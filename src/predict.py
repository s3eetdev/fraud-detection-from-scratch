import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data import load_input
from src.features import build_features, validate_processed_features


MODEL_FILES = {
    "lightgbm": "lightgbm_model.txt",
    "xgboost": "xgboost_model.ubj",
    "catboost": "catboost_model.cbm",
}
MODEL_CHOICES = (*MODEL_FILES, "average", "weighted", "stacking", "auto")


class _NotebookStacking:
    """Container for the fields saved by the notebook's Stacking class."""


class _NotebookUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("__main__", "Stacking"):
            return _NotebookStacking
        return super().find_class(module, name)


def load_prediction_features(input_path, identity_path, models_dir, *, expected_columns=None):
    """Load prepared features or transform raw data with the saved training state."""
    state_path = models_dir / "feature_state.pkl"
    state = None
    if expected_columns is None:
        state = load_feature_state(models_dir)
        expected_columns = state["processed_columns"]

    data, is_processed = load_input(input_path, identity_path, expected_columns=expected_columns)
    if is_processed:
        return data

    if state is None:
        if not state_path.is_file():
            raise FileNotFoundError(
                f"Raw input requires the preprocessing state in {state_path}. "
                "Use a processed CSV for the notebook models or train a new bundle with --train."
            )
        state = load_feature_state(models_dir)

    return transform_raw_features(data, state)


def load_feature_state(models_dir: Path) -> dict:
    with (models_dir / "feature_state.pkl").open("rb") as file:
        return pickle.load(file)


def transform_raw_features(data: pd.DataFrame, state: dict) -> pd.DataFrame:
    features, _ = build_features(data, state)
    validate_processed_features(features, state["processed_columns"])
    return features


def predict_saved_model(
    data: pd.DataFrame, model_name: str, models_dir: Path
) -> tuple[pd.DataFrame, str, dict[str, float]]:
    """Return predictions, the selected model, and any validation scores."""
    if model_name not in MODEL_CHOICES:
        raise ValueError(f"Unknown model: {model_name}")

    non_numeric = data.select_dtypes(exclude=["number", "bool"]).columns
    if len(non_numeric):
        raise ValueError(f"Processed features must be numeric: {non_numeric.tolist()}")

    if (models_dir / "bundle.json").is_file():
        return _predict_trained_ensemble(data, model_name, models_dir)

    if model_name in ("auto", "weighted", "stacking"):
        if (models_dir / "stacking_model.pkl").is_file():
            return _predict_trained_ensemble(data, model_name, models_dir)
        if model_name == "stacking":
            raise FileNotFoundError(f"Trained stacking model not found in {models_dir}")

    base_names = (model_name,) if model_name in MODEL_FILES else MODEL_FILES
    validation_scores = {}
    input_scores = {}
    validation_predictions = {}
    compare = model_name in ("auto", "weighted")
    if compare:
        validation_data, target = _load_validation_data(models_dir / "stacking.pkl")

    for name in base_names:
        model_path = models_dir / MODEL_FILES[name]
        columns, predict = _load_base_model(name, model_path)
        input_scores[name] = _predict(data, columns, predict, model_path)
        if compare:
            validation_predictions[name] = _predict(
                validation_data, columns, predict, model_path
            )

    if model_name in ("average", "auto"):
        input_scores["average"] = np.mean(list(input_scores.values()), axis=0)

    if compare:
        from src.tuning import tune_ensemble_weights

        weights, weighted_auc = tune_ensemble_weights(target, validation_predictions)
        input_scores["weighted"] = sum(
            weight * input_scores[name] for name, weight in weights.items()
        )
        if model_name == "auto":
            validation_predictions["average"] = np.mean(
                list(validation_predictions.values()), axis=0
            )
            validation_scores = {
                name: roc_auc_score(target, scores)
                for name, scores in validation_predictions.items()
            }
        validation_scores["weighted"] = weighted_auc

    selected = model_name
    if model_name == "auto":
        selected = max(validation_scores, key=validation_scores.__getitem__)
    predictions = pd.DataFrame({"isFraud": input_scores[selected]}, index=data.index)
    return predictions, selected, validation_scores


def base_predictions(data, models_dir, names=MODEL_FILES):
    scores = {}
    for name in names:
        path = models_dir / MODEL_FILES[name]
        columns, predict = _load_base_model(name, path)
        scores[name] = _predict(data, columns, predict, path)
    return scores


def blend_predictions(name, scores, *, weights=None, stacking=None):
    if name == "average":
        return np.mean([scores[base] for base in MODEL_FILES], axis=0)
    if name == "weighted":
        return sum(scores[base] * weights[base] for base in MODEL_FILES)
    if name == "stacking":
        meta_features = np.column_stack([scores[base] for base in MODEL_FILES])
        return stacking.predict_proba(meta_features)[:, 1]
    return scores[name]


class BundlePredictor:
    """Load the selected model once and reuse it for each request."""

    def __init__(self, models_dir: Path, model_name: str = "auto"):
        report = json.loads((models_dir / "training_results.json").read_text(encoding="utf-8"))
        manifest_path = models_dir / "bundle.json"
        selection_metric = "holdout_roc_auc"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("format_version") != 1:
                raise ValueError("Unsupported model bundle format")
            selection_metric = manifest["selection_metric"]
            winner = manifest["selected_model"]
        else:
            winner = max(report, key=lambda name: report[name][selection_metric])

        self.selected = winner if model_name == "auto" else model_name
        if self.selected not in MODEL_CHOICES[:-1] or self.selected not in report:
            raise ValueError(f"Unknown model in bundle: {self.selected}")
        self.validation_scores = {
            name: result[selection_metric]
            for name, result in report.items()
            if model_name == "auto" or name == self.selected
        }
        names = (self.selected,) if self.selected in MODEL_FILES else MODEL_FILES
        self.models = {}
        for name in names:
            path = models_dir / MODEL_FILES[name]
            columns, predict = _load_base_model(name, path)
            self.models[name] = (columns, predict, path)

        self.weights = report["weighted"]["weights"] if self.selected == "weighted" else None
        self.stacking = None
        if self.selected == "stacking":
            with (models_dir / "stacking_model.pkl").open("rb") as file:
                self.stacking = pickle.load(file)

    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        scores = {
            name: _predict(data, columns, predict, path)
            for name, (columns, predict, path) in self.models.items()
        }
        values = blend_predictions(self.selected, scores, weights=self.weights, stacking=self.stacking)
        if not np.all(np.isfinite(values)) or not np.all((0 <= values) & (values <= 1)):
            raise ValueError("Bundle did not return valid fraud probabilities")
        return pd.DataFrame({"isFraud": values}, index=data.index)


def _predict_trained_ensemble(data, model_name, models_dir):
    bundle = BundlePredictor(models_dir, model_name)
    return bundle.predict(data), bundle.selected, bundle.validation_scores


def _load_validation_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    # This pickle is the project's own notebook artifact. Load only a trusted copy.
    with path.open("rb") as source:
        artifact = _NotebookUnpickler(source).load()
    data, target = artifact.test_x, artifact.test_y
    if not data.index.equals(target.index) or set(target.unique()) != {0, 1}:
        raise ValueError(f"Invalid labeled validation data in {path}")
    return data, target


def _load_base_model(model_name: str, model_path: Path):
    if not model_path.is_file():
        raise FileNotFoundError(f"Saved model file was not found: {model_path}")

    if model_name == "lightgbm":
        from lightgbm import Booster

        model = Booster(model_file=str(model_path))
        return model.feature_name(), model.predict

    if model_name == "xgboost":
        from xgboost import XGBClassifier

        model = XGBClassifier()
        model.load_model(model_path)
        return model.get_booster().feature_names, lambda data: model.predict_proba(data)[:, 1]

    from catboost import CatBoostClassifier

    model = CatBoostClassifier()
    model.load_model(str(model_path))
    return model.feature_names_, lambda data: model.predict_proba(data)[:, 1]


def _predict(data, columns, predict, model_path: Path) -> np.ndarray:
    validate_processed_features(data, columns)
    scores = np.asarray(predict(data))
    if scores.shape != (len(data),) or not np.all((0 <= scores) & (scores <= 1)):
        raise ValueError(f"{model_path} did not return one valid fraud score per row")
    return scores
