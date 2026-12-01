import hashlib
import json
import pickle
import shutil
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from src.data import load_train_data
from src.features import build_features
from src.predict import MODEL_FILES, base_predictions, blend_predictions
from src.stacking import fit_stacking
from src.tuning import fit_model, score_model_fold, tune, tune_ensemble_weights


def _development_partitions(times, n_splits):
    tune_end, selection_start = np.searchsorted(
        times, times[[len(times) // 2, 5 * len(times) // 6]]
    )
    starts = np.r_[0, np.flatnonzero(times[1:] != times[:-1]) + 1]
    oof_starts = starts[(starts >= tune_end) & (starts < selection_start)]
    if not 0 < tune_end < selection_start < len(times) or len(oof_starts) < n_splits:
        raise ValueError("Cannot create distinct tuning, OOF and model selection periods")
    boundaries = [groups[0] for groups in np.array_split(oof_starts, n_splits)]
    boundaries.append(selection_start)
    oof_folds = [
        (slice(0, start), slice(start, end))
        for start, end in zip(boundaries, boundaries[1:])
    ]
    return tune_end, selection_start, oof_folds


def split_data(data: pd.DataFrame):
    """Split transactions chronologically into history, tuning and holdout."""
    data = data.sort_values("TransactionDT", kind="stable")
    times = data["TransactionDT"].to_numpy()
    if len(times) < 5 or not np.isfinite(times).all():
        raise ValueError("Expected at least five transactions with finite TransactionDT")

    history_end, tuning_end = np.searchsorted(
        times, times[[len(times) // 5, 4 * len(times) // 5]]
    )
    if not 0 < history_end < tuning_end < len(data):
        raise ValueError("Cannot create three chronological partitions by TransactionDT")

    return data.iloc[:history_end], data.iloc[history_end:tuning_end], data.iloc[tuning_end:]


def _tuning_folds(times, target, n_splits):
    # Split timestamp groups so transactions at the same time stay together.
    boundaries = np.r_[0, np.flatnonzero(times[1:] != times[:-1]) + 1, len(times)]
    folds = []
    for train_groups, valid_groups in TimeSeriesSplit(n_splits=n_splits).split(
        boundaries[:-1]
    ):
        train = slice(boundaries[train_groups[0]], boundaries[train_groups[-1] + 1])
        valid = slice(boundaries[valid_groups[0]], boundaries[valid_groups[-1] + 1])
        if target.iloc[train].nunique() != 2 or target.iloc[valid].nunique() != 2:
            raise ValueError(
                f"Both classes are required in training and validation for fold {len(folds) + 1}"
            )
        folds.append((train, valid))
    return folds


def _prepare_tuning_data(data_dir, n_splits):
    transactions, target = load_train_data(data_dir)
    history, tuning_data, holdout = split_data(transactions)
    y = target.loc[tuning_data.index]
    y_holdout = target.loc[holdout.index]
    if y_holdout.nunique() != 2:
        raise ValueError("Both classes are required in the final holdout")
    times = tuning_data["TransactionDT"].to_numpy()
    tune_end, selection_start, oof_folds = _development_partitions(times, n_splits)
    folds = _tuning_folds(times[:tune_end], y.iloc[:tune_end], n_splits)
    if y.iloc[selection_start:].nunique() != 2:
        raise ValueError("Both classes are required in the model selection period")
    state = build_features(history)[1]
    X = build_features(tuning_data, state)[0]
    return X, y, folds, oof_folds, selection_start, state, holdout, y_holdout


def _tune_models(X, y, folds, trials, max_estimators, seed):
    results = {}
    for name in MODEL_FILES:
        trial_estimators = []

        def objective(params):
            fold_results = [
                score_model_fold(
                    name, params, X.iloc[train], y.iloc[train], X.iloc[valid], y.iloc[valid],
                    max_estimators=max_estimators, seed=seed,
                )
                for train, valid in folds
            ]
            scores, iterations = zip(*fold_results)
            trial_estimators.append(max(1, int(np.median(iterations))))
            return float(np.mean(scores))

        params, history = tune(name, objective, trials, seed)
        best = max(history, key=lambda trial: trial["roc_auc"])
        results[name] = {
            "best_params": params,
            "best_roc_auc": best["roc_auc"],
            "estimators": trial_estimators[best["trial"]],
            "trials": history,
        }
    return results


def _oof_fingerprint(data_dir, trials, n_splits, max_estimators, seed):
    digest = hashlib.sha256()
    files = [
        data_dir / "train_transaction.csv", data_dir / "train_identity.csv",
        Path(__file__), Path(__file__).with_name("features.py"),
        Path(__file__).with_name("tuning.py"), Path(__file__).with_name("data.py"),
    ]
    for path in files:
        with path.open("rb") as file:
            digest.update(hashlib.file_digest(file, "sha256").digest())
    settings = [trials, n_splits, max_estimators, seed]
    packages = ("numpy", "pandas", "scikit-learn", "lightgbm", "xgboost", "catboost", "optuna")
    digest.update(json.dumps([settings, [version(p) for p in packages]]).encode("utf-8"))
    return digest.hexdigest()


def _build_oof(X, y, folds, results, seed):
    scores = np.full((len(X), len(MODEL_FILES)), np.nan)
    for column, name in enumerate(MODEL_FILES):
        config = results[name]
        for train, valid in folds:
            model = fit_model(
                name, config["best_params"], X.iloc[train], y.iloc[train],
                estimators=config["estimators"], seed=seed,
            )
            scores[valid, column] = model.predict_proba(X.iloc[valid])[:, 1]
    return scores[folds[0][1].start:folds[-1][1].stop]


def _load_oof_bundle(path, fingerprint, oof_index):
    report = json.loads((path / "training_results.json").read_text(encoding="utf-8"))
    with np.load(path / "oof_predictions.npz", allow_pickle=False) as cache:
        if cache["fingerprint"].item() != fingerprint:
            raise ValueError("Saved OOF do not match the data, folds or base training settings")
        if not np.array_equal(cache["transaction_ids"], oof_index.to_numpy()):
            raise ValueError("Saved OOF TransactionIDs do not match the current folds")
        if tuple(cache["model_names"]) != tuple(MODEL_FILES):
            raise ValueError("Saved OOF model names or order do not match")
        scores = cache["scores"]
    results = {name: report[name] for name in MODEL_FILES}
    return results, scores


def train_from_scratch(
    data_dir: Path, output_dir: Path, *, trials: int = 10, n_splits: int = 3,
    max_estimators: int = 5000, seed: int = 42, meta_trials: int = 10,
    reuse_oof: Path | None = None,
) -> dict:
    """Train or reuse boosters and compare them and their ensembles on the holdout."""
    if min(trials, meta_trials, max_estimators) < 1 or n_splits < 2:
        raise ValueError("Expected positive trials and estimators and at least two folds")
    if output_dir.exists():
        raise FileExistsError(f"Training output directory already exists: {output_dir}")

    fingerprint = _oof_fingerprint(data_dir, trials, n_splits, max_estimators, seed)
    X, y, folds, oof_folds, selection_start, state, holdout, y_holdout = (
        _prepare_tuning_data(data_dir, n_splits)
    )
    oof_slice = slice(oof_folds[0][1].start, selection_start)
    oof_index, oof_target = X.index[oof_slice], y.iloc[oof_slice].to_numpy()
    if reuse_oof is None:
        results = _tune_models(X, y, folds, trials, max_estimators, seed)
        oof = _build_oof(X, y, oof_folds, results, seed)
    else:
        results, oof = _load_oof_bundle(reuse_oof, fingerprint, oof_index)
    if oof.shape != (len(oof_index), len(MODEL_FILES)) or not np.all((0 <= oof) & (oof <= 1)):
        raise ValueError("Invalid OOF scores")

    weights, weighted_auc = tune_ensemble_weights(
        oof_target, dict(zip(MODEL_FILES, oof.T)), seed=seed
    )
    stack, stacking_result = fit_stacking(
        oof, oof_target, X["TransactionDT"].iloc[oof_slice].to_numpy(),
        trials=meta_trials, seed=seed,
    )
    X_holdout = build_features(holdout, state)[0]
    X_fit, y_fit = X.iloc[:selection_start], y.iloc[:selection_start]
    X_selection, y_selection = X.iloc[selection_start:], y.iloc[selection_start:]

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".training-", dir=output_dir.parent) as temp_dir:
        temporary = Path(temp_dir)
        if reuse_oof is None:
            for name, result in results.items():
                model = fit_model(
                    name, result["best_params"], X_fit, y_fit,
                    estimators=result["estimators"], seed=seed,
                )
                model_path = temporary / MODEL_FILES[name]
                if name == "lightgbm":
                    model.booster_.save_model(str(model_path))
                else:
                    model.save_model(str(model_path))
        else:
            for filename in MODEL_FILES.values():
                shutil.copyfile(reuse_oof / filename, temporary / filename)

        results.update(
            average={},
            weighted={"weights": weights, "oof_roc_auc": weighted_auc},
            stacking=stacking_result,
        )
        def candidate_scores(features):
            scores = base_predictions(features, temporary)
            for name in ("average", "weighted", "stacking"):
                scores[name] = blend_predictions(name, scores, weights=weights, stacking=stack)
            return scores

        selection_scores = candidate_scores(X_selection)
        for name, scores in selection_scores.items():
            results[name]["selection_roc_auc"] = float(roc_auc_score(y_selection, scores))
        selected = max(results, key=lambda name: results[name]["selection_roc_auc"])

        holdout_scores = candidate_scores(X_holdout)
        for name, scores in holdout_scores.items():
            results[name]["holdout_roc_auc"] = float(roc_auc_score(y_holdout, scores))
            results[name]["holdout_average_precision"] = float(average_precision_score(y_holdout, scores))
            results[name]["holdout_brier_score"] = float(brier_score_loss(y_holdout, scores))

        state["processed_columns"] = X.columns.tolist()
        np.savez_compressed(
            temporary / "oof_predictions.npz", scores=oof,
            transaction_ids=oof_index.to_numpy(), model_names=list(MODEL_FILES),
            fingerprint=fingerprint,
        )
        for filename, artifact in (
            ("feature_state.pkl", state), ("stacking_model.pkl", stack)
        ):
            with (temporary / filename).open("wb") as file:
                pickle.dump(artifact, file, protocol=pickle.HIGHEST_PROTOCOL)
        pd.DataFrame(holdout_scores, index=X_holdout.index).assign(
            isFraud=y_holdout
        ).to_csv(temporary / "holdout_predictions.csv")
        (temporary / "training_results.json").write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        manifest = {
            "format_version": 1,
            "selected_model": selected,
            "selection_metric": "selection_roc_auc",
            "selection_rows": len(X_selection),
            "holdout_rows": len(X_holdout),
        }
        (temporary / "bundle.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        temporary.rename(output_dir)
    return results
