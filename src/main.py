import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

from src.data import load_train_data
from src.features import build_features
from src.predict import MODEL_CHOICES, load_prediction_features, predict_saved_model


DEFAULT_TRAIN_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
DEFAULT_TRAIN_OUTPUT = DEFAULT_MODELS_DIR / "trained"


def _training_feature_columns(train_dir: Path) -> pd.Index:
    training_data, _target = load_train_data(train_dir)
    training_features, _state = build_features(training_data)
    return training_features.columns


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fraud models or predict with saved models.")
    parser.add_argument(
        "input", nargs="?", type=Path, help="Raw transactions or processed features CSV"
    )
    parser.add_argument("--identity", type=Path, help="Identity CSV for raw input")
    parser.add_argument(
        "--train-dir", type=Path, default=DEFAULT_TRAIN_DIR,
        help="Directory containing train_transaction.csv and train_identity.csv",
    )
    parser.add_argument("--model", choices=MODEL_CHOICES, default="auto")
    parser.add_argument("--models-dir", type=Path, help="Directory to load or save models")
    parser.add_argument("--train", action="store_true", help="Tune and train three new models")
    parser.add_argument("--trials", type=int, default=10, help="Optuna trials per model")
    parser.add_argument("--folds", type=int, default=3, help="Time-ordered folds for tuning")
    parser.add_argument("--meta-trials", type=int, default=10, help="Optuna trials for stacking")
    parser.add_argument("--reuse-oof", type=Path, help="Reuse OOF and boosters from this training run")
    parser.add_argument(
        "--max-estimators", type=int, default=5000, help="Maximum boosting rounds per fold"
    )
    args = parser.parse_args()

    if not args.train and args.input is None:
        parser.error("input is required for prediction")

    try:
        models_dir = args.models_dir
        expected_columns = None
        if args.train:
            from src.train import train_from_scratch

            models_dir = models_dir or DEFAULT_TRAIN_OUTPUT
            results = train_from_scratch(
                args.train_dir, models_dir, trials=args.trials, n_splits=args.folds,
                max_estimators=args.max_estimators, meta_trials=args.meta_trials,
                reuse_oof=args.reuse_oof,
            )
            diagnostics = sys.stdout if args.input is None else sys.stderr
            for name, result in results.items():
                print(
                    f"{name} | holdout ROC-AUC: {result['holdout_roc_auc']:.6f}",
                    file=diagnostics,
                )
            print(f"Saved trained models to {models_dir}", file=diagnostics)
            if args.input is None:
                winner = max(results, key=lambda name: results[name]["selection_roc_auc"])
                print(f"Selected model: {winner}")
                return
        else:
            if models_dir is None:
                models_dir = (
                    DEFAULT_TRAIN_OUTPUT
                    if (DEFAULT_TRAIN_OUTPUT / "feature_state.pkl").is_file()
                    else DEFAULT_MODELS_DIR
                )
            if not (models_dir / "feature_state.pkl").is_file():
                expected_columns = _training_feature_columns(args.train_dir)

        data = load_prediction_features(
            args.input, args.identity, models_dir, expected_columns=expected_columns
        )
        predictions, selected, validation_scores = predict_saved_model(
            data, args.model, models_dir
        )
    except (OSError, ValueError, csv.Error, NotImplementedError) as error:
        parser.error(str(error))

    if not args.train:
        for name, score in validation_scores.items():
            print(f"{name} | validation ROC-AUC: {score:.6f}", file=sys.stderr)
    if args.train or args.model == "auto":
        print(f"Selected model: {selected}", file=sys.stderr)
    predictions.to_csv(sys.stdout, index=predictions.index.name == "TransactionID")


if __name__ == "__main__":
    main()
