import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import IDENTITY_COLUMNS, TRANSACTION_COLUMNS, raw_records_to_frame
from src.predict import BundlePredictor, load_feature_state, transform_raw_features
from src.train import train_from_scratch


EXAMPLE_TRANSACTIONS = [
    {"TransactionID": 900001, "TransactionDT": 540100, "TransactionAmt": 72.35,
     "card1": 102, "addr1": 300, "ProductCD": "W", "DeviceType": "desktop"},
    {"TransactionID": 900002, "TransactionDT": 540200, "TransactionAmt": 186.00,
     "card1": 107, "addr1": 301, "ProductCD": "C", "DeviceType": "mobile"},
]


def write_demo_csvs(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=False)
    positions = np.arange(600)
    target = (positions % 5 == 0).astype(int)
    random = np.random.default_rng(42)
    ids = 100000 + positions
    records = pd.DataFrame({
        "TransactionID": ids,
        "TransactionDT": (positions + 1) * 900,
        "TransactionAmt": random.uniform(15, 140, len(ids)) + 55 * target,
        "ProductCD": np.where(positions % 3 == 0, "C", "W"),
        "card1": 100 + positions % 11,
        "addr1": 300 + positions % 3,
        "D1": (positions % 144) / 96,
        "D15": positions % 3,
        "isFraud": target,
    })
    records.reindex(columns=[*TRANSACTION_COLUMNS, "isFraud"]).to_csv(
        data_dir / "train_transaction.csv", index=False,
    )
    identity = pd.DataFrame({"TransactionID": ids[::2], "DeviceType": "desktop"})
    identity.reindex(columns=["TransactionID", *IDENTITY_COLUMNS]).to_csv(
        data_dir / "train_identity.csv", index=False,
    )


def main():
    parser = argparse.ArgumentParser(description="Run the fraud pipeline on generated transactions")
    parser.add_argument("--output-dir", type=Path, default=Path("models/demo"))
    args = parser.parse_args()
    directory = args.output_dir
    try:
        write_demo_csvs(directory / "data")
        models_dir = directory / "bundle"
        train_from_scratch(
            directory / "data", models_dir, trials=1, n_splits=2, meta_trials=1, max_estimators=8,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    sample = directory / "requests.json"
    sample.write_text(json.dumps({"transactions": EXAMPLE_TRANSACTIONS}, indent=2) + "\n",
                      encoding="utf-8")
    predictor = BundlePredictor(models_dir)
    features = transform_raw_features(
        raw_records_to_frame(EXAMPLE_TRANSACTIONS), load_feature_state(models_dir),
    )
    print(predictor.predict(features).to_csv(), end="")
    print(f"Saved bundle to {models_dir} and API example to {sample}")


if __name__ == "__main__":
    main()
