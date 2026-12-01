import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.api import create_app
from src.data import load_train_data, raw_records_to_frame
from src.demo import EXAMPLE_TRANSACTIONS, write_demo_csvs
from src.predict import load_feature_state, transform_raw_features
from src.train import _development_partitions, split_data, train_from_scratch


class LifecycleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        root = Path(temporary.name)
        data_dir, training_bundle = root / "data", root / "trained"
        write_demo_csvs(data_dir)
        cls.results = train_from_scratch(
            data_dir, training_bundle, trials=1, n_splits=2, meta_trials=1, max_estimators=8,
        )
        cls.bundle = root / "portable"
        cls.bundle.mkdir()
        for artifact in training_bundle.iterdir():
            if artifact.name not in {"oof_predictions.npz", "holdout_predictions.csv"}:
                shutil.copyfile(artifact, cls.bundle / artifact.name)
        shutil.rmtree(data_dir)
        cls.state = load_feature_state(cls.bundle)
        cls.client = cls.enterClassContext(TestClient(create_app(cls.bundle)))

    def test_api_scores_one_and_batch_after_copying_bundle(self):
        chosen = max(self.results, key=lambda name: self.results[name]["selection_roc_auc"])
        manifest = json.loads((self.bundle / "bundle.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["selected_model"], chosen)
        self.assertIn("holdout_average_precision", self.results[chosen])
        self.assertIn("holdout_brier_score", self.results[chosen])
        self.assertEqual(self.client.get("/health").json(), {"status": "ok", "model": chosen})

        one = self.client.post("/predict", json=EXAMPLE_TRANSACTIONS[0])
        batch = self.client.post("/predict/batch", json={"transactions": EXAMPLE_TRANSACTIONS})
        self.assertEqual(one.status_code, 200, one.text)
        self.assertEqual(batch.status_code, 200, batch.text)
        self.assertEqual(one.json()["transaction_id"], 900001)
        self.assertEqual([row["transaction_id"] for row in batch.json()], [900001, 900002])
        self.assertAlmostEqual(one.json()["fraud_probability"], batch.json()[0]["fraud_probability"])
        self.assertTrue(all(0 <= row["fraud_probability"] <= 1 for row in batch.json()))
        self.assertIn("fraud_transactions_scored_total 3", self.client.get("/metrics").text)

    def test_api_rejects_bad_inputs(self):
        for changes in ({"misspelled": 1}, {"D9": "x"}, {"TransactionID": True}, {"TransactionAmt": -1}):
            with self.subTest(changes=changes):
                result = self.client.post("/predict", json={**EXAMPLE_TRANSACTIONS[0], **changes})
                self.assertEqual(result.status_code, 422, result.text)
        result = self.client.post("/predict/batch", json={"transactions": [EXAMPLE_TRANSACTIONS[0]] * 2})
        self.assertEqual(result.status_code, 422, result.text)
        self.assertIn('status="422"', self.client.get("/metrics").text)

    def test_csv_and_json_have_the_same_features(self):
        with TemporaryDirectory() as temporary:
            data_dir = Path(temporary) / "data"
            write_demo_csvs(data_dir)
            csv_frame, _ = load_train_data(data_dir)
            index = [100002, 100000, 100001]
            row = csv_frame.loc[index]
            restored = row.astype(object).where(row.notna(), None).copy()
            records = restored.reset_index().to_dict("records")
            api_frame = raw_records_to_frame(records)
            csv_features = transform_raw_features(row, self.state)
            api_features = transform_raw_features(api_frame, self.state)
            pd.testing.assert_frame_equal(csv_features, api_features)


class DataValidationTest(unittest.TestCase):
    def test_timestamp_groups_do_not_cross_periods(self):
        data = pd.DataFrame({"TransactionDT": np.repeat(np.arange(100), 3)})
        history, development, holdout = split_data(data.iloc[::-1])
        times = development["TransactionDT"].to_numpy()
        tune_end, selection_start, oof_folds = _development_partitions(times, 3)
        self.assertLess(history["TransactionDT"].max(), times[0])
        self.assertLess(times[tune_end - 1], times[oof_folds[0][1].start])
        self.assertLess(times[selection_start - 1], times[selection_start])
        self.assertLess(times[-1], holdout["TransactionDT"].min())
        for train, validation in oof_folds:
            self.assertLess(times[train.stop - 1], times[validation.start])

    def test_csv_rejects_duplicate_headers_and_identity_ids(self):
        with TemporaryDirectory() as temporary:
            data_dir = Path(temporary) / "data"
            write_demo_csvs(data_dir)
            identity_path = data_dir / "train_identity.csv"
            header, *rows = identity_path.read_text(encoding="utf-8").splitlines()
            identity_path.write_text(header + ",DeviceType\n" + "\n".join(rows) + "\n",
                                     encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate columns"):
                load_train_data(data_dir)
            identity_path.write_text("\n".join([header, *rows, rows[0]]) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate TransactionID"):
                load_train_data(data_dir)
