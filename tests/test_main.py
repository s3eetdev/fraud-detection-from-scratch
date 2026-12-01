import io
import pickle
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.main import main


class PredictionCliTest(unittest.TestCase):
    def test_processed_prediction_uses_bundle_schema_without_training_csvs(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            input_path = path / "input.csv"
            input_path.write_text("TransactionID,feature\n101,0.5\n", encoding="utf-8")
            with (path / "feature_state.pkl").open("wb") as file:
                pickle.dump({"processed_columns": ["feature"]}, file)
            args = [
                "src.main", str(input_path), "--models-dir", str(path),
                "--train-dir", str(path / "missing-training"), "--model", "lightgbm",
            ]

            with (
                patch.object(sys, "argv", args),
                patch("src.main.predict_saved_model") as predict,
                redirect_stdout(io.StringIO()) as output,
            ):
                def predict_one(data, model, models_dir):
                    self.assertEqual(list(data.columns), ["feature"])
                    self.assertEqual(list(data.index), [101])
                    self.assertEqual(model, "lightgbm")
                    self.assertEqual(models_dir, path)
                    return data.rename(columns={"feature": "isFraud"}), model, {}

                predict.side_effect = predict_one
                main()

            self.assertEqual(output.getvalue().splitlines(), ["TransactionID,isFraud", "101,0.5"])
