import csv
import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

from src.model import SpamCascade, cascade_predictions
from src.spam_detector import (
    DEFAULT_C,
    DEFAULT_TRIALS,
    FEATURE_COLUMNS,
    ROOT,
    build_parser,
    feature_matrix,
    label_vector,
    optimize_parameters,
    read_dataset,
    run_experiment,
    save_model,
    score_predictions,
    train_ensemble,
    train_model,
    weighted_error_cost,
)


class DatasetTests(unittest.TestCase):
    def test_course_partitions_have_expected_schema_and_sizes(self):
        train = read_dataset(ROOT / "data" / "train.csv")
        validation = read_dataset(ROOT / "data" / "validation.csv")

        self.assertEqual(len(train), 180)
        self.assertEqual(Counter(row["label"] for row in train), {"ham": 120, "spam": 60})
        self.assertEqual(len(validation), 60)
        self.assertEqual(
            Counter(row["label"] for row in validation), {"ham": 40, "spam": 20}
        )
        self.assertFalse(
            {row["message_id"] for row in train}
            & {row["message_id"] for row in validation}
        )
        self.assertEqual(feature_matrix(train).shape, (180, len(FEATURE_COLUMNS)))
        self.assertEqual(set(label_vector(train)), {0, 1})

    def test_identifiers_labels_and_text_are_not_features(self):
        row = {column: "0" for column in FEATURE_COLUMNS}
        row.update(message_id="first", label="spam", text="original text")
        first = feature_matrix([row])
        row.update(message_id="second", label="ham", text="changed text")
        self.assertEqual(feature_matrix([row]).tolist(), first.tolist())

    def test_rejects_duplicate_ids_and_invalid_numeric_features(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "messages.csv"
            columns = ["message_id", "label", *FEATURE_COLUMNS]
            row = ["same", "ham", *["0"] * len(FEATURE_COLUMNS)]
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(columns)
                writer.writerow(row)
                writer.writerow(row)
            with self.assertRaisesRegex(ValueError, "duplicate message_id"):
                read_dataset(path)

            row[2] = "nan"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(columns)
                writer.writerow(row)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                read_dataset(path)

    def test_rejects_data_that_disagrees_with_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            columns = ["message_id", "label", *FEATURE_COLUMNS]
            row = ["one", "ham", *["0"] * len(FEATURE_COLUMNS)]
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(columns)
                writer.writerow(row)
            (path.parent / "manifest.json").write_text(
                json.dumps({"files": {"train.csv": {"sha256": "0" * 64}}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "hash does not match"):
                read_dataset(path)

    def test_rejects_malformed_manifest_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            path.write_text("message_id,label\nid,ham\n", encoding="utf-8")
            (path.parent / "manifest.json").write_text("{", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid JSON manifest"):
                read_dataset(path)

    def test_training_saves_reloadable_scaler_and_classifier(self):
        rows = read_dataset(ROOT / "data" / "train.csv")
        model = train_model(rows)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "models" / "spam.joblib"
            save_model(model, path)
            loaded = joblib.load(path)

        self.assertEqual(model[-1].C, DEFAULT_C)
        self.assertEqual(
            model.predict_proba(feature_matrix(rows)).tolist(),
            loaded.predict_proba(feature_matrix(rows)).tolist(),
        )

    def test_training_rejects_invalid_regularization(self):
        rows = read_dataset(ROOT / "data" / "train.csv")
        with self.assertRaisesRegex(ValueError, "C must be"):
            train_model(rows, c=0)

    def test_weighted_objective_charges_false_negative_twice(self):
        self.assertEqual(weighted_error_cost({"fp": 1, "fn": 0}), 1)
        self.assertEqual(weighted_error_cost({"fp": 0, "fn": 1}), 2)

    def test_optuna_rejects_zero_trials(self):
        rows = read_dataset(ROOT / "data" / "train.csv")
        with self.assertRaisesRegex(ValueError, "at least one"):
            optimize_parameters(rows, n_trials=0)

    def test_optuna_rejects_class_counts_too_small_for_nested_cv(self):
        rows = [
            {"label": label}
            for label in ("ham", "spam")
            for _ in range(6)
        ]
        with self.assertRaisesRegex(ValueError, "at least five examples per class"):
            optimize_parameters(rows, n_trials=1)

    def test_stacking_uses_oof_probabilities_and_all_train_rows(self):
        rows = read_dataset(ROOT / "data" / "train.csv")
        model = train_ensemble(rows)
        meta_features = model.transform(feature_matrix(rows))

        self.assertEqual(meta_features.shape, (180, len(FEATURE_COLUMNS) + 2))
        self.assertEqual(model.final_estimator_.class_count_.sum(), 180)

    def test_rf_gate_shortcuts_only_high_confidence_spam(self):
        rows = [
            {"message_id": "gate"},
            {"message_id": "verifier"},
            {"message_id": "reject"},
        ]
        predictions = cascade_predictions(
            rows,
            logistic_probabilities=np.array([0.3, 0.4, 0.4]),
            forest_probabilities=np.array([0.95, 0.8, 0.8]),
            verifier_probabilities=np.array([0.1, 0.8, 0.49]),
        )
        self.assertEqual(predictions[0]["route"], "rf_high_confidence")
        self.assertEqual(predictions[0]["prediction"], "spam")
        self.assertEqual(predictions[1]["route"], "gaussian_nb_meta")
        self.assertEqual(predictions[1]["prediction"], "spam")
        self.assertEqual(predictions[2]["route"], "gaussian_nb_meta")
        self.assertEqual(predictions[2]["prediction"], "ham")

    def test_scoring_joins_by_id_and_rejects_mismatched_messages(self):
        predictions = [
            {"message_id": "b", "p_spam": 0.8, "prediction": "spam"},
            {"message_id": "a", "p_spam": 0.2, "prediction": "ham"},
        ]
        references = [
            {"message_id": "a", "label": "spam"},
            {"message_id": "b", "label": "ham"},
        ]
        metrics = score_predictions(predictions, references)
        self.assertEqual((metrics["fp"], metrics["fn"], metrics["errors"]), (1, 1, 2))
        with self.assertRaisesRegex(ValueError, "different message IDs"):
            score_predictions(predictions, [{"message_id": "other", "label": "ham"}])
        with self.assertRaisesRegex(ValueError, "invalid label"):
            score_predictions(
                [{"message_id": "a", "prediction": "maybe"}],
                [{"message_id": "a", "label": "spam"}],
            )

    def test_cli_defaults_and_end_to_end_artifacts(self):
        args = build_parser().parse_args([])
        self.assertEqual(args.train_data, ROOT / "data" / "train.csv")
        self.assertEqual(args.validation_data, ROOT / "data" / "validation.csv")
        self.assertEqual(args.trials, DEFAULT_TRIALS)
        self.assertIn(f"default: {DEFAULT_TRIALS}", build_parser().format_help())

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            model_path = base / "model.joblib"
            metrics = run_experiment(
                ROOT / "data" / "train.csv",
                ROOT / "data" / "validation.csv",
                model_path,
                base / "results",
                n_trials=1,
            )
            with (base / "results" / "predictions.csv").open(
                encoding="utf-8", newline=""
            ) as stream:
                reader = csv.DictReader(stream)
                predictions = list(reader)
            self.assertEqual(
                reader.fieldnames,
                [
                    "message_id",
                    "p_logistic",
                    "p_rf",
                    "p_nb",
                    "p_spam",
                    "route",
                    "prediction",
                ],
            )
            self.assertEqual(len(predictions), 60)
            self.assertNotIn("label", reader.fieldnames)
            self.assertTrue(
                all(
                    0 <= float(row[column]) <= 1
                    for row in predictions
                    for column in ("p_logistic", "p_rf", "p_nb", "p_spam")
                )
            )
            self.assertEqual(metrics["n"], 60)
            self.assertEqual(
                metrics["tp"] + metrics["tn"] + metrics["fp"] + metrics["fn"], 60
            )
            self.assertTrue((base / "model.joblib").is_file())
            self.assertTrue((base / "results" / "metrics.json").is_file())
            self.assertTrue((base / "results" / "baseline_metrics.json").is_file())
            self.assertTrue((base / "results" / "optimization.json").is_file())
            optimization = json.loads(
                (base / "results" / "optimization.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                set(optimization["best_params"]),
                {"logistic_c", "nb_threshold", "rf_gate_threshold"},
            )
            self.assertEqual(optimization["fn_cost_weight"], 2)
            loaded_model = joblib.load(model_path)
            self.assertIsInstance(loaded_model, SpamCascade)
            self.assertEqual(type(loaded_model).__module__, "src.model")
            validation_rows = read_dataset(ROOT / "data" / "validation.csv")
            loaded_predictions = loaded_model.predict(
                feature_matrix(validation_rows)
            )
            np.testing.assert_array_equal(
                loaded_predictions, [row["prediction"] for row in predictions]
            )
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import joblib, sys; joblib.load(sys.argv[1])",
                    str(model_path),
                ],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )


if __name__ == "__main__":
    unittest.main()
