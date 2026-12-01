import csv
import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.svm import SVC

from src.digit_recognizer import (
    evaluate_models,
    load_manifest,
    predict_image,
    read_image_features,
    train_models,
)


def _write_split(data_dir: Path, name: str, examples_per_class: int) -> None:
    rows = []
    for label in range(10):
        pixels = np.zeros((8, 8), dtype=np.uint8)
        pixels.flat[label] = 255
        for sample in range(examples_per_class):
            image_id = f"{name}-{label}-{sample}"
            image_path = f"images/{image_id}.png"
            destination = data_dir / image_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels).save(destination)
            rows.append(
                {"image_id": image_id, "image_path": image_path, "label": str(label)}
            )
    with (data_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=("image_id", "image_path", "label"))
        writer.writeheader()
        writer.writerows(rows)


class DigitRecognizerTests(unittest.TestCase):
    def test_reads_png_as_normalized_row_major_features(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / "digit.png"
            pixels = np.zeros((8, 8), dtype=np.uint8)
            pixels[0, 0] = 255
            pixels[7, 7] = 128
            Image.fromarray(pixels).save(image_path)

            features = read_image_features(image_path)

        self.assertEqual(features.shape, (1, 64))
        self.assertEqual(features[0, 0], 1.0)
        self.assertAlmostEqual(float(features[0, 63]), 128 / 255)

    def test_rejects_non_8_by_8_png(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / "wrong-size.png"
            Image.new("L", (9, 8)).save(image_path)

            with self.assertRaisesRegex(ValueError, "expected an 8x8 image"):
                read_image_features(image_path)

    def test_load_manifest_rejects_paths_outside_data_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            with (root / "train.csv").open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(
                    output, fieldnames=("image_id", "image_path", "label")
                )
                writer.writeheader()
                writer.writerow(
                    {"image_id": "outside", "image_path": "../outside.png", "label": "0"}
                )

            with self.assertRaisesRegex(ValueError, "must stay inside"):
                load_manifest(root, "train.csv")

    def test_training_evaluation_and_saved_model_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "data"
            models_dir = root / "models"
            results_dir = root / "results"
            data_dir.mkdir()
            _write_split(data_dir, "train", 6)
            _write_split(data_dir, "validation", 2)
            _write_split(data_dir, "test", 2)

            training_result = train_models(data_dir, models_dir, results_dir)
            evaluation = evaluate_models(data_dir, models_dir, results_dir)
            test_image = data_dir / "images/test-3-0.png"
            prediction = predict_image(models_dir / "svm_rbf.joblib", test_image)
            selection = json.loads((models_dir / "selection.json").read_text())
            prediction_csv = (results_dir / "predictions_svm_rbf.csv").read_bytes()

        self.assertEqual(training_result["training_rows"], 60)
        self.assertEqual(training_result["validation_rows"], 20)
        self.assertEqual(selection["selected_model"], "svm_rbf")
        self.assertEqual(evaluation["test_rows"], 20)
        self.assertEqual(evaluation["models"]["svm_rbf"]["correct"], 20)
        self.assertEqual(prediction, 3)
        self.assertNotIn(b"\r\n", prediction_csv)

    def test_prediction_uses_saved_model_without_a_label(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_path = root / "digit.png"
            Image.new("L", (8, 8), color=0).save(image_path)
            model_path = root / "model.joblib"
            features = np.vstack([np.zeros((1, 64)), np.ones((1, 64))])
            estimator = SVC(kernel="linear").fit(features, np.asarray([0, 1]))
            joblib.dump(
                {
                    "model_name": "svm_rbf",
                    "estimator": estimator,
                    "input_shape": [8, 8],
                },
                model_path,
            )

            prediction = predict_image(model_path, image_path)

        self.assertEqual(prediction, 0)


if __name__ == "__main__":
    unittest.main()
