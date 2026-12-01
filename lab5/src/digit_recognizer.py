from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

ModelName = Literal["svm_rbf", "knn"]
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PIXEL_COUNT = 64
CLASS_LABELS = tuple(range(10))
MODEL_FILES: dict[ModelName, str] = {
    "svm_rbf": "svm_rbf.joblib",
    "knn": "knn.joblib",
}
CANDIDATES: dict[ModelName, list[dict[str, Any]]] = {
    "svm_rbf": [
        {"name": "svm_rbf_c1", "params": {"C": 1.0}},
        {"name": "svm_rbf_c10", "params": {"C": 10.0}},
        {"name": "svm_rbf_c100", "params": {"C": 100.0}},
    ],
    "knn": [
        {"name": "knn_k3", "params": {"n_neighbors": 3}},
        {"name": "knn_k5", "params": {"n_neighbors": 5}},
    ],
}
MANIFEST_FIELDS = ("image_id", "image_path", "label")


def read_image_features(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as image:
        if image.format != "PNG":
            raise ValueError(f"{image_path}: expected a PNG image")
        if image.size != (8, 8):
            raise ValueError(f"{image_path}: expected an 8x8 image, got {image.width}x{image.height}")
        pixels = np.asarray(image.convert("L"), dtype=np.float32)
    return pixels.reshape(1, PIXEL_COUNT) / 255.0


def load_manifest(
    data_dir: Path, manifest_name: str
) -> tuple[list[dict[str, str]], np.ndarray, np.ndarray]:
    manifest_path = data_dir / manifest_name
    with manifest_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not set(MANIFEST_FIELDS).issubset(reader.fieldnames):
            raise ValueError(f"{manifest_path}: required columns are {', '.join(MANIFEST_FIELDS)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{manifest_path}: dataset is empty")

    data_root = data_dir.resolve()
    seen_ids: set[str] = set()
    features: list[np.ndarray] = []
    labels: list[int] = []
    for row_number, row in enumerate(rows, start=2):
        image_id = row["image_id"]
        if not image_id or image_id in seen_ids:
            raise ValueError(f"{manifest_path}:{row_number}: image_id is empty or duplicated")
        seen_ids.add(image_id)
        relative_path = row["image_path"]
        if not relative_path:
            raise ValueError(f"{manifest_path}:{row_number}: image_path is empty")
        image_path = (data_dir / relative_path).resolve()
        if not image_path.is_relative_to(data_root):
            raise ValueError(f"{manifest_path}:{row_number}: image_path must stay inside {data_dir}")
        features.append(read_image_features(image_path))
        try:
            label = int(row["label"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{manifest_path}:{row_number}: label must be an integer") from exc
        if label not in CLASS_LABELS:
            raise ValueError(f"{manifest_path}:{row_number}: label must be in range 0..9")
        labels.append(label)
    return rows, np.vstack(features), np.asarray(labels, dtype=np.int64)


def _new_classifier(model_name: ModelName, params: dict[str, Any]) -> Any:
    if model_name == "svm_rbf":
        return SVC(kernel="rbf", C=float(params["C"]), gamma="scale")
    if model_name == "knn":
        return KNeighborsClassifier(
            n_neighbors=int(params["n_neighbors"]),
            weights="distance",
            metric="euclidean",
        )
    raise ValueError(f"unknown model: {model_name}")


def _metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, Any]:
    matrix = confusion_matrix(labels, predictions, labels=CLASS_LABELS)
    confused_pairs = [
        {"actual": actual, "predicted": predicted, "count": int(matrix[actual, predicted])}
        for actual in CLASS_LABELS
        for predicted in CLASS_LABELS
        if actual != predicted and matrix[actual, predicted] > 0
    ]
    confused_pairs.sort(key=lambda pair: (-pair["count"], pair["actual"], pair["predicted"]))
    correct = int(np.count_nonzero(predictions == labels))
    return {
        "rows": int(labels.size),
        "correct": correct,
        "errors": int(labels.size - correct),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "confusion_matrix": matrix.tolist(),
        "most_confused_pairs": confused_pairs[:5],
    }


def _prediction_rows(
    rows: list[dict[str, str]], labels: np.ndarray, predictions: np.ndarray
) -> list[dict[str, Any]]:
    return [
        {
            "image_id": row["image_id"],
            "image_path": row["image_path"],
            "label": int(label),
            "prediction": int(prediction),
        }
        for row, label, prediction in zip(rows, labels, predictions, strict=True)
    ]


def _write_csv(
    rows: list[dict[str, Any]], destination: Path, fields: tuple[str, ...]
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(value: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _assert_disjoint(
    first_rows: list[dict[str, str]],
    second_rows: list[dict[str, str]],
    first_name: str,
    second_name: str,
) -> None:
    first_ids = {row["image_id"] for row in first_rows}
    second_ids = {row["image_id"] for row in second_rows}
    first_paths = {row["image_path"] for row in first_rows}
    second_paths = {row["image_path"] for row in second_rows}
    if first_ids & second_ids or first_paths & second_paths:
        raise ValueError(f"{first_name} and {second_name} contain overlapping images")


def train_models(data_dir: Path, models_dir: Path, results_dir: Path) -> dict[str, Any]:
    train_rows, train_features, train_labels = load_manifest(data_dir, "train.csv")
    validation_rows, validation_features, validation_labels = load_manifest(
        data_dir, "validation.csv"
    )
    _assert_disjoint(train_rows, validation_rows, "train", "validation")

    validation_results: dict[str, Any] = {
        "training_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "candidates": {},
        "selected_models": {},
    }
    selected_metrics: dict[ModelName, dict[str, Any]] = {}
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    combined_features = np.vstack([train_features, validation_features])
    combined_labels = np.concatenate([train_labels, validation_labels])
    for model_name, candidates in CANDIDATES.items():
        candidate_results: list[tuple[tuple[float, float], dict[str, Any], np.ndarray]] = []
        validation_results["candidates"][model_name] = {}
        for candidate in candidates:
            estimator = _new_classifier(model_name, candidate["params"])
            estimator.fit(train_features, train_labels)
            predictions = estimator.predict(validation_features).astype(np.int64)
            metrics = _metrics(validation_labels, predictions)
            metrics["params"] = candidate["params"]
            validation_results["candidates"][model_name][candidate["name"]] = metrics
            candidate_results.append(
                ((metrics["accuracy"], metrics["macro_f1"]), candidate, predictions)
            )

        _, selected_candidate, selected_predictions = max(
            candidate_results,
            key=lambda result: (
                result[0][0],
                result[0][1],
                -candidates.index(result[1]),
            ),
        )
        selected_estimator = _new_classifier(model_name, selected_candidate["params"])
        selected_estimator.fit(combined_features, combined_labels)
        selected_metrics[model_name] = validation_results["candidates"][model_name][
            selected_candidate["name"]
        ]
        validation_results["selected_models"][model_name] = {
            "candidate": selected_candidate["name"],
            "params": selected_candidate["params"],
            "accuracy": selected_metrics[model_name]["accuracy"],
            "macro_f1": selected_metrics[model_name]["macro_f1"],
        }
        joblib.dump(
            {
                "model_name": model_name,
                "candidate": selected_candidate["name"],
                "params": selected_candidate["params"],
                "estimator": selected_estimator,
                "input_shape": [8, 8],
                "pixel_scale": "grayscale intensity divided by 255",
                "training_rows": len(combined_labels),
                "training_splits": ["train", "validation"],
            },
            models_dir / MODEL_FILES[model_name],
        )
        prediction_rows = _prediction_rows(
            validation_rows, validation_labels, selected_predictions
        )
        _write_csv(
            prediction_rows,
            results_dir / f"validation_predictions_{model_name}.csv",
            ("image_id", "image_path", "label", "prediction"),
        )

    selected_model = max(
        MODEL_FILES,
        key=lambda name: (
            selected_metrics[name]["accuracy"],
            selected_metrics[name]["macro_f1"],
            -list(MODEL_FILES).index(name),
        ),
    )
    selection = {
        "selected_model": selected_model,
        "selection_metric": "validation accuracy, then macro-F1",
        "selected_candidate": validation_results["selected_models"][selected_model]["candidate"],
    }
    validation_results["default_model"] = selection
    _write_json(validation_results, results_dir / "validation_metrics.json")
    _write_json(selection, models_dir / "selection.json")
    return validation_results


def _load_model(model_path: Path) -> tuple[str, Any]:
    artifact = joblib.load(model_path)
    if (
        not isinstance(artifact, dict)
        or not {"model_name", "estimator", "input_shape"}.issubset(artifact)
    ):
        raise ValueError(f"{model_path}: not a supported digit model artifact")
    if artifact["input_shape"] != [8, 8]:
        raise ValueError(f"{model_path}: unsupported input shape {artifact['input_shape']}")
    return str(artifact["model_name"]), artifact["estimator"]


def predict_image(model_path: Path, image_path: Path) -> int:
    _, estimator = _load_model(model_path)
    predictions = estimator.predict(read_image_features(image_path))
    return int(predictions[0])


def _selected_model(models_dir: Path) -> str:
    selection_path = models_dir / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    model_name = selection.get("selected_model")
    if model_name not in MODEL_FILES:
        raise ValueError(f"{selection_path}: invalid selected_model")
    return model_name


def evaluate_models(data_dir: Path, models_dir: Path, results_dir: Path) -> dict[str, Any]:
    test_rows, test_features, test_labels = load_manifest(data_dir, "test.csv")
    results_dir.mkdir(parents=True, exist_ok=True)
    evaluation: dict[str, Any] = {"test_rows": len(test_rows), "models": {}}
    for model_name, model_file in MODEL_FILES.items():
        loaded_name, estimator = _load_model(models_dir / model_file)
        if loaded_name != model_name:
            raise ValueError(f"{model_file}: artifact contains model {loaded_name!r}")
        predictions = estimator.predict(test_features).astype(np.int64)
        metrics = _metrics(test_labels, predictions)
        prediction_rows = _prediction_rows(test_rows, test_labels, predictions)
        errors = [row for row in prediction_rows if row["label"] != row["prediction"]]
        _write_csv(
            prediction_rows,
            results_dir / f"predictions_{model_name}.csv",
            ("image_id", "image_path", "label", "prediction"),
        )
        _write_csv(
            errors,
            results_dir / f"errors_{model_name}.csv",
            ("image_id", "image_path", "label", "prediction"),
        )
        _write_csv(
            [
                {
                    "actual": actual,
                    **{
                        str(predicted): metrics["confusion_matrix"][actual][predicted]
                        for predicted in CLASS_LABELS
                    },
                }
                for actual in CLASS_LABELS
            ],
            results_dir / f"confusion_matrix_{model_name}.csv",
            ("actual", *(str(label) for label in CLASS_LABELS)),
        )
        evaluation["models"][model_name] = {
            **metrics,
            "prediction_file": f"predictions_{model_name}.csv",
            "error_file": f"errors_{model_name}.csv",
        }
    _write_json(evaluation, results_dir / "test_metrics.json")
    return evaluation


def main(argv: list[str] | None = None) -> int:
    data_default = PROJECT_ROOT / "data"
    models_default = PROJECT_ROOT / "models"
    results_default = PROJECT_ROOT / "results"
    parser = argparse.ArgumentParser(description="Local 8x8 handwritten digit recognizer")
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser(
        "train", help="select settings on validation and save final models"
    )
    train_parser.add_argument("--data-dir", type=Path, default=data_default)
    train_parser.add_argument("--models-dir", type=Path, default=models_default)
    train_parser.add_argument("--results-dir", type=Path, default=results_default)

    evaluate_parser = commands.add_parser(
        "evaluate", help="evaluate saved models on the held-out test split"
    )
    evaluate_parser.add_argument("--data-dir", type=Path, default=data_default)
    evaluate_parser.add_argument("--models-dir", type=Path, default=models_default)
    evaluate_parser.add_argument("--results-dir", type=Path, default=results_default)

    predict_parser = commands.add_parser(
        "predict", help="predict one 8x8 PNG without its label"
    )
    predict_parser.add_argument("--image", type=Path, required=True)
    predict_parser.add_argument("--model", choices=("best", *MODEL_FILES), default="best")
    predict_parser.add_argument("--models-dir", type=Path, default=models_default)

    args = parser.parse_args(argv)
    if args.command == "train":
        result = train_models(args.data_dir, args.models_dir, args.results_dir)
        for model_name, selection in result["selected_models"].items():
            print(
                f"{model_name} ({selection['candidate']}): validation accuracy "
                f"{selection['accuracy']:.4f}"
            )
        print(f"Selected default: {result['default_model']['selected_model']}")
    elif args.command == "evaluate":
        result = evaluate_models(args.data_dir, args.models_dir, args.results_dir)
        for model_name, metrics in result["models"].items():
            print(
                f"{model_name}: {metrics['correct']}/{result['test_rows']} correct "
                f"({metrics['accuracy']:.4f}); errors={metrics['errors']}"
            )
    elif args.command == "predict":
        model_name = _selected_model(args.models_dir) if args.model == "best" else args.model
        model_path = args.models_dir / MODEL_FILES[model_name]
        print(predict_image(model_path, args.image))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
