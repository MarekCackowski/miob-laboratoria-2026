"""Local spam classification prototype."""

import argparse
import csv
import hashlib
import json
import math
import platform
import warnings
from pathlib import Path

import joblib
import numpy as np
import optuna
import sklearn
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.model import (
    DEFAULT_RF_GATE_THRESHOLD,
    DEFAULT_THRESHOLD,
    SpamCascade,
)

DEFAULT_C = 0.01
DEFAULT_TRIALS = 8
OPTIMIZATION_CV_FOLDS = 3
FN_COST_WEIGHT = 2
ROOT = Path(__file__).resolve().parents[1]
FEATURE_COLUMNS = (
    "free_rate",
    "money_rate",
    "remove_rate",
    "exclamation_rate",
    "dollar_rate",
    "capital_run_mean",
)
REQUIRED_COLUMNS = ("message_id", "label", *FEATURE_COLUMNS)


def read_dataset(path: Path) -> list[dict[str, str]]:
    """Load labeled messages and reject malformed rows before model use."""
    manifest_path = path.parent / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"{manifest_path}: invalid JSON manifest") from error
        try:
            expected_hash = manifest["files"][path.name]["sha256"]
        except (KeyError, TypeError) as error:
            raise ValueError(f"{manifest_path}: missing hash for {path.name}") from error
        if _sha256(path) != expected_hash:
            raise ValueError(f"{path}: hash does not match the data manifest")

    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        if columns is None or len(columns) != len(set(columns)):
            raise ValueError(f"{path}: missing or duplicate CSV column names")
        missing = set(REQUIRED_COLUMNS) - set(columns)
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing))}")

        rows = list(reader)

    if not rows:
        raise ValueError(f"{path}: dataset is empty")

    identifiers: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        if None in row or any(row.get(column) in (None, "") for column in REQUIRED_COLUMNS):
            raise ValueError(f"{path}: incomplete row {row_number}")
        message_id = row["message_id"]
        if message_id in identifiers:
            raise ValueError(f"{path}: duplicate message_id {message_id!r}")
        identifiers.add(message_id)
        if row["label"] not in ("ham", "spam"):
            raise ValueError(f"{path}: invalid label at row {row_number}")
        for column in FEATURE_COLUMNS:
            try:
                value = float(row[column])
            except ValueError as error:
                raise ValueError(
                    f"{path}: non-numeric feature {column!r} at row {row_number}"
                ) from error
            if not math.isfinite(value):
                raise ValueError(f"{path}: non-finite feature {column!r} at row {row_number}")
    return rows


def feature_matrix(rows: list[dict[str, str]]) -> np.ndarray:
    """Select only the six numeric model features."""
    return np.asarray(
        [[float(row[column]) for column in FEATURE_COLUMNS] for row in rows],
        dtype=float,
    )


def label_vector(rows: list[dict[str, str]]) -> np.ndarray:
    return np.asarray([int(row["label"] == "spam") for row in rows], dtype=int)


def train_model(rows: list[dict[str, str]], c: float = DEFAULT_C) -> Pipeline:
    if not math.isfinite(c) or c <= 0:
        raise ValueError("C must be a finite positive number")
    labels = label_vector(rows)
    if len(set(labels.tolist())) != 2:
        raise ValueError("Training data must contain both ham and spam messages")

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c, solver="lbfgs", max_iter=2000, random_state=2026),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(feature_matrix(rows), labels)
    return model


def train_ensemble(
    rows: list[dict[str, str]], c: float = DEFAULT_C
) -> StackingClassifier:
    labels = label_vector(rows)
    if len(set(labels.tolist())) != 2:
        raise ValueError("Training data must contain both ham and spam messages")
    if len(rows) < 5 or min(np.bincount(labels)) < 5:
        raise ValueError("Stacked training needs at least five examples of each class")
    if not math.isfinite(c) or c <= 0:
        raise ValueError("C must be a finite positive number")

    model = StackingClassifier(
        estimators=[
            (
                "logistic",
                make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        C=c, solver="lbfgs", max_iter=2000, random_state=2026
                    ),
                ),
            ),
            (
                "random_forest",
                RandomForestClassifier(
                    n_estimators=300,
                    class_weight="balanced",
                    random_state=2026,
                    n_jobs=1,
                ),
            ),
        ],
        final_estimator=GaussianNB(),
        stack_method="predict_proba",
        passthrough=True,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=2026),
        n_jobs=1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(feature_matrix(rows), labels)
    return model


def weighted_error_cost(metrics: dict[str, int | float]) -> int:
    return int(metrics["fp"] + FN_COST_WEIGHT * metrics["fn"])


def optimize_parameters(
    rows: list[dict[str, str]], n_trials: int = DEFAULT_TRIALS
) -> optuna.study.Study:
    if n_trials < 1:
        raise ValueError("Optuna trial count must be at least one")

    labels = label_vector(rows)
    class_counts = np.bincount(labels, minlength=2)
    if min(class_counts) < OPTIMIZATION_CV_FOLDS:
        raise ValueError(
            f"Optimization requires at least {OPTIMIZATION_CV_FOLDS} examples per class"
        )
    cv = StratifiedKFold(
        n_splits=OPTIMIZATION_CV_FOLDS, shuffle=True, random_state=2026
    )
    folds = list(cv.split(np.zeros(len(rows)), labels))
    for train_indices, _ in folds:
        fold_class_counts = np.bincount(labels[train_indices], minlength=2)
        if min(fold_class_counts) < 5:
            raise ValueError(
                "Each optimization fold needs at least five examples per class "
                "for the inner stacking CV"
            )

    def objective(trial: optuna.Trial) -> float:
        c = trial.suggest_float("logistic_c", 1e-4, 10.0, log=True)
        threshold = trial.suggest_float("nb_threshold", 0.05, 0.95)
        rf_gate_threshold = trial.suggest_float(
            "rf_gate_threshold", 0.8, 1.0
        )
        total_cost = 0

        for train_indices, validation_indices in folds:
            fold_train = [rows[int(index)] for index in train_indices]
            fold_validation = [rows[int(index)] for index in validation_indices]
            stacked_model = train_ensemble(fold_train, c=c)
            model = SpamCascade(
                stacked_model,
                nb_threshold=threshold,
                rf_gate_threshold=rf_gate_threshold,
            )
            features = feature_matrix(fold_validation)
            predictions = model.predict_details(
                [row["message_id"] for row in fold_validation], features
            )
            total_cost += weighted_error_cost(
                score_predictions(predictions, fold_validation)
            )
        return total_cost / len(rows)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=2026, n_startup_trials=4),
    )
    study.optimize(objective, n_trials=n_trials, n_jobs=1, show_progress_bar=False)
    return study


def save_model(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def score_predictions(
    predictions: list[dict[str, str | float]],
    references: list[dict[str, str]],
) -> dict[str, int | float]:
    if not predictions:
        raise ValueError("Cannot score an empty set of predictions")
    reference_by_id = {row["message_id"]: row["label"] for row in references}
    if len(reference_by_id) != len(references):
        raise ValueError("References contain duplicate message IDs")
    if any(label not in ("ham", "spam") for label in reference_by_id.values()):
        raise ValueError("References contain an invalid label")
    prediction_ids = [row["message_id"] for row in predictions]
    if len(prediction_ids) != len(set(prediction_ids)):
        raise ValueError("Predictions contain duplicate message IDs")
    if any(row["prediction"] not in ("ham", "spam") for row in predictions):
        raise ValueError("Predictions contain an invalid label")
    if set(prediction_ids) != set(reference_by_id):
        raise ValueError("Predictions and references contain different message IDs")

    tp = tn = fp = fn = 0
    for prediction in predictions:
        actual_spam = reference_by_id[prediction["message_id"]] == "spam"
        predicted_spam = prediction["prediction"] == "spam"
        if actual_spam and predicted_spam:
            tp += 1
        elif actual_spam:
            fn += 1
        elif predicted_spam:
            fp += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": len(predictions),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "errors": fp + fn,
        "accuracy": (tp + tn) / len(predictions),
        "precision": precision,
        "recall": recall,
        "f1": (2 * precision * recall / (precision + recall))
        if precision + recall
        else 0.0,
    }


def run_experiment(
    train_path: Path,
    validation_path: Path,
    model_path: Path,
    results_dir: Path,
    n_trials: int = DEFAULT_TRIALS,
) -> dict[str, int | float]:
    train_rows = read_dataset(train_path)
    validation_rows = read_dataset(validation_path)
    train_ids = {row["message_id"] for row in train_rows}
    validation_ids = {row["message_id"] for row in validation_rows}
    if train_ids & validation_ids:
        raise ValueError("Training and validation data contain overlapping message IDs")

    study = optimize_parameters(train_rows, n_trials=n_trials)
    best_params = study.best_params
    c = best_params["logistic_c"]
    threshold = best_params["nb_threshold"]
    rf_gate_threshold = best_params["rf_gate_threshold"]

    validation_features = feature_matrix(validation_rows)
    baseline_model = train_model(train_rows, c=DEFAULT_C)
    baseline_probabilities = baseline_model.predict_proba(validation_features)[:, 1]
    baseline_predictions = [
        {
            "message_id": row["message_id"],
            "prediction": "spam"
            if probability >= DEFAULT_THRESHOLD
            else "ham",
        }
        for row, probability in zip(
            validation_rows, baseline_probabilities, strict=True
        )
    ]
    baseline_metrics = score_predictions(baseline_predictions, validation_rows)

    model = SpamCascade(
        train_ensemble(train_rows, c=c),
        nb_threshold=threshold,
        rf_gate_threshold=rf_gate_threshold,
    )
    predictions = model.predict_details(
        [row["message_id"] for row in validation_rows], validation_features
    )
    metrics = score_predictions(predictions, validation_rows)

    save_model(model, model_path)
    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / "predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "message_id",
                "p_logistic",
                "p_rf",
                "p_nb",
                "p_spam",
                "route",
                "prediction",
            ),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(predictions)
    (results_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    (results_dir / "baseline_metrics.json").write_text(
        json.dumps(baseline_metrics, indent=2) + "\n", encoding="utf-8"
    )
    optimization = {
        "objective": "(FP + 2 * FN) / n, averaged across 3 stratified CV folds",
        "fn_cost_weight": FN_COST_WEIGHT,
        "cv_folds": OPTIMIZATION_CV_FOLDS,
        "trials": len(study.trials),
        "best_value": study.best_value,
        "best_params": best_params,
        "trial_results": [
            {
                "number": trial.number,
                "state": trial.state.name,
                "value": trial.value,
                "params": trial.params,
            }
            for trial in study.trials
        ],
    }
    (results_dir / "optimization.json").write_text(
        json.dumps(optimization, indent=2) + "\n", encoding="utf-8"
    )
    run_metadata = {
        "model": "LogisticRegression + RandomForest -> GaussianNB",
        "C": c,
        "threshold": threshold,
        "rf_gate_threshold": rf_gate_threshold,
        "optimization_trials": len(study.trials),
        "optimization_objective": optimization["objective"],
        "fn_cost_weight": FN_COST_WEIGHT,
        "stacking": "5-fold stratified out-of-fold probabilities; passthrough enabled",
        "features": list(FEATURE_COLUMNS),
        "training_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "training_sha256": _sha256(train_path),
        "validation_sha256": _sha256(validation_path),
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
    }
    (results_dir / "run.json").write_text(
        json.dumps(run_metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--train-data",
        type=Path,
        default=ROOT / "data" / "train.csv",
        help="Training partition CSV.",
    )
    parser.add_argument(
        "--validation-data",
        type=Path,
        default=ROOT / "data" / "validation.csv",
        help="Held-out validation partition CSV.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=ROOT / "models" / "spam_model.joblib",
        help="Output path for the trained ensemble.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "results",
        help="Directory for predictions and metrics.",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=DEFAULT_TRIALS,
        help=(
            "Number of bounded Optuna trials; tuning uses training data only "
            "and scores FN twice as FP."
        ),
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        metrics = run_experiment(
            args.train_data,
            args.validation_data,
            args.model_path,
            args.results_dir,
            n_trials=args.trials,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())