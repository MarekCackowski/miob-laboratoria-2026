"""Inference wrapper for the trained stacked spam classifier."""

import math

import numpy as np
from sklearn.ensemble import StackingClassifier

DEFAULT_THRESHOLD = 0.5
DEFAULT_RF_GATE_THRESHOLD = 0.9


def cascade_predictions(
    rows: list[dict[str, str]],
    logistic_probabilities: np.ndarray,
    forest_probabilities: np.ndarray,
    verifier_probabilities: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD,
    rf_gate_threshold: float = DEFAULT_RF_GATE_THRESHOLD,
) -> list[dict[str, str | float]]:
    scores = (logistic_probabilities, forest_probabilities, verifier_probabilities)
    if any(len(score) != len(rows) for score in scores):
        raise ValueError("Model probabilities must match the number of messages")
    if any(
        not np.isfinite(score).all() or ((score < 0) | (score > 1)).any()
        for score in scores
    ):
        raise ValueError("Model probabilities must be finite values between 0 and 1")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1")
    if not math.isfinite(rf_gate_threshold) or not 0 <= rf_gate_threshold <= 1:
        raise ValueError("RF gate threshold must be between 0 and 1")

    predictions: list[dict[str, str | float]] = []
    for row, p_logistic, p_rf, p_nb in zip(rows, *scores, strict=True):
        rf_gate = p_rf >= rf_gate_threshold
        p_spam = float(p_rf if rf_gate else p_nb)
        predictions.append(
            {
                "message_id": row["message_id"],
                "p_logistic": float(p_logistic),
                "p_rf": float(p_rf),
                "p_nb": float(p_nb),
                "p_spam": p_spam,
                "route": "rf_high_confidence" if rf_gate else "gaussian_nb_meta",
                "prediction": "spam"
                if rf_gate or p_nb >= threshold
                else "ham",
            }
        )
    return predictions


class SpamCascade:
    """Apply the saved RF gate and GaussianNB decision policy consistently."""

    def __init__(
        self,
        stacked_model: StackingClassifier,
        nb_threshold: float,
        rf_gate_threshold: float,
    ) -> None:
        if not math.isfinite(nb_threshold) or not 0 <= nb_threshold <= 1:
            raise ValueError("NB threshold must be between 0 and 1")
        if not math.isfinite(rf_gate_threshold) or not 0 <= rf_gate_threshold <= 1:
            raise ValueError("RF gate threshold must be between 0 and 1")
        self.stacked_model = stacked_model
        self.nb_threshold = nb_threshold
        self.rf_gate_threshold = rf_gate_threshold

    def _probabilities(
        self, features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        logistic = self.stacked_model.named_estimators_["logistic"].predict_proba(
            features
        )[:, 1]
        forest = self.stacked_model.named_estimators_["random_forest"].predict_proba(
            features
        )[:, 1]
        verifier = self.stacked_model.predict_proba(features)[:, 1]
        return logistic, forest, verifier

    def predict(self, features: np.ndarray) -> np.ndarray:
        _, forest, verifier = self._probabilities(features)
        spam = (forest >= self.rf_gate_threshold) | (verifier >= self.nb_threshold)
        return np.where(spam, "spam", "ham")

    def predict_details(
        self, message_ids: list[str], features: np.ndarray
    ) -> list[dict[str, str | float]]:
        if len(message_ids) != len(features):
            raise ValueError("Message IDs and features must have the same length")
        rows = [{"message_id": message_id} for message_id in message_ids]
        return cascade_predictions(
            rows,
            *self._probabilities(features),
            threshold=self.nb_threshold,
            rf_gate_threshold=self.rf_gate_threshold,
        )
