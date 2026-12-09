"""
reliability_model.py – Machine Learning Period Trustworthiness Classifier
==========================================================================
Answers the core Data Science question:
  "Can an ML model predict whether a detected period is physically trustworthy,
   separating true periodicity from harmonic traps, aliasing, and stochastic noise?"

Target Label:
  y = D_reliable = 1 if (|P_hat - P0| / P0 < 0.15 and FAP < 0.01) else 0

Models:
  - Interpretable Logistic Regression (odds ratios / feature weights)
  - Non-linear Random Forest Classifier (feature importances, ROC-AUC)
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List, Optional
from pathlib import Path
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)


FEATURE_COLUMNS = [
    "log_fap",
    "ls_power",
    "power_to_mean",
    "second_peak_ratio",
    "harmonic_ratio",
    "window_power_at_peak",
    "n_peaks",
    "phase_dispersion",
    "flux_skewness",
    "duty_cycle",
]


class PeriodReliabilityClassifier:
    """
    Supervised classifier that predicts P(period is physically trustworthy | features).
    """

    def __init__(self, model_type: str = "random_forest", random_state: int = 42):
        self.model_type = model_type
        self.random_state = random_state
        self.scaler = StandardScaler()

        if model_type == "logistic_regression":
            self.model = LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=random_state,
            )
        else:
            self.model = RandomForestClassifier(
                n_estimators=150,
                max_depth=6,
                class_weight="balanced",
                random_state=random_state,
            )
        self.is_fitted = False

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "PeriodReliabilityClassifier":
        X_vals = X[FEATURE_COLUMNS].values
        X_scaled = self.scaler.fit_transform(X_vals)
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet.")
        X_vals = X[FEATURE_COLUMNS].values
        X_scaled = self.scaler.transform(X_vals)
        return self.model.predict_proba(X_scaled)[:, 1]

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        probas = self.predict_proba(X)
        return (probas >= threshold).astype(int)

    def evaluate(self, X_test: pd.DataFrame, y_test: np.ndarray) -> Dict[str, Any]:
        probas = self.predict_proba(X_test)
        preds = (probas >= 0.5).astype(int)

        roc_auc = float(roc_auc_score(y_test, probas))
        avg_prec = float(average_precision_score(y_test, probas))
        cm = confusion_matrix(y_test, preds).tolist()
        fpr, tpr, _ = roc_curve(y_test, probas)
        prec, rec, _ = precision_recall_curve(y_test, probas)

        return {
            "roc_auc": roc_auc,
            "average_precision": avg_prec,
            "confusion_matrix": cm,
            "fpr": fpr,
            "tpr": tpr,
            "precision_curve": prec,
            "recall_curve": rec,
            "classification_report": classification_report(y_test, preds, output_dict=True),
        }

    def feature_importances(self) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet.")

        if self.model_type == "logistic_regression":
            weights = self.model.coef_[0]
            df = pd.DataFrame({
                "feature": FEATURE_COLUMNS,
                "importance": np.abs(weights),
                "coefficient": weights,
            })
        else:
            weights = self.model.feature_importances_
            df = pd.DataFrame({
                "feature": FEATURE_COLUMNS,
                "importance": weights,
            })

        return df.sort_values("importance", ascending=False).reset_index(drop=True)

    def save(self, filepath: Path) -> None:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "scaler": self.scaler, "type": self.model_type}, filepath)

    @classmethod
    def load(cls, filepath: Path) -> "PeriodReliabilityClassifier":
        data = joblib.load(filepath)
        inst = cls(model_type=data["type"])
        inst.model = data["model"]
        inst.scaler = data["scaler"]
        inst.is_fitted = True
        return inst
