"""
reliability_model.py — Supervised ML Period Trustworthiness Classifier
======================================================================

Predicts ``P(period is physically trustworthy | diagnostic features)``, where:
  ``y = D_reliable = 1[(FAP < 0.01) & (|P_hat - P0| / P0 < 0.15)]``

Supports:
  - Interpretable Logistic Regression (L2 regularized, balanced weights)
  - Random Forest Classifier (balanced class weights)
  - Gradient Boosting Classifier
  - 5-fold Stratified Cross-Validation
  - Permutation Feature Importance (unbiased on held-out test sets)
  - Feature ablation without ``log_fap``
"""

from pathlib import Path
from typing import Dict, Any, List, Optional
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)

FEATURE_COLUMNS: List[str] = [
    "log_fap",
    "ls_power",
    "power_to_mean",
    "second_peak_ratio",
    "harmonic_ratio",
    "window_power_at_peak",
    "peaks_per_cycle",
    "phase_dispersion",
    "flux_skewness",
    "duty_cycle",
    "peak_rayleigh_r",
    "spectral_concentration",
]

FEATURE_COLUMNS_NO_FAP: List[str] = [c for c in FEATURE_COLUMNS if c != "log_fap"]


class PeriodReliabilityClassifier:
    """Supervised classifier predicting whether a candidate period is physically reliable."""

    def __init__(
        self,
        model_type: str = "random_forest",
        feature_cols: Optional[List[str]] = None,
        random_state: int = 42,
    ):
        self.model_type = model_type
        self.feature_cols = list(feature_cols) if feature_cols is not None else list(FEATURE_COLUMNS)
        self.random_state = random_state
        self.scaler = StandardScaler()

        if model_type == "logistic_regression":
            self.model = LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=random_state,
            )
        elif model_type == "gradient_boosting":
            self.model = GradientBoostingClassifier(
                n_estimators=180,
                max_depth=3,
                learning_rate=0.06,
                random_state=random_state,
            )
        elif model_type == "random_forest":
            self.model = RandomForestClassifier(
                n_estimators=250,
                max_depth=7,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=random_state,
            )
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")
        self.is_fitted = False

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "PeriodReliabilityClassifier":
        X_vals = X[self.feature_cols].values
        X_scaled = self.scaler.fit_transform(X_vals)
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet.")
        X_vals = X[self.feature_cols].values
        X_scaled = self.scaler.transform(X_vals)
        return self.model.predict_proba(X_scaled)[:, 1]

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def evaluate(self, X_test: pd.DataFrame, y_test: np.ndarray) -> Dict[str, Any]:
        probas = self.predict_proba(X_test)
        preds = (probas >= 0.5).astype(int)

        roc_auc = float(roc_auc_score(y_test, probas))
        avg_prec = float(average_precision_score(y_test, probas))
        brier = float(brier_score_loss(y_test, probas))
        cm = confusion_matrix(y_test, preds).tolist()
        fpr, tpr, _ = roc_curve(y_test, probas)
        prec, rec, _ = precision_recall_curve(y_test, probas)

        return {
            "roc_auc": roc_auc,
            "average_precision": avg_prec,
            "brier_score": brier,
            "confusion_matrix": cm,
            "fpr": fpr,
            "tpr": tpr,
            "precision_curve": prec,
            "recall_curve": rec,
            "classification_report": classification_report(y_test, preds, output_dict=True, zero_division=0),
        }

    def cross_validate(
        self, X: pd.DataFrame, y: np.ndarray, n_splits: int = 5
    ) -> Dict[str, float]:
        """Compute stratified K-fold cross-validated ROC-AUC and Average Precision."""
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        aucs, aps, briers = [], [], []
        for train_idx, val_idx in skf.split(X, y):
            clf = PeriodReliabilityClassifier(
                model_type=self.model_type,
                feature_cols=self.feature_cols,
                random_state=self.random_state,
            )
            clf.fit(X.iloc[train_idx], y[train_idx])
            ev = clf.evaluate(X.iloc[val_idx], y[val_idx])
            aucs.append(ev["roc_auc"])
            aps.append(ev["average_precision"])
            briers.append(ev["brier_score"])

        return {
            "cv_roc_auc_mean": float(np.mean(aucs)),
            "cv_roc_auc_std": float(np.std(aucs)),
            "cv_ap_mean": float(np.mean(aps)),
            "cv_ap_std": float(np.std(aps)),
            "cv_brier_mean": float(np.mean(briers)),
        }

    def permutation_feature_importances(
        self, X_test: pd.DataFrame, y_test: np.ndarray, n_repeats: int = 15
    ) -> pd.DataFrame:
        """Compute unbiased permutation importance (ROC-AUC drop) on held-out test set."""
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet.")
        X_scaled = self.scaler.transform(X_test[self.feature_cols].values)
        res = permutation_importance(
            self.model,
            X_scaled,
            y_test,
            scoring="roc_auc",
            n_repeats=n_repeats,
            random_state=self.random_state,
        )
        df = pd.DataFrame({
            "feature": self.feature_cols,
            "importance": res.importances_mean,
            "importance_std": res.importances_std,
        })
        return df.sort_values("importance", ascending=False).reset_index(drop=True)

    def feature_importances(self) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet.")
        if self.model_type == "logistic_regression":
            weights = self.model.coef_[0]
            df = pd.DataFrame({
                "feature": self.feature_cols,
                "importance": np.abs(weights),
                "coefficient": weights,
            })
        else:
            df = pd.DataFrame({
                "feature": self.feature_cols,
                "importance": self.model.feature_importances_,
            })
        return df.sort_values("importance", ascending=False).reset_index(drop=True)

    def save(self, filepath: Path) -> None:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "scaler": self.scaler,
                "type": self.model_type,
                "feature_cols": self.feature_cols,
            },
            filepath,
        )

    @classmethod
    def load(cls, filepath: Path) -> "PeriodReliabilityClassifier":
        data = joblib.load(filepath)
        inst = cls(model_type=data["type"], feature_cols=data.get("feature_cols", FEATURE_COLUMNS))
        inst.model = data["model"]
        inst.scaler = data["scaler"]
        inst.is_fitted = True
        return inst
