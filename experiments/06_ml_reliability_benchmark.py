#!/usr/bin/env python3
"""
experiments/06_ml_reliability_benchmark.py – Machine Learning Period Trustworthiness
=====================================================================================
Answers the Data Science Core Question:
  "Can an ML model reliably predict whether a detected period is physically trustworthy,
   overcoming the naive FAP trap and aliasing artifacts?"

Dataset Generation:
  Synthesizes a heterogeneous dataset of 600 light curves:
    - 300 Periodic transients (varying jitter, drift, seasonal gaps)
    - 150 Damped Random Walk (AGN stochastic red noise)
    - 150 Poisson random bursts

Feature Engineering (10 diagnostic signals):
  - log_fap, ls_power, power_to_mean, second_peak_ratio, harmonic_ratio
  - window_power_at_peak, n_peaks, phase_dispersion, flux_skewness, duty_cycle

Classifiers:
  - Interpretable Logistic Regression
  - Random Forest Classifier

Outputs:
  - data/processed/period_reliability_rf_model.joblib
  - figures/fig7_ml_reliability_roc.png
"""

import sys
from pathlib import Path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.model_selection import train_test_split

from simulator import SimulationConfig, simulate_dataset
from null_models import generate_null_lightcurve
from cadence import ztf_cadence
from period_search import extract_period_features
from reliability_model import PeriodReliabilityClassifier, FEATURE_COLUMNS

OUT_DATA = ROOT / "data" / "processed"
OUT_FIGS = ROOT / "figures"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)


def build_training_dataset(n_periodic: int = 300, n_drw: int = 150, n_poisson: int = 150) -> pd.DataFrame:
    print(f"\n[Exp 06] Building ML Dataset: {n_periodic} periodic + {n_drw} DRW + {n_poisson} Poisson...")
    records = []
    rng = np.random.default_rng(42)

    # 1. Periodic class (positive & negative physical recovery)
    for i in tqdm(range(n_periodic), desc="Synthesizing Periodic"):
        p0 = float(rng.uniform(40.0, 180.0))
        jr = float(rng.uniform(0.0, 0.35))
        j_model = rng.choice(["accumulating", "non_accumulating"])
        drift = float(rng.uniform(-0.005, 0.005))
        seasonal = bool(rng.random() > 0.3)
        dropout = float(rng.uniform(0.1, 0.4))

        cfg = SimulationConfig(
            P0=p0,
            n_flares=int(rng.integers(6, 12)),
            duration=1000.0,
            jitter_sigma=jr * p0,
            jitter_model=j_model,
            period_drift=drift,
            seasonal_gaps=seasonal,
            dropout_fraction=dropout,
            photometric_noise=float(rng.uniform(0.05, 0.12)),
            seed=10000 + i,
        )
        ds = simulate_dataset(cfg)
        feats = extract_period_features(ds["t_obs"], ds["flux"], ds["flux_err"], p_min=20.0, p_max=300.0)

        # Ground truth label: Reliable = (FAP < 0.01) AND (|P_hat - P0| / P0 < 0.15)
        p_hat = feats["candidate_period"]
        fap = 10.0 ** feats["log_fap"]
        err = abs(p_hat - p0) / p0
        label = int((fap < 0.01) and (err < 0.15))

        feats["true_period"] = p0
        feats["source_type"] = "periodic"
        feats["is_reliable"] = label
        records.append(feats)

    # 2. Null class: DRW (AGN red noise)
    for i in tqdm(range(n_drw), desc="Synthesizing DRW Null"):
        t_obs = ztf_cadence(duration=1000.0, step=3.0, dropout_fraction=0.3, seasonal_gap=True, rng=rng)
        flux, flux_err = generate_null_lightcurve(t_obs, null_type="drw", noise_sigma=0.08, rng=rng)
        feats = extract_period_features(t_obs, flux, flux_err, p_min=20.0, p_max=300.0)

        feats["true_period"] = np.nan
        feats["source_type"] = "drw_null"
        feats["is_reliable"] = 0  # pure noise is NEVER physically periodic
        records.append(feats)

    # 3. Null class: Poisson random bursts
    for i in tqdm(range(n_poisson), desc="Synthesizing Poisson Null"):
        t_obs = ztf_cadence(duration=1000.0, step=3.0, dropout_fraction=0.3, seasonal_gap=True, rng=rng)
        flux, flux_err = generate_null_lightcurve(t_obs, null_type="poisson_flares", noise_sigma=0.08, rng=rng)
        feats = extract_period_features(t_obs, flux, flux_err, p_min=20.0, p_max=300.0)

        feats["true_period"] = np.nan
        feats["source_type"] = "poisson_null"
        feats["is_reliable"] = 0  # stochastic bursts are NEVER physically periodic
        records.append(feats)

    df = pd.DataFrame(records)
    csv_path = OUT_DATA / "ml_features_dataset.csv"
    df.to_csv(csv_path, index=False)
    print(f"  + Generated dataset: {len(df)} samples ({df['is_reliable'].sum()} reliable, {len(df) - df['is_reliable'].sum()} unreliable)")
    return df


def train_and_evaluate_reliability_models(df: pd.DataFrame) -> None:
    print("\n--> Training Period Reliability Classifiers...")

    X = df[FEATURE_COLUMNS]
    y = df["is_reliable"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # 1. Logistic Regression (Linear Baseline)
    lr_clf = PeriodReliabilityClassifier(model_type="logistic_regression", random_state=42)
    lr_clf.fit(X_train, y_train)
    lr_eval = lr_clf.evaluate(X_test, y_test)

    # 2. Random Forest Classifier
    rf_clf = PeriodReliabilityClassifier(model_type="random_forest", random_state=42)
    rf_clf.fit(X_train, y_train)
    rf_eval = rf_clf.evaluate(X_test, y_test)

    # Save model
    model_path = OUT_DATA / "period_reliability_rf_model.joblib"
    rf_clf.save(model_path)
    print(f"  + Saved trained model -> {model_path}")

    print("\n================ ML EVALUATION REPORT ================")
    print(f"  Logistic Regression ROC-AUC : {lr_eval['roc_auc']:.3f} | Avg Precision: {lr_eval['average_precision']:.3f}")
    print(f"  Random Forest ROC-AUC       : {rf_eval['roc_auc']:.3f} | Avg Precision: {rf_eval['average_precision']:.3f}")
    print("------------------------------------------------------")
    print("  Random Forest Feature Importances:")
    fi_df = rf_clf.feature_importances()
    print(fi_df.to_string(index=False))

    plot_ml_results(lr_eval, rf_eval, fi_df)


def plot_ml_results(lr_eval: dict, rf_eval: dict, fi_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), dpi=200)

    # Panel 1: ROC Curve
    ax = axes[0]
    ax.plot(rf_eval["fpr"], rf_eval["tpr"], color="#1976D2", lw=2.2,
            label=f"Random Forest (AUC = {rf_eval['roc_auc']:.3f})")
    ax.plot(lr_eval["fpr"], lr_eval["tpr"], color="#E65100", lw=1.8, ls="--",
            label=f"Logistic Regression (AUC = {lr_eval['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1.0, label="Random Guess (0.50)")
    ax.set_xlabel("False Positive Rate", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("True Positive Rate", fontsize=10.5, fontweight="bold")
    ax.set_title("1. ROC Curves: Period Trustworthiness", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3)

    # Panel 2: Precision-Recall Curve
    ax = axes[1]
    ax.plot(rf_eval["recall_curve"], rf_eval["precision_curve"], color="#1976D2", lw=2.2,
            label=f"Random Forest (AP = {rf_eval['average_precision']:.3f})")
    ax.plot(lr_eval["recall_curve"], lr_eval["precision_curve"], color="#E65100", lw=1.8, ls="--",
            label=f"Logistic Regression (AP = {lr_eval['average_precision']:.3f})")
    ax.set_xlabel("Recall", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Precision", fontsize=10.5, fontweight="bold")
    ax.set_title("2. Precision-Recall Curves", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(True, alpha=0.3)

    # Panel 3: Feature Importances
    ax = axes[2]
    top_fi = fi_df.head(8).sort_values("importance", ascending=True)
    colors = ["#2196F3" if "window" not in f else "#D32F2F" for f in top_fi["feature"]]
    ax.barh(top_fi["feature"], top_fi["importance"], color=colors, alpha=0.85)
    ax.set_xlabel("Gini Feature Importance", fontsize=10.5, fontweight="bold")
    ax.set_title("3. Most Predictive Diagnostic Features\n(Red = Aliasing / Window Power Detector)", fontsize=11, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    fig7_path = OUT_FIGS / "fig7_ml_reliability_roc.png"
    plt.savefig(fig7_path)
    print(f"  + Saved Figure 7: {fig7_path}")
    plt.close()


if __name__ == "__main__":
    df_data = build_training_dataset(n_periodic=300, n_drw=150, n_poisson=150)
    train_and_evaluate_reliability_models(df_data)
