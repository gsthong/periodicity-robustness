#!/usr/bin/env python3
"""
experiments/06_ml_reliability_benchmark.py — ML Period Trustworthiness Benchmark
================================================================================

Synthesizes 1,200 heterogeneous light curves (600 periodic + 300 DRW + 300 Poisson)
with **matched cadence and noise distributions** across all three classes to prevent
confounder leakage.

Evaluates:
  - Logistic Regression, Random Forest, and Gradient Boosting (5-fold CV + held-out test)
  - Broker-flagged subset (FAP < 0.01) conditional performance
  - Feature ablation without ``log_fap``
  - Unbiased permutation feature importances (ROC-AUC drop)
  - Inference on real ASASSN-14ko optical light curve
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.model_selection import train_test_split

from periodicity_bench.seeding import make_rng
from periodicity_bench.simulator import SimulationConfig, simulate_dataset
from periodicity_bench.null_models import generate_null_lightcurve
from periodicity_bench.cadence import ztf_cadence
from periodicity_bench.period_search import extract_period_features
from periodicity_bench.reliability_model import (
    PeriodReliabilityClassifier,
    FEATURE_COLUMNS,
    FEATURE_COLUMNS_NO_FAP,
)
from periodicity_bench.real_data import load_asassn14ko_optical
from periodicity_bench.plotting import apply_pub_style, save_pub_figure, PALETTE

ROOT = Path(__file__).resolve().parent.parent
OUT_DATA = ROOT / "data" / "processed"
OUT_FIGS = ROOT / "figures"
WEB_DATA = ROOT / "web" / "public" / "data"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)
WEB_DATA.mkdir(parents=True, exist_ok=True)


def build_training_dataset(
    n_periodic: int = 600, n_drw: int = 300, n_poisson: int = 300
) -> pd.DataFrame:
    print(f"\n[Exp 06] Building Matched ML Dataset: {n_periodic} periodic + {n_drw} DRW + {n_poisson} Poisson...")
    records = []

    # 1. Periodic class
    for i in tqdm(range(n_periodic), desc="Synthesizing Periodic"):
        rng = make_rng(601, i)
        p0 = float(rng.uniform(40.0, 180.0))
        jr = float(rng.uniform(0.0, 0.35))
        j_model = str(rng.choice(["accumulating", "non_accumulating"]))
        drift = float(rng.uniform(-0.005, 0.005))
        seasonal = bool(rng.random() > 0.25)
        dropout = float(rng.uniform(0.10, 0.40))
        noise_sig = float(rng.uniform(0.05, 0.12))

        cfg = SimulationConfig(
            P0=p0,
            n_flares=int(rng.integers(6, 12)),
            duration=1000.0,
            jitter_sigma=jr * p0,
            jitter_model=j_model,
            period_drift=drift,
            seasonal_gaps=seasonal,
            dropout_fraction=dropout,
            photometric_noise=noise_sig,
            seed=610000 + i,
        )
        ds = simulate_dataset(cfg)
        feats = extract_period_features(ds["t_obs"], ds["flux"], ds["flux_err"], p_min=20.0, p_max=300.0)

        p_hat = feats["candidate_period"]
        fap = 10.0 ** feats["log_fap"]
        err = abs(p_hat - p0) / p0
        label = int((fap < 0.01) and (err < 0.15))

        feats["true_period"] = p0
        feats["source_type"] = "periodic"
        feats["is_reliable"] = label
        records.append(feats)

    # 2. DRW Null class (matched cadence & noise distribution)
    for i in tqdm(range(n_drw), desc="Synthesizing DRW Null"):
        rng = make_rng(602, i)
        seasonal = bool(rng.random() > 0.25)
        dropout = float(rng.uniform(0.10, 0.40))
        noise_sig = float(rng.uniform(0.05, 0.12))
        tau_dec = float(rng.uniform(80.0, 220.0))

        t_obs = ztf_cadence(duration=1000.0, step=3.0, dropout_fraction=dropout, seasonal_gap=seasonal, rng=rng)
        flux, flux_err = generate_null_lightcurve(
            t_obs, null_type="drw", noise_sigma=noise_sig, tau_decorr=tau_dec, rng=rng
        )
        feats = extract_period_features(t_obs, flux, flux_err, p_min=20.0, p_max=300.0)
        feats["true_period"] = np.nan
        feats["source_type"] = "drw_null"
        feats["is_reliable"] = 0
        records.append(feats)

    # 3. Poisson Burst Null class (matched cadence, burst count, & noise distribution)
    for i in tqdm(range(n_poisson), desc="Synthesizing Poisson Null"):
        rng = make_rng(603, i)
        seasonal = bool(rng.random() > 0.25)
        dropout = float(rng.uniform(0.10, 0.40))
        noise_sig = float(rng.uniform(0.05, 0.12))
        n_b = int(rng.integers(6, 12))

        t_obs = ztf_cadence(duration=1000.0, step=3.0, dropout_fraction=dropout, seasonal_gap=seasonal, rng=rng)
        flux, flux_err = generate_null_lightcurve(
            t_obs, null_type="poisson_flares", noise_sigma=noise_sig, expected_n_flares=n_b, rng=rng
        )
        feats = extract_period_features(t_obs, flux, flux_err, p_min=20.0, p_max=300.0)
        feats["true_period"] = np.nan
        feats["source_type"] = "poisson_null"
        feats["is_reliable"] = 0
        records.append(feats)

    df = pd.DataFrame(records)
    csv_path = OUT_DATA / "ml_features_dataset.csv"
    df.to_csv(csv_path, index=False)
    print(f"  + Generated dataset: {len(df)} samples ({int(df['is_reliable'].sum())} reliable, {len(df) - int(df['is_reliable'].sum())} unreliable)")
    return df


def train_and_evaluate_reliability_models(df: pd.DataFrame) -> dict:
    apply_pub_style()
    print("\n--> Training & Evaluating Period Reliability Classifiers...")

    X = df[FEATURE_COLUMNS]
    y = df["is_reliable"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    models_spec = [
        ("logistic_regression", "Logistic Regression", PALETTE["orange"], "--"),
        ("random_forest", "Random Forest", PALETTE["blue"], "-"),
        ("gradient_boosting", "Gradient Boosting", PALETTE["green"], "-."),
    ]

    evals = {}
    cv_stats = {}
    fitted_models = {}

    for m_key, m_name, _, _ in models_spec:
        clf = PeriodReliabilityClassifier(model_type=m_key, random_state=42)
        cv = clf.cross_validate(X, y, n_splits=5)
        clf.fit(X_train, y_train)
        ev = clf.evaluate(X_test, y_test)
        evals[m_key] = ev
        cv_stats[m_key] = cv
        fitted_models[m_key] = clf

    # Conditional evaluation on Broker-Flagged Candidates (FAP < 0.01, i.e. log_fap < -2.0)
    sig_mask_test = X_test["log_fap"].values < -2.0
    rf_clf = fitted_models["random_forest"]
    rf_sig_eval = rf_clf.evaluate(X_test[sig_mask_test], y_test[sig_mask_test])

    # Ablation without log_fap (11 structural features only)
    rf_nofap = PeriodReliabilityClassifier(
        model_type="random_forest", feature_cols=FEATURE_COLUMNS_NO_FAP, random_state=42
    )
    rf_nofap_cv = rf_nofap.cross_validate(df[FEATURE_COLUMNS_NO_FAP], y, n_splits=5)
    rf_nofap.fit(X_train[FEATURE_COLUMNS_NO_FAP], y_train)
    rf_nofap_eval = rf_nofap.evaluate(X_test[FEATURE_COLUMNS_NO_FAP], y_test)

    # Unbiased Permutation Feature Importances
    perm_fi = rf_clf.permutation_feature_importances(X_test, y_test, n_repeats=15)

    # Save trained Random Forest
    model_path = OUT_DATA / "period_reliability_rf_model.joblib"
    rf_clf.save(model_path)
    print(f"  + Saved trained RF model -> {model_path}")

    # Real-world inference on ASASSN-14ko
    ds14 = load_asassn14ko_optical()
    feats14 = extract_period_features(ds14["t_days"], ds14["flux"], ds14["flux_err"], p_min=40.0, p_max=250.0)
    p_rel_14ko = float(rf_clf.predict_proba(pd.DataFrame([feats14]))[0])
    print(f"  + Real ASASSN-14ko P(reliable) = {p_rel_14ko:.3f} (P_cand = {feats14['candidate_period']:.2f} d)")

    print("\n================ ML EVALUATION REPORT ================")
    for m_key, m_name, _, _ in models_spec:
        ev = evals[m_key]
        cv = cv_stats[m_key]
        print(f"  {m_name:20s}: Test AUC={ev['roc_auc']:.3f} | AP={ev['average_precision']:.3f} | "
              f"5-fold CV AUC={cv['cv_roc_auc_mean']:.3f}+/-{cv['cv_roc_auc_std']:.3f}")
    print(f"  RF (FAP<0.01 Subset): Test AUC={rf_sig_eval['roc_auc']:.3f} | AP={rf_sig_eval['average_precision']:.3f} "
          f"(N={int(sig_mask_test.sum())})")
    print(f"  RF (No-FAP Ablation): Test AUC={rf_nofap_eval['roc_auc']:.3f} | 5-fold CV AUC={rf_nofap_cv['cv_roc_auc_mean']:.3f}")
    print("------------------------------------------------------")
    print("  Permutation Feature Importances (Held-out Test ROC-AUC Drop):")
    print(perm_fi.to_string(index=False))

    _plot_ml_results(models_spec, evals, perm_fi, rf_sig_eval)

    summary = {
        "n_total": int(len(df)),
        "n_periodic": int((df["source_type"] == "periodic").sum()),
        "n_drw": int((df["source_type"] == "drw_null").sum()),
        "n_poisson": int((df["source_type"] == "poisson_null").sum()),
        "n_reliable": int(df["is_reliable"].sum()),
        "models": {
            m_key: {
                "name": m_name,
                "test_roc_auc": round(evals[m_key]["roc_auc"], 4),
                "test_avg_precision": round(evals[m_key]["average_precision"], 4),
                "test_brier": round(evals[m_key]["brier_score"], 4),
                "cv_roc_auc_mean": round(cv_stats[m_key]["cv_roc_auc_mean"], 4),
                "cv_roc_auc_std": round(cv_stats[m_key]["cv_roc_auc_std"], 4),
                "cv_ap_mean": round(cv_stats[m_key]["cv_ap_mean"], 4),
            }
            for m_key, m_name, _, _ in models_spec
        },
        "broker_fap_subset": {
            "n_test_flagged": int(sig_mask_test.sum()),
            "positive_fraction": round(float(np.mean(y_test[sig_mask_test])), 4),
            "rf_roc_auc": round(rf_sig_eval["roc_auc"], 4),
            "rf_avg_precision": round(rf_sig_eval["average_precision"], 4),
        },
        "no_fap_ablation": {
            "rf_roc_auc": round(rf_nofap_eval["roc_auc"], 4),
            "rf_avg_precision": round(rf_nofap_eval["average_precision"], 4),
            "cv_roc_auc_mean": round(rf_nofap_cv["cv_roc_auc_mean"], 4),
        },
        "asassn14ko_trust_score": round(p_rel_14ko, 4),
        "permutation_importances": [
            {"feature": r["feature"], "importance": round(float(r["importance"]), 4), "std": round(float(r["importance_std"]), 4)}
            for _, r in perm_fi.iterrows()
        ],
    }

    with open(WEB_DATA / "ml_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"  + Exported web JSON -> {WEB_DATA / 'ml_benchmark.json'}")
    return summary


def _plot_ml_results(models_spec: list, evals: dict, perm_fi: pd.DataFrame, rf_sig_eval: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0))

    ax = axes[0]
    for m_key, m_name, color, ls in models_spec:
        ev = evals[m_key]
        ax.plot(ev["fpr"], ev["tpr"], color=color, lw=2.0, ls=ls,
                label=f"{m_name} (AUC = {ev['roc_auc']:.3f})")
    ax.plot(rf_sig_eval["fpr"], rf_sig_eval["tpr"], color=PALETTE["purple"], lw=1.7, ls=":",
            label=f"RF on FAP<0.01 Subset (AUC = {rf_sig_eval['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1.0, label="Random Guess (0.50)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("1. ROC Curves: Period Trustworthiness")
    ax.legend(fontsize=8.2, loc="lower right")

    ax = axes[1]
    for m_key, m_name, color, ls in models_spec:
        ev = evals[m_key]
        ax.plot(ev["recall_curve"], ev["precision_curve"], color=color, lw=2.0, ls=ls,
                label=f"{m_name} (AP = {ev['average_precision']:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("2. Precision–Recall Curves")
    ax.legend(fontsize=8.5, loc="lower left")

    ax = axes[2]
    top_fi = perm_fi.head(9).sort_values("importance", ascending=True)
    colors = [
        PALETTE["red"] if "window" in f else (PALETTE["teal"] if "rayleigh" in f or "spectral" in f else PALETTE["blue"])
        for f in top_fi["feature"]
    ]
    ax.barh(top_fi["feature"], top_fi["importance"], xerr=top_fi["importance_std"], color=colors, alpha=0.88, capsize=3)
    ax.set_xlabel("Permutation ROC-AUC Drop (Test Set)")
    ax.set_title("3. Unbiased Permutation Importance\n(Red = Window Alias; Teal = Coherence/Shape)")

    save_pub_figure(fig, OUT_FIGS / "fig7_ml_reliability_roc.png")
    print(f"  + Saved Figure 7: {OUT_FIGS / 'fig7_ml_reliability_roc.png'}")


if __name__ == "__main__":
    df_data = build_training_dataset(n_periodic=600, n_drw=300, n_poisson=300)
    res = train_and_evaluate_reliability_models(df_data)
    print(json.dumps(res, indent=2))
