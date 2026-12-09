#!/usr/bin/env python3
"""
run_experiment.py – Unified Command-Line Runner for Periodicity Robustness
==========================================================================
Usage:
    python run_experiment.py configs/baseline.yaml
    python run_experiment.py configs/jitter_ablation.yaml
    python run_experiment.py configs/cadence_ablation.yaml
    python run_experiment.py --all

Outputs results to results/ or figures/ and data/processed/.
"""

import sys
import argparse
import json
from pathlib import Path
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from simulator import SimulationConfig, simulate_dataset
from period_search import run_lomb_scargle, run_peak_interval
from metrics import compute_detection_indicators


def run_single_config(config_path: Path) -> None:
    print(f"\n--> Running experiment from: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)

    # Check if this is a sweep config or a single simulation
    if "jitter_levels" in raw_cfg:
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "experiments/02_jitter_ablation.py")], check=True)
        return
    elif "tiers" in raw_cfg:
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "experiments/03_cadence_ablation.py")], check=True)
        return

    # Single baseline simulation
    cfg = SimulationConfig(**raw_cfg)
    ds = simulate_dataset(cfg)
    t_obs, flux, flux_err = ds["t_obs"], ds["flux"], ds["flux_err"]

    ls_res = run_lomb_scargle(t_obs, flux, flux_err, p_min=20.0, p_max=300.0)
    ls_ind = compute_detection_indicators(
        fap=ls_res["fap"],
        p_hat=ls_res["best_period"],
        p_true=cfg.P0,
        fap_threshold=0.01,
        epsilon=0.15,
    )

    pk_res = run_peak_interval(t_obs, flux, prominence=float(np.std(flux) * 0.75))

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "config_file": str(config_path.name),
        "true_period": cfg.P0,
        "n_observations": len(t_obs),
        "lomb_scargle": {
            "recovered_period": ls_res["best_period"],
            "period_error_pct": ls_ind["period_error"] * 100,
            "fap": ls_res["fap"],
            "d_sig": ls_ind["d_sig"],
            "d_correct": ls_ind["d_correct"],
            "d_reliable": ls_ind["d_reliable"],
        },
        "peak_method": {
            "n_peaks_found": pk_res["n_peaks"],
            "recovered_period": pk_res["period_median"],
        },
    }

    # Save summary.json
    sum_path = out_dir / "summary.json"
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"  + Saved: {sum_path}")

    # Plot single light curve + LS
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0), dpi=150)
    axes[0].errorbar(t_obs, flux, yerr=flux_err, fmt=".k", ms=3, alpha=0.6, lw=0.6)
    for b in ds["burst_times"]:
        axes[0].axvline(b, color="#D32F2F", ls="--", lw=0.8, alpha=0.6)
    axes[0].set_xlabel("Time (days)")
    axes[0].set_ylabel("Flux")
    axes[0].set_title(f"Light Curve (P₀ = {cfg.P0} d)")

    axes[1].plot(1.0 / ls_res["freq"], ls_res["power"], color="#1565C0", lw=1.2)
    axes[1].axvline(cfg.P0, color="#2E7D32", ls="--", lw=1.5, label=f"True P₀ = {cfg.P0} d")
    axes[1].axvline(ls_res["best_period"], color="#D32F2F", ls=":", lw=1.5,
                    label=f"LS = {ls_res['best_period']:.1f} d")
    axes[1].set_xlabel("Period (days)")
    axes[1].set_ylabel("Power")
    axes[1].set_title(f"Lomb-Scargle (FAP = {ls_res['fap']:.2e})")
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    fig_path = out_dir / "baseline_run.png"
    plt.savefig(fig_path)
    print(f"  + Saved figure: {fig_path}")
    plt.close()

    print("\nSummary Result:")
    print(json.dumps(summary, indent=2))


def run_full_benchmark_suite() -> None:
    import subprocess
    scripts = [
        "experiments/01_null_test.py",
        "experiments/02_jitter_ablation.py",
        "experiments/03_cadence_ablation.py",
        "experiments/04_window_aliasing.py",
        "experiments/05_real_data_asassn14ko.py",
        "experiments/06_ml_reliability_benchmark.py",
        "experiments/07_failure_map_3d.py",
        "experiments/08_causal_cadence_experiment.py",
        "experiments/09_phase_coherence_3d.py",
        "experiments/10_period_drift_ablation.py",
    ]
    print("\n" + "=" * 70)
    print("   RUNNING COMPLETE 10-EXPERIMENT BENCHMARK & 3D SUITE")
    print("=" * 70)
    for s in scripts:
        print(f"\n---> Executing: {s}")
        subprocess.run([sys.executable, str(ROOT / s)], check=True)
    print("\n" + "=" * 70)
    print("   ALL 10 BENCHMARK EXPERIMENTS & 3D SUITES COMPLETED!")
    print("   Figures generated in figures/:")
    for f in sorted((ROOT / "figures").glob("*.png")):
        print(f"     - {f.name}")
    print("   Interactive 3D HTML Visualizations:")
    for h in sorted((ROOT / "figures").glob("*.html")):
        print(f"     * {h.name}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Periodicity Robustness Benchmark Runner")
    parser.add_argument("config", nargs="?", default=None, help="Path to YAML configuration file")
    parser.add_argument("--all", action="store_true", help="Run the full 6-experiment canonical benchmark suite")
    args = parser.parse_args()

    if args.all:
        run_full_benchmark_suite()
    elif args.config:
        cfg_p = Path(args.config)
        if not cfg_p.exists():
            print(f"Error: Config file not found: {cfg_p}")
            sys.exit(1)
        run_single_config(cfg_p)
    else:
        # Default run baseline config
        run_single_config(ROOT / "configs/baseline.yaml")


if __name__ == "__main__":
    main()
