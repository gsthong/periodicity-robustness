#!/usr/bin/env python3
"""
run_experiment.py — Unified Command-Line Runner for Periodicity Robustness
===========================================================================

Usage:
    python run_experiment.py configs/baseline.yaml
    python run_experiment.py configs/jitter_ablation.yaml
    python run_experiment.py configs/cadence_ablation.yaml
    python run_experiment.py --all
"""

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import yaml

from periodicity_bench.simulator import SimulationConfig, simulate_dataset
from periodicity_bench.period_search import run_lomb_scargle, run_peak_interval
from periodicity_bench.metrics import compute_detection_indicators
from periodicity_bench.plotting import apply_pub_style, save_pub_figure, PALETTE

ROOT = Path(__file__).resolve().parent


def _load_module(script_path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def run_single_config(config_path: Path) -> None:
    apply_pub_style()
    print(f"\n--> Running experiment from: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)

    if "jitter_levels" in raw_cfg:
        subprocess.run([sys.executable, str(ROOT / "experiments/02_jitter_ablation.py")], check=True)
        return
    if "tiers" in raw_cfg:
        subprocess.run([sys.executable, str(ROOT / "experiments/03_cadence_ablation.py")], check=True)
        return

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
        "n_observations": int(len(t_obs)),
        "lomb_scargle": {
            "recovered_period": float(ls_res["best_period"]),
            "period_error_pct": float(ls_ind["period_error"] * 100.0),
            "fap": float(ls_res["fap"]),
            "d_sig": ls_ind["d_sig"],
            "d_correct": ls_ind["d_correct"],
            "d_reliable": ls_ind["d_reliable"],
        },
        "peak_method": {
            "n_peaks_found": pk_res["n_peaks"],
            "recovered_period": None if np.isnan(pk_res["period_median"]) else float(pk_res["period_median"]),
        },
    }

    sum_path = out_dir / "summary.json"
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"  + Saved: {sum_path}")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    axes[0].errorbar(t_obs, flux, yerr=flux_err, fmt=".k", ms=3, alpha=0.6, lw=0.6)
    for b in ds["burst_times"]:
        axes[0].axvline(b, color=PALETTE["red"], ls="--", lw=0.8, alpha=0.6)
    axes[0].set_xlabel("Time (days)")
    axes[0].set_ylabel("Flux")
    axes[0].set_title(f"Light Curve ($P_0$ = {cfg.P0} d)")

    axes[1].plot(1.0 / ls_res["freq"], ls_res["power"], color=PALETTE["navy"], lw=1.2)
    axes[1].axvline(cfg.P0, color=PALETTE["green"], ls="--", lw=1.5, label=f"True $P_0$ = {cfg.P0} d")
    axes[1].axvline(ls_res["best_period"], color=PALETTE["red"], ls=":", lw=1.5,
                    label=f"LS = {ls_res['best_period']:.1f} d")
    axes[1].set_xlabel("Period (days)")
    axes[1].set_ylabel("Power")
    axes[1].set_title(f"Lomb-Scargle (FAP = {ls_res['fap']:.2e})")
    axes[1].legend(fontsize=8.5)

    save_pub_figure(fig, out_dir / "baseline_run.png")
    print(f"  + Saved figure: {out_dir / 'baseline_run.png'}")
    print("\nSummary Result:")
    print(json.dumps(summary, indent=2))


def run_full_benchmark_suite() -> None:
    print("\n" + "=" * 72)
    print("   RUNNING COMPLETE 11-EXPERIMENT BENCHMARK, PHYSICS & 3D SUITE")
    print("=" * 72)

    exp01 = _load_module(ROOT / "experiments/01_null_test.py", "exp01").run_null_benchmark(n_trials=200)
    exp02 = _load_module(ROOT / "experiments/02_jitter_ablation.py", "exp02").run_jitter_ablation(n_realizations=120)
    exp03 = _load_module(ROOT / "experiments/03_cadence_ablation.py", "exp03").run_cadence_ablation(n_runs=120)
    exp04 = _load_module(ROOT / "experiments/04_window_aliasing.py", "exp04").run_window_aliasing_analysis(T0=100.0)
    exp05 = _load_module(ROOT / "experiments/05_real_data_asassn14ko.py", "exp05").run_asassn14ko_benchmark()

    m06 = _load_module(ROOT / "experiments/06_ml_reliability_benchmark.py", "exp06")
    df_ml = m06.build_training_dataset(n_periodic=600, n_drw=300, n_poisson=300)
    exp06 = m06.train_and_evaluate_reliability_models(df_ml)

    exp07 = _load_module(ROOT / "experiments/07_failure_map_3d.py", "exp07").run_3d_failure_map(n_trials=35)
    exp08 = _load_module(ROOT / "experiments/08_causal_cadence_experiment.py", "exp08").run_causal_cadence_experiment()
    exp09 = _load_module(ROOT / "experiments/09_phase_coherence_3d.py", "exp09").run_phase_coherence_experiment(n_trials=50)
    exp10 = _load_module(ROOT / "experiments/10_period_drift_ablation.py", "exp10").run_period_drift_ablation(n_trials=35)
    exp11 = _load_module(ROOT / "experiments/11_physics_1pn_and_gp.py", "exp11").run_1pn_and_gp_benchmark()

    benchmark_summary = {
        "exp01_null_test": exp01,
        "exp02_jitter_ablation": exp02,
        "exp03_cadence_ablation": exp03,
        "exp04_window_aliasing": exp04,
        "exp05_asassn14ko": exp05,
        "exp06_ml_reliability": exp06,
        "exp07_failure_map_3d": exp07,
        "exp08_causal_cadence": exp08,
        "exp09_phase_coherence_3d": exp09,
        "exp10_period_drift": exp10,
        "exp11_physics_1pn_and_gp": exp11,
    }

    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    summary_path = res_dir / "benchmark_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_summary, f, indent=2)

    web_data_dir = ROOT / "web" / "public" / "data"
    web_figs_dir = ROOT / "web" / "public" / "figures"
    web_data_dir.mkdir(parents=True, exist_ok=True)
    web_figs_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(summary_path, web_data_dir / "benchmark_summary.json")

    for fig_file in sorted((ROOT / "figures").glob("*.png")):
        shutil.copy2(fig_file, web_figs_dir / fig_file.name)

    print("\n" + "=" * 72)
    print(f"   ALL 11 EXPERIMENTS COMPLETED! Summary -> {summary_path}")
    print("   Figures generated in figures/ and synced to web/public/figures/:")
    for f in sorted((ROOT / "figures").glob("*.png")):
        print(f"     - {f.name}")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Periodicity Robustness Benchmark Runner")
    parser.add_argument("config", nargs="?", default=None, help="Path to YAML configuration file")
    parser.add_argument("--all", action="store_true", help="Run the full 11-experiment benchmark suite")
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
        run_single_config(ROOT / "configs/baseline.yaml")


if __name__ == "__main__":
    main()
