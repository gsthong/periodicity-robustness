# `periodicity-robustness` v2.0

[![CI](https://github.com/gsthong/periodicity-robustness/actions/workflows/ci.yml/badge.svg)](https://github.com/gsthong/periodicity-robustness/actions/workflows/ci.yml)
[![3D Observatory & Blog](https://img.shields.io/badge/Live_3D_Observatory-Three.js_%2B_WebGL-0ea5e9?logo=threedotjs)](https://gsthong.github.io/periodicity-robustness/)
[![Paper](https://img.shields.io/badge/Paper-LaTeX_%2B_Markdown-b91c1c)](paper/PAPER.md)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.14-3b82f6?logo=python)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg)](LICENSE)

> **Central Thesis:**
> $$\boxed{\text{Statistical Periodicity } (R_{\rm sig}) \neq \text{Physical Period Recovery } (R_{\rm reliable})}$$
> **Core Research Question:** *When does an astronomical periodicity detector report high statistical significance ($\mathrm{FAP} < 0.01$) while recovering the wrong physical period in irregular repeating transients?*

**Live Interactive 3D Observatory & Research Monograph:** **[gsthong.github.io/periodicity-robustness](https://gsthong.github.io/periodicity-robustness/)**  
**Full Research Paper:** [`paper/PAPER.md`](paper/PAPER.md) · [`paper/main.tex`](paper/main.tex) · [`paper/references.bib`](paper/references.bib)

---

## Overview

Wide-field optical time-domain alert brokers (ZTF, ALeRCE, Fink, Rubin LSST) rely heavily on Fourier-based periodograms such as Lomb–Scargle (LS) and analytical Baluev False Alarm Probabilities (FAP) to flag repeating partial tidal disruption events (pTDEs), quasi-periodic eruptions (QPEs), and variable nuclei. **`periodicity-robustness`** is a deterministic, open-source 11-experiment benchmark, N-body relativistic validation suite, machine-learning reliability filter, and interactive **Three.js 3D Observatory** demonstrating how non-linear timing jitter, secular orbital decay ($\dot{P}$), stochastic red noise, and seasonal solar-exclusion gaps deceive standard period-finding pipelines.

---

## Mathematical & Evaluation Framework

For any candidate period $\hat{P}$ and analytical Baluev $\mathrm{FAP}$ given ground-truth physical period $P_0$:

* **Statistical Significance Indicator:** $D_{\rm sig} = \mathbf{1}[\mathrm{FAP} < 0.01]$
* **Physical Period Recovery Indicator:** $D_{\rm correct} = \mathbf{1}\!\left[\frac{|\hat{P} - P_0|}{P_0} < 0.15\right]$
* **Reliable Detection Indicator:** $D_{\rm reliable} = D_{\rm sig} \times D_{\rm correct}$

All Monte Carlo rates are reported with exact 95% Wilson score confidence intervals and generated via collision-free `numpy.random.SeedSequence` streams.

---

## Recomputed Benchmark Results (12 Canonical Figures)

| Figure | Experiment | Key Quantitative Finding |
| :--- | :--- | :--- |
| [**Fig. 1**](figures/fig1_period_error_vs_jitter.png) | **Period Error vs. Jitter** | Model B (accumulating lognormal intervals) pushes median period error past 15% ($\epsilon$) at $\sigma/P_0 \approx 0.30$, reaching **19.67%** at $\sigma/P_0 = 0.35$. |
| [**Fig. 2**](figures/fig2_detection_vs_reliability.png) | **Core Thesis Plot** | **$R_{\rm sig}$ stays pinned at 98.33%–100.0%** across all jitter levels, whereas $R_{\rm reliable}$ crosses 50% collapse at **$\sigma/P_0 = 0.294$** and drops to **37.50%** at $\sigma/P_0 = 0.35$. |
| [**Fig. 3**](figures/fig3_null_false_alarms.png) | **Null Hypothesis Trap** | Across 400 non-periodic nulls, naive $\mathrm{FAP} < 0.01$ falsely triggers on **91.5%** [86.8, 94.6] of DRW AGN curves and **98.5%** [95.7, 99.5] of Poisson bursts. |
| [**Fig. 4**](figures/fig4_cadence_ablation.png) | **5-Tier Cadence Ablation** | Isolates jitter, 30% weather dropouts, and 80 d/yr solar gaps. Direct peak spacing collapses from 95.83% to **1.67%** under seasonal gaps ($P \to 2P$). |
| [**Fig. 5**](figures/fig5_window_aliasing.png) | **1-Year Window Aliasing** | Window peak $|W(f_{\rm yr})|^2 = 0.0905$ at $f_{\rm yr}=1/365.25\text{ d}^{-1}$ produces aliases at **137.70 d** (+37.7%) and **78.51 d** (−21.5%) for $P_0=100\text{ d}$. |
| [**Fig. 6**](figures/fig6_asassn14ko_validation.png) | **ASASSN-14ko Real Data** | 895 ASAS-SN $V/g$ epochs (6.05 yr, 19 flares): quadratic ephemeris yields $P_0 = 115.96 \pm 0.77\text{ d}$, $\dot{P} = \mathbf{-0.00312 \pm 0.00066}$, optical $\sigma/P_0 = \mathbf{0.0438 \pm 0.0098}$. |
| [**Fig. 7**](figures/fig7_ml_reliability_roc.png) | **ML Trustworthiness Filter** | Trained on 1,200 matched light curves: **RF 5-fold CV AUC = 0.9043**, **Test AUC = 0.9045**, and **AUC = 0.8953** even restricted to broker-flagged $\mathrm{FAP}<0.01$ alerts. |
| [**Fig. 8**](figures/fig8_failure_map_3d.png) | **3D Failure Landscape** | 4,200 runs over $(\sigma/P_0, \mathrm{SNR}, N_{\rm bursts})$. Even at $\mathrm{SNR}=25$, $R_{\rm reliable}$ drops to **54.29%** at $\sigma/P_0=0.35$ while $R_{\rm sig}=100\%$. |
| [**Fig. 9**](figures/fig9_causal_cadence_comparison.png) | **Causal Observation Ablation** | Identical burst train ($P_0=140\text{ d}$) yields $\hat{P}=143.5\text{ d}$ (2.5% err) under uniform cadence vs **187.57 d (33.98% err, $\mathrm{FAP}=4.1\times 10^{-3}$)** under ZTF solar gaps. |
| [**Fig. 10**](figures/fig10_3d_phase_coherence.png) | **3D Phase Decoherence** | Rayleigh vector strength $R$ drops from **1.000** (clockwork) to **0.261** (Model B random walk), geometrically explaining Fourier breakdown. |
| [**Fig. 11**](figures/fig11_period_drift_phase_diagram.png) | **Secular Drift Phase Diagram** | 4,095 simulations mapping the joint $(\sigma/P_0, \dot{P})$ 50% recovery boundary across $\dot{P} \in [-0.012, +0.012]$. |
| [**Fig. 12**](figures/fig12_1pn_rebound_and_gp.png) | **1PN `REBOUNDx` & Blind GP** | Continuous IAS15 1PN orbit yields $\Delta\omega = \mathbf{60.64^\circ/\text{orbit}}$ and $\dot{P}_{\rm peri} = \mathbf{-0.00311}$; blind stationary `SHOTerm` GP locks on pulse width ($40.0\text{ d}$) while LS gets $111.49\text{ d}$. |

---

## Interactive 3D Three.js Observatory & Research Blog (`web/`)

The [`web/`](web/) application is a self-contained Vite + Three.js + KaTeX observatory and Distill-style technical blog featuring:
1. **Hero 3D Relativistic Partial-TDE Observatory:** Custom GLSL Doppler-beamed accretion disk shader, photon ring, tidal radius $r_t$, stream self-intersection radius $r_{\rm si}$, animated 1PN rosette orbit with debris particle stream & shock flashes, and a **real-time browser Lomb–Scargle + Rayleigh HUD**.
2. **Interactive 3D Failure Map Surface:** Driven by `failure_map_3d.json` with $N \in \{5,8,12\}$ toggles, $R_{\rm sig}$ ghost ceiling overlay, hover raycaster readouts, and astrophysical beacons (`eRO-QPE2`, `ASASSN-14ko`, `eRO-QPE1`).
3. **Interactive 3D Phase-Time-Flux Helix:** Cylindrical vs. Cartesian unfolding across 4 dynamical regimes (`phase_coherence_3d.json`).

```bash
cd web
npm install
npm run dev     # local dev server
npm run build   # production static bundle -> web/dist/
```

---

## Repository Architecture

```text
periodicity-robustness/
├── src/periodicity_bench/       # Installable core Python package (v2.0.0)
│   ├── seeding.py               # SeedSequence collision-free RNG
│   ├── simulator.py             # Models A & B, drift, flare profile simulator
│   ├── cadence.py               # Uniform, ZTF seasonal gap cadence & |W(f)|^2
│   ├── period_search.py         # Lomb-Scargle, peak spacing, 12-feature extractor
│   ├── metrics.py               # D_sig, D_correct, D_reliable, Wilson 95% CIs
│   ├── phase_space.py           # Rayleigh vector strength R & 3D coordinates
│   ├── null_models.py           # AGN DRW red noise & Poisson burst generators
│   ├── reliability_model.py     # RF / GBM / LR classifiers + permutation importance
│   ├── physics.py               # Relativistic TDE & 1PN analytical formulas
│   ├── rebound_orbit.py         # Continuous IAS15 + REBOUNDx gr_potential integrator
│   ├── gp_period.py             # Blind multi-start celerite2 SHOTerm GP
│   ├── real_data.py             # ASASSN-14ko & ALeRCE/ZTF loaders + bootstrap O-C
│   └── plotting.py              # Shared publication matplotlib styling
├── experiments/                 # 11 deterministic benchmark scripts (01..11)
├── tests/                       # Automated unittest suite (13 physics & ML checks)
├── paper/                       # ApJ/arXiv-ready LaTeX (main.tex), BibTeX & PAPER.md
├── web/                         # Three.js 3D Observatory + Research Blog (Vite)
├── app/dashboard.py             # Interactive Streamlit scientific explorer
├── configs/                     # YAML experiment configurations
├── data/raw/                    # ASASSN-14ko photometry, ZTF CSVs & target catalogs
├── figures/                     # 12 publication PNGs + 2 interactive Plotly HTMLs
└── results/                     # benchmark_summary.json & baseline summary.json
```

---

## Quickstart (Python Package, Tests & Benchmarks)

```bash
git clone https://github.com/gsthong/periodicity-robustness.git
cd periodicity-robustness
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-build-isolation --no-deps

# 1. Run unit & physics verification tests
python -m unittest discover -s tests -v

# 2. Run single baseline config
python run_experiment.py configs/baseline.yaml

# 3. Run the complete 11-experiment benchmark suite (also exports web JSONs & figures)
python run_experiment.py --all

# 4. Launch the interactive Streamlit explorer
streamlit run app/dashboard.py
```

---

## Citation

```bibtex
@article{thong2026periodicity,
  author  = {Thong, Gia Sy},
  title   = {Statistical Significance Is Not Physical Period Recovery: A Deterministic Benchmark, Relativistic Dynamical Validation, and Machine Learning Filter for Irregular Repeating Transients},
  year    = {2026},
  url     = {https://github.com/gsthong/periodicity-robustness},
  note    = {Open-source benchmark v2.0 and interactive 3D Three.js observatory}
}
```
