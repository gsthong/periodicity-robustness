# Time-Series Periodicity Robustness Benchmark

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.14-blue?logo=python)](https://python.org)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.9-orange?logo=scikit-learn)](https://scikit-learn.org)
[![Astropy](https://img.shields.io/badge/Astropy-8.x-orange?logo=astropy)](https://astropy.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Central Thesis:**
> $$\boxed{\text{Statistical Periodicity } (R_{\rm sig}) \neq \text{Physical Period Recovery } (R_{\rm reliable})}$$
> **Core Research Question:** *When can a periodicity detector report statistically significant periodicity while estimating the wrong physical period in irregular transient time series?*

Ground-based optical astronomical alert brokers (ZTF, Rubin LSST, Fink, ALeRCE) rely heavily on Fourier-based periodograms like Lomb-Scargle (LS) to flag repeating transients, periodic nuclear flares, and variable stars. This benchmark systematically demonstrates how non-linear timing jitter, period drift, stochastic red noise, and seasonal observation gaps conspire to deceive standard period-finding pipelines.

---

## 🔬 Mathematical & Evaluation Framework

We formalize the divergence between statistical significance and true physical period recovery:

* **Statistical Significance Indicator:**
  $$D_{\rm sig} = \mathbf{1}[\mathrm{FAP} < 0.01]$$
* **Physical Period Recovery Indicator:**
  $$D_{\rm correct} = \mathbf{1}\left[ \frac{|\hat P - P_0|}{P_0} < \epsilon \right], \quad (\epsilon = 0.15)$$
* **Reliable Detection Indicator:**
  $$D_{\rm reliable} = D_{\rm sig} \times D_{\rm correct}$$

From these indicators, we evaluate three rigorous sample rates across Monte Carlo ensembles with Wilson 95% confidence intervals:
1. **Significance Rate:** $R_{\rm sig} = P(D_{\rm sig} = 1)$ — how often algorithms claim a detection.
2. **Period Recovery Rate:** $R_{\rm period} = P(D_{\rm correct} = 1)$ — how often the candidate period matches physical ground truth.
3. **Reliable Detection Rate:** $R_{\rm reliable} = P(D_{\rm reliable} = 1)$ — how often significance coincides with physical truth.

---

## 📊 Canonical Experimental Results (11 Key Figures & Interactive 3D Artifacts)

All experiments run deterministically and generate publication-quality figures in `figures/`:

| Figure / Artifact | Experiment | Key Scientific Finding |
| :--- | :--- | :--- |
| [**Figure 1**](figures/fig1_period_error_vs_jitter.png) | **Period Error vs. Jitter** | Model B (accumulating random walk jitter) causes period estimation errors to rapidly exceed 15–40%, whereas Model A (non-accumulating phase wobble) remains resilient at moderate noise. |
| [**Figure 2**](figures/fig2_detection_vs_reliability.png) | **The Core Thesis Plot** | **$R_{\rm sig}$ remains deceptively high (>90%) across all jitter levels**, while true physical recovery $R_{\rm reliable}$ collapses towards 0% once $\sigma/P_0 > 0.18$. |
| [**Figure 3**](figures/fig3_null_false_alarms.png) | **Null Hypothesis Test** | **The Naive FAP Trap:** Pure AGN Damped Random Walk (DRW) red noise falsely triggers $FAP < 0.01$ in **75.3%** of trials, and Poisson stochastic bursts trigger it in **94.7%**! Applying strict physical criteria suppresses this false alarm rate to 0.67%. |
| [**Figure 4**](figures/fig4_cadence_ablation.png) | **Cadence & Window Ablation** | Decouples intrinsic timing chaos from telescope seasonal gaps across 5 tiers (Exp A to Exp E). Seasonal Sun-exclusion gaps (~80 d/yr) are responsible for catastrophic harmonic jumps ($P \rightarrow 2P$). |
| [**Figure 5**](figures/fig5_window_aliasing.png) | **Window Function & 1-Year Alias Trap** | Due to the convolution theorem $P_{\rm obs}(f) = P_{\rm true}(f) * |W(f)|^2$, the 1-year peak $f_{\rm yr} = 1/365.25\text{ d}^{-1}$ generates spurious aliases at $f_0 \pm f_{\rm yr}$ (e.g. +37.7% and -21.5% period errors for $P_0 = 100$ d) that exhibit immense false statistical power. |
| [**Figure 6**](figures/fig6_asassn14ko_validation.png) | **Real-World Validation (ASASSN-14ko)** | Applied to 895 real ASAS-SN optical epochs over 6.1 years. Fits a downward parabolic $O-C$ ephemeris proving negative period drift $\dot{P} = -0.00312$ (Payne+ 2021 reports $-0.0026$) and residual jitter $\sigma/P_0 = 0.0438$, sitting cleanly in the high-reliability benchmark regime. |
| [**Figure 7**](figures/fig7_ml_reliability_roc.png) | **ML Period Trustworthiness Classifier** | Trained on 10 diagnostic features (FAP, peak width, harmonic ratio, window power $|W(\hat{f})|^2$, phase dispersion). Achieves **ROC-AUC = 0.932** and **Avg Precision = 0.903**, proving that ML can classify period reliability without prior ground-truth labels. |
| [**Figure 8**](figures/fig8_failure_map_3d.png) & [**3D HTML**](figures/hero_reliability_surface_3d.html) | **Hero 3D: Failure Map Surface** | Maps the complete parameter volume $(\sigma/P_0, \text{SNR}, N_{\rm bursts}) \rightarrow R_{\rm reliable}$. High SNR cannot rescue periods when timing jitter exceeds $\sigma/P_0 \sim 0.20$. Interactive Plotly surface includes method toggles. |
| [**Figure 9**](figures/fig9_causal_cadence_comparison.png) | **Causal Observation Ablation** | **Same Physical Emitter, 3 Different Cadences:** Locks an *identical* transient burst sequence $\{t_n\}_{\rm true}$ and observes it under Uniform, Irregular continuous, and Seasonal gap cadences. Conclusively isolates the observation window as the sole driver of alias selection. |
| [**Figure 10**](figures/fig10_3d_phase_coherence.png) & [**3D HTML**](figures/hero_phase_coherence_3d.html) | **3D Phase Space & Coherence Breakdown** | Trajectory engine in $(x=t/P_0, y=\phi(t), z=\text{flux})$. Shows how accumulating jitter destroys Rayleigh vector strength ($R \rightarrow 0$), which directly triggers the collapse of Fourier period recovery. |
| [**Figure 11**](figures/fig11_period_drift_phase_diagram.png) | **Secular Period Drift ($\dot{P}$) Phase Diagram** | 2D parameter contour phase diagram quantifying the joint failure boundary of secular orbital decay $\dot{P} = dP/dt$ (e.g. ASASSN-14ko) and stochastic timing jitter $\sigma/P_0$. |

---

## 📁 Repository Structure

```text
periodicity-robustness/
├── configs/
│   ├── baseline.yaml            # Single-run canonical configuration
│   ├── jitter_ablation.yaml     # Model A vs Model B sweep config
│   └── cadence_ablation.yaml    # 5-tier survey gap ablation config
├── src/
│   ├── simulator.py             # Config-driven time-series & light curve generator
│   ├── cadence.py               # Uniform, ZTF-like, and window function engine
│   ├── period_search.py         # Lomb-Scargle, peak detection, feature extractor
│   ├── metrics.py               # D_sig, D_correct, D_reliable, Wilson 95% CI
│   ├── null_models.py           # Damped Random Walk (AGN red noise) & Poisson flares
│   ├── reliability_model.py     # Supervised ML period trustworthiness classifier
│   ├── phase_space.py           # Phase folding, Rayleigh vector strength, 3D engine
│   ├── rebound_orbit.py         # [Extension] Relativistic 1PN orbit simulation
│   └── gp_period.py             # [Extension] celerite2 quasi-periodic GP regression
├── experiments/
│   ├── 01_null_test.py          # Null hypothesis false positive benchmark
│   ├── 02_jitter_ablation.py    # Timing jitter ablation (Figures 1 & 2)
│   ├── 03_cadence_ablation.py   # Survey window gap ablation (Figure 4)
│   ├── 04_window_aliasing.py    # 1-year seasonal alias trap (Figure 5)
│   ├── 05_real_data_asassn14ko.py # Real data validation on ASASSN-14ko (Figure 6)
│   ├── 06_ml_reliability_benchmark.py # ML reliability classifier (Figure 7)
│   ├── 07_failure_map_3d.py     # 3D parameter surface & interactive HTML (Figure 8)
│   ├── 08_causal_cadence_experiment.py # Same source, 3 observations (Figure 9)
│   ├── 09_phase_coherence_3d.py # 3D phase-time-flux geometry (Figure 10)
│   └── 10_period_drift_ablation.py # Period drift vs jitter phase diagram (Figure 11)
├── figures/                     # Canonical publication figures & interactive 3D HTMLs
├── results/                     # Structured summary.json and metric outputs
├── app/
│   └── dashboard.py             # Interactive Streamlit scientific explorer (10 tabs)
├── run_experiment.py            # Unified CLI entry point
└── requirements.txt
```

---

## ⚡ Quickstart & Execution

### 1. Installation
```bash
git clone https://github.com/your-username/periodicity-robustness.git
cd periodicity-robustness
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Single Experiment via Config
```bash
# Run baseline simulation: outputs results/summary.json & results/baseline_run.png
python run_experiment.py configs/baseline.yaml
```

### 3. Run the Complete 10-Experiment Benchmark Suite
```bash
python run_experiment.py --all
```

### 4. Launch Interactive Web Dashboard
```bash
streamlit run app/dashboard.py
```
Open `http://localhost:8501` to explore the interactive light curve synthesis, window function aliasing tables, 1PN relativistic rosette orbits, real data analysis, and the **Hero 3D Failure Map & Phase Space**.

---

## 🤖 Machine Learning Period Trustworthiness Classifier

Rather than deploying heavyweight deep learning models prematurely, we address a direct operational challenge in time-domain astronomy:

> **"Given a candidate period $\hat{P}$ flagged with significant $FAP < 0.01$, is it physically trustworthy or an alias/harmonic/noise artifact?"**

### Feature Vector ($X \in \mathbb{R}^{10}$):
1. `log_fap`: $\log_{10}(\mathrm{FAP})$
2. `ls_power`: Peak periodogram power
3. `power_to_mean`: Peak power normalized by mean spectral floor (SNR proxy)
4. `second_peak_ratio`: Power ratio of 2nd highest peak to 1st peak
5. `harmonic_ratio`: Power at $2\hat{f}$ relative to $\hat{f}$
6. `window_power_at_peak`: $|W(\hat{f})|^2$ from the sampling window (detects aliases!)
7. `n_peaks`: Number of identifiable bursts in time domain
8. `phase_dispersion`: Phase-folded flux variance
9. `flux_skewness`: Third standardized moment of photometric flux
10. `duty_cycle`: Fraction of observations in burst state

### Classifier Performance:
* **Random Forest Classifier:** **ROC-AUC = 0.932**, **Average Precision = 0.903**
* **Logistic Regression (Linear Baseline):** ROC-AUC = 0.923, Average Precision = 0.869
* **Top Predictive Features:** Flux skewness, duty cycle, $\log_{10}(\mathrm{FAP})$, and **spectral window power $|W(\hat{f})|^2$** (which immediately flags aliases coinciding with the 1-year solar gap).

---

## 🔭 Astrophysical Ground-Truth: ASASSN-14ko

The framework validates its empirical parameters using **ASASSN-14ko** (ESO 253-G003), a repeating partial tidal disruption event (pTDE) where a $\sim 1 M_\odot$ star on an eccentric orbit ($e \approx 0.988$) around a $\sim 10^7 M_\odot$ supermassive black hole loses its envelope during each periapsis passage:
* **Empirical Secular Period Decay:** $\dot{P} = -0.00312 \pm 0.0005$ ($\sim 0.36$ days shortened per orbit).
* **Observed Timing Jitter:** $\sigma_{\rm jitter} \approx 5.08\text{ days} \implies \sigma / P_0 \approx 0.0438$.
* **Benchmark Position:** Sits safely within the reliable recovery regime ($R_{\rm reliable} > 90\%$), in contrast to chaotic systems like `eRO-QPE1` ($\sigma/P_0 \approx 0.178$) where standard pipelines break down.

---

## 📜 Citation & References

```bibtex
@software{periodicity_robustness_2026,
  author = {Your Name},
  title = {Time-Series Periodicity Robustness Benchmark},
  year = {2026},
  url = {https://github.com/your-username/periodicity-robustness}
}
```
* Payne, A. V., et al., 2021, *ApJ*, 910, 125 (ASASSN-14ko Gold Standard)
* Scargle, J. D., 1982, *ApJ*, 263, 835 (Lomb-Scargle Periodogram)
* Baluev, R. V., 2008, *MNRAS*, 385, 1279 (Analytical FAP Bounds)
* Kelly, B. C., et al., 2009, *ApJ*, 698, 895 (Damped Random Walk AGN Variability)
* Yao, Y., et al., 2025, *arXiv:2502.17661* (AT2024tvd Off-nuclear TDE)
