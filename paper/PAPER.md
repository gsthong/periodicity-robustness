# Statistical Significance Is Not Physical Period Recovery: A Deterministic Benchmark, Relativistic Dynamical Validation, and Machine Learning Filter for Irregular Repeating Transients

**Author:** Gia Sy Thong (`gsthong`)  
**Repository:** [github.com/gsthong/periodicity-robustness](https://github.com/gsthong/periodicity-robustness)  
**Interactive 3D Observatory:** [gsthong.github.io/periodicity-robustness](https://gsthong.github.io/periodicity-robustness/)  
**LaTeX Source:** [`paper/main.tex`](main.tex) · [`paper/references.bib`](references.bib)

---

## Abstract

Wide-field optical time-domain alert brokers (ZTF, ALeRCE, Fink, Rubin LSST) rely heavily on Lomb–Scargle (LS) periodograms and Baluev false alarm probability (FAP) thresholds to flag repeating nuclear transients, partial tidal disruption events (pTDEs), and quasi-periodic eruptions (QPEs). Using the open-source 11-experiment benchmark suite **`periodicity-robustness` v2.0**, we demonstrate quantitatively that *statistical significance* ($R_{\rm sig} = P(\mathrm{FAP} < 0.01)$) diverges sharply from *true physical period recovery* ($R_{\rm reliable} = P(\mathrm{FAP} < 0.01 \land |\hat{P}-P_0|/P_0 < 0.15)$). Across 400 null-hypothesis curves sampled under ZTF-like cadences, naive $\mathrm{FAP} < 0.01$ thresholds falsely fire on **91.5%** of Damped Random Walk (AGN red-noise) light curves and **98.5%** of stationary Poisson burst trains. Under accumulating random-walk timing jitter (Model B), $R_{\rm sig}$ stays between **98.33% and 100.0%** across $\sigma_{\rm jitter}/P_0 \in [0, 0.35]$, whereas $R_{\rm reliable}$ collapses past $\sigma_{\rm jitter}/P_0 \approx 0.294$ down to **37.50%** at $\sigma/P_0 = 0.35$. A five-tier cadence ablation, a 4,200-run 3D parameter sweep, and a causal single-source experiment prove that seasonal solar-exclusion gaps ($\sim 80\,\mathrm{d\,yr^{-1}}$) causally trigger high-significance 1-year window aliases ($|f_0 \pm f_{\rm yr}|$). Validating on 895 ASAS-SN optical epochs of ASASSN-14ko recovers $\dot{P} = -0.00312 \pm 0.00066$ and optical $\sigma/P_0 = 0.0438 \pm 0.0098$, consistent with continuous 1PN Schwarzschild `REBOUNDx` integrations ($\dot{P}_{\rm peri} = -0.00311$, $\Delta\omega = 60.64^\circ\,\mathrm{orbit^{-1}}$). Finally, a 12-feature Random Forest filter achieves $\mathrm{ROC\text{-}AUC} = 0.904$ (5-fold CV) across 1,200 matched light curves and $\mathrm{ROC\text{-}AUC} = 0.895$ among broker-flagged ($\mathrm{FAP}<0.01$) candidates.

---

## 1. Introduction

Repeating partial tidal disruption events—including ASASSN-14ko (Payne et al. 2021, 2022, 2023), AT2020vdq (Somalwar et al. 2023), AT2022dbl (Arcavi et al. 2024), and AT2018fyk (Wevers et al. 2023)—alongside X-ray quasi-periodic eruptions such as eRO-QPE1 and eRO-QPE2 (Arcodia et al. 2021, 2024; Chakraborty et al. 2024) and off-nuclear transients like AT2024tvd (Yao et al. 2025) probe relativistic orbital mechanics near supermassive black holes (SMBHs).

Standard survey pipelines depend on the Lomb–Scargle periodogram (Scargle 1982; Zechmeister & Kürster 2009; VanderPlas 2018) and Baluev analytical FAP bounds (Baluev 2008). Yet real repeating transients break white-noise Fourier assumptions via: (1) non-accumulating and accumulating timing jitter; (2) secular orbital decay ($\dot{P} < 0$); (3) correlated red noise ($P(f)\propto f^{-2}$); and (4) seasonal $\sim 80\text{ d}$ solar exclusion gaps inducing strong $1\text{ yr}$ spectral window power.

---

## 2. Mathematical & Evaluation Framework

For candidate period $\hat{P}$, Baluev $\mathrm{FAP}$, and physical period $P_0$:

$$D_{\rm sig} = \mathbf{1}[\mathrm{FAP} < 0.01], \qquad D_{\rm correct} = \mathbf{1}\left[\frac{|\hat{P} - P_0|}{P_0} < 0.15\right], \qquad D_{\rm reliable} = D_{\rm sig} \times D_{\rm correct}.$$

We contrast two physical timing models anchored at $t_0 = 30\,\mathrm{d}$:

- **Model A (Non-Accumulating Phase Wobble):** $t_n = t_0 + n P_0 + \frac{1}{2}\dot{P} P_0 n^2 + \varepsilon_n$, with clipped Gaussian wobble $|\varepsilon_n| \le 0.45 P_0$.
- **Model B (Accumulating Orbital Random Walk):** Inter-burst intervals $\Delta t_k = t_{k+1}-t_k$ follow strictly positive lognormal draws with mean $\mu_k = \max(0.1 P_0, P_0(1 + k\dot{P}))$ and standard deviation $\sigma_{\rm jitter}$, so arrival variance grows linearly with orbit count.

Phase coherence is quantified via circular Rayleigh vector strength:

$$R = \frac{1}{N_{\rm flares}}\left|\sum_{j=1}^{N_{\rm flares}} \exp\!\left(2\pi i \frac{t_j}{P_0}\right)\right| \in [0, 1].$$

---

## 3. Null Hypothesis Benchmark: The Naive FAP Trap

Across 200 Damped Random Walk ($\tau_{\rm decorr}=150\text{ d}$) and 200 stationary Poisson burst trials under ZTF-like cadence:

| Null Process | Naive LS ($\mathrm{FAP}<0.01$) | Strict LS ($D_{\rm reliable}$) | Peak Spacing ($\ge 3$ peaks) |
| :--- | :---: | :---: | :---: |
| **DRW Red Noise** | **91.5%** [86.8, 94.6] | 3.0% [1.4, 6.4] | 2.0% [0.8, 5.0] |
| **Poisson Bursts** | **98.5%** [95.7, 99.5] | 11.5% [7.8, 16.7] | 6.5% [3.8, 10.8] |

![Figure 3: Null Hypothesis False Alarm Rates](../figures/fig3_null_false_alarms.png)

---

## 4. Timing Jitter Ablation & The Core Divergence

Sweeping $\sigma_{\rm jitter}/P_0 \in [0.00, 0.35]$ (120 realizations per point):
- **$R_{\rm sig}$ stays saturated:** $100.0\%$ for $\sigma/P_0 \le 0.25$ and $98.33\%$ at $\sigma/P_0 = 0.35$.
- **$R_{\rm reliable}$ collapses:** From $100.0\%$ ($\sigma/P_0 \le 0.05$) to $90.83\%$ ($0.15$), $73.33\%$ ($0.20$), $61.67\%$ ($0.25$), crossing $50\%$ at $\sigma/P_0 = 0.294$, and reaching $37.50\%$ (median error $19.67\%$) at $\sigma/P_0 = 0.35$.

![Figure 1: Period Error vs Jitter](../figures/fig1_period_error_vs_jitter.png)
![Figure 2: Detection Significance vs Physical Reliability](../figures/fig2_detection_vs_reliability.png)

---

## 5. Cadence Ablation, Window Aliasing & Causal Isolation

| Ablation Tier | $R_{\rm sig}$ | $R_{\rm reliable}$ (LS) | $R_{\rm reliable}$ (Peak) |
| :--- | :---: | :---: | :---: |
| **A: Ideal Uniform** | 100.0% | 100.0% [96.9, 100.0] | 100.0% [96.9, 100.0] |
| **B: Uniform + Jitter** | 100.0% | 99.17% [95.4, 99.9] | 95.83% [90.6, 98.2] |
| **C: ZTF + 30% Dropout** | 100.0% | 97.50% [92.9, 99.2] | 9.17% [5.2, 15.7] |
| **D: ZTF + Seasonal Gaps** | 100.0% | 100.0% [96.9, 100.0] | 1.67% [0.5, 5.9] |
| **E: Full Realistic** | 100.0% | 93.33% [87.4, 96.6] | 24.17% [17.4, 32.6] |

Convolving $P_0 = 100\,\mathrm{d}$ with ZTF's $f_{\rm yr} = 0.002738\,\mathrm{d^{-1}}$ window peak ($|W(f_{\rm yr})|^2 = 0.0905$) generates sideband aliases at **137.70 d** ($+37.70\%$) and **78.51 d** ($-21.49\%$).

In our **Causal Cadence Experiment** ($P_0 = 140\,\mathrm{d}$, $N_{\rm flares}=6$, $\sigma=18\,\mathrm{d}$, seed 2), locking the identical physical burst train yields:
- **Regime 1 (Uniform, $N=950$):** $\hat{P} = 143.54\,\mathrm{d}$ ($2.53\%$ error), $\mathrm{FAP}=2.67\times 10^{-45}$ (**Reliable**).
- **Regime 2 (Irregular Continuous, $N=316$):** $\hat{P} = 143.15\,\mathrm{d}$ ($2.25\%$ error), $\mathrm{FAP}=1.27\times 10^{-14}$ (**Reliable**).
- **Regime 3 (ZTF + Seasonal Gaps + 35% Dropout, $N=171$):** $\hat{P} = 187.57\,\mathrm{d}$ (**33.98% error**), $\mathrm{FAP}=4.10\times 10^{-3} < 0.01$ (**Alias Trap**).

![Figure 4: Cadence Ablation](../figures/fig4_cadence_ablation.png)
![Figure 5: Window Aliasing](../figures/fig5_window_aliasing.png)
![Figure 9: Causal Cadence Comparison](../figures/fig9_causal_cadence_comparison.png)

---

## 6. 3D Failure Map, Phase Decoherence & Secular Drift

- **3D Failure Map (4,200 runs):** At $N=8, \mathrm{SNR}=25$, $R_{\rm reliable}$ drops from $100.0\%$ ($\sigma/P_0=0$) to $54.29\%$ ($\sigma/P_0=0.35$) while $R_{\rm sig}$ remains $100.0\%$.
- **Rayleigh Phase Coherence:** $R$ equals $1.000$ (clockwork), $0.878$ (Model A), $0.899$ (ASASSN-14ko decay), and collapses to $0.261$ under Model B ($\sigma=0.15 P_0$).
- **Secular Drift Grid (4,095 runs):** Maps the joint $(\sigma/P_0, \dot{P})$ 50% boundary across $\dot{P} \in [-0.012, +0.012]$.

![Figure 8: 3D Failure Map](../figures/fig8_failure_map_3d.png)
![Figure 10: 3D Phase Coherence](../figures/fig10_3d_phase_coherence.png)
![Figure 11: Period Drift Phase Diagram](../figures/fig11_period_drift_phase_diagram.png)

---

## 7. Real-World Validation (ASASSN-14ko) & 1PN Relativistic Mechanics

Running the benchmark pipeline on 895 ASAS-SN $V/g$ epochs ($2209.71\,\mathrm{d}$ / $6.05\,\mathrm{yr}$) detects 19 outbursts with $P_{\rm LS} = 111.95\,\mathrm{d}$ ($\mathrm{FAP} = 1.52\times 10^{-53}$). Quadratic $O-C$ ephemeris fitting with 500-sample bootstrap yields:

$$P_0 = 115.96 \pm 0.77\,\mathrm{d}, \qquad \dot{P} = -0.00312 \pm 0.00066, \qquad \sigma_{\rm jitter}/P_0 = 0.0438 \pm 0.0098\text{ (optical)}.$$

Continuous 1PN Schwarzschild `REBOUNDx` IAS15 integration ($M_{\rm BH}=10^7 M_\odot, P_0=115.2\,\mathrm{d}, \beta=0.90, \Delta E/E = 0.00208$) reproduces $\Delta\omega = 60.64^\circ\,\mathrm{orbit^{-1}}$ ($r_{\rm si}=22.79\,\mathrm{AU}$) and $\dot{P}_{\rm peri} = -0.00311$ (theoretical $-0.00312$). On ZTF-sampled 1PN light curves, blind stationary `celerite2` `SHOTerm` GP regression locks onto the individual flare decay width at the $40.0\,\mathrm{d}$ search floor ($65.28\%$ error), whereas Lomb–Scargle recovers $111.49\,\mathrm{d}$ ($3.22\%$ error).

![Figure 6: ASASSN-14ko Validation](../figures/fig6_asassn14ko_validation.png)
![Figure 12: 1PN Relativistic Orbit and Blind GP](../figures/fig12_1pn_rebound_and_gp.png)

---

## 8. Machine Learning Period Trustworthiness Filter

Trained on 1,200 cadence- and noise-matched light curves (600 periodic, 300 DRW, 300 Poisson; 401 reliable positives) with 12 scale-invariant features:

| Model / Subset | Test AUC | Test AP | Brier | 5-Fold CV AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest (All 12)** | **0.9045** | **0.8366** | 0.1274 | **0.9043 ± 0.0178** |
| **Gradient Boosting (All 12)** | 0.8994 | 0.8313 | **0.1219** | 0.9009 ± 0.0181 |
| **Logistic Regression (All 12)** | 0.9004 | 0.8306 | 0.1357 | 0.8931 ± 0.0188 |
| **RF on Broker $\mathrm{FAP}<0.01$ ($N=279$)** | **0.8953** | **0.8375** | — | — |
| **RF No-FAP Ablation (11 features)** | 0.9074 | 0.8427 | — | 0.8997 |

Zero-shot evaluation on real ASASSN-14ko yields $P(\mathrm{reliable}) = 0.2663$ due to sim-to-real domain shift in multi-year multi-band `peaks_per_cycle` ($1.97$ vs. $1.4$) and `flux_skewness` ($1.04$ vs. $1.75$), underscoring the need for domain-randomized multi-year broker calibration.

![Figure 7: ML Reliability ROC & Permutation Importances](../figures/fig7_ml_reliability_roc.png)
