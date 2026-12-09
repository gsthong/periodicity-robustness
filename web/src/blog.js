import katex from "katex";
import "katex/dist/katex.min.css";

export function renderKaTeX() {
  document.querySelectorAll("[data-tex]").forEach((el) => {
    const tex = el.getAttribute("data-tex");
    const display = el.getAttribute("data-display") === "true";
    try {
      katex.render(tex, el, { displayMode: display, throwOnError: false });
    } catch {
      el.textContent = tex;
    }
  });
}

export function populateBlogData(summary, mlData, causalData) {
  // 1. Populate KPI Strip
  const setTxt = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = val;
  };

  if (summary) {
    const drw = summary.exp01_null_test.drw;
    const poi = summary.exp01_null_test.poisson_flares;
    setTxt("kpi-null-val", `${drw.naive_fap_alarm_rate_pct.toFixed(1)}% – ${poi.naive_fap_alarm_rate_pct.toFixed(1)}%`);
    setTxt("kpi-collapse-val", `σ/P₀ = ${summary.exp02_jitter_ablation.model_b_50pct_collapse_jitter.toFixed(3)}`);
    setTxt("kpi-14ko-val", `Ṗ = ${summary.exp05_asassn14ko.pdot.toFixed(5)}`);
    setTxt("kpi-ml-val", `AUC ${summary.exp06_ml_reliability.models.random_forest.cv_roc_auc_mean.toFixed(3)}`);

    // Null Hypothesis Table
    const nullBody = document.getElementById("table-null-body");
    if (nullBody) {
      nullBody.innerHTML = [
        ["DRW Red Noise (τ=150 d)", drw],
        ["Poisson Random Bursts", poi],
      ]
        .map(
          ([label, d]) => `
        <tr>
          <td><strong>${label}</strong></td>
          <td class="mono" style="color:#f43f5e">${d.naive_fap_alarm_rate_pct.toFixed(1)}% <span style="color:#64748b">[${d.naive_fap_ci95_pct[0]}, ${d.naive_fap_ci95_pct[1]}]</span></td>
          <td class="mono" style="color:#38bdf8">${d.strict_ls_rate_pct.toFixed(1)}% <span style="color:#64748b">[${d.strict_ls_ci95_pct[0]}, ${d.strict_ls_ci95_pct[1]}]</span></td>
          <td class="mono">${d.peak_spacing_rate_pct.toFixed(1)}% <span style="color:#64748b">[${d.peak_spacing_ci95_pct[0]}, ${d.peak_spacing_ci95_pct[1]}]</span></td>
        </tr>`
        )
        .join("");
    }

    // Cadence Ablation Table
    const cadBody = document.getElementById("table-cadence-body");
    if (cadBody) {
      const tiers = summary.exp03_cadence_ablation.tiers;
      cadBody.innerHTML = Object.keys(tiers)
        .map((k) => {
          const t = tiers[k];
          return `
        <tr>
          <td><strong>${t.label}</strong></td>
          <td class="mono" style="color:#f43f5e">${t.r_sig_pct.toFixed(1)}%</td>
          <td class="mono" style="color:#10b981">${t.r_ls_reliable_pct.toFixed(2)}% <span style="color:#64748b">[${t.ls_ci95_pct[0]}, ${t.ls_ci95_pct[1]}]</span></td>
          <td class="mono" style="color:#f59e0b">${t.r_peak_reliable_pct.toFixed(2)}% <span style="color:#64748b">[${t.peak_ci95_pct[0]}, ${t.peak_ci95_pct[1]}]</span></td>
        </tr>`;
        })
        .join("");
    }

    // 1PN + ASASSN-14ko telemetry
    const e5 = summary.exp05_asassn14ko;
    const e11 = summary.exp11_physics_1pn_and_gp;
    setTxt(
      "real-data-readout",
      `ASASSN-14ko (${e5.n_epochs} ASAS-SN epochs, ${e5.baseline_years} yr, ${e5.n_flares_detected} flares): ` +
        `P_LS = ${e5.lomb_scargle_period_days.toFixed(2)} d (FAP = ${e5.lomb_scargle_fap.toExponential(1)}), ` +
        `Quadratic P₀ = ${e5.quad_period_days.toFixed(2)} ± ${e5.quad_period_err_days.toFixed(2)} d, ` +
        `Ṗ = ${e5.pdot.toFixed(5)} ± ${e5.pdot_err.toFixed(5)}, optical σ/P₀ = ${e5.jitter_ratio_optical.toFixed(4)}. ` +
        `Continuous 1PN REBOUNDx: Δω = ${e11.mean_precession_deg.toFixed(2)}°/orbit, Ṗ_peri = ${e11.pdot_pericenter.toFixed(5)}.`
    );
  }

  // ML Benchmark Table
  if (mlData) {
    const mlBody = document.getElementById("table-ml-body");
    if (mlBody) {
      const rows = Object.values(mlData.models).map(
        (m) => `
        <tr>
          <td><strong>${m.name} (12 features)</strong></td>
          <td class="mono" style="color:#38bdf8">${m.test_roc_auc.toFixed(4)}</td>
          <td class="mono">${m.test_avg_precision.toFixed(4)}</td>
          <td class="mono">${m.test_brier.toFixed(4)}</td>
          <td class="mono" style="color:#10b981">${m.cv_roc_auc_mean.toFixed(4)} ± ${m.cv_roc_auc_std.toFixed(4)}</td>
        </tr>`
      );
      rows.push(`
        <tr>
          <td><strong>RF on Broker FAP &lt; 0.01 Subset (N=${mlData.broker_fap_subset.n_test_flagged})</strong></td>
          <td class="mono" style="color:#a855f7">${mlData.broker_fap_subset.rf_roc_auc.toFixed(4)}</td>
          <td class="mono">${mlData.broker_fap_subset.rf_avg_precision.toFixed(4)}</td>
          <td class="mono">—</td>
          <td class="mono">Pos. rate ${(mlData.broker_fap_subset.positive_fraction * 100).toFixed(1)}%</td>
        </tr>
        <tr>
          <td><strong>RF No-FAP Ablation (11 features)</strong></td>
          <td class="mono" style="color:#f59e0b">${mlData.no_fap_ablation.rf_roc_auc.toFixed(4)}</td>
          <td class="mono">${mlData.no_fap_ablation.rf_avg_precision.toFixed(4)}</td>
          <td class="mono">—</td>
          <td class="mono">${mlData.no_fap_ablation.cv_roc_auc_mean.toFixed(4)}</td>
        </tr>
      `);
      mlBody.innerHTML = rows.join("");
    }
  }

  // Causal Cadence Interactive Canvas
  if (causalData) {
    setupCausalViewer(causalData);
  }

  // Figure Gallery + Lightbox
  setupGalleryAndLightbox();

  // BibTeX Copy
  const copyBtn = document.getElementById("copy-bibtex-btn");
  const bibEl = document.getElementById("bibtex-pre");
  if (copyBtn && bibEl) {
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(bibEl.textContent);
        copyBtn.textContent = "Copied!";
        setTimeout(() => (copyBtn.textContent = "Copy BibTeX"), 1800);
      } catch {
        copyBtn.textContent = "Copy failed";
      }
    });
  }
}

function setupCausalViewer(causalData) {
  const btns = document.querySelectorAll("[data-causal-idx]");
  const canvas = document.getElementById("causal-canvas");
  const info = document.getElementById("causal-info");
  if (!canvas || !btns.length) return;

  const draw = (idx) => {
    const reg = causalData.regimes[idx];
    if (!reg) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = canvas.clientWidth || 760;
    const h = canvas.clientHeight || 220;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    // Draw periodogram on right half, light curve on left half
    const mid = w * 0.54;
    const pad = 28;
    const maxT = 950;
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px JetBrains Mono, monospace";
    ctx.fillText(`LIGHT CURVE (N=${reg.n_obs})`, pad, 16);
    ctx.fillText("LOMB–SCARGLE SPECTRUM", mid + 24, 16);

    ctx.strokeStyle = "rgba(245, 158, 11, 0.35)";
    for (const bt of causalData.burst_times) {
      const x = pad + (bt / maxT) * (mid - pad - 18);
      ctx.beginPath();
      ctx.moveTo(x, 24);
      ctx.lineTo(x, h - 22);
      ctx.stroke();
    }

    ctx.fillStyle = reg.d_reliable ? "#10b981" : "#f43f5e";
    for (let i = 0; i < reg.t_obs.length; i++) {
      const x = pad + (reg.t_obs[i] / maxT) * (mid - pad - 18);
      const y = h - 24 - ((Math.max(-0.2, Math.min(1.4, reg.flux_obs[i])) + 0.2) / 1.6) * (h - 52);
      ctx.fillRect(x - 1.2, y - 1.2, 2.5, 2.5);
    }

    // Periodogram
    const pgX = mid + 24;
    const pgW = w - pgX - 18;
    const pMin = 35;
    const pMax = 350;

    // True P0 = 140d
    const xTrue = pgX + ((causalData.true_period_days - pMin) / (pMax - pMin)) * pgW;
    ctx.strokeStyle = "#10b981";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(xTrue, 24);
    ctx.lineTo(xTrue, h - 22);
    ctx.stroke();

    // Curve
    ctx.strokeStyle = reg.d_reliable ? "#38bdf8" : "#f43f5e";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    for (let i = 0; i < reg.periods.length; i++) {
      const p = reg.periods[i];
      if (p < pMin || p > pMax) continue;
      const x = pgX + ((p - pMin) / (pMax - pMin)) * pgW;
      const y = h - 24 - Math.min(1, reg.power[i]) * (h - 52);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    if (info) {
      info.innerHTML =
        `<strong>${reg.name}</strong> · P̂ = <span class="mono">${reg.p_hat_days.toFixed(2)} d</span> ` +
        `(Err: <span class="mono">${reg.period_error_pct.toFixed(2)}%</span>) · ` +
        `FAP = <span class="mono">${reg.fap < 1e-4 ? reg.fap.toExponential(1) : reg.fap.toFixed(4)}</span> · ` +
        `<strong style="color:${reg.d_reliable ? "#10b981" : "#f43f5e"}">${reg.d_reliable ? "RELIABLE" : "1-YEAR ALIAS TRAP!"}</strong>`;
    }
  };

  btns.forEach((btn) => {
    btn.addEventListener("click", () => {
      btns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      draw(Number(btn.dataset.causalIdx));
    });
  });
  draw(2); // Start on Regime 3 to highlight the alias trap immediately!
}

function setupGalleryAndLightbox() {
  const figures = [
    ["fig1_period_error_vs_jitter.png", "Fig 1 · Period Error vs Jitter", "Model B accumulating random walk pushes median error past 15%."],
    ["fig2_detection_vs_reliability.png", "Fig 2 · Core Thesis Divergence", "R_sig stays ~100% while physical recovery R_reliable collapses."],
    ["fig3_null_false_alarms.png", "Fig 3 · Naive FAP Trap", "DRW (91.5%) & Poisson bursts (98.5%) trigger FAP < 0.01."],
    ["fig4_cadence_ablation.png", "Fig 4 · 5-Tier Cadence Ablation", "Decoupling timing jitter, 30% dropouts, and seasonal gaps."],
    ["fig5_window_aliasing.png", "Fig 5 · 1-Year Window Aliasing", "Convolving f0 with 365.25d window creates 137.7d & 78.5d aliases."],
    ["fig6_asassn14ko_validation.png", "Fig 6 · ASASSN-14ko Real Data", "895 ASAS-SN epochs showing downward O–C curvature (Ṗ = -0.00312)."],
    ["fig7_ml_reliability_roc.png", "Fig 7 · ML Reliability Filter", "Random Forest achieves AUC 0.904 (0.895 on FAP < 0.01 subset)."],
    ["fig8_failure_map_3d.png", "Fig 8 · 3D Failure Surface", "High photometric SNR cannot rescue high timing jitter."],
    ["fig9_causal_cadence_comparison.png", "Fig 9 · Causal Observation Ablation", "Identical burst train hits alias trap only under seasonal gaps."],
    ["fig10_3d_phase_coherence.png", "Fig 10 · 3D Phase Decoherence", "Rayleigh vector strength R links timing chaos to Fourier failure."],
    ["fig11_period_drift_phase_diagram.png", "Fig 11 · Secular Drift Boundary", "Joint (sigma/P0, dP/dt) phase diagram with ASASSN-14ko."],
    ["fig12_1pn_rebound_and_gp.png", "Fig 12 · 1PN REBOUNDx & Blind GP", "60.6°/orbit precession, Ṗ=-0.00311, and SHOTerm pulse-width trap."],
  ];

  const grid = document.getElementById("gallery-grid");
  if (grid) {
    grid.innerHTML = figures
      .map(
        ([file, title, desc]) => `
      <div class="gallery-card" data-zoom-src="./figures/${file}" data-zoom-cap="${title} — ${desc}">
        <img src="./figures/${file}" alt="${title}" loading="lazy" />
        <h4>${title}</h4>
        <p>${desc}</p>
      </div>`
      )
      .join("");
  }

  const lb = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightbox-img");
  const lbCap = document.getElementById("lightbox-cap");
  if (!lb || !lbImg || !lbCap) return;

  document.addEventListener("click", (e) => {
    const zoomTarget = e.target.closest("[data-zoom-src]") || (e.target.tagName === "IMG" && e.target.closest(".figure-feature") ? e.target : null);
    if (zoomTarget) {
      const src = zoomTarget.getAttribute("data-zoom-src") || zoomTarget.getAttribute("src");
      const cap = zoomTarget.getAttribute("data-zoom-cap") || zoomTarget.getAttribute("alt") || "";
      lbImg.src = src;
      lbCap.textContent = cap;
      lb.classList.add("open");
    } else if (e.target === lb || e.target.id === "lightbox-close") {
      lb.classList.remove("open");
    }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") lb.classList.remove("open");
  });
}
