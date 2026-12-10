import katex from "katex";
import "katex/dist/katex.min.css";

export const BIBLIOGRAPHY = {
  scargle1982: {
    label: "Scargle 1982",
    citation: "Scargle, J. D. (1982). Studies in astronomical time series analysis. II. Statistical aspects of spectral analysis of unevenly spaced data. ApJ, 263, 835–853.",
  },
  baluev2008: {
    label: "Baluev 2008",
    citation: "Baluev, R. V. (2008). Assessing the statistical significance of periodogram peaks. MNRAS, 385(3), 1279–1285.",
  },
  zechmeister2009: {
    label: "Zechmeister & Kürster 2009",
    citation: "Zechmeister, M., & Kürster, M. (2009). The generalised Lomb-Scargle periodogram. A&A, 496(2), 577–584.",
  },
  kelly2009: {
    label: "Kelly et al. 2009",
    citation: "Kelly, B. C., Bechtold, J., & Siemiginowska, A. (2009). Are the variations in quasar optical flux driven by thermal fluctuations? ApJ, 698(1), 895–910.",
  },
  vanderplas2018: {
    label: "VanderPlas 2018",
    citation: "VanderPlas, J. T. (2018). Understanding the Lomb-Scargle periodogram. ApJS, 236(1), 16.",
  },
  payne2021: {
    label: "Payne et al. 2021",
    citation: "Payne, A. V., Shappee, B. J., Hinkle, J. T., et al. (2021). ASASSN-14ko is a periodic nuclear transient in ESO 253-G003. ApJ, 910(2), 125.",
  },
  arcodia2021: {
    label: "Arcodia et al. 2021",
    citation: "Arcodia, R., Merloni, A., Nandra, K., et al. (2021). X-ray quasi-periodic eruptions from two previously quiescent galaxies. Nature, 592, 704–707.",
  },
  chakraborty2024: {
    label: "Chakraborty et al. 2024",
    citation: "Chakraborty, J., Kara, E., Masterson, M., et al. (2024). Testing physical mechanisms for quasi-periodic eruptions with timing residuals in eRO-QPE1. ApJ, 965(1), 12.",
  },
  somalwar2023: {
    label: "Somalwar et al. 2023",
    citation: "Somalwar, J. J., Ravi, V., Yao, Y., et al. (2023). A repeating partial tidal disruption event candidate in ZTF: AT 2020vdq. arXiv:2310.03782.",
  },
  arcavi2024: {
    label: "Arcavi et al. 2024",
    citation: "Arcavi, I., Lin, Z., et al. (2024). AT 2022dbl: Two nearly identical optical flares from a repeating tidal disruption event. arXiv:2412.15326.",
  },
  wevers2023: {
    label: "Wevers et al. 2023",
    citation: "Wevers, T., Coughlin, E. R., Pasham, D. R., et al. (2023). Live to die another day: the rebrightening of AT 2018fyk. ApJL, 942(2), L33.",
  },
  yao2025: {
    label: "Yao et al. 2025",
    citation: "Yao, Y., Chornock, R., Ward, C., et al. (2025). AT 2024tvd: The first off-nuclear tidal disruption event discovered in optical sky surveys. arXiv:2502.17661.",
  },
  rein2015: {
    label: "Rein & Spiegel 2015",
    citation: "Rein, H., & Spiegel, D. S. (2015). IAS15: a fast, adaptive, high-order integrator for gravitational dynamics. MNRAS, 446(2), 1424–1437.",
  },
  tamayo2020: {
    label: "Tamayo et al. 2020",
    citation: "Tamayo, D., Rein, H., Shi, P., & Hernandez, D. M. (2020). REBOUNDx: a library for adding conservative and dissipative forces. MNRAS, 491(2), 2885–2901.",
  },
  dai2015: {
    label: "Dai et al. 2015",
    citation: "Dai, L., McKinney, J. C., & Miller, M. C. (2015). Soft X-ray temperature tidal disruption events from circularization shocks. ApJL, 812(2), L39.",
  },
  bonnerot2020: {
    label: "Bonnerot & Lu 2020",
    citation: "Bonnerot, C., & Lu, W. (2020). Simulating the stream-stream collision in tidal disruption events. MNRAS, 495(1), 1374–1391.",
  },
  foreman2017: {
    label: "Foreman-Mackey et al. 2017",
    citation: "Foreman-Mackey, D., Agol, E., Ambikasaran, S., & Angus, R. (2017). Fast and scalable Gaussian process modeling with celerite. AJ, 154(6), 220.",
  },
};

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

export function setupCitations() {
  const refList = document.getElementById("ref-list");
  const keys = Object.keys(BIBLIOGRAPHY);
  if (refList) {
    refList.innerHTML = keys
      .map((k, idx) => `<li id="ref-${k}">${BIBLIOGRAPHY[k].citation}</li>`)
      .join("");
  }

  let tooltip = document.getElementById("cite-tooltip");
  if (!tooltip) {
    tooltip = document.createElement("div");
    tooltip.id = "cite-tooltip";
    tooltip.className = "cite-tooltip";
    document.body.appendChild(tooltip);
  }

  document.querySelectorAll("[data-cite]").forEach((el) => {
    const citeKeys = el.getAttribute("data-cite").split(",").map((s) => s.trim());
    const labels = citeKeys.map((k) => (BIBLIOGRAPHY[k] ? BIBLIOGRAPHY[k].label : k)).join("; ");
    el.textContent = `[${labels}]`;
    el.setAttribute("href", `#ref-${citeKeys[0]}`);

    el.addEventListener("mouseenter", () => {
      const html = citeKeys
        .map((k) => (BIBLIOGRAPHY[k] ? `<div>${BIBLIOGRAPHY[k].citation}</div>` : ""))
        .join("<hr style='border:0;border-top:1px solid rgba(0,0,0,0.08);margin:0.4rem 0;'>");
      tooltip.innerHTML = html;
      tooltip.style.display = "block";
      const rect = el.getBoundingClientRect();
      const top = Math.min(window.innerHeight - tooltip.offsetHeight - 12, rect.bottom + 8);
      const left = Math.min(window.innerWidth - tooltip.offsetWidth - 12, Math.max(12, rect.left));
      tooltip.style.top = `${Math.max(12, top)}px`;
      tooltip.style.left = `${left}px`;
    });

    el.addEventListener("mouseleave", () => {
      tooltip.style.display = "none";
    });
  });
}

export function populateBlogData(summary, mlData, causalData) {
  if (summary) {
    const drw = summary.exp01_null_test.drw;
    const poi = summary.exp01_null_test.poisson_flares;

    const nullBody = document.getElementById("table-null-body");
    if (nullBody) {
      nullBody.innerHTML = [
        ["Damped Random Walk (τ = 150 d)", drw],
        ["Poisson Random Bursts (stationary)", poi],
      ]
        .map(
          ([label, d]) => `
        <tr>
          <td>${label}</td>
          <td class="num"><strong>${d.naive_fap_alarm_rate_pct.toFixed(1)}%</strong> [${d.naive_fap_ci95_pct[0]}, ${d.naive_fap_ci95_pct[1]}]</td>
          <td class="num">${d.strict_ls_rate_pct.toFixed(1)}% [${d.strict_ls_ci95_pct[0]}, ${d.strict_ls_ci95_pct[1]}]</td>
          <td class="num">${d.peak_spacing_rate_pct.toFixed(1)}% [${d.peak_spacing_ci95_pct[0]}, ${d.peak_spacing_ci95_pct[1]}]</td>
        </tr>`
        )
        .join("");
    }

    const cadBody = document.getElementById("table-cadence-body");
    if (cadBody) {
      const tiers = summary.exp03_cadence_ablation.tiers;
      cadBody.innerHTML = Object.keys(tiers)
        .map((k) => {
          const t = tiers[k];
          return `
        <tr>
          <td>${t.label}</td>
          <td class="num">${t.r_sig_pct.toFixed(1)}%</td>
          <td class="num"><strong>${t.r_ls_reliable_pct.toFixed(2)}%</strong> [${t.ls_ci95_pct[0]}, ${t.ls_ci95_pct[1]}]</td>
          <td class="num">${t.r_peak_reliable_pct.toFixed(2)}% [${t.peak_ci95_pct[0]}, ${t.peak_ci95_pct[1]}]</td>
        </tr>`;
        })
        .join("");
    }

    const e5 = summary.exp05_asassn14ko;
    const e11 = summary.exp11_physics_1pn_and_gp;
    const realEl = document.getElementById("real-data-summary");
    if (realEl) {
      realEl.innerHTML =
        `Across <strong>${e5.n_epochs}</strong> ASAS-SN V/g epochs (${e5.baseline_years} yr, ${e5.n_flares_detected} outbursts), ` +
        `Lomb–Scargle recovers <code>P_LS = ${e5.lomb_scargle_period_days.toFixed(2)} d</code> (FAP = <code>${e5.lomb_scargle_fap.toExponential(1)}</code>). ` +
        `A 500-sample bootstrap quadratic ephemeris yields <code>P₀ = ${e5.quad_period_days.toFixed(2)} ± ${e5.quad_period_err_days.toFixed(2)} d</code>, ` +
        `<code>Ṗ = ${e5.pdot.toFixed(5)} ± ${e5.pdot_err.toFixed(5)}</code>, and optical <code>σ/P₀ = ${e5.jitter_ratio_optical.toFixed(4)}</code>. ` +
        `Continuous 1PN <code>REBOUNDx</code> integration yields precession <code>Δω = ${e11.mean_precession_deg.toFixed(2)}°/orbit</code> and contraction <code>Ṗ_peri = ${e11.pdot_pericenter.toFixed(5)}</code>.`;
    }
  }

  if (mlData) {
    const mlBody = document.getElementById("table-ml-body");
    if (mlBody) {
      const rows = Object.values(mlData.models).map(
        (m) => `
        <tr>
          <td>${m.name} (all 12 features)</td>
          <td class="num"><strong>${m.test_roc_auc.toFixed(4)}</strong></td>
          <td class="num">${m.test_avg_precision.toFixed(4)}</td>
          <td class="num">${m.test_brier.toFixed(4)}</td>
          <td class="num">${m.cv_roc_auc_mean.toFixed(4)} ± ${m.cv_roc_auc_std.toFixed(4)}</td>
        </tr>`
      );
      rows.push(`
        <tr class="midrule-row">
          <td>RF on Broker Flagged Subset (FAP &lt; 0.01, N=${mlData.broker_fap_subset.n_test_flagged})</td>
          <td class="num"><strong>${mlData.broker_fap_subset.rf_roc_auc.toFixed(4)}</strong></td>
          <td class="num">${mlData.broker_fap_subset.rf_avg_precision.toFixed(4)}</td>
          <td class="num">—</td>
          <td class="num">Pos. rate ${(mlData.broker_fap_subset.positive_fraction * 100).toFixed(1)}%</td>
        </tr>
        <tr>
          <td>RF No-FAP Ablation (11 structural features)</td>
          <td class="num">${mlData.no_fap_ablation.rf_roc_auc.toFixed(4)}</td>
          <td class="num">${mlData.no_fap_ablation.rf_avg_precision.toFixed(4)}</td>
          <td class="num">—</td>
          <td class="num">${mlData.no_fap_ablation.cv_roc_auc_mean.toFixed(4)}</td>
        </tr>
      `);
      mlBody.innerHTML = rows.join("");
    }
  }

  if (causalData) {
    setupCausalViewer(causalData);
  }

  setupArchiveAndLightbox();

  const copyBtn = document.getElementById("copy-bibtex-btn");
  const bibEl = document.getElementById("bibtex-pre");
  if (copyBtn && bibEl) {
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(bibEl.textContent);
        copyBtn.textContent = "Copied";
        setTimeout(() => (copyBtn.textContent = "Copy"), 1600);
      } catch {
        copyBtn.textContent = "Failed";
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
    const h = canvas.clientHeight || 230;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, w, h);

    const mid = w * 0.54;
    const pad = 28;
    const maxT = 950;

    ctx.fillStyle = "#334155";
    ctx.font = "600 10px JetBrains Mono, monospace";
    ctx.fillText(`OBSERVED TIME SERIES (N = ${reg.n_obs})`, pad, 16);
    ctx.fillText("LOMB–SCARGLE SPECTRUM", mid + 24, 16);

    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1;
    ctx.strokeRect(pad, 24, mid - pad - 18, h - 46);
    ctx.strokeRect(mid + 24, 24, w - (mid + 24) - 18, h - 46);

    ctx.strokeStyle = "rgba(180, 83, 9, 0.35)";
    for (const bt of causalData.burst_times) {
      const x = pad + (bt / maxT) * (mid - pad - 18);
      ctx.beginPath();
      ctx.moveTo(x, 24);
      ctx.lineTo(x, h - 22);
      ctx.stroke();
    }

    ctx.fillStyle = reg.d_reliable ? "#1f5a99" : "#b71c1c";
    for (let i = 0; i < reg.t_obs.length; i++) {
      const x = pad + (reg.t_obs[i] / maxT) * (mid - pad - 18);
      const y = h - 22 - ((Math.max(-0.2, Math.min(1.4, reg.flux_obs[i])) + 0.2) / 1.6) * (h - 46);
      ctx.fillRect(x - 1.2, y - 1.2, 2.4, 2.4);
    }

    const pgX = mid + 24;
    const pgW = w - pgX - 18;
    const pMin = 35;
    const pMax = 350;

    const xTrue = pgX + ((causalData.true_period_days - pMin) / (pMax - pMin)) * pgW;
    ctx.strokeStyle = "#1b5e20";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(xTrue, 24);
    ctx.lineTo(xTrue, h - 22);
    ctx.stroke();

    ctx.strokeStyle = reg.d_reliable ? "#1f5a99" : "#b71c1c";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    for (let i = 0; i < reg.periods.length; i++) {
      const p = reg.periods[i];
      if (p < pMin || p > pMax) continue;
      const x = pgX + ((p - pMin) / (pMax - pMin)) * pgW;
      const y = h - 22 - Math.min(1, reg.power[i]) * (h - 46);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    ctx.fillStyle = "#64748b";
    ctx.font = "500 9px JetBrains Mono, monospace";
    ctx.fillText("0 d", pad, h - 8);
    ctx.fillText("950 d", mid - 46, h - 8);
    ctx.fillText("P0 = 140 d", xTrue - 24, h - 8);

    if (info) {
      info.innerHTML =
        `P̂ = <strong>${reg.p_hat_days.toFixed(2)} d</strong> (${reg.period_error_pct.toFixed(2)}% err) · ` +
        `FAP = <code>${reg.fap < 1e-4 ? reg.fap.toExponential(1) : reg.fap.toFixed(4)}</code> · ` +
        `<strong style="color:${reg.d_reliable ? "#1b5e20" : "#b71c1c"}">${reg.d_reliable ? "RELIABLE" : "ALIAS TRAP"}</strong>`;
    }
  };

  btns.forEach((btn) => {
    btn.addEventListener("click", () => {
      btns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      draw(Number(btn.dataset.causalIdx));
    });
  });
  draw(2);
}

function setupArchiveAndLightbox() {
  const figures = [
    ["fig1_period_error_vs_jitter.png", "Figure 1 · Period Error vs. Jitter"],
    ["fig2_detection_vs_reliability.png", "Figure 2 · Core Thesis Divergence"],
    ["fig3_null_false_alarms.png", "Figure 3 · Naive FAP Trap (Null Test)"],
    ["fig4_cadence_ablation.png", "Figure 4 · Five-Tier Cadence Ablation"],
    ["fig5_window_aliasing.png", "Figure 5 · 1-Year Window Aliasing"],
    ["fig6_asassn14ko_validation.png", "Figure 6 · ASASSN-14ko Real Data"],
    ["fig7_ml_reliability_roc.png", "Figure 7 · ML Reliability Classifier"],
    ["fig8_failure_map_3d.png", "Figure 8 · 3D Failure Map Surface"],
    ["fig9_causal_cadence_comparison.png", "Figure 9 · Causal Cadence Ablation"],
    ["fig10_3d_phase_coherence.png", "Figure 10 · 3D Phase Decoherence"],
    ["fig11_period_drift_phase_diagram.png", "Figure 11 · Secular Drift Diagram"],
    ["fig12_1pn_rebound_and_gp.png", "Figure 12 · 1PN REBOUNDx & Blind GP"],
  ];

  const grid = document.getElementById("archive-grid");
  if (grid) {
    grid.innerHTML = figures
      .map(
        ([file, title]) => `
      <div class="archive-item" data-zoom-src="./figures/${file}" data-zoom-cap="${title}">
        <img src="./figures/${file}" alt="${title}" loading="lazy" />
        <div class="cap">${title}</div>
      </div>`
      )
      .join("");
  }

  const lb = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightbox-img");
  const lbCap = document.getElementById("lightbox-cap");
  if (!lb || !lbImg || !lbCap) return;

  document.addEventListener("click", (e) => {
    const zoomTarget =
      e.target.closest("[data-zoom-src]") ||
      (e.target.tagName === "IMG" && e.target.closest("figure.fig-plate") ? e.target : null);
    if (zoomTarget) {
      const src = zoomTarget.getAttribute("data-zoom-src") || zoomTarget.getAttribute("src");
      const cap = zoomTarget.getAttribute("data-zoom-cap") || zoomTarget.getAttribute("alt") || "";
      lbImg.src = src;
      lbCap.textContent = cap;
      lb.classList.add("open");
    } else if (e.target === lb) {
      lb.classList.remove("open");
    }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") lb.classList.remove("open");
  });
}
