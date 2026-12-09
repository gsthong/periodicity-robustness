import "./styles.css";
import { BlackHoleObservatory } from "./scenes/blackHoleObservatory.js";
import { FailureLandscape3D } from "./scenes/failureLandscape3d.js";
import { PhaseCoherence3D } from "./scenes/phaseCoherence3d.js";
import { renderKaTeX, populateBlogData } from "./blog.js";

async function fetchJson(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`Failed to fetch ${path}: ${res.status}`);
  return res.json();
}

function observeVisibility(element, sceneObj) {
  if (!element || !sceneObj || typeof IntersectionObserver === "undefined") return;
  const obs = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => sceneObj.setActive(entry.isIntersecting));
    },
    { threshold: 0.05 }
  );
  obs.observe(element);
}

window.addEventListener("scroll", () => {
  const bar = document.getElementById("scroll-progress");
  if (!bar) return;
  const h = document.documentElement;
  const pct = (h.scrollTop / Math.max(1, h.scrollHeight - h.clientHeight)) * 100;
  bar.style.width = `${Math.min(100, Math.max(0, pct))}%`;
});

async function bootstrap() {
  renderKaTeX();

  // 1. Mount Hero 3D Relativistic Black Hole Observatory immediately
  const heroViewport = document.getElementById("hero-3d-viewport");
  const telemetryCanvas = document.getElementById("hero-telemetry-canvas");
  if (heroViewport && telemetryCanvas) {
    const heroObs = new BlackHoleObservatory(heroViewport, telemetryCanvas, {
      p0Slider: document.getElementById("ctrl-p0"),
      jrSlider: document.getElementById("ctrl-jr"),
      pdotSlider: document.getElementById("ctrl-pdot"),
      mbhSlider: document.getElementById("ctrl-mbh"),
      p0Val: document.getElementById("val-p0"),
      jrVal: document.getElementById("val-jr"),
      pdotVal: document.getElementById("val-pdot"),
      mbhVal: document.getElementById("val-mbh"),
      gapToggle: document.getElementById("ctrl-gaps"),
      pauseBtn: document.getElementById("ctrl-pause"),
      cameraBtns: document.querySelectorAll("[data-view]"),
      presetBtns: document.querySelectorAll("[data-preset]"),
      readoutEl: document.getElementById("hero-telemetry-readout"),
      hudOrbitMeta: document.getElementById("hud-orbit-meta"),
      verdictEl: document.getElementById("hero-verdict-card"),
    });
    observeVisibility(heroViewport, heroObs);
  }

  // 2. Load Benchmark JSON Datasets in parallel
  try {
    const [summary, failure3d, phase3d, mlData, causalData] = await Promise.all([
      fetchJson("./data/benchmark_summary.json"),
      fetchJson("./data/failure_map_3d.json"),
      fetchJson("./data/phase_coherence_3d.json"),
      fetchJson("./data/ml_benchmark.json"),
      fetchJson("./data/causal_cadence.json"),
    ]);

    populateBlogData(summary, mlData, causalData);

    const failureEl = document.getElementById("failure-3d-viewport");
    if (failureEl && failure3d) {
      const failScene = new FailureLandscape3D(failureEl, failure3d, {
        burstSelect: document.getElementById("fail-bursts"),
        methodSelect: document.getElementById("fail-method"),
        ghostToggle: document.getElementById("fail-ghost"),
        readoutEl: document.getElementById("fail-readout"),
      });
      observeVisibility(failureEl, failScene);
    }

    const phaseEl = document.getElementById("phase-3d-viewport");
    if (phaseEl && phase3d) {
      const phaseScene = new PhaseCoherence3D(phaseEl, phase3d, {
        regimeBtns: document.querySelectorAll("[data-regime]"),
        modeToggle: document.getElementById("phase-mode-toggle"),
        readoutEl: document.getElementById("phase-readout"),
      });
      observeVisibility(phaseEl, phaseScene);
    }
  } catch (err) {
    console.error("Error loading observatory datasets:", err);
  }
}

bootstrap();
