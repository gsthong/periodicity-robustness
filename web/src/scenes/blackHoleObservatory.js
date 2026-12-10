import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import {
  generateSyntheticBursts,
  simulateObservedLightCurve,
  computeLombScargle,
  computeRayleighR,
  computeYearAliases,
} from "../math/lombScargle.js";

const DISK_VERT = `
  varying vec2 vUv;
  varying vec3 vPos;
  void main() {
    vUv = uv;
    vPos = position;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const DISK_FRAG = `
  uniform float uTime;
  uniform float uFluxFlash;
  varying vec2 vUv;
  varying vec3 vPos;

  float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
  }
  float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash(i);
    float b = hash(i + vec2(1.0, 0.0));
    float c = hash(i + vec2(0.0, 1.0));
    float d = hash(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
  }
  float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; i++) {
      v += a * noise(p);
      p *= 2.05;
      a *= 0.5;
    }
    return v;
  }

  void main() {
    float r = length(vPos.xy);
    if (r < 1.35 || r > 6.2) discard;

    float theta = atan(vPos.y, vPos.x);
    float omega = 2.6 / pow(max(r, 1.0), 1.35);
    float angle = theta + uTime * omega;

    float n1 = fbm(vec2(r * 2.1, angle * 2.2 - uTime * 0.35));
    float n2 = fbm(vec2(r * 4.4 - uTime * 0.4, angle * 3.8));
    float filament = smoothstep(0.25, 0.85, n1 * 0.65 + n2 * 0.35);

    float innerMask = smoothstep(1.35, 1.85, r);
    float outerMask = 1.0 - smoothstep(3.8, 6.2, r);
    float radialProfile = innerMask * outerMask;

    // Relativistic Doppler beaming (approaching left side brighter/bluer)
    float doppler = 1.0 + 0.42 * cos(theta + 0.6);

    vec3 hotCore = vec3(1.0, 0.88, 0.62);
    vec3 warmMid = vec3(0.98, 0.48, 0.14);
    vec3 coolEdge = vec3(0.45, 0.14, 0.32);

    float temp = clamp(1.0 - (r - 1.4) / 4.2, 0.0, 1.0);
    vec3 col = mix(coolEdge, warmMid, smoothstep(0.0, 0.55, temp));
    col = mix(col, hotCore, smoothstep(0.55, 1.0, temp));
    col += vec3(0.22, 0.62, 0.95) * (max(0.0, doppler - 1.0) * 0.65 * temp);
    col += vec3(0.45, 0.82, 1.0) * uFluxFlash * smoothstep(2.8, 1.5, r);

    float alpha = radialProfile * (0.42 + 0.58 * filament) * doppler;
    gl_FragColor = vec4(col * (0.85 + 0.75 * filament) * doppler, clamp(alpha, 0.0, 0.95));
  }
`;

export class BlackHoleObservatory {
  constructor(containerEl, telemetryCanvas, ui) {
    this.container = containerEl;
    this.telemetryCanvas = telemetryCanvas;
    this.ui = ui;

    this.state = {
      P0: 115.0,
      jitterRatio: 0.044,
      pdot: -0.0031,
      logMbh: 7.0,
      seasonalGaps: true,
      paused: false,
      simSpeed: 1.0,
    };

    this.simData = null;
    this.orbitAngle = 0;
    this.shockFlash = 0;
    this.lastFlashEpoch = -1;
    this.active = true;

    this._initScene();
    this._recomputePhysicsAndSpectrum();
    this._bindControls();
    this._animate();
  }

  _initScene() {
    const w = this.container.clientWidth || 720;
    const h = this.container.clientHeight || 500;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(45, w / h, 0.1, 400);
    this.camera.position.set(0, 18, 22);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    this.renderer.setSize(w, h);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.minDistance = 7;
    this.controls.maxDistance = 60;

    // Lights
    this.scene.add(new THREE.AmbientLight(0x8fa8d6, 0.55));
    const coreLight = new THREE.PointLight(0xffb347, 3.2, 60);
    this.scene.add(coreLight);

    // Deep-space starfield
    const starGeo = new THREE.BufferGeometry();
    const nStars = 1400;
    const starPos = new Float32Array(nStars * 3);
    for (let i = 0; i < nStars; i++) {
      const r = 65 + Math.random() * 110;
      const th = Math.random() * Math.PI * 2;
      const ph = Math.acos(2 * Math.random() - 1);
      starPos[i * 3] = r * Math.sin(ph) * Math.cos(th);
      starPos[i * 3 + 1] = r * Math.sin(ph) * Math.sin(th);
      starPos[i * 3 + 2] = r * Math.cos(ph);
    }
    starGeo.setAttribute("position", new THREE.BufferAttribute(starPos, 3));
    this.scene.add(
      new THREE.Points(starGeo, new THREE.PointsMaterial({ color: 0xcbd5e1, size: 0.28, transparent: true, opacity: 0.72 }))
    );

    // SMBH Event Horizon + Photon Ring
    const bhMesh = new THREE.Mesh(
      new THREE.SphereGeometry(1.15, 48, 48),
      new THREE.MeshBasicMaterial({ color: 0x000000 })
    );
    this.scene.add(bhMesh);

    const photonRing = new THREE.Mesh(
      new THREE.TorusGeometry(1.26, 0.045, 24, 96),
      new THREE.MeshBasicMaterial({ color: 0xffd180, transparent: true, opacity: 0.92 })
    );
    photonRing.rotation.x = Math.PI / 2;
    this.scene.add(photonRing);
    this.photonRing = photonRing;

    // Relativistic Accretion Disk (Custom GLSL)
    this.diskUniforms = {
      uTime: { value: 0 },
      uFluxFlash: { value: 0 },
    };
    const diskMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(13.0, 13.0, 1, 1),
      new THREE.ShaderMaterial({
        vertexShader: DISK_VERT,
        fragmentShader: DISK_FRAG,
        uniforms: this.diskUniforms,
        transparent: true,
        side: THREE.DoubleSide,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      })
    );
    diskMesh.rotation.x = -Math.PI / 2;
    this.scene.add(diskMesh);

    // Tidal radius r_t ring
    this.tidalRing = this._makeDashedCircle(3.2, 0xf43f5e, 0.55);
    this.scene.add(this.tidalRing);

    // Stream self-intersection radius r_si ring
    this.rsiRing = this._makeDashedCircle(7.4, 0xf59e0b, 0.45);
    this.scene.add(this.rsiRing);

    // 1PN Rosette Orbit Trail
    const trailGeo = new THREE.BufferGeometry();
    this.trailMax = 650;
    trailGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(this.trailMax * 3), 3));
    this.rosetteLine = new THREE.Line(
      trailGeo,
      new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.65 })
    );
    this.scene.add(this.rosetteLine);

    // Orbiting Star + Glow Halo
    this.starGroup = new THREE.Group();
    const starCore = new THREE.Mesh(
      new THREE.SphereGeometry(0.32, 24, 24),
      new THREE.MeshBasicMaterial({ color: 0xe0f2fe })
    );
    const starGlow = new THREE.Mesh(
      new THREE.SphereGeometry(0.58, 24, 24),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.32, blending: THREE.AdditiveBlending })
    );
    this.starGroup.add(starCore, starGlow);
    this.scene.add(this.starGroup);

    // Debris Particle Stream (stripped stellar envelope)
    this.nDebris = 220;
    const debGeo = new THREE.BufferGeometry();
    debGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(this.nDebris * 3), 3));
    this.debrisPoints = new THREE.Points(
      debGeo,
      new THREE.PointsMaterial({
        color: 0xfbbf24,
        size: 0.16,
        transparent: true,
        opacity: 0.78,
        blending: THREE.AdditiveBlending,
      })
    );
    this.scene.add(this.debrisPoints);

    // Shock-flare expanding pulse ring at stream self-intersection
    this.shockRing = new THREE.Mesh(
      new THREE.RingGeometry(0.25, 0.55, 48),
      new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.0,
        blending: THREE.AdditiveBlending,
      })
    );
    this.shockRing.rotation.x = -Math.PI / 2;
    this.scene.add(this.shockRing);

    window.addEventListener("resize", () => this._onResize());
  }

  _makeDashedCircle(radius, color, opacity) {
    const pts = [];
    const seg = 96;
    for (let i = 0; i <= seg; i++) {
      const a = (i / seg) * Math.PI * 2;
      pts.push(new THREE.Vector3(Math.cos(a) * radius, 0, Math.sin(a) * radius));
    }
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    const line = new THREE.Line(
      geo,
      new THREE.LineDashedMaterial({ color, dashSize: 0.35, gapSize: 0.22, transparent: true, opacity })
    );
    line.computeLineDistances();
    return line;
  }

  _recomputePhysicsAndSpectrum() {
    const { P0, jitterRatio, pdot, logMbh, seasonalGaps } = this.state;
    const Mbh = Math.pow(10, logMbh);

    // Precession scales with M_BH / a: visual scaled in [0.18, 1.15] rad/orbit
    this.precessionRad = Math.min(1.2, Math.max(0.16, 0.45 * Math.pow(Mbh / 1e7, 0.55) * Math.pow(115.0 / P0, 0.6)));
    const rtScale = 2.6 + 0.55 * (logMbh - 6.0);
    const rsiScale = rtScale * (1.75 + 0.55 * this.precessionRad);
    this.tidalRing.scale.setScalar(rtScale / 3.2);
    this.rsiRing.scale.setScalar(rsiScale / 7.4);
    this.rtWorld = rtScale;
    this.rsiWorld = rsiScale;

    // Precompute rosette path vertices in 3D scene
    const posArr = this.rosetteLine.geometry.attributes.position.array;
    const eVis = 0.72;
    let aVis = rtScale / (1.0 - eVis);
    for (let i = 0; i < this.trailMax; i++) {
      const frac = i / (this.trailMax - 1);
      const orbNum = frac * 5.0;
      const theta = orbNum * Math.PI * 2.0;
      const omega = orbNum * this.precessionRad;
      const aNow = aVis * Math.max(0.55, 1.0 + pdot * 22.0 * orbNum);
      const r = (aNow * (1 - eVis * eVis)) / (1 + eVis * Math.cos(theta));
      posArr[i * 3] = r * Math.cos(theta + omega);
      posArr[i * 3 + 1] = 0.08 * Math.sin(theta * 2.0);
      posArr[i * 3 + 2] = r * Math.sin(theta + omega);
    }
    this.rosetteLine.geometry.attributes.position.needsUpdate = true;

    // Generate synthetic bursts & observed light curve + real-time Lomb-Scargle
    const { times } = generateSyntheticBursts({
      P0,
      nFlares: 9,
      jitterRatio,
      pdot,
      jitterModel: "accumulating",
      seed: 42,
    });
    const lc = simulateObservedLightCurve({
      burstTimes: times,
      duration: Math.max(950, P0 * 9.5),
      step: 4.0,
      seasonalGap: seasonalGaps,
      dropout: seasonalGaps ? 0.28 : 0.05,
      noiseSigma: 0.08,
      seed: 101,
    });
    const ls = computeLombScargle(lc.tObs, lc.flux, { pMin: 35, pMax: 280, nGrid: 220 });
    const ray = computeRayleighR(times, P0);
    const aliases = computeYearAliases(P0);

    const errRel = Math.abs(ls.bestPeriod - P0) / P0;
    const isSig = ls.fap < 0.01;
    const isCorrect = errRel < 0.15;
    const isReliable = isSig && isCorrect;

    this.simData = { times, lc, ls, ray, aliases, errRel, isSig, isCorrect, isReliable };
    this._updateVerdictUI();
    this._drawTelemetry();
  }

  _updateVerdictUI() {
    const { ls, ray, errRel, isSig, isReliable } = this.simData;
    const { P0, logMbh } = this.state;

    if (this.ui.readoutEl) {
      this.ui.readoutEl.innerHTML =
        `P̂ = ${ls.bestPeriod.toFixed(1)} d (err ${(errRel * 100).toFixed(1)}%) · ` +
        `FAP = ${ls.fap < 1e-4 ? ls.fap.toExponential(1) : ls.fap.toFixed(3)} · ` +
        `Rayleigh R = ${ray.R.toFixed(2)}`;
    }
    if (this.ui.hudOrbitMeta) {
      this.ui.hudOrbitMeta.textContent =
        `M_BH = 10^${logMbh.toFixed(1)} M☉ · Δφ_1PN ≈ ${(this.precessionRad * 57.3).toFixed(1)}°/orbit · P0 = ${P0.toFixed(0)} d`;
    }
    if (this.ui.verdictEl) {
      this.ui.verdictEl.className = "verdict-strip " + (isReliable ? "verdict-ok" : isSig ? "verdict-trap" : "verdict-none");
      if (isReliable) {
        this.ui.verdictEl.innerHTML = `<span>STATUS: RELIABLE RECOVERY</span><span>D_reliable = 1</span>`;
      } else if (isSig) {
        this.ui.verdictEl.innerHTML = `<span>TRAP: FAP &lt; 0.01 YET WRONG PERIOD</span><span>Err ${(errRel * 100).toFixed(0)}%</span>`;
      } else {
        this.ui.verdictEl.innerHTML = `<span>STATUS: NO SIGNIFICANT PERIOD</span><span>FAP = ${ls.fap.toFixed(2)}</span>`;
      }
    }
  }

  _drawTelemetry() {
    const canvas = this.telemetryCanvas;
    if (!canvas || !this.simData) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = canvas.clientWidth || 440;
    const cssH = canvas.clientHeight || 252;
    if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
      canvas.width = cssW * dpr;
      canvas.height = cssH * dpr;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, cssW, cssH);

    const { times, lc, ls, ray, aliases } = this.simData;
    const { P0, seasonalGaps } = this.state;

    // 1. Top strip: Observed Light Curve
    const padL = 32;
    const padR = 12;
    const lcTop = 20;
    const lcH = 72;
    const lcW = cssW - padL - padR;
    const maxT = Math.max(950, P0 * 9.5);

    ctx.fillStyle = "#334155";
    ctx.font = "600 9.5px JetBrains Mono, monospace";
    ctx.fillText("OBSERVED LIGHT CURVE & SOLAR GAPS", padL, 12);

    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, lcTop, lcW, lcH);

    if (seasonalGaps) {
      ctx.fillStyle = "rgba(183, 28, 28, 0.09)";
      for (let yr = 0; yr < 4; yr++) {
        const g1 = yr * 365.25 + 200;
        const g2 = yr * 365.25 + 280;
        if (g1 > maxT) break;
        const x1 = padL + (g1 / maxT) * lcW;
        const x2 = padL + (Math.min(g2, maxT) / maxT) * lcW;
        ctx.fillRect(x1, lcTop, x2 - x1, lcH);
      }
    }

    ctx.strokeStyle = "rgba(180, 83, 9, 0.35)";
    ctx.lineWidth = 1;
    for (const bt of times) {
      if (bt > maxT) continue;
      const x = padL + (bt / maxT) * lcW;
      ctx.beginPath();
      ctx.moveTo(x, lcTop);
      ctx.lineTo(x, lcTop + lcH);
      ctx.stroke();
    }

    ctx.fillStyle = "#18181b";
    for (let i = 0; i < lc.tObs.length; i++) {
      const x = padL + (lc.tObs[i] / maxT) * lcW;
      const yNorm = Math.max(-0.2, Math.min(1.4, lc.flux[i]));
      const y = lcTop + lcH - ((yNorm + 0.2) / 1.6) * lcH;
      ctx.fillRect(x - 1, y - 1, 2.2, 2.2);
    }

    // 2. Bottom-left: Lomb-Scargle Periodogram
    const pgTop = 114;
    const pgH = cssH - pgTop - 22;
    const pgW = cssW - padL - 108;

    ctx.fillStyle = "#334155";
    ctx.font = "600 9.5px JetBrains Mono, monospace";
    ctx.fillText("LOMB–SCARGLE SPECTRUM", padL, pgTop - 5);

    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, pgTop, pgW, pgH);

    // Subtle window power |W(f)|^2
    ctx.strokeStyle = "rgba(180, 83, 9, 0.42)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i < ls.periods.length; i++) {
      const x = padL + ((ls.periods[i] - 35) / (280 - 35)) * pgW;
      const y = pgTop + pgH - ls.windowPower[i] * pgH * 0.9;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // True P0 line (forest green)
    const xTrue = padL + ((P0 - 35) / (280 - 35)) * pgW;
    ctx.strokeStyle = "#1b5e20";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(xTrue, pgTop);
    ctx.lineTo(xTrue, pgTop + pgH);
    ctx.stroke();

    // 1-year alias markers (violet dashed)
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = "#6b21a8";
    ctx.lineWidth = 1.1;
    for (const ap of [aliases.aliasMinus, aliases.aliasPlus]) {
      if (ap >= 35 && ap <= 280) {
        const xa = padL + ((ap - 35) / (280 - 35)) * pgW;
        ctx.beginPath();
        ctx.moveTo(xa, pgTop);
        ctx.lineTo(xa, pgTop + pgH);
        ctx.stroke();
      }
    }
    ctx.restore();

    // LS power curve (academic cobalt)
    ctx.strokeStyle = "#1f5a99";
    ctx.lineWidth = 1.7;
    ctx.beginPath();
    for (let i = 0; i < ls.periods.length; i++) {
      const x = padL + ((ls.periods[i] - 35) / (280 - 35)) * pgW;
      const y = pgTop + pgH - ls.power[i] * pgH * 0.92;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Detected peak dot
    const xHat = padL + ((ls.bestPeriod - 35) / (280 - 35)) * pgW;
    const yHat = pgTop + pgH - ls.bestPower * pgH * 0.92;
    ctx.fillStyle = this.simData.isReliable ? "#1b5e20" : "#b71c1c";
    ctx.beginPath();
    ctx.arc(xHat, yHat, 3.8, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#475569";
    ctx.font = "500 9px JetBrains Mono, monospace";
    ctx.fillText("35 d", padL, cssH - 7);
    ctx.fillText("P0=" + P0.toFixed(0), Math.min(pgW + padL - 36, Math.max(padL + 20, xTrue - 16)), cssH - 7);
    ctx.fillText("280 d", padL + pgW - 28, cssH - 7);

    // 3. Bottom-right: Rayleigh Phase Vector Compass
    const cx = cssW - 50;
    const cy = pgTop + pgH * 0.5;
    const cr = 34;

    ctx.fillStyle = "#334155";
    ctx.font = "600 9.5px JetBrains Mono, monospace";
    ctx.fillText("RAYLEIGH R", cx - 31, pgTop - 5);

    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(cx, cy, cr, 0, Math.PI * 2);
    ctx.stroke();

    let sumC = 0;
    let sumS = 0;
    ctx.fillStyle = "#b45309";
    for (const phi of ray.phases) {
      const a = phi * Math.PI * 2;
      const c = Math.cos(a);
      const s = Math.sin(a);
      sumC += c;
      sumS += s;
      ctx.beginPath();
      ctx.arc(cx + cr * c, cy - cr * s, 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
    const nPh = Math.max(1, ray.phases.length);
    const vx = (sumC / nPh) * cr;
    const vy = (sumS / nPh) * cr;
    ctx.strokeStyle = ray.R > 0.5 ? "#1b5e20" : "#b71c1c";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + vx, cy - vy);
    ctx.stroke();

    ctx.fillStyle = "#18181b";
    ctx.fillText(`R = ${ray.R.toFixed(2)}`, cx - 22, cssH - 7);
  }

  _bindControls() {
    const syncSliders = () => {
      if (this.ui.p0Val) this.ui.p0Val.textContent = `${this.state.P0.toFixed(0)} d`;
      if (this.ui.jrVal) this.ui.jrVal.textContent = this.state.jitterRatio.toFixed(3);
      if (this.ui.pdotVal) this.ui.pdotVal.textContent = this.state.pdot.toFixed(4);
      if (this.ui.mbhVal) this.ui.mbhVal.textContent = `10^${this.state.logMbh.toFixed(1)} M☉`;
    };

    const bindRange = (el, key, parseFn = parseFloat) => {
      if (!el) return;
      el.addEventListener("input", () => {
        this.state[key] = parseFn(el.value);
        syncSliders();
        this._recomputePhysicsAndSpectrum();
      });
    };

    bindRange(this.ui.p0Slider, "P0");
    bindRange(this.ui.jrSlider, "jitterRatio");
    bindRange(this.ui.pdotSlider, "pdot");
    bindRange(this.ui.mbhSlider, "logMbh");

    if (this.ui.gapToggle) {
      this.ui.gapToggle.addEventListener("change", () => {
        this.state.seasonalGaps = this.ui.gapToggle.checked;
        this._recomputePhysicsAndSpectrum();
      });
    }

    if (this.ui.pauseBtn) {
      this.ui.pauseBtn.addEventListener("click", () => {
        this.state.paused = !this.state.paused;
        this.ui.pauseBtn.textContent = this.state.paused ? "▶ Play" : "⏸ Pause";
      });
    }

    if (this.ui.cameraBtns) {
      this.ui.cameraBtns.forEach((btn) => {
        btn.addEventListener("click", () => {
          this.ui.cameraBtns.forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          const view = btn.dataset.view;
          if (view === "top") this.camera.position.set(0, 27, 0.1);
          else if (view === "edge") this.camera.position.set(18, 4.5, 16);
          else this.camera.position.set(0, 12, 13);
          this.controls.target.set(0, 0, 0);
          this.controls.update();
        });
      });
    }

    if (this.ui.presetBtns) {
      const presets = {
        clockwork: { P0: 100, jitterRatio: 0.0, pdot: 0.0, logMbh: 6.8, seasonalGaps: false },
        asassn14ko: { P0: 115, jitterRatio: 0.044, pdot: -0.0031, logMbh: 7.0, seasonalGaps: true },
        eroqpe1: { P0: 95, jitterRatio: 0.24, pdot: 0.0, logMbh: 6.5, seasonalGaps: true },
        alias: { P0: 140, jitterRatio: 0.13, pdot: 0.0, logMbh: 7.0, seasonalGaps: true },
      };
      this.ui.presetBtns.forEach((btn) => {
        btn.addEventListener("click", () => {
          const p = presets[btn.dataset.preset];
          if (!p) return;
          this.ui.presetBtns.forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          Object.assign(this.state, p);
          if (this.ui.p0Slider) this.ui.p0Slider.value = p.P0;
          if (this.ui.jrSlider) this.ui.jrSlider.value = p.jitterRatio;
          if (this.ui.pdotSlider) this.ui.pdotSlider.value = p.pdot;
          if (this.ui.mbhSlider) this.ui.mbhSlider.value = p.logMbh;
          if (this.ui.gapToggle) this.ui.gapToggle.checked = p.seasonalGaps;
          syncSliders();
          this._recomputePhysicsAndSpectrum();
        });
      });
    }

    syncSliders();
  }

  setActive(active) {
    this.active = active;
  }

  _onResize() {
    const w = this.container.clientWidth || 720;
    const h = this.container.clientHeight || 500;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this._drawTelemetry();
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    if (!this.active) return;

    const dt = this.state.paused ? 0 : 0.018 * this.state.simSpeed;
    this.diskUniforms.uTime.value += 0.016;
    this.orbitAngle += dt * (115.0 / this.state.P0) * 1.45;

    // Star position along 1PN precessing Keplerian-like rosette
    const eVis = 0.72;
    const orbIndex = this.orbitAngle / (Math.PI * 2);
    const omega = orbIndex * this.precessionRad;
    const aVis = (this.rtWorld / (1 - eVis)) * Math.max(0.55, 1.0 + this.state.pdot * 22.0 * (orbIndex % 5));
    const jitterPhase = this.state.jitterRatio * Math.sin(orbIndex * 4.7) * 0.65;
    const theta = this.orbitAngle + jitterPhase;
    const r = (aVis * (1 - eVis * eVis)) / (1 + eVis * Math.cos(theta));

    const sx = r * Math.cos(theta + omega);
    const sy = 0.08 * Math.sin(theta * 2.0);
    const sz = r * Math.sin(theta + omega);
    this.starGroup.position.set(sx, sy, sz);

    // Detect periapsis passage (cos(theta) near +1) -> trigger shock flare!
    const currentEpoch = Math.floor((theta + Math.PI) / (Math.PI * 2));
    if (currentEpoch !== this.lastFlashEpoch && Math.cos(theta) > 0.92) {
      this.lastFlashEpoch = currentEpoch;
      this.shockFlash = 1.0;
      const shockAngle = omega + Math.PI * 0.85;
      this.shockRing.position.set(
        this.rsiWorld * Math.cos(shockAngle) * 0.55,
        0.05,
        this.rsiWorld * Math.sin(shockAngle) * 0.55
      );
    }

    this.shockFlash = Math.max(0, this.shockFlash - 0.022);
    this.diskUniforms.uFluxFlash.value = this.shockFlash;
    this.shockRing.material.opacity = this.shockFlash * 0.85;
    this.shockRing.scale.setScalar(1.0 + (1.0 - this.shockFlash) * 4.5);

    // Update tidal debris particle stream lagging behind star
    const debPos = this.debrisPoints.geometry.attributes.position.array;
    for (let i = 0; i < this.nDebris; i++) {
      const lag = (i / this.nDebris) * 2.3;
      const thD = theta - lag;
      const rD = (aVis * (1 - eVis * eVis)) / (1 + eVis * Math.cos(thD));
      const spread = 0.12 * (i / this.nDebris);
      debPos[i * 3] = rD * Math.cos(thD + omega) + Math.sin(i * 1.7) * spread;
      debPos[i * 3 + 1] = 0.06 * Math.sin(thD * 2.0) + Math.cos(i * 2.3) * spread * 0.4;
      debPos[i * 3 + 2] = rD * Math.sin(thD + omega) + Math.cos(i * 1.1) * spread;
    }
    this.debrisPoints.geometry.attributes.position.needsUpdate = true;

    this.photonRing.rotation.z += 0.008;
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
