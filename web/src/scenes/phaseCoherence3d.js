import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

export class PhaseCoherence3D {
  constructor(containerEl, data, ui) {
    this.container = containerEl;
    this.data = data;
    this.ui = ui;
    this.activeKey = "clockwork";
    this.mode = "helix"; // 'helix' | 'cartesian'
    this.pulsePhase = 0;
    this.active = true;

    this._initScene();
    this._renderScenario();
    this._bindUI();
    this._animate();
  }

  _initScene() {
    const w = this.container.clientWidth || 720;
    const h = this.container.clientHeight || 460;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(42, w / h, 0.1, 200);
    this.camera.position.set(11.5, 7.5, 13.5);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setSize(w, h);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;

    this.scene.add(new THREE.AmbientLight(0xdbeafe, 0.85));

    // Reference Cylinder Frame for Helix Mode
    this.cylFrame = new THREE.Mesh(
      new THREE.CylinderGeometry(2.6, 2.6, 12.0, 32, 8, true),
      new THREE.MeshBasicMaterial({ color: 0x334155, wireframe: true, transparent: true, opacity: 0.18 })
    );
    this.cylFrame.rotation.z = Math.PI / 2;
    this.scene.add(this.cylFrame);

    // Phase-0 alignment stripe
    const refGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-6.0, 2.65, 0),
      new THREE.Vector3(6.0, 2.65, 0),
    ]);
    this.refStripe = new THREE.Line(refGeo, new THREE.LineBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.45 }));
    this.scene.add(this.refStripe);

    this.group = new THREE.Group();
    this.scene.add(this.group);

    this.pulseOrb = new THREE.Mesh(
      new THREE.SphereGeometry(0.22, 18, 18),
      new THREE.MeshBasicMaterial({ color: 0xfef08a })
    );
    this.scene.add(this.pulseOrb);

    window.addEventListener("resize", () => this._onResize());
  }

  _toCoords(cycle, phase, flux) {
    const x = (cycle / 11.0 - 0.5) * 12.0;
    if (this.mode === "helix") {
      const r = 2.6 + flux * 1.45;
      const a = phase * Math.PI * 2.0;
      return new THREE.Vector3(x, r * Math.cos(a), r * Math.sin(a));
    }
    return new THREE.Vector3(x, flux * 2.8 - 0.5, (phase - 0.5) * 7.0);
  }

  _renderScenario() {
    while (this.group.children.length) {
      const c = this.group.children[0];
      this.group.remove(c);
      if (c.geometry) c.geometry.dispose();
    }

    const sc = this.data.scenarios.find((s) => s.key === this.activeKey) || this.data.scenarios[0];
    this.currentScenario = sc;
    this.cylFrame.visible = this.mode === "helix";
    this.refStripe.visible = this.mode === "helix";

    const pts = [];
    this.curveCoords = [];
    for (let i = 0; i < sc.cycle_fine.length; i++) {
      const v = this._toCoords(sc.cycle_fine[i], sc.phase_fine[i], sc.flux_fine[i]);
      pts.push(v);
      this.curveCoords.push(v);
    }

    const col = new THREE.Color(sc.color);
    this.group.add(
      new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(pts),
        new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.9 })
      )
    );

    // Burst Peak Spheres
    const peakMat = new THREE.MeshBasicMaterial({ color: 0xf43f5e });
    for (let i = 0; i < sc.burst_cycles.length; i++) {
      const p = this._toCoords(sc.burst_cycles[i], sc.burst_phases[i], 1.0);
      const m = new THREE.Mesh(new THREE.SphereGeometry(0.16, 16, 16), peakMat);
      m.position.copy(p);
      this.group.add(m);
    }

    if (this.ui.readoutEl) {
      this.ui.readoutEl.innerHTML =
        `<div><strong>${sc.name}</strong></div>` +
        `<div>Rayleigh R: <span style="color:${sc.vector_strength > 0.5 ? "#10b981" : "#f43f5e"}">${sc.vector_strength.toFixed(3)}</span></div>` +
        `<div>Circ. Std σ_circ: ${sc.circular_std.toFixed(3)} rad</div>` +
        `<div>Rayleigh p: ${sc.rayleigh_p_value < 1e-3 ? sc.rayleigh_p_value.toExponential(1) : sc.rayleigh_p_value.toFixed(3)}</div>`;
    }
  }

  _bindUI() {
    if (this.ui.regimeBtns) {
      this.ui.regimeBtns.forEach((btn) => {
        btn.addEventListener("click", () => {
          this.ui.regimeBtns.forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          this.activeKey = btn.dataset.regime;
          this._renderScenario();
        });
      });
    }
    if (this.ui.modeToggle) {
      this.ui.modeToggle.addEventListener("click", () => {
        this.mode = this.mode === "helix" ? "cartesian" : "helix";
        this.ui.modeToggle.textContent = this.mode === "helix" ? "Switch to Cartesian Sheet" : "Switch to Cylindrical Helix";
        this._renderScenario();
      });
    }
  }

  setActive(active) {
    this.active = active;
  }

  _onResize() {
    const w = this.container.clientWidth || 720;
    const h = this.container.clientHeight || 460;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    if (!this.active) return;
    if (this.curveCoords && this.curveCoords.length) {
      this.pulsePhase = (this.pulsePhase + 0.0025) % 1.0;
      const idx = Math.floor(this.pulsePhase * (this.curveCoords.length - 1));
      this.pulseOrb.position.copy(this.curveCoords[idx]);
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
