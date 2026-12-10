import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

function viridisColor(t) {
  // Smooth 5-stop Viridis-inspired palette
  const stops = [
    [0.267, 0.005, 0.329],
    [0.229, 0.322, 0.545],
    [0.128, 0.567, 0.551],
    [0.369, 0.789, 0.383],
    [0.993, 0.906, 0.144],
  ];
  const x = Math.max(0, Math.min(1, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  return new THREE.Color(
    stops[i][0] + f * (stops[i + 1][0] - stops[i][0]),
    stops[i][1] + f * (stops[i + 1][1] - stops[i][1]),
    stops[i][2] + f * (stops[i + 1][2] - stops[i][2])
  );
}

function bilinearSample(grid, u, v) {
  const rows = grid.length;
  const cols = grid[0].length;
  const y = Math.max(0, Math.min(rows - 1.0001, v * (rows - 1)));
  const x = Math.max(0, Math.min(cols - 1.0001, u * (cols - 1)));
  const i0 = Math.floor(y);
  const j0 = Math.floor(x);
  const fy = y - i0;
  const fx = x - j0;
  const z00 = grid[i0][j0];
  const z01 = grid[i0][j0 + 1];
  const z10 = grid[i0 + 1][j0];
  const z11 = grid[i0 + 1][j0 + 1];
  return (1 - fy) * ((1 - fx) * z00 + fx * z01) + fy * ((1 - fx) * z10 + fx * z11);
}

export class FailureLandscape3D {
  constructor(containerEl, data, ui) {
    this.container = containerEl;
    this.data = data;
    this.ui = ui;
    this.nBursts = "8";
    this.method = "r_reliable_ls";
    this.showRsigGhost = true;
    this.active = true;

    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2(-99, -99);

    this._initScene();
    this._buildSurface();
    this._bindUI();
    this._animate();
  }

  _initScene() {
    const w = this.container.clientWidth || 720;
    const h = this.container.clientHeight || 460;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(42, w / h, 0.1, 200);
    this.camera.position.set(11.5, 9.2, 12.0);

    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setClearColor(0xfbfaf5, 1);
    this.renderer.setSize(w, h);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.target.set(0, 2.2, 0);

    this.scene.add(new THREE.AmbientLight(0xffffff, 0.85));
    const dir = new THREE.DirectionalLight(0xffffff, 0.65);
    dir.position.set(8, 16, 10);
    this.scene.add(dir);

    // Light studio grid & crisp bounding box
    const gridHelper = new THREE.GridHelper(10, 10, 0x94a3b8, 0xe2e8f0);
    this.scene.add(gridHelper);

    const boxGeo = new THREE.EdgesGeometry(new THREE.BoxGeometry(10, 5, 10));
    const boxEdges = new THREE.LineSegments(
      boxGeo,
      new THREE.LineBasicMaterial({ color: 0x64748b, transparent: true, opacity: 0.45 })
    );
    boxEdges.position.y = 2.5;
    this.scene.add(boxEdges);

    this.threshPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(10, 10),
      new THREE.MeshBasicMaterial({ color: 0xb71c1c, transparent: true, opacity: 0.08, side: THREE.DoubleSide })
    );
    this.threshPlane.rotation.x = -Math.PI / 2;
    this.threshPlane.position.y = 2.5;
    this.scene.add(this.threshPlane);

    // Astrophysical beacons (eRO-QPE2, ASASSN-14ko, eRO-QPE1)
    this._addBeacon(0.016, 0.75, 0x1b5e20, "eRO-QPE2");
    this._addBeacon(0.0438, 0.70, 0x1f5a99, "ASASSN-14ko");
    this._addBeacon(0.178, 0.50, 0xb45309, "eRO-QPE1");

    this.renderer.domElement.addEventListener("pointermove", (e) => {
      const rect = this.renderer.domElement.getBoundingClientRect();
      this.pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      this._updateHoverReadout();
    });
    window.addEventListener("resize", () => this._onResize());
  }

  _addBeacon(jr, snrFrac, color, label) {
    const x = (jr / 0.35 - 0.5) * 10.0;
    const z = (snrFrac - 0.5) * 10.0;
    const geo = new THREE.CylinderGeometry(0.04, 0.04, 5.2, 12);
    const mat = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.65 });
    const pin = new THREE.Mesh(geo, mat);
    pin.position.set(x, 2.6, z);
    this.scene.add(pin);

    const orb = new THREE.Mesh(new THREE.SphereGeometry(0.18, 16, 16), new THREE.MeshBasicMaterial({ color }));
    orb.position.set(x, 5.2, z);
    orb.userData = { label, jr };
    this.scene.add(orb);
  }

  _buildSurface() {
    if (this.surfaceMesh) {
      this.scene.remove(this.surfaceMesh);
      this.surfaceMesh.geometry.dispose();
    }
    if (this.wireMesh) {
      this.scene.remove(this.wireMesh);
      this.wireMesh.geometry.dispose();
    }
    if (this.ghostMesh) {
      this.scene.remove(this.ghostMesh);
      this.ghostMesh.geometry.dispose();
    }

    const surfData = this.data.surfaces[this.nBursts];
    const zGrid = surfData[this.method];
    const sigGrid = surfData.r_sig_ls;

    const seg = 34;
    const geo = new THREE.PlaneGeometry(10, 10, seg, seg);
    geo.rotateX(-Math.PI / 2);

    const pos = geo.attributes.position;
    const colors = new Float32Array(pos.count * 3);

    const ghostGeo = new THREE.PlaneGeometry(10, 10, seg, seg);
    ghostGeo.rotateX(-Math.PI / 2);
    const gPos = ghostGeo.attributes.position;

    for (let i = 0; i < pos.count; i++) {
      const px = pos.getX(i);
      const pz = pos.getZ(i);
      const u = (px + 5.0) / 10.0; // jitter [0..0.35]
      const v = (pz + 5.0) / 10.0; // SNR [3..25]

      const valPct = bilinearSample(zGrid, u, v);
      const sigPct = bilinearSample(sigGrid, u, v);

      pos.setY(i, (valPct / 100.0) * 5.0);
      gPos.setY(i, (sigPct / 100.0) * 5.0);

      const c = viridisColor(valPct / 100.0);
      colors[i * 3] = c.r;
      colors[i * 3 + 1] = c.g;
      colors[i * 3 + 2] = c.b;
    }

    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geo.computeVertexNormals();

    this.surfaceMesh = new THREE.Mesh(
      geo,
      new THREE.MeshStandardMaterial({
        vertexColors: true,
        side: THREE.DoubleSide,
        roughness: 0.45,
        metalness: 0.1,
      })
    );
    this.scene.add(this.surfaceMesh);

    this.wireMesh = new THREE.Mesh(
      geo,
      new THREE.MeshBasicMaterial({ color: 0x0f172a, wireframe: true, transparent: true, opacity: 0.10 })
    );
    this.scene.add(this.wireMesh);

    this.ghostMesh = new THREE.Mesh(
      ghostGeo,
      new THREE.MeshBasicMaterial({
        color: 0xb71c1c,
        wireframe: true,
        transparent: true,
        opacity: 0.28,
      })
    );
    this.ghostMesh.visible = this.showRsigGhost;
    this.scene.add(this.ghostMesh);
  }

  _updateHoverReadout() {
    if (!this.surfaceMesh || !this.ui.readoutEl) return;
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObject(this.surfaceMesh);
    if (!hits.length) return;
    const pt = hits[0].point;
    const u = Math.max(0, Math.min(1, (pt.x + 5.0) / 10.0));
    const v = Math.max(0, Math.min(1, (pt.z + 5.0) / 10.0));
    const jr = u * 0.35;
    const snr = 3.0 + v * (25.0 - 3.0);

    const surfData = this.data.surfaces[this.nBursts];
    const rRel = bilinearSample(surfData[this.method], u, v);
    const rSig = bilinearSample(surfData.r_sig_ls, u, v);

    this.ui.readoutEl.innerHTML =
      `<div><strong>N_bursts = ${this.nBursts}</strong></div>` +
      `<div>σ_jitter / P₀: <span style="color:#1f5a99">${jr.toFixed(3)}</span></div>` +
      `<div>Photometric SNR: <span style="color:#b45309">${snr.toFixed(1)}</span></div>` +
      `<div>R_reliable: <span style="color:#1b5e20">${rRel.toFixed(1)}%</span></div>` +
      `<div>R_sig (FAP&lt;0.01): <span style="color:#b71c1c">${rSig.toFixed(1)}%</span></div>` +
      `<div>False-Conf. Gap: <strong>${Math.max(0, rSig - rRel).toFixed(1)}%</strong></div>`;
  }

  _bindUI() {
    if (this.ui.burstSelect) {
      this.ui.burstSelect.addEventListener("change", () => {
        this.nBursts = this.ui.burstSelect.value;
        this._buildSurface();
      });
    }
    if (this.ui.methodSelect) {
      this.ui.methodSelect.addEventListener("change", () => {
        this.method = this.ui.methodSelect.value;
        this._buildSurface();
      });
    }
    if (this.ui.ghostToggle) {
      this.ui.ghostToggle.addEventListener("change", () => {
        this.showRsigGhost = this.ui.ghostToggle.checked;
        if (this.ghostMesh) this.ghostMesh.visible = this.showRsigGhost;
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
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
