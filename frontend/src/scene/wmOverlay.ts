// World-model overlay (Reality View, P6): the ego frame in Three.js with the imagined BEV occupancy over the horizon,
// the candidate action sequences as KINEMATIC_APPROX lines coloured by total cost, and the chosen plan as a bold tube
// with a path ribbon. Everything is ego-frame (X forward, Y left, Z up) mapped to Three (Y up) by M_E2T, the same
// mapping as egoScene.ts. The overlay is fixed to the ego frame: there is no world pose here (one replayed scene).
//
// Look: dusk sky, glossy ground, a stylised ego car, emissive layers and bloom. The styling changes nothing about what
// is drawn: the cells, plans and costs are the trace's values, and the tab keeps every label (NEURAL_UNTRAINED, etc.).

import * as THREE from 'three';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import type { WmFrame, WmOccupancy, WmProbe } from '../api/wmTypes';
import { M_E2T } from './math';

export interface WmOverlayOptions {
  showCandidates: boolean;
  showOccupancy: boolean;
  showDrivable: boolean;
  /** 0-based horizon step to show, or null for all steps. */
  horizonStep: number | null;
}

const COL_STATIC = 0xffb020;
const COL_DYNAMIC = 0xff4d6a;
const COL_DRIVABLE = 0x1fd1b2;
const COL_BEST = 0x46e0ff;
const COL_WARN = 0xff3b3b;
const COST_LOW = new THREE.Color(0x2ecc71);
const COST_MID = new THREE.Color(0xf1c40f);
const COST_HIGH = new THREE.Color(0xe74c3c);

/** Cost colour: t = 0 (lowest cost in this frame) green, 0.5 yellow, 1 (highest) red. */
export function costColor(t: number): THREE.Color {
  const u = Math.min(1, Math.max(0, t));
  return u < 0.5 ? COST_LOW.clone().lerp(COST_MID, u * 2) : COST_MID.clone().lerp(COST_HIGH, (u - 0.5) * 2);
}

/** Opacity of horizon step k (0-based) of H: t+0.2 s is most opaque, the last step is most transparent. */
export function stepOpacity(k: number, horizon: number): number {
  const span = Math.max(1, horizon - 1);
  return 0.9 - 0.7 * (k / span);
}

/** Ego point (x forward, y left, z up, metres) -> Three.js world position. */
export function egoToThree(x: number, y: number, z: number): THREE.Vector3 {
  return new THREE.Vector3(x, y, z).applyMatrix4(M_E2T);
}

interface Disposable {
  geometry?: THREE.BufferGeometry;
  material?: THREE.Material | THREE.Material[];
}

function disposeObject(obj: THREE.Object3D): void {
  obj.traverse((o) => {
    const d = o as unknown as Disposable;
    d.geometry?.dispose();
    if (Array.isArray(d.material)) d.material.forEach((m) => m.dispose());
    else d.material?.dispose();
  });
}

/** Dusk sky dome: deep navy zenith, violet band, warm horizon glow. Unaffected by fog. */
function buildSky(): THREE.Mesh {
  const mat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    fog: false,
    uniforms: {
      zenith: { value: new THREE.Color(0x04060e) },
      band: { value: new THREE.Color(0x231a4d) },
      horizon: { value: new THREE.Color(0xd8643a) },
    },
    vertexShader: /* glsl */ `
      varying vec3 vDir;
      void main() {
        vDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: /* glsl */ `
      uniform vec3 zenith; uniform vec3 band; uniform vec3 horizon;
      varying vec3 vDir;
      void main() {
        float h = vDir.y;
        vec3 c = mix(band, zenith, smoothstep(0.08, 0.55, h));
        c = mix(horizon, c, smoothstep(-0.02, 0.16, h));
        gl_FragColor = vec4(c, 1.0);
      }`,
  });
  const sky = new THREE.Mesh(new THREE.SphereGeometry(320, 32, 16), mat);
  sky.name = 'sky';
  return sky;
}

/** Soft radial glow texture (white centre to transparent edge), for the under-car light. */
function glowTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const g = c.getContext('2d')!;
  const grad = g.createRadialGradient(64, 64, 4, 64, 64, 64);
  grad.addColorStop(0, 'rgba(255,255,255,0.9)');
  grad.addColorStop(0.5, 'rgba(255,255,255,0.25)');
  grad.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = grad;
  g.fillRect(0, 0, 128, 128);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

/**
 * Stylised ego car from primitives, rear-axle origin like egoScene.ts: body 4.5 m long centred 1.5 m ahead of the rear
 * axle, 1.8 m wide, wheelbase 2.8 m. Built along local +X (forward) and placed with M_E2T.
 */
function buildCar(paint: THREE.MeshPhysicalMaterial): THREE.Group {
  const car = new THREE.Group();
  car.name = 'ego-car';
  const extrude = (pts: [number, number][], depth: number, mat: THREE.Material, bevel: number) => {
    const shape = new THREE.Shape(pts.map(([u, v]) => new THREE.Vector2(u, v)));
    const geo = new THREE.ExtrudeGeometry(shape, {
      depth, bevelEnabled: true, bevelThickness: bevel, bevelSize: bevel, bevelSegments: 4, curveSegments: 8,
    });
    geo.translate(0, 0, -depth / 2); // centred across the width
    return new THREE.Mesh(geo, mat);
  };
  // side profile (u forward from the body centre, v up), a low fastback
  const body = extrude([[-2.2, 0.32], [2.15, 0.32], [2.25, 0.62], [1.95, 0.86], [0.85, 0.98], [-1.7, 0.98],
    [-2.25, 0.8]], 1.62, paint, 0.09);
  const glass = new THREE.MeshPhysicalMaterial({ color: 0x0a121c, metalness: 0.2, roughness: 0.05, clearcoat: 1,
    transparent: true, opacity: 0.92 });
  const cabin = extrude([[-1.55, 0.95], [0.75, 0.95], [0.2, 1.36], [-0.95, 1.4], [-1.65, 1.08]], 1.36, glass, 0.06);
  car.add(body, cabin);

  const tyre = new THREE.MeshStandardMaterial({ color: 0x0b0d10, roughness: 0.8 });
  const rim = new THREE.MeshStandardMaterial({ color: 0x9aa6b2, metalness: 0.9, roughness: 0.3 });
  const tyreGeo = new THREE.CylinderGeometry(0.35, 0.35, 0.24, 28);
  tyreGeo.rotateX(Math.PI / 2); // axle along local Z (across the car)
  const rimGeo = new THREE.CylinderGeometry(0.22, 0.22, 0.25, 20);
  rimGeo.rotateX(Math.PI / 2);
  for (const u of [-1.5, 1.3]) {
    for (const w of [-0.84, 0.84]) {
      const t = new THREE.Mesh(tyreGeo, tyre);
      t.position.set(u, 0.35, w);
      const r = new THREE.Mesh(rimGeo, rim);
      r.position.set(u, 0.35, w * 1.01);
      car.add(t, r);
    }
  }
  // lights are unlit and bright, so the bloom pass picks them up
  const head = new THREE.MeshBasicMaterial({ color: 0xe8f6ff, toneMapped: false });
  const tail = new THREE.MeshBasicMaterial({ color: 0xff2a3a, toneMapped: false });
  for (const w of [-0.58, 0.58]) {
    const h = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.07, 0.42), head);
    h.position.set(2.27, 0.7, w);
    car.add(h);
  }
  const tl = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.06, 1.55), tail);
  tl.position.set(-2.3, 0.78, 0);
  car.add(tl);

  // local (u forward, v up, w across) -> ego (x = u + 1.5, y = -w, z = v) -> Three via M_E2T
  const local2ego = new THREE.Matrix4().set(
    1, 0, 0, 1.5,
    0, 0, -1, 0,
    0, 1, 0, 0,
    0, 0, 0, 1,
  );
  car.applyMatrix4(new THREE.Matrix4().multiplyMatrices(M_E2T, local2ego));
  return car;
}

/** Flat ribbon on the ground along ``pts`` (Three coords), ``width`` metres, alpha fading towards the end. */
function pathRibbon(pts: THREE.Vector3[], width: number, color: number): THREE.Mesh {
  const curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal');
  const n = Math.max(16, pts.length * 6);
  const pos: number[] = [];
  const col: number[] = [];
  const idx: number[] = [];
  const c = new THREE.Color(color);
  const up = new THREE.Vector3(0, 1, 0);
  for (let i = 0; i <= n; i++) {
    const t = i / n;
    const p = curve.getPoint(t);
    const tan = curve.getTangent(t);
    const side = new THREE.Vector3().crossVectors(up, tan).normalize().multiplyScalar(width / 2);
    const a = 0.55 * (1 - t) ** 1.3;
    for (const s of [1, -1]) {
      pos.push(p.x + side.x * s, 0.035, p.z + side.z * s);
      col.push(c.r, c.g, c.b, a);
    }
    if (i < n) {
      const k = i * 2;
      idx.push(k, k + 1, k + 2, k + 1, k + 3, k + 2);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 4));
  geo.setIndex(idx);
  const mat = new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false,
    side: THREE.DoubleSide, toneMapped: false });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = 'chosen-plan-ribbon';
  return mesh;
}

export class WmOverlay {
  readonly renderer: THREE.WebGLRenderer;
  private readonly canvas: HTMLCanvasElement;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(42, 1, 0.3, 900);
  private readonly composer: EffectComposer;
  private readonly bloom: UnrealBloomPass;
  private readonly clock = new THREE.Clock();
  private readonly occGroup = new THREE.Group();
  private readonly drvGroup = new THREE.Group();
  private readonly candGroup = new THREE.Group();
  private readonly bestGroup = new THREE.Group();
  private readonly paint: THREE.MeshPhysicalMaterial;
  private readonly ringMat: THREE.MeshBasicMaterial;
  private readonly glowMat: THREE.MeshBasicMaterial;
  private warn = false;
  private probe: WmProbe | null = null;
  private yawDeg = 0;
  private pitchDeg = 12;
  private distM = 19;
  private cam = { yaw: 0, pitch: 12, dist: 19 }; // eased towards yaw/pitch/dist each frame
  private readonly targetEgo = { x: 9, y: 0, z: 1.2 };
  private options: WmOverlayOptions = { showCandidates: true, showOccupancy: true, showDrivable: false, horizonStep: null };
  private drag: { x: number; y: number } | null = null;

  constructor(container: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x05070e, 1);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.85;
    this.canvas = this.renderer.domElement;
    this.canvas.className = 'wm-canvas';
    container.appendChild(this.canvas);

    // environment and atmosphere
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.18; // reflections only; the room map is far brighter than a dusk scene
    pmrem.dispose();
    this.scene.fog = new THREE.FogExp2(0x5a2a30, 0.0085); // warm haze so the ground fades into the dusk horizon
    this.scene.add(buildSky());
    this.scene.add(new THREE.HemisphereLight(0x8fa8ff, 0x0b0a12, 0.35));
    const sun = new THREE.DirectionalLight(0xffa46b, 1.2); // low warm key light from behind-left
    sun.position.copy(egoToThree(-60, 40, 18));
    const rim = new THREE.DirectionalLight(0x6fb8ff, 0.3);
    rim.position.copy(egoToThree(40, -30, 12));
    this.scene.add(sun, rim);

    // glossy ground and a faint grid (z = 0 is Three y = 0)
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(700, 700),
      new THREE.MeshStandardMaterial({ color: 0x07090f, metalness: 0.25, roughness: 0.62 }));
    ground.rotation.x = -Math.PI / 2;
    ground.name = 'ground';
    this.scene.add(ground);
    const grid = new THREE.GridHelper(160, 64, 0x2a3550, 0x182033);
    (grid.material as THREE.Material).transparent = true;
    (grid.material as THREE.Material).opacity = 0.35;
    grid.position.y = 0.005;
    this.scene.add(grid);

    this.scene.add(this.drvGroup, this.occGroup, this.candGroup, this.bestGroup);

    // ego car with an under-glow and the safety ring
    this.paint = new THREE.MeshPhysicalMaterial({ color: 0xaeb7c2, metalness: 0.6, roughness: 0.28, clearcoat: 1,
      clearcoatRoughness: 0.06 });
    this.scene.add(buildCar(this.paint));
    this.glowMat = new THREE.MeshBasicMaterial({ map: glowTexture(), color: COL_BEST, transparent: true, opacity: 0.3,
      depthWrite: false, toneMapped: false });
    const glow = new THREE.Mesh(new THREE.PlaneGeometry(7, 9), this.glowMat);
    glow.rotation.x = -Math.PI / 2;
    glow.position.copy(egoToThree(1.5, 0, 0.02));
    this.scene.add(glow);

    this.ringMat = new THREE.MeshBasicMaterial({ color: COL_WARN, transparent: true, opacity: 0.9, side: THREE.DoubleSide,
      toneMapped: false });
    const ringGeo = new THREE.RingGeometry(3.6, 3.95, 72);
    ringGeo.rotateX(-Math.PI / 2);
    const ring = new THREE.Mesh(ringGeo, this.ringMat);
    ring.position.copy(egoToThree(1.5, 0, 0.05));
    ring.visible = false;
    ring.name = 'safety-ring';
    this.scene.add(ring);

    // post-processing: render, bloom on the bright emissive parts, then tone mapping and sRGB output
    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.7, 0.5, 0.82);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());

    this.camera.up.set(0, 1, 0);
    this.canvas.addEventListener('pointerdown', (e) => {
      this.drag = { x: e.clientX, y: e.clientY };
      this.canvas.setPointerCapture(e.pointerId);
    });
    this.canvas.addEventListener('pointermove', (e) => {
      if (!this.drag) return;
      const dx = e.clientX - this.drag.x;
      const dy = e.clientY - this.drag.y;
      this.drag = { x: e.clientX, y: e.clientY };
      this.orbit(-dx * 0.4, dy * 0.25);
    });
    const endDrag = () => (this.drag = null);
    this.canvas.addEventListener('pointerup', endDrag);
    this.canvas.addEventListener('pointercancel', endDrag);
    this.canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.zoom(e.deltaY > 0 ? 1.1 : 1 / 1.1);
    }, { passive: false });
    this.resize();
  }

  get domElement(): HTMLCanvasElement {
    return this.canvas;
  }

  resize(): void {
    const parent = this.canvas.parentElement;
    if (!parent) return;
    const w = Math.max(64, parent.clientWidth);
    const h = Math.max(64, parent.clientHeight);
    this.renderer.setSize(w, h, false);
    this.composer.setSize(w, h);
    this.bloom.resolution.set(w, h);
    this.canvas.style.width = `${w}px`;
    this.canvas.style.height = `${h}px`;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  setProbe(p: WmProbe): void {
    this.probe = p;
  }

  setOptions(o: WmOverlayOptions): void {
    this.options = { ...o };
    this.occGroup.visible = o.showOccupancy;
    this.drvGroup.visible = o.showOccupancy && o.showDrivable;
    this.candGroup.visible = o.showCandidates;
    for (const child of this.occGroup.children) {
      const step = child.userData.step as number | undefined;
      child.visible = o.horizonStep === null || step === o.horizonStep;
    }
  }

  orbit(dyawDeg: number, dpitchDeg: number): void {
    this.yawDeg = Math.max(-180, Math.min(180, this.yawDeg + dyawDeg));
    this.pitchDeg = Math.max(5, Math.min(85, this.pitchDeg + dpitchDeg));
  }

  zoom(factor: number): void {
    this.distM = Math.max(8, Math.min(120, this.distM * factor));
  }

  /** Clear and rebuild the frame-dependent groups. ``occ`` is null when the occupancy request failed. */
  setFrame(frame: WmFrame, occ: WmOccupancy | null): void {
    this.clearGroup(this.occGroup);
    this.clearGroup(this.drvGroup);
    this.clearGroup(this.candGroup);
    this.clearGroup(this.bestGroup);

    const costs = frame.candidates.map((c) => c.total_cost);
    const lo = costs.length ? Math.min(...costs) : 0;
    const hi = costs.length ? Math.max(...costs) : 0;
    for (const c of frame.candidates) {
      if (c.is_best) continue; // the chosen plan is drawn as the bold tube below
      const t = hi > lo ? (c.total_cost - lo) / (hi - lo) : 0;
      const pts = c.xy.map(([x, y]) => egoToThree(x, y, 0.1));
      if (pts.length < 2) continue;
      const curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal');
      const mat = new THREE.MeshBasicMaterial({ color: costColor(t), transparent: true, opacity: 0.75, toneMapped: false });
      const line = new THREE.Mesh(new THREE.TubeGeometry(curve, Math.max(8, pts.length * 3), 0.045, 6, false), mat);
      line.userData.rank = c.rank;
      this.candGroup.add(line);
    }

    const bp = frame.best_plan;
    const pts = bp.xy.map(([x, y]) => egoToThree(x, y, 0.18));
    let length = 0;
    for (let i = 1; i < pts.length; i++) length += pts[i].distanceTo(pts[i - 1]);
    if (length < 0.05) {
      // a (nearly) stationary plan: a marker instead of a degenerate tube
      const dot = new THREE.Mesh(new THREE.SphereGeometry(0.35, 16, 12),
        new THREE.MeshBasicMaterial({ color: COL_BEST, toneMapped: false }));
      dot.position.copy(pts[0] ?? egoToThree(0, 0, 0.2));
      this.bestGroup.add(dot);
    } else {
      const curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal');
      const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, Math.max(8, pts.length * 4), 0.13, 10, false),
        new THREE.MeshBasicMaterial({ color: COL_BEST, toneMapped: false }));
      tube.name = 'chosen-plan';
      this.bestGroup.add(tube, pathRibbon(pts, 1.9, COL_BEST));
    }

    if (occ && this.probe) this.buildOccupancy(occ, this.probe);

    this.warn = frame.warning.safety_cost_high;
    const ring = this.scene.getObjectByName('safety-ring');
    if (ring) ring.visible = this.warn;
    this.paint.emissive.set(this.warn ? 0x5a0a0a : 0x000000);
    this.glowMat.color.set(this.warn ? COL_WARN : COL_BEST);
    this.setOptions(this.options);
  }

  private buildOccupancy(occ: WmOccupancy, p: WmProbe): void {
    const H = occ.horizon;
    const R = occ.rows;
    const C = occ.cols;
    const n = R * C;
    const cell = p.cell_m;
    const xMax = p.x_range_m[1];
    const yMax = p.y_range_m[1];
    const m = new THREE.Matrix4();
    const col = new THREE.Color();
    for (let k = 0; k < H; k++) {
      const idx: number[] = [];
      for (let i = 0; i < n; i++) if (occ.cls[k * n + i] !== 0) idx.push(i);
      if (idx.length > 0) {
        // nearer horizon steps are taller and brighter; later steps are lower, thinner "ghost" layers
        const height = Math.max(0.06, 0.5 - 0.04 * k);
        const geo = new THREE.BoxGeometry(cell * 0.88, height, cell * 0.88);
        geo.translate(0, height / 2, 0);
        const mat = new THREE.MeshBasicMaterial({ transparent: true, opacity: stepOpacity(k, H) * 0.8, depthWrite: false,
          toneMapped: false, blending: THREE.AdditiveBlending });
        const mesh = new THREE.InstancedMesh(geo, mat, idx.length);
        mesh.userData.step = k;
        mesh.name = `occupancy-t${k}`;
        idx.forEach((cellIndex, j) => {
          const r = Math.floor(cellIndex / C);
          const c = cellIndex % C;
          // ORV BEV convention (configs/bev.yaml): row 0 = front edge (+X), col 0 = left edge (+Y); cell centres.
          const x = xMax - (r + 0.5) * cell;
          const y = yMax - (c + 0.5) * cell;
          const v = egoToThree(x, y, 0.02 + 0.004 * k);
          m.makeTranslation(v.x, v.y, v.z);
          mesh.setMatrixAt(j, m);
          col.set(occ.cls[k * n + cellIndex] === 2 ? COL_DYNAMIC : COL_STATIC);
          mesh.setColorAt(j, col);
        });
        mesh.instanceMatrix.needsUpdate = true;
        if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
        this.occGroup.add(mesh);
      }
    }
    // Drivable probability at the first horizon step: cells with P > 0.5 (threshold as in the probe target).
    const drvIdx: number[] = [];
    for (let i = 0; i < n; i++) if (occ.drivable[i] > 0.5) drvIdx.push(i);
    if (drvIdx.length > 0) {
      const geo = new THREE.PlaneGeometry(cell * 0.96, cell * 0.96);
      geo.rotateX(-Math.PI / 2);
      const mat = new THREE.MeshBasicMaterial({ color: COL_DRIVABLE, transparent: true, opacity: 0.14, depthWrite: false,
        toneMapped: false });
      const mesh = new THREE.InstancedMesh(geo, mat, drvIdx.length);
      mesh.name = 'drivable-t0';
      drvIdx.forEach((cellIndex, j) => {
        const r = Math.floor(cellIndex / C);
        const c = cellIndex % C;
        const v = egoToThree(xMax - (r + 0.5) * cell, yMax - (c + 0.5) * cell, 0.015);
        m.makeTranslation(v.x, v.y, v.z);
        mesh.setMatrixAt(j, m);
      });
      mesh.instanceMatrix.needsUpdate = true;
      this.drvGroup.add(mesh);
    }
  }

  private clearGroup(group: THREE.Group): void {
    while (group.children.length) {
      const child = group.children.pop() as THREE.Object3D;
      disposeObject(child);
    }
  }

  /** Place the chase camera around the ego frame (yaw 0 = behind the ego, pitch = downward tilt), eased. */
  private updateCamera(): void {
    const ease = 0.12;
    this.cam.yaw += (this.yawDeg - this.cam.yaw) * ease;
    this.cam.pitch += (this.pitchDeg - this.cam.pitch) * ease;
    this.cam.dist += (this.distM - this.cam.dist) * ease;
    const yaw = (this.cam.yaw * Math.PI) / 180;
    const pitch = (this.cam.pitch * Math.PI) / 180;
    const dir = { x: -Math.cos(pitch) * Math.cos(yaw), y: -Math.cos(pitch) * Math.sin(yaw), z: Math.sin(pitch) };
    const tx = this.targetEgo.x;
    const ty = this.targetEgo.y;
    const tz = this.targetEgo.z;
    const pos = egoToThree(tx + this.cam.dist * dir.x, ty + this.cam.dist * dir.y, tz + this.cam.dist * dir.z);
    this.camera.position.copy(pos);
    this.camera.lookAt(egoToThree(tx, ty, tz));
    this.camera.updateProjectionMatrix();
  }

  render(): void {
    const t = this.clock.getElapsedTime();
    if (this.warn) this.ringMat.opacity = 0.55 + 0.4 * Math.sin(t * 6.0) ** 2; // pulsing warning
    this.glowMat.opacity = 0.26 + 0.06 * Math.sin(t * 1.5);
    this.updateCamera();
    this.composer.render();
  }

  dispose(): void {
    this.clearGroup(this.occGroup);
    this.clearGroup(this.drvGroup);
    this.clearGroup(this.candGroup);
    this.clearGroup(this.bestGroup);
    this.composer.dispose();
    this.renderer.dispose();
    this.canvas.remove();
  }
}
