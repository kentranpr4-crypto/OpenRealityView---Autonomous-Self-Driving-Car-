// World-model overlay (Reality View, P6): the ego frame in Three.js with the imagined BEV occupancy over the horizon,
// the candidate action sequences as KINEMATIC_APPROX lines coloured by total cost, and the chosen plan as a bold tube.
// Everything is ego-frame (X forward, Y left, Z up) mapped to Three (Y up) by M_E2T, the same mapping as egoScene.ts.
// The overlay is fixed to the ego frame: there is no world pose here (the trace is one replayed scene).

import * as THREE from 'three';
import type { WmFrame, WmOccupancy, WmProbe } from '../api/wmTypes';
import { M_E2T } from './math';

export interface WmOverlayOptions {
  showCandidates: boolean;
  showOccupancy: boolean;
  showDrivable: boolean;
  /** 0-based horizon step to show, or null for all steps. */
  horizonStep: number | null;
}

const COL_EGO = 0x3ec9e6;
const COL_STATIC = 0xffb020;
const COL_DYNAMIC = 0xff4d4d;
const COL_DRIVABLE = 0x2ecc71;
const COL_BEST = 0x3ec9e6;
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
  const d = obj as unknown as Disposable;
  d.geometry?.dispose();
  if (Array.isArray(d.material)) d.material.forEach((m) => m.dispose());
  else d.material?.dispose();
}

export class WmOverlay {
  readonly renderer: THREE.WebGLRenderer;
  private readonly canvas: HTMLCanvasElement;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(45, 1, 0.5, 500);
  private readonly occGroup = new THREE.Group();
  private readonly drvGroup = new THREE.Group();
  private readonly candGroup = new THREE.Group();
  private readonly bestGroup = new THREE.Group();
  private readonly egoMat: THREE.LineBasicMaterial;
  private readonly ringMat: THREE.MeshBasicMaterial;
  private probe: WmProbe | null = null;
  private yawDeg = 0;
  private pitchDeg = 28;
  private distM = 28;
  private readonly targetEgo = { x: 6, y: 0, z: 0 };
  private options: WmOverlayOptions = { showCandidates: true, showOccupancy: true, showDrivable: false, horizonStep: null };
  private drag: { x: number; y: number } | null = null;

  constructor(container: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x0a0e13, 1);
    this.canvas = this.renderer.domElement;
    this.canvas.className = 'wm-canvas';
    container.appendChild(this.canvas);
    this.scene.add(this.occGroup, this.drvGroup, this.candGroup, this.bestGroup);

    this.scene.add(new THREE.GridHelper(120, 24, 0x1c2733, 0x141c25)); // ground plane z = 0 (Three XZ)

    // Ego vehicle box (rear-axle origin, same proportions as egoScene.ts) and a forward arrow.
    this.egoMat = new THREE.LineBasicMaterial({ color: COL_EGO });
    const egoEdges = new THREE.EdgesGeometry(new THREE.BoxGeometry(1.8, 1.5, 4.5));
    const ego = new THREE.LineSegments(egoEdges, this.egoMat);
    ego.position.copy(egoToThree(1.5, 0, 0.75));
    this.scene.add(ego);
    const arrow = new THREE.BufferGeometry().setFromPoints([egoToThree(0, 0, 0.3), egoToThree(6, 0, 0.3)]);
    this.scene.add(new THREE.Line(arrow, new THREE.LineBasicMaterial({ color: COL_EGO })));

    // Warning ring around the ego (shown only when the safety flag is set).
    this.ringMat = new THREE.MeshBasicMaterial({ color: COL_WARN, transparent: true, opacity: 0.9, side: THREE.DoubleSide });
    const ringGeo = new THREE.RingGeometry(3.3, 3.7, 56);
    ringGeo.rotateX(-Math.PI / 2);
    const ring = new THREE.Mesh(ringGeo, this.ringMat);
    ring.position.copy(egoToThree(0, 0, 0.06));
    ring.visible = false;
    ring.name = 'safety-ring';
    this.scene.add(ring);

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
      const geo = new THREE.BufferGeometry().setFromPoints(c.xy.map(([x, y]) => egoToThree(x, y, 0.12)));
      const mat = new THREE.LineBasicMaterial({ color: costColor(t), transparent: true, opacity: 0.85 });
      const line = new THREE.Line(geo, mat);
      line.userData.rank = c.rank;
      this.candGroup.add(line);
    }

    const bp = frame.best_plan;
    const pts = bp.xy.map(([x, y]) => egoToThree(x, y, 0.2));
    let length = 0;
    for (let i = 1; i < pts.length; i++) length += pts[i].distanceTo(pts[i - 1]);
    if (length < 0.05) {
      // a (nearly) stationary plan: a marker instead of a degenerate tube
      const dot = new THREE.Mesh(new THREE.SphereGeometry(0.35, 12, 8), new THREE.MeshBasicMaterial({ color: COL_BEST }));
      dot.position.copy(pts[0] ?? egoToThree(0, 0, 0.2));
      this.bestGroup.add(dot);
    } else {
      const curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal');
      const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, Math.max(8, pts.length * 4), 0.16, 8, false),
        new THREE.MeshBasicMaterial({ color: COL_BEST }));
      tube.name = 'chosen-plan';
      this.bestGroup.add(tube);
    }

    if (occ && this.probe) this.buildOccupancy(occ, this.probe);

    const warn = frame.warning.safety_cost_high;
    const ring = this.scene.getObjectByName('safety-ring');
    if (ring) ring.visible = warn;
    this.egoMat.color.set(warn ? COL_WARN : COL_EGO);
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
    const geo = new THREE.PlaneGeometry(cell * 0.94, cell * 0.94);
    geo.rotateX(-Math.PI / 2); // lies on the ground plane, normal +Y (Three)
    const m = new THREE.Matrix4();
    const col = new THREE.Color();
    for (let k = 0; k < H; k++) {
      const idx: number[] = [];
      for (let i = 0; i < n; i++) if (occ.cls[k * n + i] !== 0) idx.push(i);
      if (idx.length > 0) {
        const mat = new THREE.MeshBasicMaterial({ transparent: true, opacity: stepOpacity(k, H), depthWrite: false });
        const mesh = new THREE.InstancedMesh(geo, mat, idx.length);
        mesh.userData.step = k;
        mesh.name = `occupancy-t${k}`;
        idx.forEach((cellIndex, j) => {
          const r = Math.floor(cellIndex / C);
          const c = cellIndex % C;
          // ORV BEV convention (configs/bev.yaml): row 0 = front edge (+X), col 0 = left edge (+Y); cell centres.
          const x = xMax - (r + 0.5) * cell;
          const y = yMax - (c + 0.5) * cell;
          const v = egoToThree(x, y, 0.03 + 0.004 * k);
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
      const mat = new THREE.MeshBasicMaterial({ color: COL_DRIVABLE, transparent: true, opacity: 0.22, depthWrite: false });
      const mesh = new THREE.InstancedMesh(geo, mat, drvIdx.length);
      mesh.name = 'drivable-t0';
      drvIdx.forEach((cellIndex, j) => {
        const r = Math.floor(cellIndex / C);
        const c = cellIndex % C;
        const v = egoToThree(xMax - (r + 0.5) * cell, yMax - (c + 0.5) * cell, 0.02);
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

  /** Place the chase camera around the ego frame (yaw 0 = behind the ego, pitch = downward tilt). */
  private updateCamera(): void {
    const yaw = (this.yawDeg * Math.PI) / 180;
    const pitch = (this.pitchDeg * Math.PI) / 180;
    const dir = { x: -Math.cos(pitch) * Math.cos(yaw), y: -Math.cos(pitch) * Math.sin(yaw), z: Math.sin(pitch) };
    const tx = this.targetEgo.x;
    const ty = this.targetEgo.y;
    const tz = this.targetEgo.z;
    const pos = egoToThree(tx + this.distM * dir.x, ty + this.distM * dir.y, tz + this.distM * dir.z);
    this.camera.position.copy(pos);
    this.camera.lookAt(egoToThree(tx, ty, tz));
    this.camera.updateProjectionMatrix();
  }

  render(): void {
    this.updateCamera();
    this.renderer.render(this.scene, this.camera);
  }

  dispose(): void {
    this.clearGroup(this.occGroup);
    this.clearGroup(this.drvGroup);
    this.clearGroup(this.candGroup);
    this.clearGroup(this.bestGroup);
    this.renderer.dispose();
    this.canvas.remove();
  }
}
