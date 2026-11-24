// Three.js 3D view: camera-derived point cloud, BEV ground texture, predicted tracks, ego marker.
// Everything from the server is in the CURRENT ego frame; one group transform places it in the world.
// The virtual camera is a chase camera around either the live ego pose (follow on) or a frozen
// world pose (follow off). Only camera-derived data is drawn; no oracle actors exist in this scene.

import * as THREE from 'three';
import type { ParsedPoints } from '../api/points';
import type { TrackOut, ViewParams } from '../api/types';
import { M_E2T, chasePoseThree, contentMatrix, rowsToMatrix4 } from './math';

export interface BevExtent {
  x_min: number;
  x_max: number;
  y_min: number;
  y_max: number;
}

const COLOR_TRACK = 0xffb020;
const COLOR_EGO = 0x3ec9e6;

/** Map an ego point (x fwd, y left, z up) to Three coordinates. */
function egoToThree(x: number, y: number, z: number): THREE.Vector3 {
  return new THREE.Vector3(x, y, z).applyMatrix4(M_E2T);
}

export class EgoScene {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(50, 1, 0.1, 2000);
  private readonly content = new THREE.Group();
  private readonly canvas: HTMLCanvasElement;
  private points: THREE.Points | null = null;
  private ground: THREE.Mesh | null = null;
  private groundTex: THREE.Texture | null = null;
  private readonly trackGroup = new THREE.Group();
  private readonly ego: THREE.LineSegments;
  private anchorWorld: THREE.Matrix4 | null = null; // frozen anchor when follow is off

  constructor(container: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x0a0e13, 1);
    this.canvas = this.renderer.domElement;
    this.canvas.className = 'scene-canvas';
    container.appendChild(this.canvas);
    this.scene.add(this.content);
    this.content.add(this.trackGroup);

    const grid = new THREE.GridHelper(120, 24, 0x1c2733, 0x141c25);
    grid.rotation.set(0, 0, 0);
    this.scene.add(grid); // world ground reference (z = 0 plane in Three = XZ plane)

    const egoBox = new THREE.BoxGeometry(1.8, 1.5, 4.5); // width (ego Y), height (ego Z), length (ego X)
    const edges = new THREE.EdgesGeometry(egoBox);
    this.ego = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ color: COLOR_EGO }));
    this.ego.position.copy(egoToThree(1.5, 0, 0.75));
    this.content.add(this.ego);

    // Forward arrow from ego origin along +X ego.
    const arrowGeom = new THREE.BufferGeometry().setFromPoints([egoToThree(0, 0, 0.3), egoToThree(6, 0, 0.3)]);
    this.content.add(new THREE.Line(arrowGeom, new THREE.LineBasicMaterial({ color: COLOR_EGO })));

    this.camera.up.set(0, 1, 0);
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

  /** Replace the point cloud (ego frame, Three coordinates are computed here). */
  setPoints(p: ParsedPoints): void {
    const n = p.n;
    const pos = new Float32Array(n * 3);
    const col = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const x = p.xyz[i * 3];
      const y = p.xyz[i * 3 + 1];
      const z = p.xyz[i * 3 + 2];
      // ego -> three: (x,y,z) -> (-y, z, -x)
      pos[i * 3] = -y;
      pos[i * 3 + 1] = z;
      pos[i * 3 + 2] = -x;
      col[i * 3] = p.rgb[i * 3] / 255;
      col[i * 3 + 1] = p.rgb[i * 3 + 1] / 255;
      col[i * 3 + 2] = p.rgb[i * 3 + 2] / 255;
    }
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geom.setAttribute('color', new THREE.BufferAttribute(col, 3));
    const mat = new THREE.PointsMaterial({ size: 0.16, vertexColors: true, sizeAttenuation: true });
    if (this.points) {
      this.content.remove(this.points);
      this.points.geometry.dispose();
      (this.points.material as THREE.Material).dispose();
    }
    this.points = new THREE.Points(geom, mat);
    this.content.add(this.points);
  }

  /** BEV ground plane: texture rows = X (top = front), columns = Y (left = +Y). Alpha = observed. */
  setGround(bitmap: ImageBitmap | null, extent: BevExtent): void {
    if (!bitmap) {
      if (this.ground) this.ground.visible = false;
      return;
    }
    if (!this.ground) {
      // Dimmed and offset below z=0 so camera points (which sit near z=0) are not hidden by z-fighting.
      const mat = new THREE.MeshBasicMaterial({
        transparent: true,
        opacity: 0.8,
        depthWrite: false,
        side: THREE.DoubleSide,
        color: new THREE.Color(0.55, 0.55, 0.55),
        polygonOffset: true,
        polygonOffsetFactor: 2,
        polygonOffsetUnits: 2,
      });
      this.ground = new THREE.Mesh(new THREE.BufferGeometry(), mat);
      this.ground.renderOrder = -1;
      this.content.add(this.ground);
    }
    // Four corners in ego coords; UV: u = (y_max - y)/(y_max - y_min) (left edge = 0), v = (x - x_min)/(x_max - x_min).
    const corners: Array<[number, number]> = [
      [extent.x_max, extent.y_max],
      [extent.x_max, extent.y_min],
      [extent.x_min, extent.y_max],
      [extent.x_min, extent.y_min],
    ];
    const pos = new Float32Array(12);
    const uv = new Float32Array(8);
    corners.forEach(([x, y], i) => {
      const v3 = egoToThree(x, y, -0.03);
      pos.set([v3.x, v3.y, v3.z], i * 3);
      uv[i * 2] = (extent.y_max - y) / (extent.y_max - extent.y_min);
      uv[i * 2 + 1] = (x - extent.x_min) / (extent.x_max - extent.x_min);
    });
    const g = this.ground.geometry as THREE.BufferGeometry;
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    g.setIndex([0, 1, 2, 2, 1, 3]);
    g.computeBoundingSphere();
    const tex = new THREE.Texture(bitmap);
    tex.magFilter = THREE.NearestFilter;
    tex.minFilter = THREE.LinearFilter;
    tex.generateMipmaps = false;
    tex.needsUpdate = true;
    const mat = this.ground.material as THREE.MeshBasicMaterial;
    mat.map?.dispose();
    mat.map = tex;
    mat.needsUpdate = true;
    this.groundTex?.dispose();
    this.groundTex = tex;
    this.ground.visible = true;
  }

  /** Predicted tracks as wireframe boxes (only PerceptionOutput tracks; never oracle actors). */
  setTracks(tracks: TrackOut[]): void {
    while (this.trackGroup.children.length) {
      const c = this.trackGroup.children.pop() as THREE.LineSegments;
      c.geometry.dispose();
      (c.material as THREE.Material).dispose();
    }
    for (const t of tracks) {
      const [L, W, H] = t.extent_m;
      const box = new THREE.BoxGeometry(W, H, L);
      const edges = new THREE.EdgesGeometry(box);
      box.dispose();
      const line = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ color: COLOR_TRACK }));
      const c = egoToThree(t.center_ego[0], t.center_ego[1], t.center_ego[2]);
      line.position.copy(c);
      // yaw about ego Z == rotation about Three Y by +yaw (see math.ts mapping).
      line.rotation.set(0, t.yaw_ego, 0);
      this.trackGroup.add(line);
    }
  }

  /**
   * Place the content group at the current ego pose and move the virtual camera.
   * followEgo: anchor = live pose. Otherwise the anchor is frozen at the moment follow was turned off.
   */
  update(T_world_ego: number[][], params: ViewParams, followEgo: boolean): void {
    const T = rowsToMatrix4(T_world_ego);
    this.content.matrixAutoUpdate = false;
    this.content.matrix.copy(contentMatrix(T));
    this.content.matrixWorldNeedsUpdate = true;
    let anchor: THREE.Matrix4;
    if (followEgo || !this.anchorWorld) {
      anchor = T;
      if (!followEgo) this.anchorWorld = T.clone();
    } else {
      anchor = this.anchorWorld;
    }
    const { position, target } = chasePoseThree(anchor, params);
    this.camera.position.copy(position);
    this.camera.up.set(0, 1, 0);
    this.camera.lookAt(target);
    this.camera.fov = 50;
    this.camera.updateProjectionMatrix();
  }

  /** Forget the frozen anchor; the next update with followEgo=false freezes at the then-current pose. */
  releaseAnchor(): void {
    this.anchorWorld = null;
  }

  render(): void {
    this.renderer.render(this.scene, this.camera);
  }

  dispose(): void {
    this.renderer.dispose();
    this.points?.geometry.dispose();
    this.groundTex?.dispose();
    this.canvas.remove();
  }
}
