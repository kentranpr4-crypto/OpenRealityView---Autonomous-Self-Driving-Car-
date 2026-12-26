// Cinematic in-car style view of one replayed frame: the imagined drivable surface, the planner's candidate and
// chosen plans, the imagined dynamic cells, and a stylised ego car. Everything is drawn in the ego frame of the
// frame (ORV ego: x forward, y left, z up) mapped to three.js as  three.x = -y, three.y = z, three.z = -x.

import * as THREE from 'three';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { Environment } from './environment';
import type { DriveFrame, ModelFrame, Probe, XY } from './types';

export const MODEL_COLORS: Record<string, [string, string]> = {
  // [ribbon start, ribbon end]; the start colours are the chart series colours (validated on the dark surface)
  navfix: ['#3987e5', '#8a6cff'],
  orig: ['#d95926', '#f0b04a'],
};

const ego3 = (x: number, y: number, z = 0): THREE.Vector3 => new THREE.Vector3(-y, z, -x);

function decode(b64: string, n: number): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(n);
  for (let i = 0; i < n && i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

// ------------------------------------------------------------------ shaders

const ROAD_VS = /* glsl */ `
varying vec2 vUv;
varying vec3 vWorld;
void main() {
  vUv = uv;
  vec4 w = modelMatrix * vec4(position, 1.0);
  vWorld = w.xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
}`;
const ROAD_FS = /* glsl */ `
uniform sampler2D uDrivable;
uniform float uTravel;
uniform float uFade;
varying vec2 vUv;
varying vec3 vWorld;
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
void main() {
  float d = texture2D(uDrivable, vUv).r;
  float road = smoothstep(0.35, 0.65, d);
  float edge = smoothstep(0.38, 0.5, d) * (1.0 - smoothstep(0.5, 0.62, d));
  vec2 wp = vec2(vWorld.x, vWorld.z - uTravel);           // world-fixed grain that streams past at the ego speed
  float grain = (hash(floor(wp * 6.0)) - 0.5) * 0.010;
  vec3 asphalt = vec3(0.026, 0.029, 0.036) + grain;
  vec3 col = asphalt * road + vec3(0.42, 0.50, 0.62) * edge * 0.32;
  float r = length(vWorld.xz * vec2(1.0, 0.55));
  float fade = 1.0 - smoothstep(uFade * 0.35, uFade, r);
  gl_FragColor = vec4(col, (road * 0.97 + edge * 0.6) * fade);
}`;

const RIBBON_VS = /* glsl */ `
attribute float aS;
varying float vS;
varying vec2 vUv;
void main() { vS = aS; vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
const RIBBON_FS = /* glsl */ `
uniform vec3 uA;
uniform vec3 uB;
uniform float uTime;
uniform float uLen;
uniform float uAlpha;
varying float vS;
varying vec2 vUv;
void main() {
  float across = abs(vUv.y - 0.5) * 2.0;                 // 0 centre, 1 edge
  vec3 col = mix(uA, uB, clamp(vS / max(uLen, 1.0), 0.0, 1.0));
  float core = 1.0 - smoothstep(0.55, 1.0, across);
  float rim = smoothstep(0.75, 0.95, across) * (1.0 - smoothstep(0.95, 1.0, across));
  float chevron = smoothstep(0.75, 1.0, fract((vS - uTime * 4.0) / 2.4 - across * 0.35));
  float tail = 1.0 - smoothstep(uLen * 0.75, uLen + 0.01, vS);
  float a = (core * 0.55 + rim * 0.9 + chevron * core * 0.35) * tail * uAlpha;
  gl_FragColor = vec4(col * (1.2 + chevron * 0.8), a);
}`;

// ------------------------------------------------------------------ ego car

function buildEgoCar(): THREE.Group {
  const car = new THREE.Group();
  const L = 4.7, W = 1.92;
  // side profile (x along the car, y up), extruded across the width
  const s = new THREE.Shape();
  s.moveTo(-L / 2, 0.32);
  s.lineTo(-L / 2, 0.78);
  s.quadraticCurveTo(-L / 2 + 0.05, 0.98, -L / 2 + 0.55, 1.0);
  s.lineTo(-0.85, 1.04);
  s.quadraticCurveTo(-0.35, 1.46, 0.25, 1.44);
  s.quadraticCurveTo(0.95, 1.40, 1.25, 1.02);
  s.lineTo(L / 2 - 0.35, 0.86);
  s.quadraticCurveTo(L / 2, 0.80, L / 2, 0.55);
  s.lineTo(L / 2, 0.32);
  s.lineTo(-L / 2, 0.32);
  const body = new THREE.ExtrudeGeometry(s, { depth: W - 0.12, bevelEnabled: true, bevelThickness: 0.06,
    bevelSize: 0.06, bevelSegments: 6, curveSegments: 24 });
  body.translate(0, 0, -(W - 0.12) / 2);
  const paint = new THREE.MeshPhysicalMaterial({ color: 0xb9bfc8, metalness: 0.55, roughness: 0.32,
    clearcoat: 1.0, clearcoatRoughness: 0.06 });
  const bodyMesh = new THREE.Mesh(body, paint);
  car.add(bodyMesh);
  // glass canopy: a slightly inset copy of the greenhouse
  const g = new THREE.Shape();
  g.moveTo(-1.0, 1.02);
  g.quadraticCurveTo(-0.38, 1.42, 0.25, 1.40);
  g.quadraticCurveTo(0.92, 1.36, 1.18, 1.02);
  g.lineTo(-1.0, 1.02);
  const glass = new THREE.ExtrudeGeometry(g, { depth: W - 0.3, bevelEnabled: true, bevelThickness: 0.03,
    bevelSize: 0.03, bevelSegments: 4, curveSegments: 20 });
  glass.translate(0, 0.012, -(W - 0.3) / 2);
  car.add(new THREE.Mesh(glass, new THREE.MeshPhysicalMaterial({ color: 0x0b0f16, metalness: 0.1, roughness: 0.05,
    clearcoat: 1, transparent: true, opacity: 0.92 })));
  // light strips
  const tail = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.05, W - 0.25),
    new THREE.MeshBasicMaterial({ color: new THREE.Color(3.2, 0.25, 0.22) }));
  tail.position.set(-L / 2 - 0.045, 0.80, 0);
  car.add(tail);
  const head = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.035, W - 0.35),
    new THREE.MeshBasicMaterial({ color: new THREE.Color(2.4, 2.6, 3.0) }));
  head.position.set(L / 2 - 0.06, 0.74, 0);
  car.add(head);
  // wheels
  const wheelGeo = new THREE.CylinderGeometry(0.36, 0.36, 0.26, 32);
  wheelGeo.rotateX(Math.PI / 2);
  const tyre = new THREE.MeshStandardMaterial({ color: 0x0c0d10, roughness: 0.7 });
  for (const [x, z] of [[1.42, 0.86], [1.42, -0.86], [-1.42, 0.86], [-1.42, -0.86]] as const) {
    const w = new THREE.Mesh(wheelGeo, tyre);
    w.position.set(x, 0.36, z);
    car.add(w);
  }
  // soft contact shadow
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const ctx = c.getContext('2d')!;
  const grd = ctx.createRadialGradient(64, 64, 8, 64, 64, 64);
  grd.addColorStop(0, 'rgba(0,0,0,0.85)');
  grd.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = grd;
  ctx.fillRect(0, 0, 128, 128);
  const shadow = new THREE.Mesh(new THREE.PlaneGeometry(L * 1.25, W * 1.6),
    new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthWrite: false }));
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.y = 0.012;
  car.add(shadow);
  // car x axis = forward -> three -z ; the rear axle sits ~1.42 m behind the centre
  car.rotation.y = Math.PI / 2;
  car.position.set(0, 0, -1.42);
  return car;
}

// ------------------------------------------------------------------ ribbons

function ribbonGeometry(xy: XY[], width: number, lift: number): { geo: THREE.BufferGeometry; len: number } | null {
  if (xy.length < 2) return null;
  const pts = xy.map(([x, y]) => ego3(x, y, lift));
  let total = 0;
  for (let i = 1; i < pts.length; i++) total += pts[i].distanceTo(pts[i - 1]);
  if (total < 0.4) return null;
  const curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal');
  const n = 64;
  const pos: number[] = [], uv: number[] = [], s: number[] = [], idx: number[] = [];
  let acc = 0;
  let prev = curve.getPoint(0);
  for (let i = 0; i <= n; i++) {
    const t = i / n;
    const p = curve.getPoint(t);
    acc += i ? p.distanceTo(prev) : 0;
    prev = p;
    const tan = curve.getTangent(t);
    const side = new THREE.Vector3(-tan.z, 0, tan.x).normalize().multiplyScalar(width / 2);
    pos.push(p.x - side.x, p.y, p.z - side.z, p.x + side.x, p.y, p.z + side.z);
    uv.push(t, 0, t, 1);
    s.push(acc, acc);
    if (i < n) idx.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 1, 2 * i + 3, 2 * i + 2);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geo.setAttribute('aS', new THREE.Float32BufferAttribute(s, 1));
  geo.setIndex(idx);
  return { geo, len: acc };
}

class Ribbon {
  readonly mesh: THREE.Mesh;
  private readonly mat: THREE.ShaderMaterial;
  constructor(a: string, b: string) {
    this.mat = new THREE.ShaderMaterial({
      vertexShader: RIBBON_VS, fragmentShader: RIBBON_FS, transparent: true, depthWrite: false,
      blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
      uniforms: { uA: { value: new THREE.Color(a) }, uB: { value: new THREE.Color(b) }, uTime: { value: 0 },
        uLen: { value: 1 }, uAlpha: { value: 1 } },
    });
    this.mesh = new THREE.Mesh(new THREE.BufferGeometry(), this.mat);
    this.mesh.renderOrder = 3;
  }
  set(xy: XY[] | null, width: number, alpha: number): void {
    this.mesh.geometry.dispose();
    const r = xy ? ribbonGeometry(xy, width, 0.04) : null;
    this.mesh.visible = !!r;
    if (!r) return;
    this.mesh.geometry = r.geo;
    this.mat.uniforms.uLen.value = r.len;
    this.mat.uniforms.uAlpha.value = alpha;
  }
  tick(t: number): void { this.mat.uniforms.uTime.value = t; }
}

// ------------------------------------------------------------------ scene

export class DriveScene {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(42, 1, 0.1, 1200);
  private readonly composer: EffectComposer;
  private readonly bloom: UnrealBloomPass;
  private readonly roadMat: THREE.ShaderMaterial;
  private readonly drivableTex: THREE.DataTexture;
  private readonly ribbons: Record<string, Ribbon> = {};
  private readonly candidates = new THREE.Group();
  private readonly dynamic: THREE.InstancedMesh;
  private readonly route: THREE.Points;
  private readonly clock = new THREE.Clock();
  private readonly env: Environment;
  private travel = 0;
  private speed = 0;
  private steerView = 0;
  private steerTarget = 0;
  private drag: { x: number; y: number; yaw: number; pitch: number } | null = null;
  private yaw = 0;
  private pitch = 0;
  private readonly ro: ResizeObserver;
  private raf = 0;

  constructor(private readonly host: HTMLElement, private readonly probe: Probe, modelIds: string[],
    initialEnv = 'aurora') {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.8;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    host.appendChild(this.renderer.domElement);

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.28;
    const key = new THREE.DirectionalLight(0xffc89a, 0.9);
    key.position.set(-30, 18, -60);
    this.scene.add(key, new THREE.HemisphereLight(0x8fb2ff, 0x0b0c10, 0.18));
    // sky, horizon ridges and the reflective plain: decorative only (environment.ts)
    this.env = new Environment(this.scene, key, initialEnv);

    const { rows, cols } = probe;
    this.drivableTex = new THREE.DataTexture(new Uint8Array(rows * cols), cols, rows, THREE.RedFormat);
    this.drivableTex.magFilter = THREE.LinearFilter;
    this.drivableTex.minFilter = THREE.LinearFilter;
    this.drivableTex.needsUpdate = true;
    this.roadMat = new THREE.ShaderMaterial({
      vertexShader: ROAD_VS, fragmentShader: ROAD_FS, transparent: true, depthWrite: false,
      uniforms: { uDrivable: { value: this.drivableTex }, uTravel: { value: 0 }, uFade: { value: 30 } },
    });
    const [x0, x1] = probe.x_range_m, [y0, y1] = probe.y_range_m;
    const road = new THREE.Mesh(new THREE.PlaneGeometry(y1 - y0, x1 - x0), this.roadMat);
    road.rotation.x = -Math.PI / 2;  // plane +y -> three -z (ego forward); uv v = 0 at the rear edge
    const c = ego3((x0 + x1) / 2, (y0 + y1) / 2);
    road.position.set(c.x, 0.005, c.z);
    road.renderOrder = 1;
    this.scene.add(road);

    for (const id of modelIds) {
      const [a, b] = MODEL_COLORS[id] ?? ['#3987e5', '#8a6cff'];
      this.ribbons[id] = new Ribbon(a, b);
      this.scene.add(this.ribbons[id].mesh);
    }
    this.scene.add(this.candidates);

    this.dynamic = new THREE.InstancedMesh(new THREE.BoxGeometry(0.9, 1.2, 0.9),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(2.2, 0.35, 0.3), transparent: true, opacity: 0.55 }),
      rows * cols);
    this.dynamic.count = 0;
    this.scene.add(this.dynamic);

    this.route = new THREE.Points(new THREE.BufferGeometry(),
      new THREE.PointsMaterial({ color: 0xcfe0ff, size: 0.22, transparent: true, opacity: 0.55 }));
    this.route.visible = false; // nav waypoints follow MetaDrive's reference lane, not the ego lane: not drawn
    this.scene.add(this.route);

    this.scene.add(buildEgoCar());

    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.55, 0.45, 0.88);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());

    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(host);
    this.resize();
    this.bindDrag();
    this.loop();
  }

  /** Show frame ``f`` for the given models (one or two). ``primary`` drives the drivable surface. */
  setFrame(f: DriveFrame, show: string[], primary: string): void {
    const { rows, cols } = this.probe;
    const m: ModelFrame | undefined = f.models[primary];
    if (m) {
      const src = decode(m.drivable, rows * cols);
      const dst = this.drivableTex.image.data as Uint8Array;
      for (let r = 0; r < rows; r++) dst.set(src.subarray((rows - 1 - r) * cols, (rows - r) * cols), r * cols);
      this.drivableTex.needsUpdate = true;
      this.steerTarget = m.action[0];
    }
    this.speed = f.speed_mps;
    for (const [id, rib] of Object.entries(this.ribbons)) {
      const mf = f.models[id];
      rib.set(show.includes(id) && mf ? mf.plan_xy : null, show.length > 1 ? 1.25 : 1.9, show.length > 1 ? 0.85 : 1);
    }
    this.setCandidates(show.length === 1 && m ? m : null);
    this.setDynamic(m ? decode(m.dynamic, rows * cols) : null);
    const pts = f.route_xy.map(([x, y]) => ego3(x, y, 0.05));
    this.route.geometry.dispose();
    this.route.geometry = new THREE.BufferGeometry().setFromPoints(pts);
  }

  private setCandidates(m: ModelFrame | null): void {
    for (const child of [...this.candidates.children]) {
      (child as THREE.Line).geometry.dispose();
      this.candidates.remove(child);
    }
    if (!m) return;
    const costs = m.candidates.map((c) => c.cost);
    const lo = Math.min(...costs), hi = Math.max(...costs);
    m.candidates.forEach((c, i) => {
      if (i === 0) return; // the chosen plan is the ribbon
      const q = hi > lo ? (c.cost - lo) / (hi - lo) : 0;
      const geo = new THREE.BufferGeometry().setFromPoints(c.xy.map(([x, y]) => ego3(x, y, 0.03)));
      const mat = new THREE.LineBasicMaterial({ color: new THREE.Color().setHSL(0.6 - q * 0.6, 0.6, 0.62),
        transparent: true, opacity: 0.38 - q * 0.2 });
      this.candidates.add(new THREE.Line(geo, mat));
    });
  }

  private setDynamic(cells: Uint8Array | null): void {
    const { rows, cols, cell_m } = this.probe;
    const [, x1] = this.probe.x_range_m, [, y1] = this.probe.y_range_m;
    let k = 0;
    const mtx = new THREE.Matrix4();
    if (cells) {
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
        if (!cells[r * cols + c]) continue;
        const p = ego3(x1 - (r + 0.5) * cell_m, y1 - (c + 0.5) * cell_m, 0.6);
        this.dynamic.setMatrixAt(k++, mtx.makeTranslation(p.x, p.y, p.z));
      }
    }
    this.dynamic.count = k;
    this.dynamic.instanceMatrix.needsUpdate = true;
  }

  private bindDrag(): void {
    const el = this.renderer.domElement;
    el.addEventListener('pointerdown', (e) => {
      this.drag = { x: e.clientX, y: e.clientY, yaw: this.yaw, pitch: this.pitch };
      el.setPointerCapture(e.pointerId);
    });
    el.addEventListener('pointermove', (e) => {
      if (!this.drag) return;
      this.yaw = this.drag.yaw - (e.clientX - this.drag.x) * 0.004;
      this.pitch = Math.max(-0.25, Math.min(0.6, this.drag.pitch + (e.clientY - this.drag.y) * 0.003));
    });
    const end = () => { this.drag = null; };
    el.addEventListener('pointerup', end);
    el.addEventListener('pointercancel', end);
    el.addEventListener('dblclick', () => { this.yaw = 0; this.pitch = 0; });
  }

  private resize(): void {
    const w = Math.max(1, this.host.clientWidth), h = Math.max(1, this.host.clientHeight);
    this.renderer.setSize(w, h, false);
    this.composer.setSize(w, h);
    this.bloom.resolution.set(w / 2, h / 2);
    this.camera.aspect = w / h;
    this.camera.fov = w / h < 1 ? 62 : 52;
    this.camera.updateProjectionMatrix();
  }

  private loop = (): void => {
    this.raf = requestAnimationFrame(this.loop);
    const dt = Math.min(this.clock.getDelta(), 0.1);
    const t = this.clock.elapsedTime;
    this.travel += this.speed * dt;
    this.roadMat.uniforms.uTravel.value = -this.travel;
    for (const r of Object.values(this.ribbons)) r.tick(t);
    this.env.tick(t, dt);
    this.steerView += (this.steerTarget - this.steerView) * Math.min(1, dt * 3);
    // chase camera: behind and above the car, a slight lean into the steering, user orbit on top
    const yaw = this.yaw + this.steerView * 0.08;
    const dist = 13.0, height = 5.2 + this.pitch * 9;
    this.camera.position.set(Math.sin(yaw) * dist, height, Math.cos(yaw) * dist - 1.4);
    this.camera.lookAt(0, 1.2, -30);
    this.composer.render();
  };

  setEnvironment(id: string): void { this.env.set(id); }

  dispose(): void {
    cancelAnimationFrame(this.raf);
    this.ro.disconnect();
    this.renderer.dispose();
  }
}
