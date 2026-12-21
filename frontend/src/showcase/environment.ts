// Decorative surroundings for the drive view: sky (with animated aurora and stars), a ring of snowy mountains on the
// horizon, and a reflective plain beyond the road. None of it is data: the road surface, plans and candidates drawn
// by DriveScene are the only model output, and nothing here sits on the road.

import * as THREE from 'three';

export interface EnvPreset {
  id: string;
  label: string;
  zenith: [number, number, number];
  horizon: [number, number, number];
  glowCol: [number, number, number];
  glow: number;
  stars: number;
  aurora: number;
  milky: number;
  snow: [number, number, number]; // lit snow colour on the peaks
  key: number; // key light colour (hex) for the car
}

export const ENV_PRESETS: EnvPreset[] = [
  { id: 'aurora', label: 'Aurora', zenith: [0.002, 0.005, 0.014], horizon: [0.012, 0.03, 0.05],
    glowCol: [0.1, 0.55, 0.42], glow: 0.18, stars: 1.0, aurora: 1.0, milky: 0.25, snow: [0.16, 0.26, 0.34], key: 0x9fe8d0 },
  { id: 'dusk', label: 'Dusk', zenith: [0.02, 0.028, 0.06], horizon: [0.08, 0.07, 0.14],
    glowCol: [0.95, 0.42, 0.14], glow: 0.55, stars: 0.15, aurora: 0.0, milky: 0.0, snow: [0.42, 0.28, 0.3], key: 0xffc89a },
  { id: 'night', label: 'Starry night', zenith: [0.002, 0.003, 0.009], horizon: [0.014, 0.018, 0.034],
    glowCol: [0.25, 0.22, 0.45], glow: 0.12, stars: 1.3, aurora: 0.0, milky: 0.8, snow: [0.1, 0.12, 0.18], key: 0xb8c4ff },
  { id: 'bluehour', label: 'Blue hour', zenith: [0.025, 0.05, 0.12], horizon: [0.16, 0.18, 0.28],
    glowCol: [0.9, 0.55, 0.35], glow: 0.32, stars: 0.05, aurora: 0.0, milky: 0.0, snow: [0.45, 0.5, 0.62], key: 0xd6e2ff },
];

// ------------------------------------------------------------------ shared GLSL

const COMMON = /* glsl */ `
uniform vec3 uZenith;
uniform vec3 uHorizon;
uniform vec3 uGlowCol;
uniform float uGlow;
uniform float uStars;
uniform float uAurora;
uniform float uMilky;
uniform float uTime;
float hash1(float n) { return fract(sin(n) * 43758.5453123); }
float hash2(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123); }
float hash3(vec3 p) { return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453123); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash2(i), hash2(i + vec2(1, 0)), u.x), mix(hash2(i + vec2(0, 1)), hash2(i + vec2(1, 1)), u.x), u.y);
}
float fbm(vec2 p) {
  float v = 0.0, a = 0.5;
  for (int i = 0; i < 4; i++) { v += a * noise(p); p *= 2.03; a *= 0.5; }
  return v;
}
vec3 aurora(vec3 dir) {
  float h = dir.y;
  if (h <= 0.0 || uAurora <= 0.0) return vec3(0.0);
  float az = atan(dir.x, -dir.z);                       // 0 = straight ahead
  vec3 acc = vec3(0.0);
  for (int i = 0; i < 3; i++) {
    float fi = float(i);
    float base = 0.07 + 0.045 * fi + 0.05 * sin(az * 1.6 + uTime * 0.05 + fi * 1.9)
               + 0.05 * (fbm(vec2(az * 2.5 + fi * 7.0, uTime * 0.035)) - 0.5);
    float above = h - base;
    float shape = above > 0.0 ? exp(-above * (7.0 - 1.5 * fi)) : exp(above * 70.0);
    float rays = 0.35 + 0.65 * pow(noise(vec2(az * 26.0 + uTime * (0.18 + 0.06 * fi), fi * 3.7)), 1.3)
               * (0.7 + 0.3 * noise(vec2(az * 90.0, fi + uTime * 0.1)));
    float fold = 0.5 + 0.5 * sin(az * 9.0 + uTime * 0.15 + fi * 4.0 + fbm(vec2(az * 3.0, uTime * 0.07)) * 4.0);
    float mask = smoothstep(-0.35, 0.65, sin(az * 1.1 + fi * 2.3 + uTime * 0.02));
    vec3 green = vec3(0.10, 1.00, 0.55);
    vec3 pink = vec3(0.95, 0.22, 0.65);
    vec3 col = mix(green, pink, smoothstep(0.02, 0.3, above) * (0.55 + 0.45 * fi / 2.0));
    acc += col * shape * rays * (0.55 + 0.45 * fold) * mask * (1.0 - 0.25 * fi);
  }
  return acc * uAurora * 1.25;
}
vec3 skyColor(vec3 dir, bool withStars) {
  float h = dir.y;
  float az = atan(dir.x, -dir.z);
  vec3 col = mix(uHorizon, uZenith, smoothstep(0.0, 0.55, max(h, 0.0)));
  float hz = max(h, 0.0);
  col += uGlowCol * uGlow * exp(-pow(hz * 14.0, 1.25)) * (0.55 + 0.45 * cos(az));
  col += uGlowCol * uGlow * 0.6 * exp(-hz * 70.0) * (0.6 + 0.4 * cos(az));
  if (withStars && h > 0.0) {
    if (uMilky > 0.0) {
      vec3 n = normalize(vec3(0.35, 0.55, 0.76));
      float band = exp(-pow(dot(dir, n) / 0.18, 2.0));
      col += vec3(0.55, 0.6, 0.8) * band * (0.35 + 0.65 * fbm(dir.xz * 9.0 + dir.y * 4.0)) * 0.06 * uMilky;
    }
    if (uStars > 0.0) {
      vec3 d = dir * 260.0;
      vec3 cell = floor(d);
      float r = hash3(cell);
      float s = smoothstep(0.42, 0.0, length(fract(d) - 0.5)) * step(0.982, r);
      float tw = 0.55 + 0.45 * sin(uTime * (1.5 + r * 3.0) + r * 60.0);
      col += vec3(0.9, 0.95, 1.0) * s * tw * uStars * (0.5 + 1.5 * hash1(r * 91.0)) * smoothstep(0.0, 0.12, h);
    }
  }
  col += aurora(dir);
  return col;
}`;

const SKY_VS = /* glsl */ `
varying vec3 vDir;
void main() { vDir = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
const SKY_FS = COMMON + /* glsl */ `
varying vec3 vDir;
void main() {
  vec3 d = normalize(vDir);
  vec3 col = skyColor(d, true);
  col = mix(col, uHorizon * 0.25, smoothstep(0.0, -0.08, d.y));
  gl_FragColor = vec4(col, 1.0);
}`;

const WORLD_VS = /* glsl */ `
varying vec3 vWorld;
varying float vH;
attribute float aH;
void main() {
  vH = aH;
  vec4 w = modelMatrix * vec4(position, 1.0);
  vWorld = w.xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
}`;

// Snowy ridges: dark rock, snow on the upper slopes in gullies, a rim lit by the sky, haze toward the horizon colour.
const MOUNTAIN_FS = COMMON + /* glsl */ `
uniform vec3 uSnow;
uniform float uHaze;
uniform float uMirror;
varying vec3 vWorld;
varying float vH;
void main() {
  float az = atan(vWorld.x, -vWorld.z);
  float y = abs(vWorld.y);
  float gully = fbm(vec2(az * 140.0, y * 0.05)) * 0.6 + fbm(vec2(az * 40.0, y * 0.02)) * 0.4;
  float snow = smoothstep(0.58, 0.9, vH + (gully - 0.5) * 0.55);
  vec3 rock = vec3(0.005, 0.006, 0.009);
  vec3 lit = uSnow * (0.3 + 0.7 * gully) + aurora(normalize(vec3(vWorld.x, 60.0, vWorld.z))) * 0.1;
  vec3 col = mix(rock, lit, snow);
  col += uGlowCol * uGlow * 0.35 * smoothstep(0.86, 1.0, vH) * (0.5 + 0.5 * cos(az));
  col = mix(col, uHorizon * 0.9 + uGlowCol * uGlow * 0.15, uHaze * (1.0 - vH * 0.4));
  if (uMirror > 0.5) {
    float ripple = noise(vec2(az * 220.0, vWorld.y * 0.6 + uTime * 0.4));
    col *= 0.38 * (0.75 + 0.5 * ripple);
  }
  gl_FragColor = vec4(col, 1.0);
}`;

// Glassy plain: mirrors the sky at grazing angles (Fresnel), almost black under the car.
const GROUND_FS = COMMON + /* glsl */ `
varying vec3 vWorld;
void main() {
  vec3 v = normalize(vWorld - cameraPosition);
  vec2 rip = vec2(noise(vWorld.xz * 0.15 + uTime * 0.05), noise(vWorld.zx * 0.15 - uTime * 0.04)) - 0.5;
  vec3 r = normalize(reflect(v, normalize(vec3(rip.x * 0.04, 1.0, rip.y * 0.04))));
  float fres = pow(1.0 - max(dot(-v, vec3(0.0, 1.0, 0.0)), 0.0), 5.0);
  float dist = length(vWorld.xz);
  float far = smoothstep(35.0, 160.0, dist);                          // dark foreground, mirror toward the horizon
  vec3 col = vec3(0.005, 0.006, 0.009) + skyColor(r, true) * (0.01 + 0.7 * fres * far);
  float alpha = mix(1.0, 0.45, smoothstep(60.0, 260.0, dist) * fres);  // let the mirrored ridges show far out
  gl_FragColor = vec4(col, alpha);
}`;

function ridgeHeight(az: number, seed: number, scale: number): number {
  // a few octaves of sines in azimuth: deterministic, no texture needed
  let h = 0;
  for (let k = 1; k <= 6; k++) {
    const f = 1.7 * k * k + seed;
    const ridge = 1 - Math.abs(Math.sin(az * f + seed * 3.1 + 0.6 * Math.sin(az * f * 0.41 + k))); // sharp crests
    h += (ridge * ridge) / (k * 0.85);
  }
  const valley = 0.35 + 0.65 * Math.min(1, Math.abs(az) / 1.0); // keep the view ahead open, peaks to the sides
  return scale * valley * (0.12 + h * 0.36);
}

function ridgeGeometry(radius: number, scale: number, seed: number): THREE.BufferGeometry {
  const n = 720;
  const pos: number[] = [], hh: number[] = [], idx: number[] = [];
  for (let i = 0; i <= n; i++) {
    const az = -Math.PI + (2 * Math.PI * i) / n;
    const top = ridgeHeight(az, seed, scale);
    const x = Math.sin(az) * radius, z = -Math.cos(az) * radius;
    pos.push(x, -1, z, x, top, z);
    hh.push(0, 1);
    if (i < n) idx.push(2 * i, 2 * i + 2, 2 * i + 1, 2 * i + 1, 2 * i + 2, 2 * i + 3);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('aH', new THREE.Float32BufferAttribute(hh, 1));
  g.setIndex(idx);
  return g;
}

// ------------------------------------------------------------------ environment

export class Environment {
  private readonly uniforms = {
    uZenith: { value: new THREE.Vector3() }, uHorizon: { value: new THREE.Vector3() },
    uGlowCol: { value: new THREE.Vector3() }, uGlow: { value: 0 }, uStars: { value: 0 }, uAurora: { value: 0 },
    uMilky: { value: 0 }, uTime: { value: 0 }, uSnow: { value: new THREE.Vector3() },
  };
  private target: EnvPreset;
  private readonly key: THREE.DirectionalLight;

  constructor(scene: THREE.Scene, key: THREE.DirectionalLight, initial: string) {
    this.key = key;
    this.target = ENV_PRESETS.find((p) => p.id === initial) ?? ENV_PRESETS[0];
    this.snap(this.target);
    const u = this.uniforms;
    const sky = new THREE.Mesh(new THREE.SphereGeometry(450, 64, 32), new THREE.ShaderMaterial({
      vertexShader: SKY_VS, fragmentShader: SKY_FS, side: THREE.BackSide, depthWrite: false, uniforms: u }));
    sky.renderOrder = -10;
    scene.add(sky);
    const ridges: [number, number, number, number][] = [[400, 150, 1.3, 0.5], [280, 70, 4.7, 0.18]]; // r, scale, seed, haze
    for (const [r, s, seed, haze] of ridges) {
      const geo = ridgeGeometry(r, s, seed);
      for (const mirror of [0, 1]) {
        const m = new THREE.Mesh(geo, new THREE.ShaderMaterial({
          vertexShader: WORLD_VS, fragmentShader: MOUNTAIN_FS, side: THREE.DoubleSide,
          uniforms: { ...u, uHaze: { value: haze }, uMirror: { value: mirror } } }));
        if (mirror) { m.scale.y = -1; m.position.y = -0.04; }
        m.renderOrder = -5;
        scene.add(m);
      }
    }
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(900, 900), new THREE.ShaderMaterial({
      vertexShader: WORLD_VS.replace('attribute float aH;', '').replace('vH = aH;', 'vH = 0.0;'),
      fragmentShader: GROUND_FS, transparent: true, depthWrite: false, uniforms: u }));
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = -0.03;
    ground.renderOrder = 0;
    scene.add(ground);
  }

  set(id: string): void { this.target = ENV_PRESETS.find((p) => p.id === id) ?? this.target; }

  private snap(p: EnvPreset): void {
    const u = this.uniforms;
    u.uZenith.value.set(...p.zenith); u.uHorizon.value.set(...p.horizon); u.uGlowCol.value.set(...p.glowCol);
    u.uSnow.value.set(...p.snow);
    u.uGlow.value = p.glow; u.uStars.value = p.stars; u.uAurora.value = p.aurora; u.uMilky.value = p.milky;
    this.key.color.setHex(p.key);
  }

  /** Ease every parameter toward the selected preset (about 1.5 s) and advance the animation clock. */
  tick(t: number, dt: number): void {
    const u = this.uniforms, p = this.target, k = 1 - Math.exp(-dt * 2.5);
    u.uTime.value = t;
    u.uZenith.value.lerp(new THREE.Vector3(...p.zenith), k);
    u.uHorizon.value.lerp(new THREE.Vector3(...p.horizon), k);
    u.uGlowCol.value.lerp(new THREE.Vector3(...p.glowCol), k);
    u.uSnow.value.lerp(new THREE.Vector3(...p.snow), k);
    u.uGlow.value += (p.glow - u.uGlow.value) * k;
    u.uStars.value += (p.stars - u.uStars.value) * k;
    u.uAurora.value += (p.aurora - u.uAurora.value) * k;
    u.uMilky.value += (p.milky - u.uMilky.value) * k;
    this.key.color.lerp(new THREE.Color(p.key), k);
  }
}
