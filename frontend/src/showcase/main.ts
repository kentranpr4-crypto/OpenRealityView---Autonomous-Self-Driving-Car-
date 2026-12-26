// JEPA Drive showcase: one page that presents the P6 world-model project end to end, from exported run data
// (scripts/p6_export_showcase.py -> /showcase/data). Labels follow AGENTS.md rule 3: the drive view is an
// OPEN_LOOP_REPLAY of recorded frames, the model output is NEURAL_PREDICTED, trajectories are KINEMATIC_APPROX.

import './showcase.css';
import { DriveScene, MODEL_COLORS } from './driveScene';
import { ENV_PRESETS } from './environment';
import { SERIES, closedLoopTable, lambdaChart, rankingChart, sensitivityChart } from './charts';
import type { ClosedLoopGroup, DriveFrame, SceneData, Showcase, Variant } from './types';

const DATA = 'showcase/data';
type Mode = 'compare' | string;

function h<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
const pad6 = (n: number) => String(n).padStart(6, '0');
const camUrl = (scene: string, fid: number, cam: string) => `${DATA}/cams/${scene}/${pad6(fid)}_${cam}.jpg`;

// ------------------------------------------------------------------ hero drive view

class DriveView {
  readonly root = h('section', 'sc-hero');
  private readonly stage = h('div', 'sc-stage');
  private readonly scene: DriveScene;
  private readonly speedNum = h('div', 'sc-speed-num', '0');
  private readonly thrBars: Record<string, HTMLElement> = {};
  private readonly steerDial = h('div', 'sc-steer-dial');
  private readonly steerVal = h('div', 'sc-steer-val');
  private readonly pip = h('img', 'sc-pip-img') as HTMLImageElement;
  private readonly sideCams: Record<string, HTMLImageElement> = {};
  private readonly scrub = h('input', 'sc-scrub') as HTMLInputElement;
  private readonly timeLabel = h('span', 'sc-time');
  private readonly playBtn = h('button', 'sc-play');
  private readonly readouts = h('div', 'sc-readouts');
  private readonly modeBtns: Record<string, HTMLButtonElement> = {};
  private mode: Mode = 'compare';
  private sceneIdx = 0;
  private readonly sceneBtns: HTMLButtonElement[] = [];
  private envId = DriveView.savedEnv();
  private readonly envBtns: Record<string, HTMLButtonElement> = {};
  private index = 0;
  private playing = true;
  private timer = 0;

  constructor(private readonly data: Showcase) {
    const d = data.drive;
    this.root.id = 'drive';
    this.root.appendChild(this.stage);
    this.scene = new DriveScene(this.stage, d.probe, d.variants.map((v) => v.id), this.envId);
    const top = h('div', 'sc-topcenter');
    top.append(this.buildModeSwitch(d.variants), this.buildSceneSwitch(d.scenes));
    this.root.append(this.buildTopLeft(), top, this.buildCams(d.cameras), this.buildDock());
    this.setScene(0);
    this.setPlaying(true);
  }

  private buildTopLeft(): HTMLElement {
    const box = h('div', 'sc-cluster glass');
    const sp = h('div', 'sc-speed');
    sp.append(this.speedNum, h('div', 'sc-speed-unit', 'km/h'));
    const sub = h('div', 'sc-cluster-sub');
    sub.append(h('span', 'sc-gear', 'D'), h('span', 'sc-cluster-note', 'recorded ego speed'));
    const thr = h('div', 'sc-thr');
    thr.appendChild(h('div', 'sc-thr-title', 'Planner command · throttle / brake'));
    for (const v of this.data.drive.variants) {
      const row = h('div', 'sc-thr-row');
      const track = h('div', 'sc-thr-track');
      track.appendChild(h('i', 'sc-thr-zero'));
      const bar = h('i', 'sc-thr-bar');
      bar.style.background = MODEL_COLORS[v.id]?.[0] ?? '#3987e5';
      track.appendChild(bar);
      this.thrBars[v.id] = row;
      row.append(h('span', 'sc-thr-name', v.name), track, h('span', 'sc-thr-num'));
      thr.appendChild(row);
    }
    const steer = h('div', 'sc-steer');
    this.steerDial.innerHTML = '<svg viewBox="0 0 40 40"><circle cx="20" cy="20" r="16" /><path d="M5 22 h30 M20 22 v14" /></svg>';
    steer.append(this.steerDial, this.steerVal);
    box.append(sp, sub, thr, steer);
    return box;
  }

  private buildModeSwitch(vs: Variant[]): HTMLElement {
    const seg = h('div', 'sc-seg glass');
    const opts: [Mode, string][] = [['compare', 'Compare'], ...vs.map((v) => [v.id, v.name] as [Mode, string])];
    for (const [id, label] of opts) {
      const b = h('button', 'sc-seg-btn', label);
      if (id !== 'compare') {
        const dot = h('i', 'sc-dot');
        dot.style.background = MODEL_COLORS[id]?.[0] ?? '#3987e5';
        b.prepend(dot);
      }
      b.addEventListener('click', () => { this.mode = id; this.render(); });
      this.modeBtns[id] = b;
      seg.appendChild(b);
    }
    return seg;
  }

  private get sc(): SceneData { return this.data.drive.scenes[this.sceneIdx]; }

  private buildSceneSwitch(scenes: SceneData[]): HTMLElement {
    const box = h('div', 'sc-scenes glass');
    box.appendChild(h('span', 'sc-scenes-label', 'Scene'));
    scenes.forEach((s, i) => {
      const n = s.scene_id.replace(/^p6_/, '').replace(/_0*(\d+)$/, ' $1');
      const b = h('button', 'sc-scene-btn', n);
      b.title = `${s.scene_id}: ${s.summary.duration_s.toFixed(0)} s, mean recorded speed `
        + `${(s.summary.speed_mean_mps * 3.6).toFixed(0)} km/h`;
      b.addEventListener('click', () => this.setScene(i));
      this.sceneBtns.push(b);
      box.appendChild(b);
    });
    return box;
  }

  private setScene(i: number): void {
    this.sceneIdx = i;
    this.sceneBtns.forEach((b, k) => b.classList.toggle('on', k === i));
    this.scrub.max = String(this.sc.frames.length - 1);
    for (const f of this.sc.frames) new Image().src = camUrl(this.sc.scene_id, f.frame_id, 'front'); // warm the cache
    this.go(0);
  }

  private buildCams(cams: string[]): HTMLElement {
    const box = h('div', 'sc-cams');
    const pipWrap = h('figure', 'sc-pip glass');
    pipWrap.append(this.pip, h('figcaption', '', 'front camera · model input'));
    const grid = h('div', 'sc-camgrid');
    for (const c of cams.filter((c) => c !== 'front')) {
      const img = h('img') as HTMLImageElement;
      img.alt = c;
      this.sideCams[c] = img;
      const fig = h('figure', 'glass');
      fig.append(img, h('figcaption', '', c.replace('_', ' ')));
      grid.appendChild(fig);
    }
    const toggle = h('button', 'sc-chip-btn', 'All 6 cameras');
    toggle.addEventListener('click', () => { box.classList.toggle('all'); });
    box.append(pipWrap, grid, toggle);
    return box;
  }

  buildCaption(): HTMLElement {
    const c = h('section', 'sc-intro');
    c.append(h('div', 'sc-eyebrow', 'Action-conditioned JEPA world model · 6 surround cameras · CEM planner'),
      h('h1', '', 'What the world model wants to do, frame by frame.'),
      h('p', '', 'Two trained world models replay the same 12 s of validation maps. The ribbon is the plan '
        + 'the planner picks from its imagined futures; faint lines are the runner-up candidates; the road surface is '
        + 'the drivable area the model imagines one step ahead.'));
    return c;
  }

  private buildDock(): HTMLElement {
    const dock = h('div', 'sc-dock glass');
    this.playBtn.addEventListener('click', () => this.setPlaying(!this.playing));
    this.scrub.type = 'range';
    this.scrub.min = '0';
    this.scrub.addEventListener('input', () => { this.setPlaying(false); this.go(Number(this.scrub.value)); });
    const labels = h('div', 'sc-labels');
    const lab = this.data.drive.variants[0].labels;
    for (const t of [lab.render_mode, `${lab.view_mode} · ${lab.checkpoint_label_effective ?? lab.checkpoint_label}`,
      `${lab.trajectory_model} trajectories`, lab.data_label]) labels.appendChild(h('span', '', String(t)));
    labels.appendChild(h('span', 'muted', 'The planner sees recorded frames; its actions are not executed.'));
    const row = h('div', 'sc-dock-row');
    row.append(this.playBtn, this.scrub, this.timeLabel, this.buildEnvSwitch());
    dock.append(row, this.readouts, labels);
    window.addEventListener('keydown', (e) => {
      if (e.target instanceof HTMLInputElement && e.target.type !== 'range') return;
      if (e.code === 'Space') { e.preventDefault(); this.setPlaying(!this.playing); }
      if (e.code === 'ArrowRight') { this.setPlaying(false); this.go(this.index + 1); }
      if (e.code === 'ArrowLeft') { this.setPlaying(false); this.go(this.index - 1); }
    });
    return dock;
  }

  /** Backdrop presets (decorative sky and horizon only; the road and plans are unchanged). */
  private buildEnvSwitch(): HTMLElement {
    const box = h('div', 'sc-env');
    for (const p of ENV_PRESETS) {
      const b = h('button', 'sc-env-btn', p.label);
      b.addEventListener('click', () => {
        this.envId = p.id;
        this.scene.setEnvironment(p.id);
        try { localStorage.setItem('sc-env', p.id); } catch { /* storage unavailable: keep the choice in memory */ }
        for (const [id, x] of Object.entries(this.envBtns)) x.classList.toggle('on', id === p.id);
      });
      b.classList.toggle('on', p.id === this.envId);
      this.envBtns[p.id] = b;
      box.appendChild(b);
    }
    return box;
  }

  private static savedEnv(): string {
    try {
      const v = localStorage.getItem('sc-env');
      if (v && ENV_PRESETS.some((p) => p.id === v)) return v;
    } catch { /* storage unavailable */ }
    return ENV_PRESETS[0].id;
  }

  private setPlaying(on: boolean): void {
    this.playing = on;
    this.playBtn.innerHTML = on
      ? '<svg viewBox="0 0 20 20"><rect x="5" y="4" width="3.2" height="12" rx="1"/><rect x="11.8" y="4" width="3.2" height="12" rx="1"/></svg>'
      : '<svg viewBox="0 0 20 20"><path d="M6 4 L16 10 L6 16 Z"/></svg>';
    this.playBtn.setAttribute('aria-label', on ? 'Pause' : 'Play');
    window.clearInterval(this.timer);
    if (on) this.timer = window.setInterval(() => this.go((this.index + 1) % this.sc.frames.length),
      this.data.drive.dt_s * 1000);
  }

  private go(i: number): void {
    const n = this.sc.frames.length;
    this.index = Math.max(0, Math.min(n - 1, i));
    this.render();
  }

  private render(): void {
    const d = this.data.drive;
    const frames = this.sc.frames;
    const f: DriveFrame = frames[this.index];
    const ids = d.variants.map((v) => v.id);
    const show = this.mode === 'compare' ? ids : [this.mode];
    const primary = show.includes('navfix') ? 'navfix' : show[0];
    this.scene.setFrame(f, show, primary);
    for (const [id, b] of Object.entries(this.modeBtns)) b.classList.toggle('on', id === this.mode);
    this.speedNum.textContent = String(Math.round(f.speed_mps * 3.6));
    for (const v of d.variants) {
      const row = this.thrBars[v.id];
      const a = f.models[v.id]?.action[1] ?? 0;
      row.classList.toggle('dim', !show.includes(v.id));
      const bar = row.querySelector('.sc-thr-bar') as HTMLElement;
      bar.style.left = a >= 0 ? '50%' : `${50 + a * 50}%`;
      bar.style.width = `${Math.abs(a) * 50}%`;
      (row.querySelector('.sc-thr-num') as HTMLElement).textContent = `${a >= 0 ? '+' : '−'}${Math.abs(a).toFixed(2)}`;
    }
    const steer = f.models[primary]?.action[0] ?? 0;
    this.steerDial.style.transform = `rotate(${-steer * 120}deg)`;
    this.steerVal.textContent = `steer ${steer >= 0 ? 'L' : 'R'} ${Math.abs(steer).toFixed(2)}`;
    this.pip.src = camUrl(this.sc.scene_id, f.frame_id, 'front');
    for (const [c, img] of Object.entries(this.sideCams)) img.src = camUrl(this.sc.scene_id, f.frame_id, c);
    this.scrub.value = String(this.index);
    this.scrub.style.setProperty('--p', `${(this.index / Math.max(1, frames.length - 1)) * 100}%`);
    this.timeLabel.textContent = `t ${f.t.toFixed(1)} s · frame ${this.index + 1}/${frames.length}`;
    this.readouts.replaceChildren(...show.map((id) => {
      const m = f.models[id];
      const v = d.variants.find((x) => x.id === id)!;
      const r = h('div', 'sc-readout');
      const name = h('span', 'sc-readout-name');
      const dot = h('i', 'sc-dot');
      dot.style.background = MODEL_COLORS[id]?.[0] ?? '#3987e5';
      name.append(dot, document.createTextNode(v.name));
      const kv = (k: string, val: string) => { const s = h('span', 'kv'); s.append(h('b', '', val), h('em', '', k)); return s; };
      const reach = m.plan_xy[m.plan_xy.length - 1];
      r.append(name, kv('plan reach', `${Math.hypot(reach[0], reach[1]).toFixed(1)} m`),
        kv('imagined progress', m.terms.progress.toFixed(2)), kv('P(collision) max', m.p_collision_max.toFixed(3)),
        kv('P(off-road) max', m.p_offroad_max.toFixed(3)));
      return r;
    }));
  }
}

// ------------------------------------------------------------------ sections

function section(id: string, eyebrow: string, title: string, lead?: string): HTMLElement {
  const s = h('section', 'sc-section');
  s.id = id;
  const head = h('header', 'sc-section-head');
  head.append(h('div', 'sc-eyebrow', eyebrow), h('h2', '', title));
  if (lead) head.appendChild(h('p', 'sc-lead', lead));
  s.appendChild(head);
  return s;
}

function kpi(value: string, label: string, note: string, color?: string): HTMLElement {
  const k = h('div', 'sc-kpi glass');
  const v = h('div', 'sc-kpi-v', value);
  if (color) v.style.setProperty('--accent', color);
  k.append(v, h('div', 'sc-kpi-l', label), h('div', 'sc-kpi-n', note));
  return k;
}

function results(data: Showcase): HTMLElement {
  const s = section('results', 'Version 1, closed-loop evaluation · MetaDrive',
    'Behaviour cloning drives. The world-model planner does not, yet.',
    'Route completion and incidents per policy. Bars are the median route completion over episodes; hover a row for '
    + 'the mean, the distance and the exact seeds. Every number is read from the episode files.');
  const groups = data.closed_loop.groups;
  const find = (gid: string, pred: (n: string) => boolean) => groups.find((g) => g.id === gid)?.rows.find((r) => pred(r.name));
  const bcVal = find('val_fix', (n) => n === 'BC');
  const wmTest = find('test_box', (n) => /pre-registered/.test(n));
  const best = groups.find((g) => g.id === 'val_fix')?.rows.filter((r) => r.policy === 'wm')
    .sort((a, b) => b.rc_median - a.rc_median)[0];
  const budget = data.studies.gpu_budget;
  const tiles = h('div', 'sc-kpis');
  if (bcVal) tiles.appendChild(kpi(bcVal.rc_median.toFixed(2), 'BC route completion', `validation maps, n=${bcVal.n}, ${Math.round(bcVal.collision * 100)}% collisions`, SERIES.bc));
  if (wmTest) tiles.appendChild(kpi(wmTest.rc_median.toFixed(3), 'Pre-registered WM', `test maps, n=${wmTest.n}: it brakes and stands still`, SERIES.orig));
  if (best) tiles.appendChild(kpi(best.rc_median.toFixed(2), 'Best WM variant', `${best.name}, n=${best.n}, ${Math.round((best.collision + best.offroad) * 100)}% incidents`, SERIES.navfix));
  if (budget) tiles.appendChild(kpi(`${budget.used_h.toFixed(1)} h`, 'GPU time, rented RTX 4090', `training + evaluation, of a ${budget.cap_h.toFixed(0)} h approved cap`));
  s.appendChild(tiles);
  const legend = h('div', 'sc-legend');
  for (const [c, t] of [[SERIES.bc, 'BC / LAW (imitation)'], [SERIES.orig, 'World model, pre-registered'],
    [SERIES.navfix, 'World model, nav-fix variants'], [SERIES.ref, 'References']] as const) {
    const i = h('span');
    const sw = h('i', 'sc-swatch');
    sw.style.background = c;
    i.append(sw, document.createTextNode(t));
    legend.appendChild(i);
  }
  s.appendChild(legend);
  const merged: ClosedLoopGroup[] = [];
  for (const g of groups) {
    const prev = merged.find((x) => x.id === g.id.replace('_nosafety', ''));
    if (prev && g.id.endsWith('_nosafety')) prev.rows.push(...g.rows); else merged.push({ ...g, rows: [...g.rows] });
  }
  for (const g of merged) {
    if (!g.rows.length) continue;
    const card = h('div', 'sc-card glass');
    card.append(h('h3', '', g.title), closedLoopTable(g.rows));
    s.appendChild(card);
  }
  return s;
}

function versions(data: Showcase): HTMLElement | null {
  const v = data.versions;
  if (!v) return null;
  const pct = (x: number) => `${Math.round(x * 100)}%`;
  const { wm, bc } = v.v2_drive;
  const [c3, c4] = [v.calls.wm_v3_s0, v.calls.wm_v4_s0];
  const s = section('versions', 'Versions 2 to 4', 'It learned to see its own danger. It still fears a safe brake.',
    'Version 2 was driven. After it, a model first had to rank real choices: keep the course, brake hard, brake gently. The car really '
    + 'did each of them in the simulator, so the right order is known. Versions 3 and 4 missed the mark and were stopped before a driving test.');
  const tiles = h('div', 'sc-kpis');
  tiles.append(kpi(pct(wm.incident), 'v2: maps with an incident', `imitation ${pct(bc.incident)}, ${wm.n} validation maps`, SERIES.navfix),
    kpi(v.same_drives.wm_v4_s0.auroc.toFixed(3), 'v4: ranking score', `${v.need.toFixed(2)} needed, ${v.drives} incident drives on unseen maps`, SERIES.navfix),
    kpi(`${c4.danger_seen}/${c4.dangers}`, 'v4: own dangers seen', `v3 saw ${c3.danger_seen} of ${c3.dangers}`, SERIES.bc),
    kpi(`${c4.false_alarms}/${c4.safe_brakes}`, 'v4: safe brakes called unsafe', `v3 did so in ${c3.false_alarms} of ${c3.safe_brakes}`, SERIES.orig));
  s.appendChild(tiles);
  const grid = h('div', 'sc-grid2');
  const a = h('div', 'sc-card glass');
  a.append(h('h3', '', `Ranking dangerous and safe choices, the same ${v.drives} drives (95% interval)`), rankingChart(v),
    h('p', 'sc-note', `The comparison favours v4, because these drives are v3's own failures. In its own check, on other drives, v3 had ${v.v3_own_gate.toFixed(3)}.`));
  const b = h('div', 'sc-card glass');
  b.append(h('h3', '', 'What changed, and what was found'));
  const list = h('dl', 'sc-versions');
  for (const [t, d] of [
    ['v2', 'Speed leak removed, five cost heads, a behaviour prior, training past an incident. It drives, but expects a crash from hard braking that is in fact safe.'],
    ['v3', '2,017 "what if" branches added. Right on known maps, guessing in the states a planner drives into.'],
    ['v4', '899 branches from the planner\'s own incidents. Sees most of its dangers, still overrates the risk of braking.'],
    ['Probe', 'Optical flow and a longer image history: no gain. Neither was built into the model.']]) {
    list.append(h('dt', '', t), h('dd', '', d));
  }
  b.appendChild(list);
  grid.append(a, b);
  s.appendChild(grid);
  return s;
}

function diagnosis(data: Showcase): HTMLElement {
  const s = section('diagnosis', 'Diagnosis of version 1', 'Why the planner brakes, then why it floors it.',
    'The planner ranks constant plans by the progress its cost head predicts. The pre-registered model was trained '
    + 'with the logged future nav vector, which contains the ego speed after each step. Given that speed, more '
    + 'throttle means less progress in the data (coefficient −0.125); given only the speed before the step, the sign '
    + 'is positive (+0.099). Holding the current nav fixed in training, as the planner does, flips the curve back.');
  const grid = h('div', 'sc-grid2');
  const a = h('div', 'sc-card glass');
  a.append(h('h3', '', 'Predicted progress vs. throttle (200 validation states, 10-step plans)'),
    sensitivityChart(data.studies.throttle_sensitivity),
    h('p', 'sc-note', 'After the fix the direction is right, but every candidate now floors the throttle: the collision '
      + 'head peaks at P = 0.022 right before real crashes, and only 0.4% of validation windows hold the throttle above 0.8 '
      + 'for 10 steps, so the planner optimises where the model has barely seen data.'));
  grid.appendChild(a);
  const sw = data.studies.lambda_sweep;
  if (sw) {
    const b = h('div', 'sc-card glass');
    b.append(h('h3', '', 'SIGReg weight λ: latent rank vs. prediction error (3000-step sweep)'), lambdaChart(sw),
      h('p', 'sc-note', `The pre-registered rule (highest rank) picked λ = ${sw.rule_choice}; λ = ${sw.chosen} was used `
        + 'after seeing ~3× lower relative error, before any closed-loop result. Without SIGReg the latent collapses '
        + '(std 0.10 vs 0.98).'));
    grid.appendChild(b);
  }
  s.appendChild(grid);
  return s;
}

function architecture(): HTMLElement {
  const s = section('architecture', 'Architecture', 'From six cameras to one action, through imagined futures.');
  const card = h('div', 'sc-card glass sc-arch');
  const blocks: [string, string, string][] = [
    ['6 cameras', '256×144 surround rig', 'in'],
    ['DINOv2-S (frozen)', '2×4 pooled tokens / cam → 48 × 384', 'enc'],
    ['Projector', '384 → 128, SIGReg on the latent', 'enc'],
    ['JEPA predictor', '4-layer transformer, history 2, action + nav conditioned', 'wm'],
    ['Imagined rollout', '10 steps × 0.2 s, 128 candidates (v1: 256) × 6 CEM iterations', 'wm'],
    ['Cost heads', 'collision · off-road · progress, five heads from v2 on  (+ BEV occupancy probe, detached)', 'wm'],
    ['Action', 'steer, throttle/brake — first step of the best plan', 'out'],
  ];
  const flow = h('div', 'sc-flow');
  blocks.forEach(([t, d, k], i) => {
    const b = h('div', `sc-node ${k}`);
    b.append(h('div', 'sc-node-t', t), h('div', 'sc-node-d', d));
    flow.appendChild(b);
    if (i < blocks.length - 1) flow.appendChild(h('div', 'sc-arrow'));
  });
  const base = h('div', 'sc-baselines');
  for (const [t, d] of [['BC', 'same frozen tokens → attention pooling → MLP → action'],
    ['LAW-style', 'BC + auxiliary next-latent prediction (2 layers)'],
    ['TD-MPC2-style', 'stop-grad target, value head by TD(0), terminal γᴴ·V in the planner']]) {
    const b = h('div', 'sc-base');
    b.append(h('b', '', t), h('span', '', d));
    base.appendChild(b);
  }
  card.append(flow, h('h3', '', 'Baselines, each in its own package'), base);
  s.appendChild(card);
  return s;
}

function journey(): HTMLElement {
  const s = section('journey', 'Engineering log', 'What happened, in order.');
  const steps: [string, string][] = [
    ['Data', '1 070 MetaDrive scenes from a privileged expert, rendered on the laptop iGPU; manifests and sha256 checked on the GPU box.'],
    ['Training', '25 gated stages on a rented RTX 4090: λ sweep, 3 training seeds, data scaling, LAW and TD-MPC2-style baselines. A DataLoader fork deadlock was fixed by spawning workers over shared memory.'],
    ['Test', 'Pre-registered world model on 10 held-out maps: route completion 0.008. It brakes on every frame.'],
    ['Leak found', 'Sensitivity test: braking scores higher than throttle. Cause: training fed the future nav (ego speed) to the predictor and heads; the planner cannot know it.'],
    ['Nav-fix', 'Retrained with the current nav held fixed. The car moves, then floors the throttle into traffic and off the road on 10/10 validation maps.'],
    ['Limits', 'BC prior and a 10-step training horizon do not save it. Collision head is near-blind: only 0.2% of its training labels were positive (the camera tokens do show vehicles ahead, AUROC 0.98).'],
    ['Version 2', 'Windows past an incident, dense-traffic data, five cost heads, a behaviour prior. It passes the offline test and still has incidents on 40% of 30 maps.'],
    ['What if', 'Recorded drives are replayed exactly and the car really brakes. It avoids 11 of 11 incidents; the model had expected a crash.'],
    ['Versions 3 and 4', 'Trained on such branches, then on branches of the planner\'s own incidents. The ranking score rises, but stays below the mark, so neither was driven in a test.'],
  ];
  const list = h('ol', 'sc-timeline');
  steps.forEach(([t, d], i) => {
    const li = h('li', 'glass');
    li.append(h('span', 'sc-step', String(i + 1).padStart(2, '0')), h('b', '', t), h('p', '', d));
    list.appendChild(li);
  });
  s.appendChild(list);
  return s;
}

function nav(): HTMLElement {
  const n = h('nav', 'sc-nav');
  const brand = h('a', 'sc-brand');
  brand.href = '#drive';
  brand.append(h('span', 'sc-mark'), h('b', '', 'JEPA Drive'), h('span', 'muted', 'OpenRealityView'));
  const links = h('div', 'sc-links');
  for (const [id, t] of [['drive', 'Drive'], ['versions', 'Versions'], ['results', 'Version 1'], ['diagnosis', 'Diagnosis'],
    ['architecture', 'Architecture'], ['journey', 'Log']]) {
    const a = h('a', '', t);
    a.href = `#${id}`;
    links.appendChild(a);
  }
  n.append(brand, links);
  return n;
}

async function main(): Promise<void> {
  const app = document.getElementById('showcase')!;
  let data: Showcase;
  try {
    const r = await fetch(`${DATA}/showcase.json`, { cache: 'no-cache' });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    data = await r.json();
  } catch (e) {
    app.appendChild(h('pre', 'sc-error', `Could not load ${DATA}/showcase.json (${String(e)}).\n`
      + 'Run: .venv/bin/python scripts/p6_export_showcase.py && (cd frontend && npm run build)'));
    return;
  }
  const foot = h('footer', 'sc-foot');
  foot.append(h('p', '', `Data exported ${data.created_utc} from the run artifacts. Scenes `
    + `${data.drive.scenes.map((s) => s.scene_id).join(', ')}. `
    + 'Simulator: MetaDrive 0.4.3. Not a production driving system; not affiliated with any vehicle maker.'));
  const drive = new DriveView(data);
  app.append(nav(), drive.root, drive.buildCaption(), ...[versions(data)].filter((x): x is HTMLElement => x !== null), results(data), diagnosis(data), architecture(), journey(), foot);
}

void main();
