// Main demo dashboard: CAMERA_GEOMETRY 3D scene, server-rendered virtual view, six-camera mosaic,
// BEV panels, playback and virtual-camera controls, performance and legend. The ORACLE_DEBUG tab
// is a separate component (oracleTab.ts) that is never mixed into these panels.

import { el, fmt, pct } from '../components/dom';
import { BEV_PANELS, BevPanels } from '../components/bevPanel';
import { Mosaic } from '../components/mosaic';
import { EgoScene } from '../scene/egoScene';
import { HttpError, StreamClient, getBytes, getJSON, parseBinaryHeader } from '../api/client';
import { parsePointsBin } from '../api/points';
import { OracleTab } from './oracleTab';
import { WorldModelTab } from './worldModelTab';
import type {
  CameraMode,
  FrameEvent,
  GeometryResponse,
  SceneResponse,
  StatusResponse,
  ViewEventMeta,
  ViewParams,
} from '../api/types';

const POINTS_MAX = 30000;
const IDENTITY_ROWS = [
  [1, 0, 0, 0],
  [0, 1, 0, 0],
  [0, 0, 1, 0],
  [0, 0, 0, 1],
];
const SLIDERS: Array<{ key: keyof ViewParams; label: string; min: number; max: number; step: number; unit: string }> = [
  { key: 'yaw_deg', label: 'Yaw', min: -180, max: 180, step: 1, unit: '°' },
  { key: 'pitch_deg', label: 'Pitch', min: 10, max: 80, step: 1, unit: '°' },
  { key: 'height_m', label: 'Height', min: 5, max: 9, step: 0.1, unit: 'm' },
  { key: 'follow_distance_m', label: 'Follow distance', min: 6, max: 25, step: 0.5, unit: 'm' },
  { key: 'fov_h_deg', label: 'FOV (server view only)', min: 30, max: 120, step: 1, unit: '°' },
];
const SPEEDS = [0.25, 0.5, 1, 2, 4];

type Refs = Record<string, HTMLElement>;

export class Dashboard {
  private status: StatusResponse | null = null;
  private scene: SceneResponse | null = null;
  private stream: StreamClient;
  private egoScene: EgoScene | null = null;
  private mosaic: Mosaic | null = null;
  private bev: BevPanels | null = null;
  private oracle: OracleTab | null = null;
  private wm: WorldModelTab | null = null;
  private r: Refs = {};
  private params: ViewParams = { yaw_deg: 0, pitch_deg: 35, height_m: 7, follow_distance_m: 12, fov_h_deg: 60 };
  private followEgo = true;
  private viewMode: CameraMode = 'CAMERA_GEOMETRY';
  private curEv: FrameEvent | null = null;
  private geom: GeometryResponse | null = null;
  private loading = false;
  private pending: FrameEvent | null = null;
  private viewMeta: ViewEventMeta | null = null;
  private lastViewSeq = -1;
  private playing = true;
  private connected = false;
  private viewTimer: number | null = null;
  private seekTimer: number | null = null;
  private drag: { x: number; y: number } | null = null;
  private tab: 'demo' | 'oracle' | 'wm' = 'demo';
  private fpsWindow = { frames: 0, t0: performance.now(), value: 0 };
  private frameMs = 0;
  private lastPipelineMs: number | null = null;
  private lastViewMs: number | null = null;
  private lastError = '';
  private sliderValues = new Map<string, HTMLInputElement>();
  private seekDragging = false;
  private frameLoads = 0;
  private frameLoadErrors = 0;

  constructor(private readonly root: HTMLElement) {
    this.stream = new StreamClient({
      onOpen: () => this.onWsOpen(),
      onClose: (reason) => this.onWsClose(reason),
      onText: (msg) => this.onText(msg),
      onBinary: (buf) => void this.onBinary(buf),
    });
  }

  async start(): Promise<void> {
    this.root.textContent = 'Loading…';
    try {
      this.status = await getJSON<StatusResponse>('/status');
      this.scene = await getJSON<SceneResponse>('/scene');
    } catch (err) {
      this.root.replaceChildren(el('div', { class: 'fatal' }, `Cannot reach the demo server: ${String(err)}`));
      return;
    }
    this.params = { ...this.status.default_view };
    this.viewMode = this.status.default_view_mode;
    this.build();
    this.oracle = new OracleTab(this.r.oracleRoot!, this.scene);
    this.stream.connect();
    window.setInterval(() => void this.pollStatus(), 2000);
    window.requestAnimationFrame(() => this.tick());
    if (location.hash.startsWith('#wm')) this.showTab('wm');
  }

  // ------------------------------------------------------------------ layout

  private build(): void {
    const sc = this.scene!;
    const sceneHost = el('div', { class: 'scene-host' });
    this.r.sceneHost = sceneHost;
    this.egoScene = new EgoScene(sceneHost);
    this.mosaic = new Mosaic(sc.camera_names);
    this.mosaic.setCalibration(sc.cameras);
    this.bev = new BevPanels();

    const tabDemo = el('button', { class: 'tab active', 'data-tab': 'demo', onclick: () => this.showTab('demo') }, 'Demo (camera-only)');
    const tabOracle = el('button', {
      class: 'tab tab-oracle',
      'data-tab': 'oracle',
      onclick: () => this.showTab('oracle'),
      title: 'Simulator ground truth. Not camera-only.',
    }, 'ORACLE_DEBUG');
    const tabWm = el('button', {
      class: 'tab tab-wm',
      'data-tab': 'wm',
      onclick: () => this.showTab('wm'),
      title: 'Offline world-model trace (P6): imagined occupancy and candidate plans. Not a live model.',
    }, 'World model (P6)');
    this.r.tabDemo = tabDemo;
    this.r.tabOracle = tabOracle;
    this.r.tabWm = tabWm;

    this.r.banner = el('div', { class: 'banner', role: 'status' });
    this.r.wsState = el('span', { class: 'pill pill-off', text: 'WS: connecting' });
    this.r.fps = el('span', { class: 'stat', text: '3D FPS —' });
    this.r.latency = el('span', { class: 'stat', text: 'server —' });

    const topbar = el('header', { class: 'topbar' },
      el('div', { class: 'brand' }, el('b', { text: 'OpenRealityView' }), el('span', { class: 'sub', text: ' camera-only surround-view demo' })),
      el('nav', { class: 'tabs' }, tabDemo, tabWm, tabOracle),
      el('div', { class: 'stats' }, this.r.fps, this.r.latency, this.r.wsState),
    );

    // Main 3D panel and server view panel.
    this.r.sceneOverlay = el('div', { class: 'scene-overlay', text: 'waiting for frame…' });
    sceneHost.appendChild(this.r.sceneOverlay);
    const scenePanel = el('section', { class: 'panel scene-panel' },
      el('div', { class: 'panel-head' },
        el('h2', { text: '3D · CAMERA_GEOMETRY' }),
        el('span', { class: 'hint', text: 'drag to orbit · points, BEV ground and predicted tracks only' }),
      ),
      sceneHost,
    );

    const viewCanvas = el('canvas', { class: 'view-canvas', width: 512, height: 288 });
    this.r.viewCanvas = viewCanvas;
    this.r.viewLabel = el('div', { class: 'view-label', text: '' });
    const mBtn = (mode: CameraMode, text: string) => el('button', {
      class: `seg ${mode === this.viewMode ? 'active' : ''}`,
      'data-mode': mode,
      onclick: () => this.setViewMode(mode),
    }, text);
    this.r.modeCam = mBtn('CAMERA_GEOMETRY', 'CAMERA_GEOMETRY');
    this.r.modeNeural = mBtn('NEURAL_UNTRAINED', 'NEURAL_UNTRAINED');
    const viewPanel = el('section', { class: 'panel view-panel' },
      el('div', { class: 'panel-head' },
        el('h2', { text: 'Server-rendered virtual view' }),
        el('div', { class: 'seg-group' }, this.r.modeCam, this.r.modeNeural),
      ),
      viewCanvas,
      this.r.viewLabel,
      el('div', { class: 'hint', text: 'Same virtual-camera parameters as the 3D panel. Re-rendered on the server after a 150 ms debounce.' }),
    );

    // Playback and virtual camera controls.
    this.r.playBtn = el('button', { class: 'btn', onclick: () => this.togglePlay() }, '⏸ Pause');
    const speedSel = el('select', { class: 'sel', onchange: (e: Event) => this.setSpeed(Number((e.target as HTMLSelectElement).value)) },
      ...SPEEDS.map((v) => el('option', { value: v, selected: v === 1 }, `${v}×`)));
    this.r.seek = el('input', {
      type: 'range', min: 0, max: Math.max(0, sc.frame_count - 1), step: 1, value: 0, class: 'seek',
      oninput: (e: Event) => this.onSeekInput(Number((e.target as HTMLInputElement).value)),
      onpointerdown: () => (this.seekDragging = true),
      onpointerup: () => (this.seekDragging = false),
    });
    this.r.frameInfo = el('div', { class: 'mono', text: '—' });
    const playback = el('section', { class: 'panel playback' },
      el('h2', { text: 'Playback' }),
      el('div', { class: 'row-inline' }, this.r.playBtn, speedSel, el('span', { class: 'hint', text: 'speed' })),
      this.r.seek,
      this.r.frameInfo,
    );

    const sliders = SLIDERS.map((sl) => {
      const input = el('input', {
        type: 'range', min: sl.min, max: sl.max, step: sl.step, value: this.params[sl.key],
        class: 'slider', 'aria-label': sl.label,
        oninput: (e: Event) => this.setParam(sl.key, Number((e.target as HTMLInputElement).value)),
      });
      this.sliderValues.set(sl.key, input);
      const val = el('span', { class: 'mono val', text: '' });
      this.r[`val_${sl.key}`] = val;
      return el('label', { class: 'slider-row' }, el('span', { class: 'slider-label', text: sl.label }), input, val);
    });
    this.r.follow = el('input', {
      type: 'checkbox', checked: true, onchange: (e: Event) => this.setFollow((e.target as HTMLInputElement).checked),
    });
    const vcam = el('section', { class: 'panel vcam' },
      el('h2', { text: 'Virtual camera' }),
      ...sliders,
      el('div', { class: 'row-inline' },
        el('label', { class: 'check' }, this.r.follow, ' Follow ego'),
        el('button', { class: 'btn', onclick: () => this.resetParams() }, 'Reset'),
      ),
      el('div', { class: 'hint', text: 'Drag on the 3D view to orbit (yaw/pitch). Follow off freezes the camera in the world.' }),
    );
    this.refreshSliderLabels();

    const mosaicPanel = el('section', { class: 'panel mosaic-panel' }, this.mosaic.root);
    const bevPanel = el('section', { class: 'panel bev-panel' },
      el('h2', { text: 'BEV layers (ego frame, front = top)' }), this.bev.root);

    const legend = el('section', { class: 'panel legend' },
      el('h2', { text: 'Legend · observed vs inferred vs unknown' }),
      el('div', { class: 'leg' }, el('span', { class: 'sw sw-drv' }), 'drivable evidence (green, observed this frame = opaque)'),
      el('div', { class: 'leg' }, el('span', { class: 'sw sw-occ' }), 'static obstacle evidence (red)'),
      el('div', { class: 'leg' }, el('span', { class: 'sw sw-dyn' }), 'current-frame dynamic evidence (blue, not accumulated)'),
      el('div', { class: 'leg' }, el('span', { class: 'sw sw-unk' }), 'unknown / never observed (translucent)'),
      el('div', { class: 'leg' }, el('span', { class: 'sw sw-trk' }), 'predicted track from cameras (orange box)'),
      el('div', { class: 'leg' }, el('span', { class: 'sw sw-ego' }), 'ego vehicle (cyan)'),
      el('div', { class: 'leg' }, el('span', { class: 'sw sw-pts' }), 'camera-derived 3D points (RGB from input images)'),
      el('div', { class: 'leg note' }, 'Oracle actors and teacher views are NOT drawn here. They live in the ORACLE_DEBUG tab.'),
    );

    this.r.tracks = el('div', { class: 'mono small', text: 'no geometry yet' });
    this.r.coverage = el('div', { class: 'mono small', text: '—' });
    this.r.notes = el('div', { class: 'mono small', text: '' });
    const tracksPanel = el('section', { class: 'panel tracks' },
      el('h2', { text: 'Predicted tracks · coverage' }), this.r.tracks, el('h2', { text: 'Coverage' }), this.r.coverage, this.r.notes);

    this.r.meta = el('div', { class: 'mono small' });
    const metaPanel = el('section', { class: 'panel meta' }, el('h2', { text: 'Scene metadata' }), this.r.meta);

    this.r.perf = el('div', { class: 'mono small' });
    const perfPanel = el('section', { class: 'panel perf' }, el('h2', { text: 'Performance & pipeline' }), this.r.perf);

    this.r.error = el('div', { class: 'error-line', text: '' });
    const demoRoot = el('main', { class: 'demo-root' },
      el('div', { class: 'grid-top' }, scenePanel, viewPanel),
      el('div', { class: 'grid-controls' }, playback, vcam),
      el('div', { class: 'grid-mid' }, mosaicPanel, bevPanel),
      el('div', { class: 'grid-bottom' }, legend, tracksPanel, metaPanel, perfPanel),
      this.r.error,
    );
    this.r.demoRoot = demoRoot;
    this.r.oracleRoot = el('main', { class: 'oracle-root', hidden: true });
    this.r.wmRoot = el('main', { class: 'wm-main', hidden: true });
    this.wm = new WorldModelTab(this.r.wmRoot);

    this.root.replaceChildren(topbar, this.r.banner!, demoRoot, this.r.oracleRoot, this.r.wmRoot);
    this.renderBanner();
    this.renderMeta();

    // Camera canvas and resize handling.
    const host = this.r_host();
    const sceneEl = this.egoScene!.domElement;
    sceneEl.addEventListener('pointerdown', (e) => {
      this.drag = { x: e.clientX, y: e.clientY };
      sceneEl.setPointerCapture(e.pointerId);
    });
    sceneEl.addEventListener('pointermove', (e) => {
      if (!this.drag) return;
      const dx = e.clientX - this.drag.x;
      const dy = e.clientY - this.drag.y;
      this.drag = { x: e.clientX, y: e.clientY };
      this.setParams({
        yaw_deg: clamp(this.params.yaw_deg - dx * 0.4, -180, 180),
        pitch_deg: clamp(this.params.pitch_deg + dy * 0.25, 10, 80),
      });
    });
    const endDrag = () => (this.drag = null);
    sceneEl.addEventListener('pointerup', endDrag);
    sceneEl.addEventListener('pointercancel', endDrag);
    new ResizeObserver(() => this.egoScene?.resize()).observe(host);
    this.egoScene!.resize();
  }

  private r_host(): HTMLElement {
    return this.r.sceneHost!;
  }

  private refreshSliderLabels(): void {
    for (const sl of SLIDERS) {
      const v = this.params[sl.key];
      const node = this.r[`val_${sl.key}`];
      if (node) node.textContent = `${Number(v).toFixed(sl.step < 1 ? 1 : 0)}${sl.unit}`;
      const input = this.sliderValues.get(sl.key);
      if (input && document.activeElement !== input) input.value = String(v);
    }
  }

  // ------------------------------------------------------------------ tabs

  private showTab(tab: 'demo' | 'oracle' | 'wm'): void {
    this.tab = tab;
    this.r.demoRoot!.hidden = tab !== 'demo';
    this.r.oracleRoot!.hidden = tab !== 'oracle';
    this.r.wmRoot!.hidden = tab !== 'wm';
    this.r.tabDemo!.classList.toggle('active', tab === 'demo');
    this.r.tabOracle!.classList.toggle('active', tab === 'oracle');
    this.r.tabWm!.classList.toggle('active', tab === 'wm');
    this.renderBanner();
    if (tab === 'oracle' && this.curEv) this.oracle?.show(this.curEv.index, this.curEv.frame_id);
    if (tab === 'wm') {
      // the offline trace does not need the live camera stream: pause it so the server does not run the pipeline
      if (this.playing) this.stream.send({ type: 'pause', ref: 'wm-pause' });
      void this.wm?.show();
    } else {
      this.wm?.hide();
    }
  }

  // ------------------------------------------------------------------ banner / meta

  private renderBanner(): void {
    const banner = this.r.banner!;
    if (this.tab === 'wm') {
      banner.className = 'banner banner-main';
      banner.replaceChildren(
        el('span', { class: 'badge badge-neural', text: 'WORLD MODEL (P6) · OFFLINE TRACE' }),
        el('span', { class: 'banner-text', text: ' open-loop replay of a checkpoint planner on recorded frames · the labels are in the tab below' }),
      );
      return;
    }
    if (this.tab === 'oracle') {
      banner.className = 'banner banner-oracle';
      banner.replaceChildren(
        el('span', { class: 'badge badge-oracle', text: 'ORACLE_DEBUG' }),
        el('span', { class: 'banner-text', text: ' NOT CAMERA-ONLY · simulator ground truth and teacher views · not an output of the camera pipeline' }),
      );
      return;
    }
    const synthetic = this.scene?.is_synthetic_fixture;
    const pipe = this.status?.pipeline;
    const badges: Node[] = [];
    if (synthetic) badges.push(el('span', { class: 'badge badge-synth', text: 'SYNTHETIC_FIXTURE' }));
    badges.push(el('span', { class: 'badge badge-cg', text: 'ACTIVE MODE: CAMERA_GEOMETRY' }));
    badges.push(el('span', { class: `badge ${this.viewMode === 'NEURAL_UNTRAINED' ? 'badge-neural' : 'badge-cg'}`,
      text: `VIEW PANEL: ${this.viewMode}` }));
    let text = synthetic
      ? ' procedural illustration generated by the simulator. Not real perception evidence.'
      : ' replayed dataset (camera inputs only).';
    if (pipe && pipe.state !== 'READY') text += `  CAMERA_GEOMETRY ${pipe.state}: ${pipe.reason ?? ''}`;
    if (this.viewMode === 'NEURAL_UNTRAINED') text += '  NEURAL_UNTRAINED = random weights: not learned, not predicted.';
    banner.className = 'banner banner-main';
    banner.replaceChildren(...badges, el('span', { class: 'banner-text', text }));
  }

  private renderMeta(): void {
    const sc = this.scene;
    const st = this.status;
    if (!sc || !st) return;
    const m = sc.metadata as Record<string, unknown>;
    const rows: Array<[string, string]> = [
      ['scene', sc.scene_id],
      ['source', `${st.source} · ${st.data ?? ''}`],
      ['label', sc.data_label],
      ['frames', String(sc.frame_count)],
      ['town / weather', `${String(m.town ?? '—')} / ${String(m.weather ?? '—')}`],
      ['lighting / split', `${String(m.lighting ?? '—')} / ${String(m.split ?? '—')}`],
      ['seed', String(m.seed ?? '—')],
      ['generator', String(m.generator ?? '—')],
      ['axes', sc.axis_convention],
      ['BEV grid', `${sc.bev_spec.rows}×${sc.bev_spec.cols} @ ${sc.bev_spec.resolution} m`],
    ];
    const calRows = sc.cameras.map((c) => `${c.name.padEnd(12)} ${c.calibration_status} ${c.width}×${c.height}`);
    this.r.meta!.replaceChildren(
      ...rows.map(([k, v]) => el('div', { class: 'kv' }, el('span', { class: 'k', text: k }), el('span', { class: 'v', text: v }))),
      el('div', { class: 'cal-list' }, ...calRows.map((t) => el('div', { class: 'mono', text: t }))),
    );
  }

  // ------------------------------------------------------------------ websocket

  private onWsOpen(): void {
    this.connected = true;
    this.setWsPill('connected', 'pill-ok');
    this.stream.send({ type: 'subscribe', binary: ['view'], ref: 'sub' });
    if (this.tab === 'wm') this.stream.send({ type: 'pause', ref: 'wm-pause' }); // opened on #wm before the socket was up
    this.stream.send({ type: 'mode', mode: this.viewMode, ref: 'mode' });
    this.stream.send({ type: 'view', mode: this.viewMode, view: this.params, ref: 'view0' });
  }

  private onWsClose(reason: string): void {
    this.connected = false;
    this.setWsPill(`disconnected (${reason}); retrying`, 'pill-off');
  }

  private setWsPill(text: string, cls: string): void {
    this.r.wsState!.className = `pill ${cls}`;
    this.r.wsState!.textContent = `WS: ${text}`;
  }

  private onText(msg: Record<string, unknown>): void {
    switch (msg.type) {
      case 'hello':
        break;
      case 'ack': {
        const state = (msg.state ?? {}) as Record<string, unknown>;
        if (typeof state.playing === 'boolean') this.setPlaying(state.playing);
        break;
      }
      case 'frame':
        this.onFrame(msg as unknown as FrameEvent);
        break;
      case 'view':
        this.viewMeta = msg as unknown as ViewEventMeta;
        break;
      case 'error': {
        this.lastError = `${String(msg.code)}: ${String(msg.message ?? '')}`;
        this.r.error!.textContent = `server: ${this.lastError}`;
        if (msg.code === 'view_unavailable' || msg.code === 'pipeline_unavailable') {
          this.r.viewLabel!.replaceChildren(
            el('span', { class: 'badge badge-off', text: 'VIEW UNAVAILABLE' }),
            el('div', { class: 'warn-red', text: `${this.viewMode}: ${String(msg.message ?? '')}` }),
          );
        }
        break;
      }
      default:
        break;
    }
  }

  private async onBinary(buf: ArrayBuffer): Promise<void> {
    const h = parseBinaryHeader(buf);
    if (!h || h.kind !== 1) return;
    const meta = this.viewMeta;
    if (!meta || meta.seq !== h.seq || h.seq <= this.lastViewSeq) return;
    this.viewMeta = null;
    this.lastViewSeq = h.seq;
    try {
      const bmp = await createImageBitmap(new Blob([h.payload], { type: 'image/jpeg' }));
      const c = this.r.viewCanvas as HTMLCanvasElement;
      c.getContext('2d')?.drawImage(bmp, 0, 0, c.width, c.height);
      bmp.close();
      this.lastViewMs = meta.latency_ms;
      this.r.viewLabel!.replaceChildren(
        el('span', { class: `badge ${meta.mode === 'NEURAL_UNTRAINED' ? 'badge-neural' : 'badge-cg'}`, text: meta.mode }),
        el('span', { class: 'mono small', text: ` frame ${meta.frame_id} · server render ${meta.latency_ms.toFixed(1)} ms` }),
        meta.mode === 'NEURAL_UNTRAINED'
          ? el('div', { class: 'warn', text: 'Random untrained weights. Not a learned renderer and not evidence of the scene. Not predicted.' })
          : el('div', { class: 'hint', text: 'Camera-derived z-buffer render. Holes = no camera evidence.' }),
      );
    } catch {
      /* corrupt frame: ignore, next view fixes it */
    }
  }

  // ------------------------------------------------------------------ playback

  private togglePlay(): void {
    this.stream.send({ type: this.playing ? 'pause' : 'play', ref: 'playpause' });
  }

  private setPlaying(p: boolean): void {
    this.playing = p;
    this.r.playBtn!.textContent = p ? '⏸ Pause' : '▶ Play';
  }

  private setSpeed(v: number): void {
    this.stream.send({ type: 'speed', value: v, ref: 'speed' });
  }

  private onSeekInput(index: number): void {
    if (this.seekTimer !== null) window.clearTimeout(this.seekTimer);
    this.seekTimer = window.setTimeout(() => this.stream.send({ type: 'seek', index, ref: 'seek' }), 80);
  }

  // ------------------------------------------------------------------ view parameters

  private setParam(key: keyof ViewParams, v: number): void {
    this.setParams({ [key]: v } as Partial<ViewParams>);
  }

  private setParams(patch: Partial<ViewParams>): void {
    this.params = { ...this.params, ...patch };
    this.refreshSliderLabels();
    if (this.viewTimer !== null) window.clearTimeout(this.viewTimer);
    this.viewTimer = window.setTimeout(() => this.sendView(), 150);
  }

  private resetParams(): void {
    this.params = { ...this.status!.default_view };
    this.refreshSliderLabels();
    this.sendView();
  }

  private sendView(): void {
    this.stream.send({ type: 'view', mode: this.viewMode, view: this.params, ref: 'view' });
  }

  private setFollow(on: boolean): void {
    this.followEgo = on;
    if (on) this.egoScene?.releaseAnchor();
  }

  private setViewMode(mode: CameraMode): void {
    this.viewMode = mode;
    this.r.modeCam!.classList.toggle('active', mode === 'CAMERA_GEOMETRY');
    this.r.modeNeural!.classList.toggle('active', mode === 'NEURAL_UNTRAINED');
    this.renderBanner();
    this.stream.send({ type: 'mode', mode, ref: 'mode' });
    this.sendView();
  }

  // ------------------------------------------------------------------ frames

  private onFrame(ev: FrameEvent): void {
    this.curEv = ev;
    this.lastPipelineMs = typeof ev.timings_ms.server_pipeline_ms === 'number' ? ev.timings_ms.server_pipeline_ms : null;
    if (!this.seekDragging) (this.r.seek as HTMLInputElement).value = String(ev.index);
    this.r.frameInfo!.textContent =
      `index ${ev.index}/${ev.frame_count - 1} · frame_id ${ev.frame_id} · t=${ev.sim_time_s.toFixed(2)} s · ` +
      `dropped frame events ${ev.dropped_frame_events}`;
    this.r.sceneOverlay!.textContent = `frame ${ev.frame_id} · t=${ev.sim_time_s.toFixed(2)} s · CAMERA_GEOMETRY`;
    this.mosaic?.update(ev);
    if (this.tab === 'oracle') this.oracle?.show(ev.index, ev.frame_id);
    this.requestFrameData(ev);
    this.renderPerf();
  }

  /** Latest-wins loader: at most one in-flight load; a newer frame replaces any queued one. */
  private requestFrameData(ev: FrameEvent): void {
    if (this.loading) {
      this.pending = ev;
      return;
    }
    void this.loadFrameData(ev);
  }

  private async loadFrameData(ev: FrameEvent): Promise<void> {
    this.loading = true;
    this.frameLoads += 1;
    const i = ev.index;
    try {
      const [geomR, ptsR, compR, ...bevR] = await Promise.allSettled([
        getJSON<GeometryResponse>(`/frames/${i}/geometry.json`),
        getBytes(`/frames/${i}/points.bin?max_points=${POINTS_MAX}`),
        getBytes(`/frames/${i}/bev.png?layer=composite`),
        ...BEV_PANELS.map((p) => getBytes(`/frames/${i}/bev.png?layer=${p.layer}`)),
      ]);
      const current = this.curEv?.index === i;
      if (current) {
        if (geomR.status === 'fulfilled') {
          this.geom = geomR.value;
          this.applyGeometry(geomR.value);
        } else {
          this.geom = null;
          const reason = geomR.reason instanceof HttpError ? geomR.reason.body.slice(0, 180) : String(geomR.reason);
          this.r.tracks!.textContent = `CAMERA_GEOMETRY unavailable: ${reason}`;
          this.r.error!.textContent = `CAMERA_GEOMETRY unavailable for frame ${i}`;
          this.egoScene?.setTracks([]);
          this.egoScene?.setPoints({ n: 0, frameId: ev.frame_id, nTotal: 0, xyz: new Float32Array(0), rgb: new Uint8Array(0), kind: new Uint8Array(0) });
        }
        if (ptsR.status === 'fulfilled') {
          this.egoScene?.setPoints(parsePointsBin(ptsR.value.data));
        }
        const extent = this.scene!.bev_spec;
        if (compR.status === 'fulfilled') {
          const bmp = await createImageBitmap(new Blob([compR.value.data], { type: 'image/png' }));
          this.egoScene?.setGround(bmp, extent);
        } else {
          this.egoScene?.setGround(null, extent);
        }
        bevR.forEach((res, k) => {
          if (res.status === 'fulfilled') {
            const layer = BEV_PANELS[k].layer;
            void createImageBitmap(new Blob([res.value.data], { type: 'image/png' })).then((bmp) => this.bev?.draw(layer, bmp));
          }
        });
      }
      const failed = [geomR, ptsR, compR, ...bevR].filter((x) => x.status === 'rejected').length;
      if (failed) this.frameLoadErrors += failed;
    } finally {
      this.loading = false;
      const next = this.pending;
      this.pending = null;
      if (next && next.index !== i) void this.loadFrameData(next);
    }
  }

  private applyGeometry(g: GeometryResponse): void {
    this.egoScene?.setTracks(g.tracks);
    const trk = g.tracks.length
      ? g.tracks.map((t) => `#${t.track_id} ${t.is_dynamic ? 'dyn' : 'static'} conf ${t.confidence.toFixed(2)} ` +
        `at (${t.center_ego.map((v) => v.toFixed(1)).join(', ')}) cams ${t.source_cameras.join(',') || '—'}`).join('\n')
      : 'no predicted tracks in this frame';
    this.r.tracks!.textContent = trk;
    const c = g.coverage;
    this.r.coverage!.textContent =
      `observed ${pct(c.observed_ratio)} · visible ${pct(c.visible_ratio)} · unknown ${pct(c.unknown_ratio)} · drivable ${pct(c.drivable_ratio)}`;
    this.r.notes!.textContent = `depth: ${g.depth_source}\nnotes: ${g.notes.join('; ') || '—'}`;
    const total = Object.values(g.timings_ms).reduce((a, b) => a + b, 0);
    this.lastPipelineMs = Number.isFinite(total) && total > 0 ? total : this.lastPipelineMs;
  }

  // ------------------------------------------------------------------ render loop

  private tick(): void {
    const now = performance.now();
    this.fpsWindow.frames += 1;
    if (now - this.fpsWindow.t0 >= 1000) {
      this.fpsWindow.value = (this.fpsWindow.frames * 1000) / (now - this.fpsWindow.t0);
      this.fpsWindow.frames = 0;
      this.fpsWindow.t0 = now;
      this.r.fps!.textContent = `3D FPS ${this.fpsWindow.value.toFixed(0)}`;
    }
    if (this.egoScene && this.tab === 'demo') {
      const t0 = performance.now();
      const rows = this.geom ? this.geom.T_world_ego : IDENTITY_ROWS;
      this.egoScene.update(rows, this.params, this.followEgo);
      this.egoScene.render();
      this.frameMs = performance.now() - t0;
    }
    window.requestAnimationFrame(() => this.tick());
  }

  // ------------------------------------------------------------------ status polling

  private async pollStatus(): Promise<void> {
    try {
      this.status = await getJSON<StatusResponse>('/status');
      this.renderBanner();
      this.renderPerf();
    } catch {
      /* server restarting: the WS reconnect loop will recover */
    }
  }

  private renderPerf(): void {
    const s = this.status;
    if (!s) return;
    this.r.latency!.textContent = `server pipeline ${fmt(this.lastPipelineMs, 1)} ms · view ${fmt(this.lastViewMs, 1)} ms`;
    const lines = [
      `pipeline: ${s.pipeline.name} · ${s.pipeline.state}${s.pipeline.reason ? ' · ' + s.pipeline.reason : ''}`,
      `pipeline per-frame p50/p95: ${fmt(s.pipeline.per_frame_ms_p50)} / ${fmt(s.pipeline.per_frame_ms_p95)} ms (server, CPU)`,
      `frames precomputed: ${s.measurements.frames_ready}/${s.frame_count} (${s.measurements.precompute_state})`,
      `view render p50/p95: ${fmt(s.measurements.view_render_ms_p50)} / ${fmt(s.measurements.view_render_ms_p95)} ms`,
      `ws delivered fps (5 s): ${s.ws.delivered_fps_last_5s} · dropped frame events (server total): ${s.ws.frame_events_dropped}`,
      `ws binary dropped: ${s.ws.binary_dropped} · connections: ${s.ws.connections}`,
      `3D client frame time: ${this.frameMs.toFixed(2)} ms (rAF FPS in header)`,
      `frame loads ok/errors: ${this.frameLoads}/${this.frameLoadErrors}`,
      `renderer: neural=${s.renderer.neural_backend ?? 'not used yet'} · virtual camera=${s.renderer.virtual_camera_impl ?? '—'}`,
      `contract ${s.contract_version} · schema ${s.schema_version} · server ${s.server_version}`,
    ];
    this.r.perf!.replaceChildren(...lines.map((t) => el('div', { class: 'mono', text: t })));
    this.r.wsState!.className = `pill ${this.connected ? 'pill-ok' : 'pill-off'}`;
    this.renderBanner();
  }
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}
