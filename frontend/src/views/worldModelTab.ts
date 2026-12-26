// World-model tab (P6, "Reality View looks into the world model's mind").
// Source: an OFFLINE trace of one checkpoint's planner, replayed open-loop on recorded camera frames
// (scripts/p6_make_wm_trace.py, served under /api/v1/wm). Labels shown here come from the trace itself:
// view_mode (NEURAL_UNTRAINED | NEURAL_PREDICTED), OPEN_LOOP_REPLAY, KINEMATIC_APPROX trajectories, SIMULATOR_METADRIVE.
// This tab uses no oracle endpoint, and the ORACLE_DEBUG tab is never mixed in.
import './worldModel.css';
import { el } from '../components/dom';
import { HttpError, getBytes, getJSON } from '../api/client';
import { WM_CAMERA_NAMES_FALLBACK, parseOccupancy } from '../api/wmTypes';
import type { WmFrame, WmOccupancy, WmStatus } from '../api/wmTypes';
import { WmOverlay } from '../scene/wmOverlay';

const SPEEDS = [0.5, 1, 2];
/** MetaDrive DefaultVehicle max steering in degrees (metadrive/component/pg_space.py:241). KINEMATIC_APPROX scale. */
const STEER_MAX_DEG = 40;

function describeSteer(s: number): string {
  if (Math.abs(s) < 0.05) return 'straight';
  return s > 0 ? 'left' : 'right';
}

function describeThrottle(t: number): string {
  if (Math.abs(t) < 0.05) return 'coast';
  return t > 0 ? 'throttle' : 'brake';
}

function fmtCost(v: number): string {
  if (!Number.isFinite(v)) return '—';
  return Math.abs(v) >= 100 ? v.toFixed(1) : v.toFixed(3);
}

export class WorldModelTab {
  private status: WmStatus | null = null;
  private statusError: string | null = null;
  private overlay: WmOverlay | null = null;
  private index = 0;
  private loading = false;
  private pending: number | null = null;
  private playing = false;
  private speed = 1;
  private playTimer: number | null = null;
  private rafId: number | null = null;
  private visible = false;
  private loadErrors = 0;
  private readonly resizeObs: ResizeObserver;

  private readonly banner: HTMLElement;
  private readonly bannerLine: HTMLElement;
  private readonly warnBar: HTMLElement;
  private readonly host: HTMLElement;
  private readonly costRange: HTMLElement;
  private readonly camGrid: HTMLElement;
  private readonly seek: HTMLInputElement;
  private readonly playBtn: HTMLButtonElement;
  private readonly speedSel: HTMLSelectElement;
  private readonly horizonSel: HTMLSelectElement;
  private readonly chkCand: HTMLInputElement;
  private readonly chkOcc: HTMLInputElement;
  private readonly chkDrv: HTMLInputElement;
  private readonly frameInfo: HTMLElement;
  private readonly chosenBox: HTMLElement;
  private readonly bestBox: HTMLElement;
  private readonly tableBody: HTMLTableSectionElement;
  private readonly verifyLine: HTMLElement;
  private readonly camImgs = new Map<string, HTMLImageElement>();

  /** ``root`` is the dashboard's container for this tab; the dashboard controls its visibility. */
  constructor(root: HTMLElement) {
    this.banner = el('div', { class: 'banner banner-main wm-banner', role: 'status' });
    this.bannerLine = el('div', { class: 'wm-banner-line', text: 'Loading the world-model trace…' });
    this.warnBar = el('div', { class: 'wm-warn', role: 'alert' });
    this.warnBar.hidden = true;
    this.host = el('div', { class: 'wm-3d' });
    this.costRange = el('span', { class: 'mono small', text: '—' });
    this.chkCand = el('input', { type: 'checkbox', onchange: () => this.applyOptions() });
    this.chkCand.checked = true;
    this.chkOcc = el('input', { type: 'checkbox', onchange: () => this.applyOptions() });
    this.chkOcc.checked = true;
    this.chkDrv = el('input', { type: 'checkbox', onchange: () => this.applyOptions() });
    this.horizonSel = el('select', { class: 'sel', onchange: () => this.applyOptions() },
      el('option', { value: 'all', text: 'all steps' }));
    this.camGrid = el('div', { class: 'wm-cams' });
    this.seek = el('input', {
      type: 'range', min: 0, max: 0, step: 1, value: 0, class: 'seek',
      oninput: (e: Event) => this.onSeek(Number((e.target as HTMLInputElement).value)),
    });
    this.playBtn = el('button', { class: 'btn', onclick: () => this.togglePlay(), text: '▶ Play' });
    this.speedSel = el('select', { class: 'sel', onchange: (e: Event) => this.setSpeed(Number((e.target as HTMLSelectElement).value)) },
      ...SPEEDS.map((v) => el('option', { value: v, selected: v === 1, text: `${v}×` })));
    this.frameInfo = el('div', { class: 'mono small', text: '—' });
    this.chosenBox = el('div', { class: 'mono small wm-chosen', text: '—' });
    this.bestBox = el('div', { class: 'mono small wm-best-box', text: '—' });
    this.verifyLine = el('div', { class: 'hint wm-verify', text: '—' });
    this.tableBody = el('tbody');

    const legend = el('div', { class: 'wm-legend' },
      el('span', { class: 'wm-grad' }), el('span', { class: 'hint', text: ' candidate cost low → high ' }), this.costRange,
      el('span', { class: 'wm-sw wm-sw-chosen' }), el('span', { class: 'hint', text: 'chosen plan' }),
      el('span', { class: 'wm-sw wm-sw-static' }), el('span', { class: 'hint', text: 'static (imagined)' }),
      el('span', { class: 'wm-sw wm-sw-dyn' }), el('span', { class: 'hint', text: 'dynamic (imagined)' }),
      el('span', { class: 'hint', text: 'opacity fades from t+0.2 s to the last step' }),
    );

    root.replaceChildren(
      this.banner,
      this.warnBar,
      el('div', { class: 'wm-root' },
        el('div', { class: 'wm-grid' },
          el('section', { class: 'panel wm-scene-panel' },
            el('div', { class: 'panel-head' },
              el('h2', { text: 'Imagined occupancy · candidate plans · chosen plan (ego frame)' }),
              el('span', { class: 'hint', text: 'drag to orbit · wheel to zoom' })),
            this.host,
            legend,
            el('div', { class: 'row-inline wm-toggles' },
              el('label', { class: 'check' }, this.chkCand, ' candidate plans'),
              el('label', { class: 'check' }, this.chkOcc, ' imagined occupancy'),
              el('label', { class: 'check' }, this.chkDrv, ' drivable P>0.5 (t+0.2 s)'),
              el('span', { class: 'hint', text: 'horizon step' }), this.horizonSel,
            ),
          ),
          el('section', { class: 'panel wm-cams-panel' },
            el('div', { class: 'panel-head' }, el('h2', { text: 'Six cameras (replayed frame, inference inputs)' })),
            this.camGrid,
          ),
        ),
        el('div', { class: 'wm-grid' },
          el('section', { class: 'panel wm-playback' },
            el('h2', { text: 'Playback' }),
            el('div', { class: 'row-inline' }, this.playBtn, this.speedSel, el('span', { class: 'hint', text: 'speed (1× = trace dt)' })),
            this.seek,
            this.frameInfo,
          ),
          el('section', { class: 'panel wm-details' },
            el('h2', { text: 'Planner output for this frame' }),
            this.chosenBox,
            this.bestBox,
            this.verifyLine,
          ),
        ),
        el('section', { class: 'panel wm-table-panel' },
          el('h2', { text: 'Candidate action sequences (lower cost = better)' }),
          el('table', { class: 'wm-table' },
            el('thead', {}, el('tr', {},
              el('th', { text: 'rank' }), el('th', { text: 'total' }), el('th', { text: 'collision' }),
              el('th', { text: 'off-road' }), el('th', { text: 'progress' }), el('th', { text: 'smooth' }),
              el('th', { text: 'max P(col)' }), el('th', { text: 'max P(off)' }), el('th', { text: 'chosen' }))),
            this.tableBody,
          ),
          el('div', { class: 'hint', text: 'Terms are discounted sums over the horizon. progress is a reward, so it enters the cost negatively. ' +
            'Trajectories are KINEMATIC_APPROX: a bicycle model applied to the actions, not a model prediction of motion.' }),
        ),
      ),
      el('div', { class: 'wm-foot hint', text: 'OPEN_LOOP_REPLAY: the planner sees recorded frames and its actions are not executed. ' +
        'SIMULATOR_METADRIVE: synthetic simulator data, not real driving. No oracle input is used on this tab.' }),
    );
    this.resizeObs = new ResizeObserver(() => this.overlay?.resize());
    this.resizeObs.observe(this.host);
  }

  // ------------------------------------------------------------------ lifecycle

  /** Called when the tab becomes visible. Loads the trace status once, then the current frame. */
  async show(): Promise<void> {
    this.visible = true;
    if (!this.status && !this.statusError) {
      this.applyHash();
      await this.loadStatus();
    }
    if (!this.visible) return;
    if (!this.overlay && this.status) {
      this.overlay = new WmOverlay(this.host);
      this.overlay.setProbe(this.status.probe);
      this.overlay.resize();
      this.applyOptions();
    }
    this.startRenderLoop();
    if (this.status) {
      this.index = Math.max(0, Math.min(this.status.frame_count - 1, this.index));
      this.seek.value = String(this.index);
      this.requestFrame(this.index);
    }
  }

  /** Deep link: ``#wm?frame=N&drv=1`` opens frame N (trace index) and shows the drivable layer. Read once. */
  private applyHash(): void {
    const frame = /[?&]frame=(\d+)/.exec(location.hash);
    if (frame) this.index = Number(frame[1]);
    if (/[?&]drv=1/.test(location.hash)) this.chkDrv.checked = true;
  }

  /** Called when another tab is shown: stop playback and the render loop. */
  hide(): void {
    this.visible = false;
    this.stopPlayback();
    if (this.rafId !== null) cancelAnimationFrame(this.rafId);
    this.rafId = null;
  }

  /** Release the WebGL context (not used by the dashboard today; kept for tests and teardown). */
  dispose(): void {
    this.hide();
    this.resizeObs.disconnect();
    this.overlay?.dispose();
    this.overlay = null;
  }

  // ------------------------------------------------------------------ status

  private applyStatus(st: WmStatus): void {
    const lab = st.labels;
    const chips: Node[] = [
      el('span', { class: `badge ${lab.view_mode === 'NEURAL_UNTRAINED' ? 'badge-neural' : 'badge-cg'}`, text: lab.view_mode }),
      el('span', { class: 'wm-chip', text: 'OPEN_LOOP_REPLAY' }),
      el('span', { class: 'wm-chip', text: 'KINEMATIC_APPROX trajectories' }),
      el('span', { class: 'wm-chip', text: lab.data_label }),
      el('span', { class: 'wm-chip wm-chip-label', text: checkpointLabelText(lab) }),
    ];
    if (st.checkpoint.step !== null) chips.push(el('span', { class: 'wm-chip', text: `step ${st.checkpoint.step}` }));
    this.banner.replaceChildren(el('div', { class: 'wm-banner-chips' }, ...chips), this.bannerLine);
    const modeText = lab.view_mode === 'NEURAL_UNTRAINED'
      ? `NEURAL_UNTRAINED: the checkpoint label "${lab.checkpoint_label}" does not state trained weights. The imagined ` +
        'occupancy and the costs come from an untrained or plumbing-only model: not predicted, not evidence.'
      : `NEURAL_PREDICTED: the checkpoint is labelled trained. Open-loop replay on recorded frames only; not validated closed-loop.`;
    this.bannerLine.textContent = `${modeText} Inputs: six camera images and the nav vector only (no oracle input).`;

    const H = st.planner.horizon;
    const opts = [el('option', { value: 'all', text: 'all steps' })];
    for (let k = 0; k < H; k++) {
      opts.push(el('option', { value: String(k), text: `t+${((k + 1) * st.planner.dt_s).toFixed(1)} s` }));
    }
    this.horizonSel.replaceChildren(...opts);
    this.seek.max = String(Math.max(0, st.frame_count - 1));
    const names = st.camera_names.length ? st.camera_names : WM_CAMERA_NAMES_FALLBACK;
    this.camImgs.clear();
    this.camGrid.replaceChildren(...names.map((name) => {
      const img = el('img', { alt: `${name} camera`, loading: 'eager' });
      this.camImgs.set(name, img);
      return el('figure', { class: 'wm-cam' }, img, el('figcaption', { text: name }));
    }));
  }

  private async loadStatus(): Promise<void> {
    try {
      this.status = await getJSON<WmStatus>('/wm/status');
      this.statusError = null;
      this.applyStatus(this.status);
    } catch (err) {
      this.statusError = err instanceof HttpError && err.status === 404
        ? 'No world-model trace is loaded on this server. Start it with scripts/run_wm_demo.py --trace <dir> --scene <dir>.'
        : `world-model status unavailable: ${String(err)}`;
      this.banner.replaceChildren(el('span', { class: 'badge badge-off', text: 'NO TRACE' }), ' ',
        el('span', { class: 'banner-text', text: this.statusError }));
    }
  }

  // ------------------------------------------------------------------ frames

  private requestFrame(index: number): void {
    this.pending = index;
    if (!this.loading) void this.drain();
  }

  /** Latest-wins loader: at most one frame in flight; a newer request replaces a queued one. */
  private async drain(): Promise<void> {
    this.loading = true;
    try {
      while (this.pending !== null) {
        const i = this.pending;
        this.pending = null;
        await this.loadFrame(i);
      }
    } finally {
      this.loading = false;
    }
  }

  private async loadFrame(i: number): Promise<void> {
    const [frameR, occR] = await Promise.allSettled([
      getJSON<WmFrame>(`/wm/frames/${i}`),
      getBytes(`/wm/frames/${i}/occupancy.bin`),
    ]);
    if (this.pending !== null) return; // a newer request is queued: do not render a stale frame
    if (frameR.status === 'rejected') {
      this.loadErrors += 1;
      this.frameInfo.textContent = `frame ${i} unavailable: ${String(frameR.reason)}`;
      return;
    }
    let occ: WmOccupancy | null = null;
    if (occR.status === 'fulfilled') {
      try {
        occ = parseOccupancy(occR.value.data);
      } catch (err) {
        this.loadErrors += 1;
        this.frameInfo.textContent = `occupancy for frame ${i} rejected: ${String(err)}`;
      }
    } else {
      this.loadErrors += 1;
    }
    this.index = i;
    this.seek.value = String(i);
    this.renderFrame(frameR.value, occ);
  }

  private renderFrame(frame: WmFrame, occ: WmOccupancy | null): void {
    this.overlay?.setFrame(frame, occ);
    for (const [name, img] of this.camImgs) {
      const url = `/api/v1/wm/frames/${frame.index}/camera/${name}.jpg`;
      if (img.dataset.url !== url) {
        img.dataset.url = url;
        img.src = url;
      }
    }
    const count = this.status?.frame_count ?? frame.frame_count;
    this.frameInfo.textContent =
      `index ${frame.index}/${count - 1} · frame_id ${frame.frame_id} · t=${frame.sim_time_s.toFixed(2)} s · ` +
      `${frame.history_reset ? 'history reset at this frame' : 'history continues'} · load errors ${this.loadErrors}`;
    const costs = frame.candidates.map((c) => c.total_cost);
    const lo = costs.length ? Math.min(...costs) : NaN;
    const hi = costs.length ? Math.max(...costs) : NaN;
    this.costRange.textContent = `${fmtCost(lo)} … ${fmtCost(hi)}`;
    this.renderWarning(frame);
    this.renderDetails(frame);
  }

  private renderWarning(frame: WmFrame): void {
    const w = frame.warning;
    if (w.safety_cost_high) {
      this.warnBar.hidden = false;
      this.warnBar.textContent = `SAFETY COST HIGH · best plan P(collision) reaches ${w.value.toFixed(3)} within the ` +
        `${frame.horizon}-step horizon (threshold ${w.threshold.toFixed(2)}). Imagined by the model, not observed. Open-loop replay.`;
    } else {
      this.warnBar.hidden = true;
      this.warnBar.textContent = '';
    }
  }

  private renderDetails(frame: WmFrame): void {
    const [steer, thr] = frame.chosen_action;
    const sign = (v: number) => (v >= 0 ? '+' : '') + v.toFixed(3);
    this.chosenBox.textContent =
      `chosen action  steer ${sign(steer)}  (${describeSteer(steer)}, ≈${(steer * STEER_MAX_DEG).toFixed(1)}° of ${STEER_MAX_DEG}°)\n` +
      `                throttle/brake ${sign(thr)}  (${describeThrottle(thr)})\n` +
      `                speed now ${frame.nav_speed_mps.toFixed(2)} m/s (nav: 3-D speed norm)\n` +
      `                chosen = top-k rank ${frame.chosen_index === null ? 'none (not in top-k)' : String(frame.chosen_index + 1)}`;
    const bp = frame.best_plan;
    const t = bp.terms;
    this.bestBox.textContent =
      `best plan cost ${fmtCost(bp.cost)} = collision ${fmtCost(t.collision)} + off-road ${fmtCost(t.offroad)} ` +
      `+ progress ${fmtCost(t.progress)} + smooth ${fmtCost(t.smooth)}\n` +
      `max P(collision) ${bp.collision_prob_max.toFixed(3)} · max P(off-road) ${bp.offroad_prob_max.toFixed(3)}`;
    const v = frame.verification;
    this.verifyLine.textContent =
      `check: planner vs recomputed cost max |Δ| = ${v.planner_top_k_cost_max_abs_diff.toExponential(1)} · ` +
      `occupancy identical to planner: ${v.occupancy_equals_planner ? 'yes' : 'NO'} · ` +
      `offline act time ${frame.timings_ms.act.toFixed(0)} ms`;
    this.tableBody.replaceChildren(...frame.candidates.map((c) => el('tr', { class: c.is_best ? 'wm-best' : '' },
      el('td', { text: `#${c.rank}${c.is_best ? ' ★' : ''}` }),
      el('td', { text: fmtCost(c.total_cost) }),
      el('td', { text: fmtCost(c.terms.collision) }),
      el('td', { text: fmtCost(c.terms.offroad) }),
      el('td', { text: fmtCost(c.terms.progress) }),
      el('td', { text: fmtCost(c.terms.smooth) }),
      el('td', { text: c.collision_prob_max.toFixed(3) }),
      el('td', { text: c.offroad_prob_max.toFixed(3) }),
      el('td', { text: c.is_best ? 'yes' : '' }),
    )));
  }

  // ------------------------------------------------------------------ controls

  private applyOptions(): void {
    const sel = this.horizonSel.value;
    this.overlay?.setOptions({
      showCandidates: this.chkCand.checked,
      showOccupancy: this.chkOcc.checked,
      showDrivable: this.chkDrv.checked,
      horizonStep: sel === 'all' ? null : Number(sel),
    });
  }

  private onSeek(index: number): void {
    if (!this.status) return;
    this.index = Math.max(0, Math.min(this.status.frame_count - 1, index));
    this.requestFrame(this.index);
  }

  private togglePlay(): void {
    if (this.playing) this.stopPlayback();
    else this.startPlayback();
  }

  private startPlayback(): void {
    if (!this.status) return;
    this.stopPlayback();
    const periodMs = Math.max(40, (this.status.planner.dt_s * 1000) / this.speed);
    this.playTimer = window.setInterval(() => this.advance(), periodMs);
    this.playing = true;
    this.playBtn.textContent = '⏸ Pause';
  }

  private stopPlayback(): void {
    if (this.playTimer !== null) window.clearInterval(this.playTimer);
    this.playTimer = null;
    this.playing = false;
    this.playBtn.textContent = '▶ Play';
  }

  private advance(): void {
    if (!this.status) return;
    const next = (this.index + 1) % this.status.frame_count;
    this.index = next;
    this.seek.value = String(next);
    this.requestFrame(next);
  }

  private setSpeed(v: number): void {
    this.speed = v;
    if (this.playing) this.startPlayback();
  }

  private startRenderLoop(): void {
    if (this.rafId !== null) return;
    const loop = () => {
      if (!this.visible) {
        this.rafId = null;
        return;
      }
      this.overlay?.render();
      this.rafId = requestAnimationFrame(loop);
    };
    this.rafId = requestAnimationFrame(loop);
  }
}

/** "checkpoint label GPU_TRAINED (run label GPU_RUN_APPROVED)" when the trace builder verified a finished GPU run. */
function checkpointLabelText(lab: WmStatus['labels']): string {
  const eff = lab.checkpoint_label_effective;
  if (eff && eff !== lab.checkpoint_label) return `checkpoint label ${eff} (run label ${lab.checkpoint_label})`;
  return `checkpoint label ${lab.checkpoint_label}`;
}
