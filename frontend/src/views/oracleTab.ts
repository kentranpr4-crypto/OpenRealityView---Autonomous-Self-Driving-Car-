// ORACLE_DEBUG tab. Simulator ground truth and teacher virtual views. NOT camera-only.
// Data comes ONLY from /api/v1/oracle/... (REST). It is never drawn in the camera-only 3D or view panels.
import { el } from '../components/dom';
import { getJSON, HttpError } from '../api/client';
import type { OracleActors, OracleStatus, OracleTeacher, SceneResponse } from '../api/types';

export class OracleTab {
  private readonly status: HTMLElement;
  private readonly poseSel: HTMLSelectElement;
  private readonly img: HTMLImageElement;
  private readonly actorsBody: HTMLTableSectionElement;
  private readonly meta: HTMLElement;
  private available = false;
  private inFlight = false;
  private queued: { index: number; frameId: number } | null = null;
  private poseIds: string[] = [];

  constructor(root: HTMLElement, scene: SceneResponse) {
    this.status = el('div', { class: 'oracle-status', text: 'loading oracle status…' });
    this.poseSel = el('select', { class: 'sel', onchange: () => this.reloadTeacherImage() }) as HTMLSelectElement;
    this.img = el('img', { class: 'teacher-img', alt: 'teacher virtual view (ORACLE_DEBUG)' }) as HTMLImageElement;
    this.meta = el('div', { class: 'mono small' });
    this.actorsBody = el('tbody') as HTMLTableSectionElement;
    const table = el('table', { class: 'actors' },
      el('thead', {}, el('tr', {},
        el('th', { text: 'id' }), el('th', { text: 'class' }), el('th', { text: 'dynamic' }),
        el('th', { text: 'center (world m)' }), el('th', { text: 'yaw °' }), el('th', { text: 'extent L×W×H' }))),
      this.actorsBody,
    );
    root.replaceChildren(
      el('div', { class: 'oracle-banner', role: 'alert' },
        el('div', { class: 'oracle-title', text: 'ORACLE_DEBUG — NOT CAMERA-ONLY' }),
        el('div', { class: 'oracle-sub', text: 'Simulator ground truth and teacher views for debugging and evaluation. Nothing on this tab is evidence from the six cameras, and it is never mixed into the camera-only panels.' }),
      ),
      el('div', { class: 'panel oracle-panel' },
        el('div', { class: 'row-inline' },
          el('span', { text: 'Teacher pose:' }), this.poseSel,
          el('span', { class: 'hint', text: `scene ${scene.scene_id} · ${scene.data_label}` })),
        this.img,
        this.meta,
      ),
      el('div', { class: 'panel oracle-panel' }, el('h2', { text: 'Oracle actors (world frame)' }), table),
      el('div', { class: 'panel oracle-panel' }, el('h2', { text: 'Status' }), this.status),
    );
    root.hidden = true;
    void this.loadStatus();
  }

  private async loadStatus(): Promise<void> {
    try {
      const st = await getJSON<OracleStatus>('/oracle/status');
      this.available = st.available;
      this.status.textContent = st.available
        ? `available · source ${st.source} · ${st.frame_count} frames`
        : `unavailable: ${st.reason ?? 'no oracle data for this source'}`;
    } catch (err) {
      this.status.textContent = `oracle status error: ${String(err)}`;
    }
  }

  /** Called on frame changes while the tab is open. Requests are latest-wins (one in flight). */
  show(index: number, frameId: number): void {
    if (this.inFlight) {
      this.queued = { index, frameId };
      return;
    }
    void this.load(index, frameId);
  }

  private async load(index: number, frameId: number): Promise<void> {
    this.inFlight = true;
    try {
      if (!this.available) {
        this.meta.textContent = this.status.textContent ?? '';
        return;
      }
      const [actors, teacher] = await Promise.all([
        getJSON<OracleActors>(`/oracle/frames/${index}/actors`),
        getJSON<OracleTeacher>(`/oracle/frames/${index}/teacher`),
      ]);
      if (this.poseIds.join() !== teacher.poses.map((p) => p.pose_id).join()) {
        this.poseIds = teacher.poses.map((p) => p.pose_id);
        this.poseSel.replaceChildren(...teacher.poses.map((p) => el('option', { value: p.pose_id },
          `${p.pose_id} · yaw ${p.yaw_deg.toFixed(0)}° pitch ${p.pitch_deg.toFixed(0)}° h ${p.height_m.toFixed(1)} m`)));
      }
      this.renderActors(actors);
      this.meta.textContent = `frame ${frameId} · index ${index} · ${actors.actors.length} actors · ` +
        `mode ${actors.mode} · not_camera_only=${String(actors.not_camera_only)}`;
      this.reloadTeacherImage(index);
    } catch (err) {
      const msg = err instanceof HttpError ? `HTTP ${err.status}: ${err.body.slice(0, 160)}` : String(err);
      this.meta.textContent = `oracle error: ${msg}`;
    } finally {
      this.inFlight = false;
      const q = this.queued;
      this.queued = null;
      if (q && q.index !== index) void this.load(q.index, q.frameId);
    }
  }

  private currentIndex = 0;

  private reloadTeacherImage(index?: number): void {
    if (index !== undefined) this.currentIndex = index;
    if (!this.available || this.poseSel.value === '') return;
    this.img.src = `/api/v1/oracle/frames/${this.currentIndex}/teacher.jpg?pose=${encodeURIComponent(this.poseSel.value)}`;
  }

  private renderActors(a: OracleActors): void {
    if (a.actors.length === 0) {
      this.actorsBody.replaceChildren(el('tr', {}, el('td', { colspan: 6, text: 'no oracle actors in this frame' })));
      return;
    }
    this.actorsBody.replaceChildren(...a.actors.map((x) => el('tr', {},
      el('td', { text: String(x.actor_id) }),
      el('td', { text: x.class_name }),
      el('td', { text: x.is_dynamic ? 'yes' : 'no' }),
      el('td', { text: x.center_world.map((v) => v.toFixed(1)).join(', ') }),
      el('td', { text: ((x.yaw_world_rad * 180) / Math.PI).toFixed(0) }),
      el('td', { text: x.extent_m.map((v) => v.toFixed(1)).join('×') }),
    )));
  }
}
