// Six-camera mosaic: each tile shows the server-side JPEG for the current frame, its name,
// the per-camera frame id and calibration status.
import { el } from './dom';
import type { CameraCalibrationStatus, FrameEvent } from '../api/types';

export class Mosaic {
  private readonly imgs = new Map<string, HTMLImageElement>();
  private readonly meta = new Map<string, HTMLElement>();
  private readonly cal = new Map<string, HTMLElement>();
  readonly root: HTMLElement;
  private readonly header: HTMLElement;

  constructor(cameraNames: string[]) {
    this.header = el('div', { class: 'mosaic-head', text: 'Six-camera input (synchronized frame)' });
    const tiles = cameraNames.map((name) => {
      const img = el('img', { class: 'cam-img', alt: `${name} camera`, loading: 'eager' });
      const meta = el('div', { class: 'cam-meta', text: '—' });
      const cal = el('span', { class: 'cal cal-unknown', text: 'calibration ?' });
      this.imgs.set(name, img);
      this.meta.set(name, meta);
      this.cal.set(name, cal);
      return el('figure', { class: 'cam-tile' }, img, el('figcaption', {}, el('b', { text: name }), ' ', cal, meta));
    });
    this.root = el('div', { class: 'mosaic' }, this.header, el('div', { class: 'mosaic-grid' }, ...tiles));
  }

  setCalibration(cams: CameraCalibrationStatus[]): void {
    for (const c of cams) {
      const node = this.cal.get(c.name);
      if (!node) continue;
      node.className = `cal cal-${c.calibration_status}`;
      node.textContent = c.calibration_status === 'ok' ? 'calibrated' : c.calibration_status;
      node.title = `fx ${c.fx.toFixed(1)} fy ${c.fy.toFixed(1)} cx ${c.cx.toFixed(1)} cy ${c.cy.toFixed(1)}`;
    }
  }

  update(ev: FrameEvent): void {
    const sameId = ev.all_cameras_same_frame_id;
    this.header.textContent = `Six-camera input · frame ${ev.frame_id} · t=${ev.sim_time_s.toFixed(2)} s · ` +
      `${sameId ? 'all 6 cameras share frame id' : 'FRAME ID MISMATCH'} · skew ${(ev.max_capture_skew_s * 1000).toFixed(2)} ms`;
    for (const [name, info] of Object.entries(ev.cameras)) {
      const img = this.imgs.get(name);
      if (img && img.dataset.url !== info.url) {
        img.dataset.url = info.url;
        img.src = info.url;
      }
      const m = this.meta.get(name);
      if (m) m.textContent = `frame ${info.frame_id} · t=${info.capture_time_s.toFixed(2)} s`;
    }
  }
}
