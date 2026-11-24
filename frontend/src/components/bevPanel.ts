// Small 2D BEV panels. Each layer is a grayscale PNG from the server (row 0 = front = top).
import { el } from './dom';

export const BEV_PANELS: Array<{ layer: string; title: string; note: string }> = [
  { layer: 'static_occupancy', title: 'Occupancy (static)', note: 'fused obstacle evidence' },
  { layer: 'drivable', title: 'Drivable', note: 'ground evidence' },
  { layer: 'visibility', title: 'Visibility', note: 'seen by a camera now' },
  { layer: 'confidence', title: 'Confidence', note: 'fused static estimate' },
  { layer: 'unknown', title: 'Unknown', note: 'never observed (white)' },
  { layer: 'age_ms', title: 'Age', note: 'bright = older (5 s full scale)' },
  { layer: 'source_cameras', title: 'Source cams', note: 'fraction of 6 cameras' },
  { layer: 'dynamic_occupancy', title: 'Dynamic occ.', note: 'current frame only' },
];

export class BevPanels {
  private readonly canvases = new Map<string, HTMLCanvasElement>();
  readonly root: HTMLElement;

  constructor() {
    const cells = BEV_PANELS.map((p) => {
      const c = el('canvas', { class: 'bev-canvas', width: 160, height: 240, title: p.note });
      this.canvases.set(p.layer, c);
      return el('figure', { class: 'bev-cell' }, c, el('figcaption', { text: p.title }));
    });
    this.root = el('div', { class: 'bev-grid' }, ...cells);
  }

  draw(layer: string, bitmap: ImageBitmap): void {
    const c = this.canvases.get(layer);
    if (!c) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, c.width, c.height);
    ctx.drawImage(bitmap, 0, 0, c.width, c.height);
  }

  clear(): void {
    for (const c of this.canvases.values()) {
      c.getContext('2d')?.clearRect(0, 0, c.width, c.height);
    }
  }
}
