// Small hand-built SVG charts for the Showcase. Series colours are the dark-surface categorical slots, validated with
// the dataviz palette checker on the page surface (#0f1318): blue #3987e5, orange #d95926, aqua #199e70.

import type { ClosedLoopRow, Studies, Versions } from './types';

export const SERIES = { navfix: '#3987e5', orig: '#d95926', bc: '#199e70', ref: '#7b8494' };
const NS = 'http://www.w3.org/2000/svg';

function svg<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number> = {},
  text?: string): SVGElementTagNameMap[K] {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  if (text !== undefined) e.textContent = text;
  return e;
}

function h<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

const pct = (v: number) => `${Math.round(v * 100)}%`;

// ------------------------------------------------------------------ tooltip

class Tip {
  readonly el = h('div', 'sc-tip');
  constructor(host: HTMLElement) { host.appendChild(this.el); }
  show(x: number, y: number, lines: [string, string][]): void {
    this.el.replaceChildren(...lines.map(([k, v]) => {
      const row = h('div', 'sc-tip-row');
      row.append(h('span', 'sc-tip-k', k), h('span', 'sc-tip-v', v));
      return row;
    }));
    this.el.style.transform = `translate(${Math.round(x + 14)}px, ${Math.round(y + 14)}px)`;
    this.el.classList.add('on');
  }
  hide(): void { this.el.classList.remove('on'); }
}

// ------------------------------------------------------------------ closed-loop rows

export function familyOf(r: ClosedLoopRow): keyof typeof SERIES {
  if (r.policy === 'bc') return 'bc';
  if (r.policy === 'wm') return /nav-fix/i.test(r.name) ? 'navfix' : 'orig';
  return 'ref';
}

/** One row per policy: route-completion bar (median, 0-1) and the incident rates as numbers. */
export function closedLoopTable(rows: ClosedLoopRow[]): HTMLElement {
  const wrap = h('div', 'sc-cl');
  const tip = new Tip(wrap);
  const head = h('div', 'sc-cl-row sc-cl-head');
  head.append(h('span', '', 'Policy'), h('span', '', 'Route completion (median)'), h('span', 'num', 'Collision'),
    h('span', 'num', 'Off-road'), h('span', 'num', 'Episodes'));
  wrap.appendChild(head);
  for (const r of rows) {
    const row = h('div', 'sc-cl-row');
    const name = h('span', 'sc-cl-name');
    const sw = h('i', 'sc-swatch');
    sw.style.background = SERIES[familyOf(r)];
    name.append(sw, document.createTextNode(r.name));
    const barCell = h('span', 'sc-cl-barcell');
    const track = h('span', 'sc-cl-track');
    const bar = h('span', 'sc-cl-bar');
    bar.style.width = `${Math.max(0.6, r.rc_median * 100)}%`;
    bar.style.background = SERIES[familyOf(r)];
    track.appendChild(bar);
    barCell.append(track, h('span', 'sc-cl-val', r.rc_median.toFixed(r.rc_median < 0.05 ? 3 : 2)));
    row.append(name, barCell, h('span', 'num', pct(r.collision)), h('span', 'num', pct(r.offroad)),
      h('span', 'num muted', String(r.n)));
    row.addEventListener('pointermove', (e) => {
      const b = wrap.getBoundingClientRect();
      tip.show(e.clientX - b.left, e.clientY - b.top, [
        ['policy', r.name], ['route completion', `median ${r.rc_median.toFixed(3)} · mean ${r.rc_mean.toFixed(3)}`],
        ['collision', pct(r.collision)], ['off-road', pct(r.offroad)],
        ['median distance', `${r.dist_median_m.toFixed(0)} m`],
        ['seeds', `${r.split ?? ''} ${r.seeds[0]}–${r.seeds[1]} (n=${r.n})`], ['label', r.label ?? '—'],
      ]);
    });
    row.addEventListener('pointerleave', () => tip.hide());
    wrap.appendChild(row);
  }
  return wrap;
}

// ------------------------------------------------------------------ throttle sensitivity (line chart)

export function sensitivityChart(sens: Studies['throttle_sensitivity']): HTMLElement {
  const W = 560, H = 300, m = { l: 52, r: 120, t: 34, b: 44 };
  const wrap = h('div', 'sc-chart');
  const tip = new Tip(wrap);
  const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img',
    'aria-label': 'Predicted progress per step against the throttle of a constant plan, for two world models' });
  const all = sens.flatMap((d) => d.points.map((p) => p[1]));
  const yMax = Math.ceil(Math.max(...all, 0.5) * 2) / 2;
  const x = (v: number) => m.l + ((v + 1) / 2) * (W - m.l - m.r);
  const y = (v: number) => H - m.b - (v / yMax) * (H - m.t - m.b);
  for (let g = 0; g <= yMax + 1e-9; g += 0.5) {
    s.append(svg('line', { x1: m.l, x2: W - m.r, y1: y(g), y2: y(g), class: 'grid' }),
      svg('text', { x: m.l - 10, y: y(g) + 4, class: 'tick', 'text-anchor': 'end' }, g.toFixed(1)));
  }
  for (const v of [-1, -0.5, 0, 0.5, 1]) {
    s.append(svg('text', { x: x(v), y: H - m.b + 20, class: 'tick', 'text-anchor': 'middle' },
      v === 0 ? '0' : (v > 0 ? `+${v}` : `${v}`)));
  }
  s.append(svg('text', { x: (m.l + W - m.r) / 2, y: H - 6, class: 'axis', 'text-anchor': 'middle' },
    'throttle held for 10 steps  (− brake · + accelerate)'));
  s.append(svg('text', { x: m.l - 10, y: m.t - 18, class: 'axis', 'text-anchor': 'end' }, 'm / step'));
  const colors = [SERIES.orig, SERIES.navfix];
  sens.forEach((d, i) => {
    const c = colors[i % colors.length];
    s.append(svg('polyline', { points: d.points.map(([a, b]) => `${x(a)},${y(b)}`).join(' '), fill: 'none',
      stroke: c, 'stroke-width': 2, 'stroke-linejoin': 'round' }));
    for (const [a, b] of d.points) s.append(svg('circle', { cx: x(a), cy: y(b), r: 4, fill: c, class: 'dot' }));
    const [la, lb] = d.points[d.points.length - 1];
    s.append(svg('text', { x: x(la) + 10, y: y(lb) + 4, class: 'direct' }, d.name));
  });
  const cross = svg('line', { y1: m.t, y2: H - m.b, class: 'cross' });
  s.append(cross);
  const hit = svg('rect', { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: 'transparent' });
  s.append(hit);
  hit.addEventListener('pointermove', (e) => {
    const r = s.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * W;
    const tv = Math.max(-1, Math.min(1, Math.round((((px - m.l) / (W - m.l - m.r)) * 2 - 1) * 2) / 2));
    cross.setAttribute('x1', String(x(tv)));
    cross.setAttribute('x2', String(x(tv)));
    cross.classList.add('on');
    const b = wrap.getBoundingClientRect();
    tip.show(e.clientX - b.left, e.clientY - b.top, [['throttle', tv.toFixed(1)],
      ...sens.map((d) => [d.name, `${(d.points.find((p) => p[0] === tv)?.[1] ?? NaN).toFixed(2)} m/step`] as [string, string])]);
  });
  hit.addEventListener('pointerleave', () => { cross.classList.remove('on'); tip.hide(); });
  wrap.appendChild(s);
  return wrap;
}

// ------------------------------------------------------------------ lambda sweep (scatter)

export function lambdaChart(sw: NonNullable<Studies['lambda_sweep']>): HTMLElement {
  const W = 560, H = 300, m = { l: 52, r: 40, t: 34, b: 44 };
  const wrap = h('div', 'sc-chart');
  const tip = new Tip(wrap);
  const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img',
    'aria-label': 'SIGReg weight sweep: effective rank of the latent against relative prediction error' });
  const ex = Math.max(...sw.points.map((p) => p.rel_pred_error)) * 1.15;
  const ey = Math.ceil(Math.max(...sw.points.map((p) => p.effective_rank)) / 16) * 16;
  const x = (v: number) => m.l + (v / ex) * (W - m.l - m.r);
  const y = (v: number) => H - m.b - (v / ey) * (H - m.t - m.b);
  for (let g = 0; g <= ey; g += 16) {
    s.append(svg('line', { x1: m.l, x2: W - m.r, y1: y(g), y2: y(g), class: 'grid' }),
      svg('text', { x: m.l - 10, y: y(g) + 4, class: 'tick', 'text-anchor': 'end' }, String(g)));
  }
  for (let g = 0; g <= ex; g += 0.1) {
    s.append(svg('text', { x: x(g), y: H - m.b + 20, class: 'tick', 'text-anchor': 'middle' }, g.toFixed(1)));
  }
  s.append(svg('text', { x: (m.l + W - m.r) / 2, y: H - 6, class: 'axis', 'text-anchor': 'middle' },
    'relative prediction error (val)  ← better'));
  s.append(svg('text', { x: m.l - 10, y: m.t - 18, class: 'axis' }, 'effective rank ↑'));
  s.append(svg('polyline', { points: sw.points.map((p) => `${x(p.rel_pred_error)},${y(p.effective_rank)}`).join(' '),
    fill: 'none', stroke: SERIES.navfix, 'stroke-width': 1.5, 'stroke-dasharray': '3 4', opacity: 0.6 }));
  for (const p of sw.points) {
    const chosen = Math.abs(p.lambda - sw.chosen) < 1e-12;
    const g = svg('g', { class: 'pt' });
    if (chosen) g.append(svg('circle', { cx: x(p.rel_pred_error), cy: y(p.effective_rank), r: 11, class: 'ring' }));
    g.append(svg('circle', { cx: x(p.rel_pred_error), cy: y(p.effective_rank), r: 6, fill: SERIES.navfix,
      stroke: '#0f1318', 'stroke-width': 2 }));
    const last = p.rel_pred_error > ex * 0.7; // keep the label inside the plot: put it left of the rightmost points
    g.append(svg('text', { x: x(p.rel_pred_error) + (last ? -14 : 14), y: y(p.effective_rank) + 4,
      class: chosen ? 'direct' : 'tick', 'text-anchor': last ? 'end' : 'start' },
      `λ ${p.lambda}${chosen ? '  · used' : ''}${Math.abs(p.lambda - sw.rule_choice) < 1e-12 ? '  · rule pick' : ''}`));
    g.addEventListener('pointermove', (e) => {
      const b = wrap.getBoundingClientRect();
      tip.show(e.clientX - b.left, e.clientY - b.top, [['λ SIGReg', String(p.lambda)],
        ['effective rank', p.effective_rank.toFixed(1)], ['rel. prediction error', p.rel_pred_error.toFixed(3)],
        ['latent std', p.z_mean_std.toFixed(3)]]);
    });
    g.addEventListener('pointerleave', () => tip.hide());
    s.append(g);
  }
  wrap.appendChild(s);
  return wrap;
}

// ------------------------------------------------------------------ v3 and v4: ranking score with its interval

export function rankingChart(v: Versions): HTMLElement {
  const W = 560, H = 190, m = { l: 52, r: 40, t: 34, b: 44 };
  const wrap = h('div', 'sc-chart');
  const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img',
    'aria-label': 'Score for ranking dangerous and safe choices, version 3 and version 4, with 95% intervals' });
  const lo = 0.5, hi = 0.9;
  const x = (a: number) => m.l + ((a - lo) / (hi - lo)) * (W - m.l - m.r);
  for (const g of [0.5, 0.6, 0.7, 0.8, 0.9]) {
    s.append(svg('line', { x1: x(g), x2: x(g), y1: m.t, y2: H - m.b, class: 'grid' }),
      svg('text', { x: x(g), y: H - m.b + 20, class: 'tick', 'text-anchor': 'middle' }, g.toFixed(1)));
  }
  s.append(svg('text', { x: x(0.5), y: H - 6, class: 'axis' }, '0.5 is guessing, 1 is perfect'),
    svg('line', { x1: x(v.need), x2: x(v.need), y1: m.t - 8, y2: H - m.b, stroke: '#e8ecf2', 'stroke-width': 1.5, 'stroke-dasharray': '4 4' }),
    svg('text', { x: x(v.need), y: m.t - 14, class: 'direct', 'text-anchor': 'middle' }, `needed ${v.need.toFixed(2)}`));
  ([['wm_v3_s0', 'v3'], ['wm_v4_s0', 'v4']] as const).forEach(([id, name], i) => {
    const d = v.same_drives[id];
    const y = m.t + 30 + i * 46;
    s.append(svg('text', { x: m.l - 14, y: y + 4, class: 'direct', 'text-anchor': 'end' }, name),
      svg('line', { x1: x(d.interval[0]), x2: x(d.interval[1]), y1: y, y2: y, stroke: SERIES.navfix, 'stroke-width': 2, opacity: 0.55 }),
      svg('circle', { cx: x(d.auroc), cy: y, r: 6, fill: SERIES.navfix, stroke: '#0f1318', 'stroke-width': 2 }),
      svg('text', { x: x(d.auroc), y: y - 13, class: 'direct', 'text-anchor': 'middle' }, d.auroc.toFixed(3)));
  });
  wrap.appendChild(s);
  return wrap;
}
