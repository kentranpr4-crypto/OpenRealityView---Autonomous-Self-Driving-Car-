// World-model trace types (P6 "Reality View looks into the world model's mind").
// Mirrors src/openrealityview/server/worldmodel_routes.py and worldmodel_schemas.py (trace format orv-p6-wm-trace-1).
// Everything here is OPEN_LOOP_REPLAY output of a checkpoint on recorded camera frames. Nothing here is oracle data.

export const WM_API_BASE = '/api/v1/wm';
export const WM_CAMERA_NAMES_FALLBACK = ['front', 'front_left', 'front_right', 'rear', 'rear_left', 'rear_right'];

export type WmViewMode = 'NEURAL_UNTRAINED' | 'NEURAL_PREDICTED';

export interface WmLabels {
  view_mode: WmViewMode;
  view_mode_reason: string;
  render_mode: string;
  trajectory_model: string;
  data_label: string;
  checkpoint_label: string;
  /** set when the trace builder promoted a finished GPU run (GPU_RUN_APPROVED -> GPU_TRAINED) */
  checkpoint_label_effective?: string;
  checkpoint_label_reason?: string;
  oracle_input: string;
  is_synthetic_fixture: boolean;
}

export interface WmProbe {
  rows: number;
  cols: number;
  cell_m: number;
  x_range_m: [number, number];
  y_range_m: [number, number];
  frame: string;
  row_axis: string;
  col_axis: string;
  classes: string[];
  drivable: string;
}

export interface WmPlannerInfo {
  horizon: number;
  dt_s: number;
  top_k: number;
  population: number;
  elites: number;
  iterations: number;
  seed: number;
  gamma: number;
  weights: { collision: number; offroad: number; progress: number; smooth_wm: number; smooth_cem: number };
  use_collision: boolean;
  use_offroad: boolean;
}

export interface WmWarning {
  metric: string;
  threshold: number;
  safety_cost_high?: boolean;
  value?: number;
}

export interface WmStatus {
  api_version: string;
  type: 'wm_status';
  trace_format: string;
  view_mode: WmViewMode;
  labels: WmLabels;
  checkpoint: { path: string; sha256: string; mode: string; step: number | null; profile: string | null;
    config_sha256: string | null; cache_manifest_sha256: string | null; encoder: string | null };
  scene: { scene_id: string; generator: string; split: string | null; frames_total: number;
    frame_selection: string; frame_ids: number[] };
  scene_available: boolean;
  planner: WmPlannerInfo;
  probe: WmProbe;
  warning: WmWarning;
  frame_count: number;
  camera_names: string[];
  summary: { frames: number; max_planner_cost_diff: number; occupancy_equals_planner_all: boolean;
    frames_with_safety_warning: number } | null;
  notes: string[];
}

export interface WmTerms {
  collision: number;
  offroad: number;
  progress: number;
  smooth: number;
}

export interface WmCandidate {
  rank: number;
  actions: number[][];
  xy: number[][];
  total_cost: number;
  terms: WmTerms;
  collision_prob_max: number;
  offroad_prob_max: number;
  is_best: boolean;
}

export interface WmBestPlan {
  actions: number[][];
  xy: number[][];
  speed_mps: number[];
  cost: number;
  terms: WmTerms;
  collision_prob: number[][];
  offroad_prob: number[][];
  collision_prob_max: number;
  offroad_prob_max: number;
}

export interface WmFrame {
  api_version: string;
  type: 'wm_frame';
  view_mode: WmViewMode;
  labels: WmLabels;
  index: number;
  frame_count: number;
  frame_id: number;
  sim_time_s: number;
  history_reset: boolean;
  nav_waypoints_ego_m: number[][];
  nav_speed_mps: number;
  chosen_action: number[];
  best_plan: WmBestPlan;
  candidates: WmCandidate[];
  chosen_index: number | null;
  warning: { metric: string; value: number; threshold: number; safety_cost_high: boolean };
  warning_threshold: number;
  horizon: number;
  dt_s: number;
  verification: {
    planner_top_k_cost_max_abs_diff: number;
    occupancy_equals_planner: boolean;
    drivable_max_abs_diff: number;
    note: string;
  };
  timings_ms: { act: number; introspect: number };
}

export interface WmFramesList {
  api_version: string;
  type: 'wm_frames';
  view_mode: WmViewMode;
  frame_count: number;
  frames: Array<{ index: number; frame_id: number; chosen_action: number[]; best_cost: number;
    safety_cost_high: boolean; history_reset: boolean }>;
}

/** Decoded ORVO v1 occupancy: class (0 free, 1 static, 2 dynamic) and drivable probability in [0, 1]. */
export interface WmOccupancy {
  horizon: number;
  rows: number;
  cols: number;
  cellM: number;
  dtS: number;
  cls: Uint8Array;
  drivable: Float32Array;
}

const OCC_HEADER_BYTES = 32;

/** Parse the ``occupancy.bin`` body (layout documented in server/worldmodel_schemas.py). Throws on any mismatch. */
export function parseOccupancy(buf: ArrayBuffer): WmOccupancy {
  if (buf.byteLength < OCC_HEADER_BYTES) throw new Error('occupancy buffer shorter than its header');
  const dv = new DataView(buf);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic !== 'ORVO') throw new Error(`not an ORVO buffer (magic ${magic})`);
  const version = dv.getUint16(4, true);
  const headerBytes = dv.getUint16(6, true);
  if (version !== 1 || headerBytes !== OCC_HEADER_BYTES) throw new Error(`unsupported ORVO v${version}/${headerBytes}`);
  const horizon = dv.getUint16(8, true);
  const rows = dv.getUint16(10, true);
  const cols = dv.getUint16(12, true);
  const cellM = dv.getFloat32(16, true);
  const dtS = dv.getFloat32(20, true);
  const n = horizon * rows * cols;
  if (buf.byteLength !== OCC_HEADER_BYTES + 2 * n) throw new Error('occupancy buffer length does not match its header');
  const cls = new Uint8Array(buf, OCC_HEADER_BYTES, n);
  const q = new Uint8Array(buf, OCC_HEADER_BYTES + n, n);
  const drivable = new Float32Array(n);
  for (let i = 0; i < n; i++) drivable[i] = q[i] / 255;
  return { horizon, rows, cols, cellM, dtS, cls, drivable };
}
