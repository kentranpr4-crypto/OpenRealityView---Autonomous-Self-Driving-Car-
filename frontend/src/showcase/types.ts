// Data written by scripts/p6_export_showcase.py (format orv-p6-showcase-1). Every number comes from a run artifact.

export type XY = [number, number]; // ego frame metres: x forward, y left

export interface ModelFrame {
  action: [number, number]; // [steer, throttle/brake] in [-1, 1]; steer > 0 = left
  plan_xy: XY[];
  plan_speed: number[];
  cost: number;
  terms: { collision: number; offroad: number; progress: number; smooth: number };
  p_collision_max: number;
  p_offroad_max: number;
  candidates: { xy: XY[]; cost: number }[];
  drivable: string; // base64 uint8 rows x cols, imagined P(drivable) at t + dt
  dynamic: string; // base64 uint8 rows x cols, imagined dynamic occupancy at the last step
}

export interface DriveFrame {
  index: number;
  frame_id: number;
  t: number;
  speed_mps: number;
  route_xy: XY[];
  models: Record<string, ModelFrame>;
}

export interface Variant {
  id: string;
  name: string;
  note: string;
  labels: Record<string, string | null>;
  step: number;
  sha12: string;
}

export interface Probe {
  rows: number;
  cols: number;
  cell_m: number;
  x_range_m: [number, number];
  y_range_m: [number, number];
}

export interface SceneData {
  scene_id: string;
  split: string | null;
  summary: { duration_s: number; speed_mean_mps: number; throttle_mean: Record<string, number> };
  frames: DriveFrame[];
}

export interface Drive {
  dt_s: number;
  horizon: number;
  probe: Probe;
  cameras: string[];
  variants: Variant[];
  scenes: SceneData[];
}

export interface ClosedLoopRow {
  name: string;
  policy: string;
  group?: string;
  n: number;
  rc_median: number;
  rc_mean: number;
  collision: number;
  offroad: number;
  dist_median_m: number;
  label: string | null;
  split: string | null;
  seeds: [number, number];
}

export interface ClosedLoopGroup {
  id: string;
  title: string;
  rows: ClosedLoopRow[];
}

export interface Studies {
  throttle_sensitivity: { name: string; points: [number, number][]; n_states: number }[];
  lambda_sweep?: {
    chosen: number;
    rule_choice: number;
    status: string;
    points: { lambda: number; effective_rank: number; rel_pred_error: number; z_mean_std: number }[];
  };
  report?: Record<string, any>;
  gpu_budget?: { used_h: number; cap_h: number; entries: number };
}

export interface Versions {
  v2_drive: Record<'wm' | 'bc', { n: number; rc: number; incident: number; collision: number; offroad: number }>;
  need: number;
  drives: number;
  v3_own_gate: number;
  same_drives: Record<'wm_v3_s0' | 'wm_v4_s0', { auroc: number; interval: [number, number] }>;
  calls: Record<'wm_v3_s0' | 'wm_v4_s0', { danger_seen: number; dangers: number; false_alarms: number; safe_brakes: number }>;
  local_gpu_h: number;
}

export interface Showcase {
  format: string;
  created_utc: string;
  drive: Drive;
  closed_loop: { groups: ClosedLoopGroup[] };
  studies: Studies;
  versions?: Versions | null;
}
