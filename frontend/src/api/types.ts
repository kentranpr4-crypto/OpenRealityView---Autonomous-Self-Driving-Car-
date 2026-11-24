// Types mirror src/openrealityview/server/schemas.py (api_version "1.0").
// Every JSON event/response carries api_version; the client refuses a different MAJOR version.

export const API_BASE = '/api/v1';
export const EXPECTED_API_MAJOR = '1';

export type CameraMode = 'CAMERA_GEOMETRY' | 'NEURAL_UNTRAINED';

export interface ViewParams {
  yaw_deg: number;
  pitch_deg: number;
  height_m: number;
  follow_distance_m: number;
  fov_h_deg: number;
}

export interface PipelineStatus {
  name: string;
  state: 'LOADING' | 'READY' | 'UNAVAILABLE' | 'ERROR';
  reason: string | null;
  contract_version: string | null;
  frames_processed: number;
  per_frame_ms_p50: number | null;
  per_frame_ms_p95: number | null;
  last_frame_timings_ms: Record<string, number>;
}

export interface WsStats {
  connections: number;
  frame_events_delivered: number;
  frame_events_dropped: number;
  binary_delivered: number;
  binary_dropped: number;
  delivered_fps_last_5s: number;
}

export interface StatusResponse {
  api_version: string;
  server_version: string;
  schema_version: string;
  contract_version: string;
  source: 'synthetic' | 'replay';
  data: string | null;
  data_label: string;
  is_synthetic_fixture: boolean;
  mode_labels: string[];
  default_view_mode: CameraMode;
  default_view: ViewParams;
  oracle_available: boolean;
  frame_count: number;
  playback_fps_default: number;
  pipeline: PipelineStatus;
  renderer: Record<string, string | null>;
  measurements: {
    precompute_state: string;
    frames_ready: number;
    view_renders: number;
    view_render_ms_p50: number | null;
    view_render_ms_p95: number | null;
    view_render_ms_by_mode: Record<string, number | null>;
  };
  ws: WsStats;
}

export interface CameraCalibrationStatus {
  name: string;
  width: number;
  height: number;
  valid: boolean;
  calibration_status: 'ok' | 'mismatch' | 'invalid';
  fx: number;
  fy: number;
  cx: number;
  cy: number;
}

export interface SceneResponse {
  api_version: string;
  scene_id: string;
  source: 'synthetic' | 'replay';
  data_label: string;
  is_synthetic_fixture: boolean;
  metadata: Record<string, unknown>;
  axis_convention: string;
  camera_names: string[];
  cameras: CameraCalibrationStatus[];
  frame_count: number;
  frame_ids: number[];
  bev_spec: { x_min: number; x_max: number; y_min: number; y_max: number; resolution: number; rows: number; cols: number };
}

export interface CameraFrameInfo {
  frame_id: number;
  capture_time_s: number;
  url: string;
}

export interface FrameEvent {
  api_version: string;
  type: 'frame';
  seq: number;
  index: number;
  frame_id: number;
  frame_count: number;
  sim_time_s: number;
  source: 'synthetic' | 'replay';
  mode: CameraMode;
  cameras: Record<string, CameraFrameInfo>;
  camera_frame_ids: Record<string, number>;
  all_cameras_same_frame_id: boolean;
  max_capture_skew_s: number;
  output_state: 'READY' | 'UNAVAILABLE' | 'ERROR';
  output_reason: string | null;
  urls: Record<string, string>;
  dropped_frame_events: number;
  dropped_binary: number;
  server_time_s: number;
  timings_ms: Record<string, number>;
}

export interface TrackOut {
  track_id: number;
  center_ego: number[];
  velocity_ego: number[];
  extent_m: number[];
  yaw_ego: number;
  confidence: number;
  age_frames: number;
  is_dynamic: boolean;
  source_cameras: string[];
}

export interface GeometryResponse {
  api_version: string;
  type: 'geometry';
  mode: CameraMode;
  label: string;
  frame_id: number;
  index: number;
  sim_time_s: number;
  depth_source: string;
  T_world_ego: number[][];
  camera_names: string[];
  tracks: TrackOut[];
  points_total: number;
  points_served_max: number;
  timings_ms: Record<string, number>;
  notes: string[];
  coverage: { observed_ratio: number; unknown_ratio: number; visible_ratio: number; drivable_ratio: number };
  bev_spec: { x_min: number; x_max: number; y_min: number; y_max: number; resolution: number; rows: number; cols: number };
  contract_version: string;
  is_synthetic_fixture: boolean;
}

export interface ViewEventMeta {
  api_version: string;
  type: 'view';
  seq: number;
  index: number;
  frame_id: number;
  mode: CameraMode;
  label: string;
  params: ViewParams;
  bytes: number;
  latency_ms: number;
  output_shape: number[];
}

export interface ErrorEvent {
  api_version: string;
  type: 'error';
  code: string;
  message: string;
}

export interface AckEvent {
  api_version: string;
  type: 'ack';
  ref: string | null;
  state: Record<string, unknown>;
}

export interface HelloEvent {
  api_version: string;
  type: 'hello';
  server_version: string;
  source: 'synthetic' | 'replay';
  data_label: string;
  mode_labels: string[];
  frame_count: number;
  camera_names: string[];
}

export interface OracleStatus {
  api_version: string;
  mode: 'ORACLE_DEBUG';
  not_camera_only: true;
  label: string;
  available: boolean;
  reason: string | null;
  source: string;
  frame_count: number;
}

export interface OracleActor {
  actor_id: number;
  class_name: string;
  is_dynamic: boolean;
  center_world: number[];
  yaw_world_rad: number;
  extent_m: number[];
}

export interface OracleActors {
  api_version: string;
  mode: 'ORACLE_DEBUG';
  not_camera_only: true;
  label: string;
  frame_id: number;
  index: number;
  actors: OracleActor[];
}

export interface OraclePose {
  pose_id: string;
  yaw_deg: number;
  pitch_deg: number;
  height_m: number;
  follow_distance_m: number;
  fov_h_deg: number;
  width: number;
  height: number;
}

export interface OracleTeacher {
  api_version: string;
  mode: 'ORACLE_DEBUG';
  not_camera_only: true;
  label: string;
  frame_id: number;
  index: number;
  poses: OraclePose[];
}
