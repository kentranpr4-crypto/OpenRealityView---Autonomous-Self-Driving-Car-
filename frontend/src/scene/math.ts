// Coordinate conventions (all documented once, here):
//   ego / world (server, REP-103-like): X forward, Y left, Z up, metres, radians.
//   Three.js (Y-up, right-handed):      x3 = -y, y3 = z, z3 = -x.  M_E2T below is a proper rotation.
// T_world_ego arrives as a row-major 4x4 list (maps ego points -> world).
// The chase camera mirrors geometry.projection.chase_camera_pose on the server.

import * as THREE from 'three';
import type { ViewParams } from '../api/types';

export const M_E2T = new THREE.Matrix4().set(
  0, -1, 0, 0,
  0, 0, 1, 0,
  -1, 0, 0, 0,
  0, 0, 0, 1,
);
const M_E2T_INV = M_E2T.clone().transpose(); // orthogonal

export function rowsToMatrix4(rows: number[][]): THREE.Matrix4 {
  const m = new THREE.Matrix4();
  m.set(
    rows[0][0], rows[0][1], rows[0][2], rows[0][3],
    rows[1][0], rows[1][1], rows[1][2], rows[1][3],
    rows[2][0], rows[2][1], rows[2][2], rows[2][3],
    rows[3][0], rows[3][1], rows[3][2], rows[3][3],
  );
  return m;
}

/** Group transform for content stored in Three coordinates of the CURRENT ego frame. */
export function contentMatrix(T_world_ego: THREE.Matrix4): THREE.Matrix4 {
  return new THREE.Matrix4().multiplyMatrices(M_E2T, T_world_ego).multiply(M_E2T_INV);
}

/** Virtual camera pose in Three coordinates for an anchor (world ego pose). Mirrors chase_camera_pose. */
export function chasePoseThree(anchor: THREE.Matrix4, p: ViewParams): { position: THREE.Vector3; target: THREE.Vector3 } {
  const e = anchor.elements; // column-major: e[12..14] translation, e[0] = R00, e[1] = R10
  const heading = Math.atan2(e[1], e[0]);
  const yaw = (p.yaw_deg * Math.PI) / 180;
  const pitch = (p.pitch_deg * Math.PI) / 180;
  const phi = heading + Math.PI - yaw;
  const u0 = Math.cos(phi);
  const u1 = Math.sin(phi);
  const ax = e[12];
  const ay = e[13];
  const az = e[14];
  const wx = ax + p.follow_distance_m * u0;
  const wy = ay + p.follow_distance_m * u1;
  const wz = az + p.height_m;
  const fx = -Math.cos(pitch) * u0;
  const fy = -Math.cos(pitch) * u1;
  const fz = -Math.sin(pitch);
  const position = new THREE.Vector3(wx, wy, wz).applyMatrix4(M_E2T);
  const target = new THREE.Vector3(wx + fx, wy + fy, wz + fz).applyMatrix4(M_E2T);
  return { position, target };
}
