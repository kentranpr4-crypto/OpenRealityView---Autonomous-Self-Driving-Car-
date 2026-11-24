// Parser for points.bin (ORVP v1). Layout is documented in src/openrealityview/server/schemas.py.
//   0-3 magic "ORVP"; 4-5 u16 version; 6-7 u16 header bytes (32); 8-11 u32 n; 12-15 u32 frame_id;
//   16-19 f32 sim_time_s; 20-23 u32 n_total; 24-27 u32 max_points; 28-31 reserved.
//   body: f32 xyz[n*3] (ego frame, metres), u8 rgb[n*3], u8 kind[n] (0 ground, 1 obstacle, 2 other).

export interface ParsedPoints {
  n: number;
  frameId: number;
  nTotal: number;
  xyz: Float32Array;
  rgb: Uint8Array;
  kind: Uint8Array;
}

export function parsePointsBin(buf: ArrayBuffer): ParsedPoints {
  const dv = new DataView(buf);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic !== 'ORVP') throw new Error('points.bin: bad magic');
  const version = dv.getUint16(4, true);
  if (version !== 1) throw new Error(`points.bin: unsupported version ${version}`);
  const hdr = dv.getUint16(6, true);
  const n = dv.getUint32(8, true);
  const frameId = dv.getUint32(12, true);
  const nTotal = dv.getUint32(20, true);
  const expected = hdr + n * 12 + n * 3 + n;
  if (buf.byteLength !== expected) throw new Error(`points.bin: size ${buf.byteLength} != ${expected}`);
  const xyz = new Float32Array(buf, hdr, n * 3);
  const rgb = new Uint8Array(buf, hdr + n * 12, n * 3);
  const kind = new Uint8Array(buf, hdr + n * 15, n);
  return { n, frameId, nTotal, xyz, rgb, kind };
}
