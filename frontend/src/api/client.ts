import { API_BASE, EXPECTED_API_MAJOR } from './types';

export class HttpError extends Error {
  constructor(public status: number, public body: string) {
    super(`HTTP ${status}: ${body.slice(0, 200)}`);
  }
}

function checkVersion(obj: { api_version?: unknown }, where: string): void {
  const v = String(obj.api_version ?? '');
  if (v.split('.')[0] !== EXPECTED_API_MAJOR) {
    throw new Error(`${where}: unsupported api_version ${v || '(missing)'}`);
  }
}

export async function getJSON<T extends { api_version?: unknown }>(path: string): Promise<T> {
  const r = await fetch(API_BASE + path, { cache: 'no-store' });
  if (!r.ok) throw new HttpError(r.status, await r.text());
  const data = (await r.json()) as T;
  checkVersion(data, path);
  return data;
}

export interface BinaryResult {
  data: ArrayBuffer;
  headers: Headers;
}

/** Fetch raw bytes. ``path`` is absolute (already including /api/v1) or relative to the API base. */
export async function getBytes(path: string): Promise<BinaryResult> {
  const url = path.startsWith('/api/') ? path : API_BASE + path;
  const r = await fetch(url, { cache: 'no-store' });
  if (!r.ok) throw new HttpError(r.status, await r.text());
  return { data: await r.arrayBuffer(), headers: r.headers };
}

export function apiUrl(path: string): string {
  return path.startsWith('/api/') ? path : API_BASE + path;
}

// ----------------------------------------------------------------------------- WebSocket

export interface StreamHandlers {
  onOpen(): void;
  onClose(reason: string): void;
  onText(msg: Record<string, unknown>): void;
  onBinary(buf: ArrayBuffer): void;
}

/** WebSocket client with capped exponential reconnect. Control messages are plain JSON. */
export class StreamClient {
  private ws: WebSocket | null = null;
  private retry = 0;
  private stopped = false;
  private timer: number | null = null;

  constructor(private readonly handlers: StreamHandlers) {}

  connect(): void {
    this.stopped = false;
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${location.host}${API_BASE}/stream`);
    ws.binaryType = 'arraybuffer';
    this.ws = ws;
    ws.onopen = () => {
      this.retry = 0;
      this.handlers.onOpen();
    };
    ws.onmessage = (ev: MessageEvent) => {
      if (typeof ev.data === 'string') {
        let msg: Record<string, unknown>;
        try {
          msg = JSON.parse(ev.data) as Record<string, unknown>;
        } catch {
          return;
        }
        this.handlers.onText(msg);
      } else if (ev.data instanceof ArrayBuffer) {
        this.handlers.onBinary(ev.data);
      }
    };
    ws.onclose = (ev: CloseEvent) => {
      this.ws = null;
      this.handlers.onClose(ev.reason || `code ${ev.code}`);
      if (!this.stopped) {
        const delay = Math.min(5000, 300 * 2 ** this.retry);
        this.retry += 1;
        this.timer = window.setTimeout(() => this.connect(), delay);
      }
    };
  }

  send(msg: Record<string, unknown>): boolean {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return false;
    this.ws.send(JSON.stringify(msg));
    return true;
  }

  close(): void {
    this.stopped = true;
    if (this.timer !== null) window.clearTimeout(this.timer);
    this.ws?.close();
  }
}

/** Parse the 16-byte ORVB binary header. Returns null for foreign payloads. */
export function parseBinaryHeader(buf: ArrayBuffer): { kind: number; seq: number; index: number; payload: ArrayBuffer } | null {
  if (buf.byteLength < 16) return null;
  const dv = new DataView(buf);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic !== 'ORVB') return null;
  return {
    kind: dv.getUint8(4),
    seq: dv.getUint32(8, true),
    index: dv.getUint32(12, true),
    payload: buf.slice(16),
  };
}
