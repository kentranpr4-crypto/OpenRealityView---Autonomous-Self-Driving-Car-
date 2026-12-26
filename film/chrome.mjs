// Minimal headless-Chrome driver over --remote-debugging-pipe (no npm packages).
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

export async function openPage(url, { width = 1920, height = 1080, args = [] } = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'orv-film-'));
  const proc = spawn('google-chrome', ['--headless=new', '--remote-debugging-pipe', `--user-data-dir=${dir}`, '--no-first-run', '--hide-scrollbars', '--mute-audio',
    '--allow-file-access-from-files', '--force-color-profile=srgb', `--window-size=${width},${height}`, ...args, 'about:blank'], { stdio: ['ignore', 'ignore', 'ignore', 'pipe', 'pipe'] });
  let id = 0, buf = Buffer.alloc(0), sessionId;
  const waiting = new Map(), logs = [];
  proc.stdio[4].on('data', (d) => {
    buf = Buffer.concat([buf, d]);
    for (let i; (i = buf.indexOf(0)) >= 0; buf = buf.subarray(i + 1)) {
      const m = JSON.parse(buf.subarray(0, i).toString());
      if (m.id) { const w = waiting.get(m.id); waiting.delete(m.id); m.error ? w.no(new Error(m.error.message)) : w.ok(m.result); }
      else if (m.method === 'Runtime.exceptionThrown') logs.push(m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text);
    }
  });
  const send = (method, params = {}) => new Promise((ok, no) => {
    waiting.set(++id, { ok, no });
    proc.stdio[3].write(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }) + '\0');
  });
  const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
  ({ sessionId } = await send('Target.attachToTarget', { targetId, flatten: true }));
  await send('Runtime.enable');
  await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false });
  await send('Page.navigate', { url });
  const evaluate = async (expression) => {
    const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
    return r.result.value;
  };
  const shot = async (format = 'jpeg', quality = 96) => Buffer.from((await send('Page.captureScreenshot', format === 'png' ? { format } : { format, quality })).data, 'base64');
  const close = async () => { try { sessionId = undefined; await send('Browser.close'); } catch { proc.kill(); } setTimeout(() => rmSync(dir, { recursive: true, force: true }), 500); };
  return { evaluate, shot, close, logs, send };
}
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
