// Render film/film.html frame by frame. node film/render.mjs stills 100,300 OUTDIR | node film/render.mjs video OUT.mp4 [workers]
import { spawn } from 'node:child_process';
import { mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { resolve, dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { openPage, sleep } from './chrome.mjs';

const url = 'file://' + join(dirname(fileURLToPath(import.meta.url)), 'film.html');
async function open() {
  const p = await openPage(url);
  for (let i = 0; i < 100 && !(await p.evaluate('window.READY===true')); i++) await sleep(100);
  if (p.logs.length) throw new Error(p.logs.join('\n'));
  return p;
}
const [mode, a, b] = process.argv.slice(2);
if (mode === 'stills') {
  mkdirSync(b, { recursive: true });
  const p = await open();
  console.log('total', await p.evaluate('TOTAL'), 'starts', JSON.stringify(await p.evaluate('STARTS')));
  for (const f of a.split(',').map(Number)) { await p.evaluate(`renderFrame(${f})`); writeFileSync(join(b, `${String(f).padStart(4, '0')}.jpg`), await p.shot('jpeg', 90)); }
  await p.close();
} else {
  const out = resolve(a), n = Number(b ?? 3), first = await open(), total = await first.evaluate('TOTAL');
  await first.close();
  const parts = [...Array(n).keys()].map((k) => [Math.round(total * k / n), Math.round(total * (k + 1) / n), `${out}.part${k}.mp4`]);
  await Promise.all(parts.map(async ([from, to, file]) => {
    const p = await open(), ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', '25', '-c:v', 'mjpeg', '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '14', '-pix_fmt', 'yuv420p', '-threads', '3', file], { stdio: ['pipe', 'inherit', 'inherit'] });
    for (let f = from; f < to; f++) { await p.evaluate(`renderFrame(${f})`); if (!ff.stdin.write(await p.shot('jpeg', 97))) await new Promise((r) => ff.stdin.once('drain', r)); }
    ff.stdin.end(); await new Promise((r) => ff.on('close', r)); await p.close();
  }));
  writeFileSync(`${out}.txt`, parts.map((x) => `file '${x[2]}'`).join('\n'));
  await new Promise((r) => spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', `${out}.txt`, '-c', 'copy', out], { stdio: 'inherit' }).on('close', r));
  for (const x of [...parts.map((q) => q[2]), `${out}.txt`]) rmSync(x);
  console.log('frames', total, out);
}
setTimeout(() => process.exit(0), 800);
