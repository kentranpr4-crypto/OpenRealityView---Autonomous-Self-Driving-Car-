// Photograph the built showcase page (frontend/dist) at every step of its first scene into runs/film/ui.
import http from 'node:http';
import { mkdirSync, writeFileSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { dirname, extname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { openPage, sleep } from './chrome.mjs';

const repo = join(dirname(fileURLToPath(import.meta.url)), '..'), root = join(repo, 'frontend/dist'), out = join(repo, 'runs/film/ui');
const T = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.jpg': 'image/jpeg' };
mkdirSync(out, { recursive: true });
const s = http.createServer(async (q, r) => {
  try { const p = decodeURIComponent(q.url.split('?')[0]), b = await readFile(join(root, p)); r.writeHead(200, { 'content-type': T[extname(p)] ?? 'application/octet-stream' }); r.end(b); } catch { r.writeHead(404); r.end(); }
}).listen(0, '127.0.0.1', async () => {
  const p = await openPage(`http://127.0.0.1:${s.address().port}/showcase.html`, { args: ['--use-angle=gl'] });
  await sleep(5000);
  await p.evaluate(`(()=>{const b=document.querySelector('.sc-play');b.click()})()`);
  for (let i = 0; i < 60; i++) {
    await p.evaluate(`(()=>{const s=document.querySelector('.sc-scrub');s.value=${i};s.dispatchEvent(new Event('input',{bubbles:true}))})()`);
    await sleep(120);
    writeFileSync(join(out, `${String(i).padStart(5, '0')}.jpg`), await p.shot('jpeg', 93));
  }
  await p.close(); s.close(); setTimeout(() => process.exit(0), 800);
});
