#!/usr/bin/env bash
# Film the takes, compute the predictions, render the pages and the music, and write docs/media. Needs local run data, google-chrome, node, ffmpeg.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2
F=runs/film; mkdir -p $F docs/media
take() { local o=$1; shift; [ -f $F/$o/frames.json ] || .venv/bin/python scripts/film_capture.py --out $F/$o "$@" > $F/$o.log 2>&1; }
( take own --seed 6122 --start 126; take rig --seed 6128 --start 84 --stop 122 --every 2 --rig --size 640x360; take open --seed 6128 --start 3 --stop 34 --every 2 --shot front --orbit 9 ) & a=$!
( take brake --seed 6122 --start 126 --brake-at 141 --tail 16; take round --seed 6126 --start 20 --stop 76 --every 2 --shot high; take arrive --seed 6126 --start 164 --every 2; take low --seed 6100 --start 122 --stop 160 --every 2 --shot low ) & b=$!
wait $a; wait $b
for p in 6122:120:151 6126:20:76 6126:164:197; do
  f=${p%:*}; [ -f $F/pred_${f/:/_}.json ] || .venv/bin/python scripts/film_predictions.py $p
done
[ -f $F/ui/00059.jpg ] || node film/capture_ui.mjs
.venv/bin/python film/build_data.py
.venv/bin/python film/music.py 89.96 $F/music.wav
node film/render.mjs video $F/film_silent.mp4 3
ffmpeg -y -loglevel error -i $F/film_silent.mp4 -i $F/music.wav -c:v libx264 -preset medium -crf 23 -pix_fmt yuv420p -movflags +faststart -c:a aac -b:a 160k -shortest docs/media/openrealityview_film.mp4
