#!/usr/bin/env bash
# setup_p6_sim.sh: installs the MetaDrive simulator into the release venv. Stage "sim_setup" (scope p6_setup).
#
#   bash setup_p6_sim.sh --python <venv python>
#
# Why --no-deps for metadrive-simulator: it declares opencv-python, which conflicts with opencv-python-headless (both own
# the cv2 package). The other simulator dependencies are installed explicitly from the list below (the same list as the
# `sim` extra in pyproject.toml, measured on the P6-A host). Nothing else is installed, no sudo, no system packages.
# Exit 0 ok, 2 usage, 22 install failed.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$ROOT" || exit 22
PY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --python) PY="${2:?--python needs a path}"; shift 2 ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "usage: setup_p6_sim.sh --python PATH" >&2; exit 2 ;;
  esac
done
[ -n "$PY" ] && [ -x "$PY" ] || { echo "FAIL: --python must be an executable interpreter (the release venv)" >&2; exit 22; }
PIPF="--disable-pip-version-check --no-input --progress-bar off"
"$PY" -m pip install $PIPF --no-deps "metadrive-simulator==0.4.3" || { echo "FAIL: metadrive-simulator install" >&2; exit 22; }
"$PY" -m pip install $PIPF "panda3d==1.10.13" "panda3d-gltf==0.13" "gymnasium>=0.28" shapely scipy psutil tqdm \
  requests progressbar matplotlib pygame lxml filelock Pygments seaborn \
  || { echo "FAIL: simulator dependency install" >&2; exit 22; }
"$PY" -c "import metadrive, panda3d; print('sim import ok: metadrive', getattr(metadrive, '__version__', '?'), 'panda3d', panda3d.__version__ if hasattr(panda3d,'__version__') else '?')" \
  || { echo "FAIL: metadrive/panda3d do not import" >&2; exit 22; }
echo "SIM SETUP OK"
exit 0
