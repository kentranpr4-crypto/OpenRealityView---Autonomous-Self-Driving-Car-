# OpenRealityView — CPU-only developer commands.
# Nothing here downloads multi-GB data/models, uses the GPU, or installs global software.
# Training targets are GATED (refuse without explicit user approval; see docs/RUN_APPROVAL.md).

PY      ?= .venv/bin/python
PIP     ?= .venv/bin/pip
DATA    ?= examples/fixture
SCENE   ?= $(DATA)/scenes/scene_0000
PORT    ?= 8765
HOST    ?= 127.0.0.1

.PHONY: help gpu-package setup setup-frontend frontend diagnose fixture smoke test check-data \
        demo-synthetic demo-replay bench eval eval-oracle-ablation collect \
        train-bev train-renderer train-bev-dry-run train-renderer-dry-run train-bev-cpu-smoke clean frontend-check

help:
	@echo "setup | setup-frontend | frontend | diagnose | fixture | smoke | test | check-data DATA=..."
	@echo "demo-synthetic | demo-replay DATA=... | bench | eval DATA=... | eval-oracle-ablation"
	@echo "collect (CARLA, optional) | train-bev / train-renderer (GATED) | *-dry-run"

# Lightweight local venv only (no torch, no CUDA). Torch is an approval item (docs/RUN_APPROVAL.md).
setup:
	test -d .venv || python3 -m venv .venv
	$(PIP) install -q --upgrade pip
	$(PIP) install -q -e ".[server,dev]"

# Local node_modules only (~20 MB download, ~80 MB on disk). Requires node >= 20.19.
setup-frontend:
	cd frontend && npm install --no-audit --no-fund

frontend:
	cd frontend && npm run build

diagnose:
	$(PY) scripts/diagnose.py

fixture:
	$(PY) scripts/generate_fixture.py --out runs/fixture_regen   # never overwrite the committed legacy examples/fixture (docs/release/FIXTURE_DETERMINISM.md)

# AC01: unit + import + API smoke, CPU only.
smoke:
	$(PY) -c "import openrealityview, openrealityview.geometry, openrealityview.datasets.replay, openrealityview.perception.pipeline, openrealityview.rendering.geometry_view, openrealityview.rendering.neural_renderer, openrealityview.server.app, openrealityview.training.gate; print('imports OK')"
	$(PY) -m pytest -q tests
	$(PY) scripts/check_dataset.py $(DATA)

test:
	$(PY) -m pytest -q tests

check-data:
	$(PY) scripts/check_dataset.py $(DATA)

# AC02: live in-memory synthetic simulator -> camera-only pipeline -> browser (http://$(HOST):$(PORT)/)
demo-synthetic: frontend-check
	$(PY) scripts/run_demo.py --source synthetic --host $(HOST) --port $(PORT)

demo-replay: frontend-check
	$(PY) scripts/run_demo.py --source replay --data $(SCENE) --host $(HOST) --port $(PORT)

frontend-check:
	@test -f frontend/dist/index.html || (echo "frontend/dist missing: run 'make setup-frontend frontend' (server still serves the API)"; true)

bench:
	$(PY) scripts/run_demo.py --bench --source replay --data $(SCENE) --bench-seconds 5

# Metrics vs oracle targets (evaluation only). Status is UNTRAINED_BASELINE / CAMERA_GEOMETRY.
eval:
	$(PY) scripts/evaluate.py $(SCENE)

eval-oracle-ablation:
	$(PY) scripts/evaluate.py $(SCENE) --oracle-depth

# Optional CARLA; exits non-zero with a helpful message if module/server/version pin are missing.
collect:
	$(PY) scripts/collect_carla.py --config configs/carla.yaml

# GATED: refuse (exit 3) unless --i-have-gpu-approval + token + .local/gpu_approval.json all match.
train-bev:
	$(PY) -m openrealityview.training.train_bev --config configs/train_bev.yaml

train-renderer:
	$(PY) -m openrealityview.training.train_renderer --config configs/renderer.yaml

train-bev-dry-run:
	$(PY) -m openrealityview.training.train_bev --config configs/train_bev.yaml --dry-run

train-renderer-dry-run:
	$(PY) -m openrealityview.training.train_renderer --config configs/renderer.yaml --dry-run

clean:
	rm -rf .pytest_cache runs/evaluate
	find src tests scripts -name __pycache__ -type d -prune -exec rm -rf {} +

# P3-G0 CPU smoke: plumbing only, CUDA hidden, no approval. Label CPU_SMOKE_PLUMBING_ONLY.
# Each invocation writes a new timestamped run directory (an existing run directory is never overwritten).
CPU_SMOKE_OUT ?= runs/p3g0/cpu_smoke/run_$(shell date -u +%Y%m%dT%H%M%SZ)

train-bev-cpu-smoke:
	CUDA_VISIBLE_DEVICES= $(PY) -m openrealityview.training.train_bev --config configs/p3_cpu_smoke.yaml --cpu-smoke --out $(CPU_SMOKE_OUT)

# P3-G2: portable RTX 4090 full-training release archive. CPU only: no GPU, no network, no download.
# Streams the 320 MB dataset (never duplicated on disk). FAILS until every P3-G2 input in release/INCLUDE.txt exists.
gpu-package:
	$(PY) scripts/build_release.py --out dist
