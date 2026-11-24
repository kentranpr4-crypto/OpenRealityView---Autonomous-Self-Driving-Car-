"""P26 ML leak tests: oracle targets must never enter the model inference path.

Extends tests/test_no_oracle_leak.py (not modified) to the torch models and the training data loader.

Static (AST/import):
  S1  models/*.py import nothing from datasets/perception/rendering/server/training.
  S2  the oracle loader is imported only by training/data.py; the input-path methods of BevSceneSource name no
      oracle object.
Dynamic:
  D1  the loader's inputs are exactly the allow-list, and building them never opens an oracle file.
  D2  model forward signatures take inputs only (no target-like parameter).
  D3  model_forward receives input tensors that share no memory with any target array.
  D4  changing targets/masks leaves model outputs bit-identical, changing inputs changes them, and changing targets
      changes the loss (targets are consumed by the loss only).
Planted violations (self-tests; nothing planted is left in src):
  P1-P3  each checker flags a planted leak; P4 monkeypatched leak is refused at sample construction.
"""

from __future__ import annotations

import ast
import builtins
import inspect
import io
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from openrealityview.datasets.schema import forbidden_fields_in, is_forbidden_inference_path

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "openrealityview"
FIXTURE_SCENE = REPO / "examples" / "fixture" / "scenes" / "scene_0000"
TRAIN_CFG = REPO / "configs" / "train_bev.yaml"

from openrealityview.models import lss_bev as lss_mod  # noqa: E402
from openrealityview.models import novel_view_unet as unet_mod  # noqa: E402
from openrealityview.models.lss_bev import LSSBEV  # noqa: E402
from openrealityview.models.novel_view_unet import NovelViewUNet  # noqa: E402
from openrealityview.training import baseline as BL  # noqa: E402
from openrealityview.training import data as D  # noqa: E402

#: Packages a model module must never import (training imports models, so models must not import training).
MODEL_FORBIDDEN_PREFIXES = (
    "openrealityview.datasets",
    "openrealityview.perception",
    "openrealityview.rendering",
    "openrealityview.server",
    "openrealityview.training",
)
ORACLE_MODULES = ("openrealityview.datasets.oracle_loader", "openrealityview.datasets.oracle_schema",
                  "openrealityview.datasets.synthetic", "openrealityview.perception.oracle_ablation")
#: Identifiers that name oracle or target data (lower-case substring match).
ORACLE_TOKENS = ("oracle", "occupancy", "target", "teacher", "actor", "virtual_rgb", "load_extent", "lidar")
#: Input-path methods of BevSceneSource: must name no oracle object.
INPUT_PATH_METHODS = ("__init__", "sample_indices", "sample_inputs", "_scatter_index", "_observable",
                        "_observable_ground_fov")


# ------------------------------------------------------------------------------------------ AST helpers

def _absolute_module(node: ast.AST, module_name: str) -> list:
    """Absolute dotted names imported by one Import / ImportFrom node (level-aware)."""
    out = []
    if isinstance(node, ast.Import):
        out = [a.name for a in node.names]
    elif isinstance(node, ast.ImportFrom):
        mod = node.module or ""
        if node.level:
            parts = module_name.split(".")
            base = ".".join(parts[: len(parts) - node.level])
            mod = f"{base}.{mod}" if mod else base
        out = [mod] + [f"{mod}.{a.name}" for a in node.names]
    return out


def import_violations(text: str, module_name: str, forbidden_prefixes: tuple, forbidden_exact: tuple = ()) -> list:
    tree = ast.parse(text)
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for name in _absolute_module(node, module_name):
                if name.startswith(forbidden_prefixes) or name in forbidden_exact:
                    bad.append(f"{module_name} imports {name}")
    return bad


def _method_tokens(tree: ast.AST, class_name: str, method_names: tuple) -> list:
    """(method, token) pairs: identifiers / attribute names / string literals inside the named methods."""
    found = []
    for cls in ast.walk(tree):
        if isinstance(cls, ast.ClassDef) and cls.name == class_name:
            for fn in cls.body:
                if isinstance(fn, ast.FunctionDef) and fn.name in method_names:
                    for sub in ast.walk(fn):
                        names = []
                        if isinstance(sub, ast.Name):
                            names.append(sub.id)
                        elif isinstance(sub, ast.Attribute):
                            names.append(sub.attr)
                        elif isinstance(sub, ast.arg):
                            names.append(sub.arg)
                        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                            names.append(sub.value)
                        for n in names:
                            low = n.lower()
                            for tok in ORACLE_TOKENS:
                                if tok in low:
                                    found.append((fn.name, n, tok))
    return found


def input_path_token_violations(text: str) -> list:
    return [f"{m}: {n!r} contains {t!r}" for m, n, t in _method_tokens(ast.parse(text), "BevSceneSource",
                                                                         INPUT_PATH_METHODS)]


def forward_param_violations(fn) -> list:
    """Parameter names of a model forward that look like oracle/target data."""
    params = [p for p in inspect.signature(fn).parameters if p != "self"]
    return [f"{fn.__qualname__} parameter {p!r} contains {tok!r}"
            for p in params for tok in ORACLE_TOKENS if tok in p.lower()]


def input_key_violations(keys) -> list:
    """Input dict keys outside the allow-list, or matching forbidden fields."""
    bad = [f"key {k!r} not in allow-list" for k in keys if k not in D.INPUT_KEYS]
    bad += [f"key {k!r} is a forbidden field" for k in forbidden_fields_in(keys)]
    return bad


def _kw_module_name(path: Path) -> str:
    return "openrealityview." + ".".join(path.relative_to(SRC).with_suffix("").parts)


# ------------------------------------------------------------------------------------------ fixtures

@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


@pytest.fixture(scope="module")
def tiny_cfg():
    return D.tiny_config(yaml.safe_load(TRAIN_CFG.read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def source(tiny_cfg):
    if not FIXTURE_SCENE.is_dir():
        pytest.skip("fixture scene missing")
    return D.BevSceneSource(FIXTURE_SCENE, tiny_cfg)


# ------------------------------------------------------------------------------------------ S: static

MODEL_FILES = sorted((SRC / "models").glob("*.py"))
TRAINING_FILES = sorted((SRC / "training").glob("*.py"))


@pytest.mark.parametrize("path", MODEL_FILES, ids=lambda p: p.name)
def test_S1_model_modules_import_no_oracle_or_pipeline_code(path: Path):
    assert import_violations(path.read_text(encoding="utf-8"), _kw_module_name(path),
                             MODEL_FORBIDDEN_PREFIXES, ORACLE_MODULES) == []


#: Training modules allowed to import the oracle loader: the label path of the loader, and the OFFLINE label audit.
ORACLE_LOADER_IMPORTERS = {"data.py", "p26_audit.py"}
#: Training-step modules that must not import the audit or the oracle loader (they run the model).
STEP_MODULES = {"baseline.py", "p26_cpu_measure.py", "__init__.py"}


@pytest.mark.parametrize("path", TRAINING_FILES, ids=lambda p: p.name)
def test_S2_only_label_modules_import_the_oracle_loader(path: Path):
    text = path.read_text(encoding="utf-8")
    module = _kw_module_name(path)
    # the simulator and the oracle ablation are forbidden in every training module
    never = import_violations(text, module, ("openrealityview.datasets.synthetic",
                                             "openrealityview.perception.oracle_ablation"))
    assert never == [], never
    loader_imports = import_violations(text, module, ("openrealityview.datasets.oracle_loader",))
    if path.name in ORACLE_LOADER_IMPORTERS:
        assert loader_imports, f"{path.name} is expected to import the oracle loader (label path / audit)"
    else:
        assert loader_imports == [], f"{path.name} must not import the oracle loader"
    if path.name in STEP_MODULES:
        assert import_violations(text, module, ("openrealityview.training.p26_audit",)) == []


def test_S2_input_path_methods_name_no_oracle_object():
    text = (SRC / "training" / "data.py").read_text(encoding="utf-8")
    assert input_path_token_violations(text) == []


def test_S2_oracle_reader_is_used_only_in_targets_method():
    tree = ast.parse((SRC / "training" / "data.py").read_text(encoding="utf-8"))
    users = set()
    for cls in ast.walk(tree):
        if isinstance(cls, ast.ClassDef):
            for fn in cls.body:
                if isinstance(fn, ast.FunctionDef):
                    for sub in ast.walk(fn):
                        if isinstance(sub, ast.Name) and sub.id == "OracleTargetLoader":
                            users.add(fn.name)
    assert users == {"_targets"}, users


# ------------------------------------------------------------------------------------------ D1: loader inputs

def test_D1_loader_inputs_are_exactly_the_allow_list(source):
    s = source.sample(5)
    assert tuple(sorted(s.inputs)) == tuple(sorted(D.INPUT_KEYS))
    assert input_key_violations(s.inputs) == []
    assert tuple(sorted(s.targets)) == tuple(sorted(D.TARGET_KEYS))
    assert tuple(sorted(s.masks)) == tuple(sorted(D.MASK_KEYS))
    assert set(s.inputs).isdisjoint(s.targets) and set(s.inputs).isdisjoint(s.masks)


def test_D1_building_inputs_never_opens_an_oracle_file(source, monkeypatch):
    """Oracle reader and target paths are blocked; inputs and the observable mask must still build."""
    from openrealityview.datasets import oracle_loader as OL

    def boom(*a, **k):
        raise AssertionError("oracle reader used on the input path")

    monkeypatch.setattr(OL.OracleTargetLoader, "__init__", boom)
    monkeypatch.setattr(OL.OracleTargetLoader, "load", boom)
    monkeypatch.setattr(OL.OracleTargetLoader, "load_extent", boom)
    scene_str = str(FIXTURE_SCENE.resolve())
    attempted = []

    def guard(name, original):
        def wrapper(file, *args, **kwargs):
            if isinstance(file, (str, bytes, os.PathLike)):
                p = os.fsdecode(file).replace("\\", "/")
                if p.startswith(scene_str + "/") and is_forbidden_inference_path(p[len(scene_str) + 1:]):
                    attempted.append((name, p))
                    raise PermissionError(f"oracle path opened by input path via {name}")
            return original(file, *args, **kwargs)
        return wrapper

    monkeypatch.setattr(builtins, "open", guard("builtins.open", builtins.open))
    monkeypatch.setattr(io, "open", guard("io.open", io.open))
    monkeypatch.setattr(np, "load", guard("np.load", np.load))
    monkeypatch.setattr(cv2, "imread", guard("cv2.imread", cv2.imread))
    inputs = source.sample_inputs(5)
    obs = source._observable()
    assert tuple(sorted(inputs)) == tuple(sorted(D.INPUT_KEYS))
    assert obs.shape == (source.spec.rows, source.spec.cols)
    assert attempted == [], attempted


# ------------------------------------------------------------------------------------------ D2: signatures

def test_D2_model_forward_signatures_take_inputs_only():
    assert tuple(p for p in inspect.signature(LSSBEV.forward).parameters if p != "self") == D.INPUT_KEYS
    assert BL.MODEL_INPUT_KEYS == D.INPUT_KEYS
    assert forward_param_violations(LSSBEV.forward) == []
    assert forward_param_violations(NovelViewUNet.forward) == []
    assert forward_param_violations(LSSBEV.lift) == []
    assert forward_param_violations(LSSBEV.splat) == []


# ------------------------------------------------------------------------------------------ D3/D4: runtime

class _Recorder(dict):
    """dict that records every key read through __getitem__ (targets/masks must be read by the loss only)."""

    def __init__(self, data, name):
        super().__init__(data)
        self.name = name
        self.reads = []

    def __getitem__(self, key):
        self.reads.append(key)
        return super().__getitem__(key)


def _as_torch(inputs):
    return {k: torch.as_tensor(v) for k, v in inputs.items()}


def _model(tiny_cfg, seed=0):
    torch.manual_seed(seed)
    return LSSBEV.from_config(tiny_cfg).eval()


def test_D3_model_inputs_share_no_memory_with_targets(source, tiny_cfg):
    inputs, targets, masks = D.collate([source.sample(5), source.sample(12)])
    model = _model(tiny_cfg)
    seen = []

    def pre_hook(mod, args, kwargs):
        seen.extend(list(kwargs.values()))

    model.register_forward_pre_hook(pre_hook, with_kwargs=True)
    x = _as_torch(inputs)
    with torch.no_grad():
        BL.model_forward(model, x)
    assert len(seen) == 3, "expected exactly the three model inputs"
    target_arrays = list(targets.values()) + list(masks.values())
    for t in seen:
        arr = t.numpy()
        for tgt in target_arrays:
            assert not np.shares_memory(arr, tgt)


def test_D4_targets_and_masks_are_read_by_the_loss_only(source, tiny_cfg):
    inputs, targets, masks = D.collate([source.sample(5)])
    model = _model(tiny_cfg)
    tg, mk = _Recorder(targets, "targets"), _Recorder(masks, "masks")
    with torch.no_grad():
        out = BL.model_forward(model, _as_torch(inputs))
    assert tg.reads == [] and mk.reads == [], "targets/masks touched before the loss"
    with torch.no_grad():
        BL.bev_loss(out, tg, mk)
    assert set(tg.reads) == {"drivable", "dynamic"}
    assert set(mk.reads) == {"observable"}


def test_D4_changing_targets_keeps_outputs_identical_and_changes_loss(source, tiny_cfg):
    inputs, targets, masks = D.collate([source.sample(5), source.sample(12)])
    model = _model(tiny_cfg)
    x = _as_torch(inputs)
    perturbed = {
        "drivable": 1.0 - targets["drivable"],
        "dynamic": np.ones_like(targets["dynamic"]),
        "occupancy_class": (targets["occupancy_class"] + 1) % 3,
    }
    with torch.no_grad():
        out_a = BL.model_forward(model, x)
        out_b = BL.model_forward(model, x)  # same inputs, targets are not an argument of the forward
        loss_a = BL.bev_loss(out_a, targets, masks)["total"]
        loss_b = BL.bev_loss(out_b, perturbed, masks)["total"]
    for k in out_a:
        assert torch.equal(out_a[k], out_b[k]), k
    assert float(loss_a) != float(loss_b), "targets do not affect the loss"


def test_D4_changing_inputs_changes_outputs(source, tiny_cfg):
    inputs, _, _ = D.collate([source.sample(5)])
    model = _model(tiny_cfg)
    x = _as_torch(inputs)
    x2 = dict(x)
    x2["images"] = torch.clamp(x["images"] + 0.25, 0.0, 1.0)
    with torch.no_grad():
        o1 = BL.model_forward(model, x)
        o2 = BL.model_forward(model, x2)
    assert any(not torch.equal(o1[k], o2[k]) for k in o1), "inputs do not affect the outputs"


def test_D4_model_forward_rejects_extra_keys(source, tiny_cfg):
    inputs, targets, _ = D.collate([source.sample(5)])
    model = _model(tiny_cfg)
    bad = dict(_as_torch(inputs))
    bad["drivable"] = torch.as_tensor(targets["drivable"])
    with pytest.raises(KeyError):
        BL.model_forward(model, bad)


# ------------------------------------------------------------------------------------------ P: planted violations

def test_P1_planted_model_import_of_oracle_loader_is_flagged():
    planted = (
        "from ..datasets.oracle_loader import OracleTargetLoader\n"
        "import openrealityview.datasets.oracle_schema\n"
        "def f(): return OracleTargetLoader\n"
    )
    v = import_violations(planted, "openrealityview.models.planted", MODEL_FORBIDDEN_PREFIXES, ORACLE_MODULES)
    assert any("oracle_loader" in x for x in v) and any("oracle_schema" in x for x in v)


def test_P2_planted_input_path_reference_to_targets_is_flagged():
    planted = (
        "class BevSceneSource:\n"
        "    def sample_inputs(self, index):\n"
        "        reader = OracleTargetLoader(self.scene_dir)\n"
        "        return {'images': reader.load(index).occupancy}\n"
    )
    v = input_path_token_violations(planted)
    assert any("sample_inputs" in x for x in v)
    assert any("OracleTargetLoader" in x for x in v) and any("occupancy" in x for x in v)


def test_P3_planted_target_parameter_in_forward_is_flagged():
    class Leaky(torch.nn.Module):
        def forward(self, images, scatter_index, warp_grids, targets):
            return {}

    assert forward_param_violations(Leaky.forward) != []


def test_P3_planted_target_read_inside_the_model_path_is_recorded(source, tiny_cfg):
    """A leaky step that reads targets before the loss is detected by the recorder used in D4."""
    inputs, targets, masks = D.collate([source.sample(5)])
    tg = _Recorder(targets, "targets")
    model = _model(tiny_cfg)

    def leaky_forward(model, inputs, targets):
        _ = targets["drivable"]              # planted: target used as a model input
        return BL.model_forward(model, inputs)

    with torch.no_grad():
        leaky_forward(model, _as_torch(inputs), tg)
    assert tg.reads == ["drivable"], "recorder failed to detect the planted read"


def test_P4_monkeypatched_target_in_inputs_is_refused_at_construction(source, monkeypatch):
    original = D.BevSceneSource.sample_inputs

    def leaky_inputs(self, index):
        out = original(self, index)
        out["drivable"] = self._targets(self.reader.frame_ids[index])["drivable"]   # planted leak
        return out

    monkeypatch.setattr(D.BevSceneSource, "sample_inputs", leaky_inputs)
    with pytest.raises(ValueError, match="inputs keys"):
        source.sample(5)


def test_P5_input_key_checker_flags_planted_keys():
    v = input_key_violations(["images", "scatter_index", "warp_grids", "drivable", "actors"])
    assert any("drivable" in x for x in v) and any("actors" in x for x in v)
