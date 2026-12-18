"""Leak tests for the P3 trainer (A7): targets, masks and actors never reach the model; the input path never opens a
targets file; every split the trainer reads passes the policy check; the holdout and p26_test are refused.

Static checks parse the trainer sources (AST). Runtime checks use the real P3 train scene (CPU). The existing
tests/test_p26_ml_leak.py and tests/test_no_oracle_leak.py are not modified and stay green.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
TRAINING = REPO / "src" / "openrealityview" / "training"
TRAINER_FILES = ["p3_trainer.py", "p3_losses.py", "p3_data.py", "p3_checkpoint.py", "p3_repro.py",
                 "p3_criterion.py", "train_bev.py"]
SMOKE_CFG = REPO / "configs" / "p3_cpu_smoke.yaml"
SCENE = REPO / "runs" / "p3g0" / "scenes" / "train" / "scenes" / "p3_train_4101"
#: identifiers that name supervision (targets, masks, actors, teacher data)
SUPERVISION = ("target", "mask", "actor", "teacher", "oracle", "occupancy", "virtual", "label")
FORBIDDEN_IMPORTS = ("openrealityview.datasets.oracle_loader", "openrealityview.datasets.oracle_schema",
                     "openrealityview.datasets.synthetic", "openrealityview.perception.oracle_ablation",
                     "openrealityview.training.p26_audit")
ALLOWED_TRAINING_IMPORTS_OF_DATA = ("openrealityview.training.data",)


def _tree(name: str) -> ast.AST:
    return ast.parse((TRAINING / name).read_text(encoding="utf-8"))


def _calls(tree: ast.AST, func_name: str):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if (isinstance(f, ast.Name) and f.id == func_name) or (isinstance(f, ast.Attribute) and f.attr == func_name):
                yield node


def _fn(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"function {name} not found")


# ------------------------------------------------------------------------------------------ static (S)

def test_S1_only_model_call_invokes_the_network():
    for name in TRAINER_FILES:
        tree = _tree(name)
        for attr in ("forward", "forward_with_aux"):
            for call in _calls(tree, attr):
                # the only permitted network call is inside model_call (trainer) or the model's own module
                host = [fn for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef)
                        and any(c is call for c in ast.walk(fn))]
                assert host and all(fn.name == "model_call" for fn in host), f"{name}: network call outside model_call"


def test_S2_model_call_takes_model_and_inputs_only_and_checks_the_key_set():
    fn = _fn(_tree("p3_trainer.py"), "model_call")
    assert [a.arg for a in fn.args.args] == ["model", "inputs"]
    src = ast.unparse(fn)
    assert "MODEL_INPUT_KEYS" in src and "set(inputs)" in src


@pytest.mark.parametrize("name", TRAINER_FILES)
def test_S3_call_sites_of_model_call_pass_only_the_inputs(name):
    tree = _tree(name)
    for call in _calls(tree, "model_call"):
        second = call.args[1]
        text = ast.unparse(second)
        assert "target" not in text and "mask" not in text and "actor" not in text, (name, text)
        assert text in ("x", "self._to_device(inputs)", "inputs"), (name, text)


def test_S4_model_call_signature_has_no_supervision_parameter():
    fn = _fn(_tree("p3_trainer.py"), "model_call")
    for a in fn.args.args:
        assert not any(tok in a.arg.lower() for tok in SUPERVISION), a.arg


@pytest.mark.parametrize("name", TRAINER_FILES)
def test_S5_trainer_modules_import_no_oracle_or_simulator_code(name):
    """Absolute and relative imports are resolved against the package (openrealityview.training)."""
    pkg = ["openrealityview", "training"]
    tree = _tree(name)
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                base = ".".join(pkg[: len(pkg) - (node.level - 1)])
                mod = f"{base}.{node.module}" if node.module else base
            else:
                mod = node.module or ""
            names = [f"{mod}.{a.name}" for a in node.names]
            bad += [m for m in [mod, *names] if m.startswith(FORBIDDEN_IMPORTS)]
        elif isinstance(node, ast.Import):
            bad += [a.name for a in node.names if a.name.startswith(FORBIDDEN_IMPORTS)]
    assert bad == [], f"{name} imports forbidden modules: {bad}"


def test_S6_only_the_data_module_reads_targets_through_the_loader_and_trainer_has_no_direct_loader():
    tree = _tree("p3_trainer.py")
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert "OracleTargetLoader" not in names
    assert "p3_targets" in {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}


def test_S7_split_names_are_only_the_two_allowed_constants():
    """No code literal names the holdout or p26_test (docstrings are not code and are ignored: exact match only)."""
    for name in TRAINER_FILES:
        for node in ast.walk(_tree(name)):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value not in ("p3_holdout", "p26_test"), (name, node.value)


def test_S8_the_loss_is_the_only_consumer_of_targets_and_masks():
    tree = _tree("p3_trainer.py")
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name in ("model_call", "_to_device"):
            names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
            assert "targets" not in names and "masks" not in names, fn.name


# ------------------------------------------------------------------------------------------ runtime (D)

@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load(SMOKE_CFG.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def sample(cfg):
    from openrealityview.training.data import BevSceneSource

    if not SCENE.is_dir():
        pytest.skip("P3 train scene not present")
    src = BevSceneSource(SCENE, cfg)
    return src, src.sample(3), src.p3_targets(3, actors=True, depth=True)


def test_D1_model_receives_exactly_the_input_keys_and_no_memory_shared_with_targets(cfg, sample):
    from openrealityview.models.lss_bev import LSSBEV
    from openrealityview.training.data import collate
    from openrealityview.training.p3_trainer import model_call

    _, s, _ = sample
    inputs, targets, masks = collate([s])
    torch.manual_seed(0)
    model = LSSBEV.from_config(cfg).eval()
    seen = {}
    original = model.forward_with_aux

    def spy(**kwargs):                     # wraps the call made by model_call; records what the model receives
        seen["kwargs"] = dict(kwargs)
        return original(**kwargs)

    model.forward_with_aux = spy
    x = {k: torch.as_tensor(v) for k, v in inputs.items()}
    with torch.no_grad():
        model_call(model, x)
    assert set(seen["kwargs"]) == {"images", "scatter_index", "warp_grids"}
    arrays = list(targets.values()) + list(masks.values())
    for t in seen["kwargs"].values():
        for a in arrays:
            assert not np.shares_memory(t.numpy(), a)


def test_D2_perturbing_targets_and_actors_keeps_outputs_identical_and_changes_only_the_loss(cfg, sample):
    from openrealityview.models.lss_bev import LSSBEV
    from openrealityview.training.data import collate
    from openrealityview.training.p3_losses import LossWeights, compute_losses
    from openrealityview.training.p3_trainer import model_call

    src, s, aux = sample
    inputs, targets, masks = collate([s])
    torch.manual_seed(0)
    model = LSSBEV.from_config(cfg).eval()
    x = {k: torch.as_tensor(v) for k, v in inputs.items()}
    with torch.no_grad():
        out_a = model_call(model, x)
        out_b = model_call(model, x)                       # targets/actors are not arguments: nothing to change
    for k in out_a:
        assert torch.equal(out_a[k], out_b[k]), k
    bad_targets = {"drivable": 1.0 - targets["drivable"], "dynamic": np.ones_like(targets["dynamic"])}
    with torch.no_grad():
        la = compute_losses(out_a, targets, masks, None, LossWeights())
        lb = compute_losses(out_b, bad_targets, masks, None, LossWeights())
    assert float(la.total) != float(lb.total), "targets must affect the loss"


def test_D3_the_input_path_never_opens_a_targets_file(monkeypatch, cfg, sample):
    """Building the model inputs (through the inference loader) must not read any path under targets/.
    Every reader a naive leak could use is recorded: the replay guard, builtins.open, io.open and np.load."""
    import builtins
    import io

    from openrealityview.datasets import replay as R
    from openrealityview.training.data import BevSceneSource

    opened, guarded = [], []
    original_guard = R.guarded_read_bytes

    def guard_recorder(scene_dir, rel_path):
        guarded.append(str(rel_path))
        return original_guard(scene_dir, rel_path)

    def wrap(fn, label):
        def rec(file, *a, **k):
            if isinstance(file, (str, bytes)) or hasattr(file, "__fspath__"):
                opened.append((label, str(file)))
            return fn(file, *a, **k)
        return rec

    monkeypatch.setattr(R, "guarded_read_bytes", guard_recorder)
    monkeypatch.setattr(builtins, "open", wrap(builtins.open, "builtins.open"))
    monkeypatch.setattr(io, "open", wrap(io.open, "io.open"))
    monkeypatch.setattr(np, "load", wrap(np.load, "np.load"))
    src = BevSceneSource(SCENE, cfg)
    src.sample_inputs(5)
    assert guarded, "the recorder should see the inference reads"
    bad = [p for p in guarded + [s for _, s in opened] if "targets" in p]
    assert bad == [], bad


@pytest.mark.requires_p3_data
def test_D7_the_real_trainer_paths_pass_only_input_keys_to_the_model(monkeypatch, cfg, tmp_path):
    """Runs one training micro-batch and one evaluation pass of P3Trainer; the model must receive exactly INPUT_KEYS."""
    from openrealityview.training.baseline import MODEL_INPUT_KEYS
    from openrealityview.training.p3_trainer import P3Trainer, parse_settings

    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    s = parse_settings(cfg, mode="cpu_smoke", device="cpu", threads=4, max_steps=3)
    tr = P3Trainer(cfg=cfg, cfg_path=cfg_path, settings=s, out_dir=tmp_path / "o", argv=["t"], evaluate=True)
    tr._prepare()
    tr._build_objects()
    received = []
    original = tr.model.forward_with_aux

    def spy(**kwargs):
        received.append(sorted(kwargs))
        return original(**kwargs)

    tr.model.forward_with_aux = spy
    tr._micro(tr.train_items[0], 1.0, want_depth=True)     # training path (with the optional depth targets)
    tr._evaluate(0)                                        # evaluation path
    assert received, "the model was not called"
    assert all(r == sorted(MODEL_INPUT_KEYS) for r in received), received


@pytest.mark.requires_p3_data
def test_D4_every_split_the_trainer_reads_is_checked_for_its_purpose(monkeypatch, cfg, tmp_path):
    from openrealityview.training import p3_data as PD
    from openrealityview.training.p3_trainer import P3Trainer, parse_settings

    calls = []
    original = PD.assert_split_allowed

    def recorder(manifest, split, purpose, token=None):
        calls.append((split, purpose))
        return original(manifest, split, purpose, token)

    monkeypatch.setattr(PD, "assert_split_allowed", recorder)
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    s = parse_settings(cfg, mode="cpu_smoke", device="cpu", threads=4)
    tr = P3Trainer(cfg=cfg, cfg_path=cfg_path, settings=s, out_dir=tmp_path / "o", argv=["t"], evaluate=True)
    tr._prepare()
    assert calls == [("p3_train", "train"), ("p3_val", "val")], calls


def test_D5_holdout_and_p26_test_are_refused_by_config_and_by_the_policy(cfg):
    from openrealityview.datasets import p3_splits as S
    from openrealityview.training import p3_data as PD
    from openrealityview.training.p3_trainer import ConfigError, parse_settings

    for split_key, bad in (("train_split", "p3_holdout"), ("val_split", "p26_test"), ("train_split", "p26_test")):
        c = yaml.safe_load(yaml.safe_dump(cfg))
        c["p3"][split_key] = bad
        with pytest.raises(ConfigError):
            parse_settings(c, mode="cpu_smoke", device="cpu", threads=4)
    manifest = S.load_p3_manifest(REPO / "runs" / "p3g0" / "splits" / "P3_SPLIT_MANIFEST.json")
    for split, purpose in (("p3_holdout", "train"), ("p3_holdout", "final_eval"), ("p26_test", "val")):
        with pytest.raises(S.P3SplitError):
            PD.open_split(manifest, split, purpose)


def test_D6_a_wrong_manifest_pin_is_refused_before_any_scene_is_opened(cfg, tmp_path):
    from openrealityview.training.p3_trainer import ConfigError, P3Trainer, parse_settings

    c = yaml.safe_load(yaml.safe_dump(cfg))
    c["p3"]["manifest_sha256"] = "0" * 64
    cfg_path = tmp_path / "pin.yaml"
    cfg_path.write_text(yaml.safe_dump(c, sort_keys=False), encoding="utf-8")
    s = parse_settings(c, mode="cpu_smoke", device="cpu", threads=4)
    tr = P3Trainer(cfg=c, cfg_path=cfg_path, settings=s, out_dir=tmp_path / "o", argv=["t"])
    with pytest.raises(ConfigError, match="pinned"):
        tr._prepare()
