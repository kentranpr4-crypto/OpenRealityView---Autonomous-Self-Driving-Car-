"""Gate S1: a template token copied from documentation must never approve a GPU run. CPU only; no approval is granted
here (every case must be refused)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from openrealityview.training import gate

REPO = Path(__file__).resolve().parents[1]
TRAIN_BEV_CFG = REPO / "configs" / "train_bev.yaml"
VALID = "a-long-local-approval-token-0123456789"


def _file(tmp_path: Path, token: str) -> Path:
    f = tmp_path / "approval.json"
    f.write_text(json.dumps({"token": token, "scope": "train_bev",
                             "config_sha256": hashlib.sha256(TRAIN_BEV_CFG.read_bytes()).hexdigest(),
                             "max_gpu_hours": 0.5}), encoding="utf-8")
    return f


@pytest.mark.parametrize("token", [
    "<USER_FILLS_<=16_CHARS>",          # the template from docs (contains '<' and '>')
    "<USER_FILLS_>=16_CHARS>",
    "USER_FILLS_16_CHARS_TOKEN",         # prefix, no brackets
    "user_fills_something_long_12345",   # case-insensitive prefix
    "<USER>abcdefghijklmnop",            # '<' and '>' inside a long string
    "a valid looking token with spaces", # whitespace
    "tokentokentoken\ttoken123",         # tab
])
def test_template_tokens_in_the_env_are_refused(token, tmp_path):
    f = _file(tmp_path, token)
    d = gate.check_gpu_approval(scope="train_bev", config_path=TRAIN_BEV_CFG, flag_present=True,
                                env={gate.ENV_TOKEN: token}, approval_file=f)
    assert not d.approved
    assert any(gate.ENV_TOKEN in r for r in d.reasons)


def test_template_token_in_the_approval_file_is_refused_even_if_env_matches(tmp_path):
    template = "<USER_FILLS_<=16_CHARS>"
    f = _file(tmp_path, template)
    d = gate.check_gpu_approval(scope="train_bev", config_path=TRAIN_BEV_CFG, flag_present=True,
                                env={gate.ENV_TOKEN: template}, approval_file=f)
    assert not d.approved
    assert any("template placeholder" in r for r in d.reasons)


def test_template_token_in_the_file_with_a_valid_env_token_is_refused(tmp_path):
    f = _file(tmp_path, "USER_FILLS_<replace with your approval token here>")
    d = gate.check_gpu_approval(scope="train_bev", config_path=TRAIN_BEV_CFG, flag_present=True,
                                env={gate.ENV_TOKEN: VALID}, approval_file=f)
    assert not d.approved and any("template placeholder" in r for r in d.reasons)


def test_a_real_random_token_is_still_accepted(tmp_path):
    f = _file(tmp_path, VALID)
    d = gate.check_gpu_approval(scope="train_bev", config_path=TRAIN_BEV_CFG, flag_present=True,
                                env={gate.ENV_TOKEN: VALID}, approval_file=f)
    assert d.approved and d.reasons == ()


def test_is_template_token_helper():
    assert gate.is_template_token("<USER_FILLS_<=16_CHARS>")
    assert gate.is_template_token("USER_FILLS_anything_here_1")
    assert gate.is_template_token("has space inside the token 1")
    assert not gate.is_template_token(VALID)
    assert not gate.is_template_token("Xk9mQ2vR7pLz0sTb")
