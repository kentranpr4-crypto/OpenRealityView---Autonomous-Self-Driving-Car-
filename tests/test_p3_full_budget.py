"""P3-G2 budget ledger: accounting policy, crash recovery, cap rules and resume rules. Fake clock, tmp dirs only."""

from __future__ import annotations

import json

import pytest

from openrealityview.training import p3_budget_ledger as L


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


def _cap(hours=0.5, cfg=0.5, dev=None):
    return L.effective_cap(hours, cfg, dev_override_s=dev)


def _new(tmp_path, clk, cap=None):
    return L.BudgetLedger.load_or_create(tmp_path / "budget" / "ledger.json", run_id="r1", label="GPU_FULL",
                                         mode="full", cap=cap or _cap(), clock=clk)


def test_effective_cap_is_the_minimum_of_approval_and_config():
    assert L.effective_cap(0.5, 0.5)["effective_s"] == pytest.approx(1800.0)
    assert L.effective_cap(2.0, 0.5)["effective_s"] == pytest.approx(1800.0)
    assert L.effective_cap(0.25, 0.5)["effective_s"] == pytest.approx(900.0)
    with pytest.raises(L.LedgerError):
        L.effective_cap(0.0, 0.5)
    with pytest.raises(L.LedgerError):
        L.effective_cap(0.5, None)


def test_dev_override_replaces_the_config_cap_but_never_the_approval():
    assert L.effective_cap(0.5, 0.5, dev_override_s=60)["effective_s"] == pytest.approx(60.0)
    assert L.effective_cap(0.01, 0.5, dev_override_s=600)["effective_s"] == pytest.approx(36.0)


def test_segments_are_charged_by_wall_time_and_summed(tmp_path):
    clk = FakeClock()
    led = _new(tmp_path, clk)
    led.open_segment("smoke", stage="smoke", pid=1)
    clk.advance(100)
    assert led.close_segment("ok") == pytest.approx(100.0)
    led.open_segment("train", stage="train", pid=2)
    clk.advance(250.5)
    assert led.spent_s() == pytest.approx(350.5)
    assert led.close_segment("ok") == pytest.approx(250.5)
    assert led.spent_s() == pytest.approx(350.5)
    assert led.remaining_s() == pytest.approx(1800.0 - 350.5)


def test_only_one_open_segment_at_a_time(tmp_path):
    clk = FakeClock()
    led = _new(tmp_path, clk)
    led.open_segment("train", stage="train", pid=1)
    with pytest.raises(L.LedgerError):
        led.open_segment("smoke", stage="smoke", pid=1)


def test_persisted_totals_survive_a_reload_and_are_never_double_counted(tmp_path):
    clk = FakeClock()
    led = _new(tmp_path, clk)
    led.open_segment("train", stage="train", pid=1)
    clk.advance(40)
    led.close_segment("ok")
    raw = json.loads((tmp_path / "budget" / "ledger.json").read_text())
    assert raw["segments"][0]["elapsed_s"] == pytest.approx(40.0)
    # a second process with a new clock sees the same total: the trainer's checkpoint elapsed_s is not an input
    clk2 = FakeClock()
    led2 = L.BudgetLedger.load_or_create(tmp_path / "budget" / "ledger.json", run_id="r1", label="GPU_FULL",
                                         mode="full", cap=_cap(), clock=clk2)
    assert led2.spent_s() == pytest.approx(40.0)


def test_ledger_of_another_run_or_label_is_refused(tmp_path):
    clk = FakeClock()
    _new(tmp_path, clk)
    with pytest.raises(L.LedgerError):
        L.BudgetLedger.load_or_create(tmp_path / "budget" / "ledger.json", run_id="other", label="GPU_FULL",
                                      mode="full", cap=_cap(), clock=clk)
    with pytest.raises(L.LedgerError):
        L.BudgetLedger.load_or_create(tmp_path / "budget" / "ledger.json", run_id="r1", label="CPU_MINI_DEV_ONLY",
                                      mode="cpu_mini", cap=_cap(), clock=clk)


def test_crashed_segment_is_recovered_with_heartbeat_plus_slack(tmp_path):
    clk = FakeClock()
    led = _new(tmp_path, clk)
    led.open_segment("train", stage="train", pid=99)
    clk.advance(30)
    led.heartbeat()                    # first call: written (no write happened since the segment opened at t=0)
    clk.advance(L.HEARTBEAT_MIN_INTERVAL_S)
    led.heartbeat()                    # 15 s later: written again; the heartbeat value is 45 s
    # the process dies here (no close). A new process recovers:
    clk2 = FakeClock()
    led2 = L.BudgetLedger.load_or_create(tmp_path / "budget" / "ledger.json", run_id="r1", label="GPU_FULL",
                                         mode="full", cap=_cap(), clock=clk2)
    rec = led2.recover_open_segments()
    assert len(rec) == 1 and rec[0]["status"] == "RECOVERED"
    assert led2.spent_s() == pytest.approx(45.0 + L.RECOVERY_SLACK_S)   # last heartbeat + bounded slack
    assert led2.recover_open_segments() == []            # charged once


def test_check_is_strict_greater_than_the_cap(tmp_path):
    clk = FakeClock()
    led = _new(tmp_path, clk, cap=_cap(hours=0.5, cfg=0.5, dev=None))
    led.open_segment("train", stage="train", pid=1)
    clk.advance(1800.0)
    assert led.check() is None                            # equal is not exceeded
    clk.advance(0.5)
    reason = led.check()
    assert reason and "effective cap" in reason


def test_exhaustion_blocks_a_start_and_a_resume_at_the_same_cap(tmp_path):
    clk = FakeClock()
    led = _new(tmp_path, clk)
    led.open_segment("train", stage="train", pid=1)
    clk.advance(2000)
    led.close_segment("BUDGET")
    led.mark_exhausted("over the cap in a test")
    assert led.data["status"] == "BUDGET_EXHAUSTED"
    with pytest.raises(L.LedgerRefused, match="budget exhausted"):
        led.assert_can_start()
    with pytest.raises(L.LedgerRefused, match="higher max_gpu_hours"):
        led.assert_resumable(_cap(hours=0.5, cfg=0.5))
    with pytest.raises(L.LedgerRefused):
        led.assert_resumable(_cap(hours=0.5, cfg=0.5))   # the same cap is never enough


def test_a_raised_cap_reopens_the_ledger_and_keeps_history(tmp_path):
    clk = FakeClock()
    led = _new(tmp_path, clk)
    led.open_segment("train", stage="train", pid=1)
    clk.advance(2000)
    led.close_segment("BUDGET")
    led.mark_exhausted("x")
    new = _cap(hours=1.0, cfg=0.75)                       # the config cap was raised (a config edit)
    assert led.assert_resumable(new) is True
    led.set_cap(new, reason="renewed")
    assert led.data["status"] == "OK" and led.data["exhausted"] is None
    assert len(led.data["exhausted_history"]) == 1 and len(led.data["cap_history"]) == 2
    led.assert_can_start()


def test_a_raised_cap_below_the_spent_time_is_refused(tmp_path):
    clk = FakeClock()
    led = _new(tmp_path, clk)
    led.open_segment("train", stage="train", pid=1)
    clk.advance(2000)
    led.close_segment("BUDGET")
    led.mark_exhausted("x")
    with pytest.raises(L.LedgerRefused, match="already reaches"):
        led.assert_resumable(L.effective_cap(1.0, 0.55))   # raised, but spent 2000 s >= 0.55 h = 1980 s


# ------------------------------------------------------------------------------------------ P3-G2-FIX D3: approval pool

SHA_A = "a" * 64
SHA_B = "b" * 64


def _run_ledger(outputs, run, clk, *, sha=SHA_A, mode="full", label=None, cap=None):
    label = label or ("GPU_FULL" if mode == "full" else "CPU_MINI_DEV_ONLY")
    return L.BudgetLedger.load_or_create(outputs / run / "budget" / "ledger.json", run_id=run, label=label, mode=mode,
                                         cap=cap or _cap(), clock=clk, approval_sha256=sha)


def test_the_approval_pool_is_shared_by_every_run_under_the_same_approval(tmp_path):
    """D3: a fresh run under the SAME approval draws on what the earlier run already spent (1200 s of 1800 s here)."""
    outputs = tmp_path / "outputs"
    clk = FakeClock()
    a = _run_ledger(outputs, "p3full_A", clk)
    a.attach_approval_pool(outputs)
    a.open_segment("train", stage="train", pid=1)
    clk.advance(1200)
    a.close_segment("ok")

    clk2 = FakeClock()
    b = _run_ledger(outputs, "p3full_B", clk2)
    assert b.attach_approval_pool(outputs) == pytest.approx(1200.0)
    b.assert_can_start()                                   # 1200 < 1800: a fresh run may start
    b.open_segment("train", stage="train", pid=2)
    clk2.advance(500)
    assert b.check() is None                               # 1700 s in the pool: still within the cap
    clk2.advance(200)
    reason = b.check()                                     # 1900 s: the shared pool is exceeded
    assert reason and "cumulative for this approval" in reason
    b.close_segment("BUDGET")
    b.mark_exhausted("pool exceeded")

    clk3 = FakeClock()
    c = _run_ledger(outputs, "p3full_C", clk3)
    assert c.attach_approval_pool(outputs) == pytest.approx(1900.0)
    with pytest.raises(L.BudgetSpent, match="budget exhausted for this approval"):
        c.assert_can_start()                                # a fresh run does NOT get a fresh budget


def test_a_new_approval_file_starts_a_new_pool(tmp_path):
    """D3: renewal = a new approval (new token -> new file sha256): the old pool does not apply."""
    outputs = tmp_path / "outputs"
    clk = FakeClock()
    a = _run_ledger(outputs, "p3full_A", clk, sha=SHA_A)
    a.attach_approval_pool(outputs)
    a.open_segment("train", stage="train", pid=1)
    clk.advance(2000)
    a.close_segment("BUDGET")
    clk2 = FakeClock()
    b = _run_ledger(outputs, "p3full_B", clk2, sha=SHA_B)
    assert b.attach_approval_pool(outputs) == 0.0
    b.assert_can_start()
    assert b.approval_remaining_s() == pytest.approx(1800.0)


def test_cpu_mini_runs_never_consume_the_full_mode_pool_of_the_same_approval(tmp_path):
    """D3: the pool is keyed by (approval sha256, mode). A cpu-mini developer run is not a full-mode charge."""
    outputs = tmp_path / "outputs"
    clk = FakeClock()
    dev = _run_ledger(outputs, "cpu-mini_dev", clk, sha=SHA_A, mode="cpu_mini", cap=_cap(dev=600))
    dev.attach_approval_pool(outputs)
    dev.open_segment("train", stage="train", pid=1)
    clk.advance(600)
    dev.close_segment("ok")
    clk2 = FakeClock()
    full = _run_ledger(outputs, "p3full_F", clk2, sha=SHA_A)
    assert full.attach_approval_pool(outputs) == 0.0
    full.assert_can_start()
    clk3 = FakeClock()
    mini2 = _run_ledger(outputs, "cpu-mini_dev2", clk3, sha=SHA_A, mode="cpu_mini", cap=_cap(dev=600))
    assert mini2.attach_approval_pool(outputs) == pytest.approx(600.0)
    with pytest.raises(L.BudgetSpent):
        mini2.assert_can_start()                           # the developer pool is shared within cpu-mini too


def test_recovered_segment_of_another_run_counts_in_the_pool(tmp_path):
    outputs = tmp_path / "outputs"
    clk = FakeClock()
    a = _run_ledger(outputs, "p3full_A", clk)
    a.attach_approval_pool(outputs)
    a.open_segment("train", stage="train", pid=99)
    clk.advance(30)
    a.heartbeat()
    # process dies: no close. The next run recovers it (heartbeat + slack) and then sees it in the pool.
    clk2 = FakeClock()
    b = _run_ledger(outputs, "p3full_B", clk2)
    assert b.attach_approval_pool(outputs) == 0.0          # A is still OPEN: not a pool charge yet
    clk_a = FakeClock()
    a2 = L.BudgetLedger.load_or_create(outputs / "p3full_A" / "budget" / "ledger.json", run_id="p3full_A",
                                       label="GPU_FULL", mode="full", cap=_cap(), clock=clk_a, approval_sha256=SHA_A)
    a2.recover_open_segments()
    assert b.attach_approval_pool(outputs) == pytest.approx(30.0 + L.RECOVERY_SLACK_S)


def test_unreadable_foreign_ledger_fails_closed(tmp_path):
    """The pool is never silently under-counted: an unreadable ledger in outputs/ refuses the computation."""
    outputs = tmp_path / "outputs"
    bad = outputs / "p3full_bad" / "budget"
    bad.mkdir(parents=True)
    (bad / "ledger.json").write_text("{not json", encoding="utf-8")
    clk = FakeClock()
    led = _run_ledger(outputs, "p3full_now", clk)
    with pytest.raises(L.LedgerError, match="cannot read budget ledger"):
        led.attach_approval_pool(outputs)


def test_legacy_ledger_without_an_approval_sha_is_per_run(tmp_path):
    """Callers that pass no approval sha (unit tools) keep the per-run accounting: the pool is the run's own total."""
    outputs = tmp_path / "outputs"
    clk = FakeClock()
    led = L.BudgetLedger.load_or_create(tmp_path / "budget" / "ledger.json", run_id="r1", label="GPU_FULL", mode="full",
                                        cap=_cap(), clock=clk)
    assert led.attach_approval_pool(outputs) == 0.0
    led.open_segment("train", stage="train", pid=1)
    clk.advance(100)
    assert led.approval_spent_s() == pytest.approx(led.spent_s()) == pytest.approx(100.0)
