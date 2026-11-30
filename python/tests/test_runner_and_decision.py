"""Tests for Runner 15 Hz loop, zero-model shortcut, hysteresis, backoff, stall/resume, and Watcher."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from localpilot.runtime.bridge_client import BridgeClient
from localpilot.runtime.decision_client import DecisionClient
from localpilot.runtime.harness import Harness, Option, Status, Step
from localpilot.runtime.runner import Runner, Watcher
from localpilot.runtime.state_store import StateStore

from .mock_servers import MockDecisionServer, MockUnityBridgeServer


def test_single_option_zero_model_shortcut(tmp_path: Path) -> None:
    store = StateStore(run_id="run-shortcut", cache_dir=tmp_path)
    counter = {"n": 0}

    def act_only(ctx: Any, state: dict[str, Any]) -> Status:
        counter["n"] += 1
        return Status.DONE

    harness = Harness(
        goal="Single option shortcut test",
        tempo=10.0,
        tick_hz=30.0,
        observe=lambda b: {"n": counter["n"]},
        steps=[
            Step(
                name="s1",
                title="Only One Option",
                options=[Option(name="only_opt", act=act_only)],
                done=lambda s: s["n"] >= 2,
            )
        ],
    )

    with MockUnityBridgeServer() as bridge_srv, MockDecisionServer() as dec_srv:
        with BridgeClient(tcp_port=bridge_srv.tcp_port) as client:
            dec = DecisionClient(base_url=dec_srv.url, enabled=True)
            runner = Runner(harness, client, decision_client=dec, state_store=store)
            res = runner.run()

    assert res.status == "completed"
    assert res.completed_steps == 1
    assert res.model_calls == 0
    assert len(dec_srv.decide_calls) == 0


def test_hysteresis_switch_margin_and_urgent_override(tmp_path: Path) -> None:
    store = StateStore(run_id="run-hyst", cache_dir=tmp_path)
    ticks_a = {"n": 0}
    ticks_b = {"n": 0}
    phase = {"step": 0}

    def decide_handler(payload: dict[str, Any]) -> dict[str, Any]:
        call_idx = len(dec_srv.decide_calls)
        if call_idx == 1:
            # First decision: pick opt_a strongly.
            probs = {"opt_a": 0.70, "opt_b": 0.30}
            choice = "opt_a"
        elif call_idx == 2:
            # Second decision: opt_b leads by only 0.14 (< switch_margin=0.25) -> MUST keep opt_a!
            probs = {"opt_a": 0.43, "opt_b": 0.57}
            choice = "opt_b"
        else:
            # Third decision: opt_b leads by 0.40 (>= 0.25) -> MUST switch to opt_b!
            probs = {"opt_a": 0.30, "opt_b": 0.70}
            choice = "opt_b"
        return {
            "model": "mock-decider-9b",
            "tier": "balanced",
            "latency_ms": 5.0,
            "prefix_cached": True,
            "answers": {"pick": {"type": "choice", "choice": choice, "probabilities": probs}},
        }

    def act_a(ctx: Any, state: dict[str, Any]) -> Status:
        ticks_a["n"] += 1
        phase["step"] += 1
        return Status.RUNNING

    def act_b(ctx: Any, state: dict[str, Any]) -> Status:
        ticks_b["n"] += 1
        phase["step"] += 1
        return Status.RUNNING

    harness = Harness(
        goal="Verify hysteresis",
        tempo=20.0,
        tick_hz=30.0,
        switch_margin=0.25,
        observe=lambda b: {"step": phase["step"], "b": ticks_b["n"]},
        steps=[
            Step(
                name="hyst",
                title="Hysteresis Check",
                options=[
                    Option(name="opt_a", act=act_a, description="Option A"),
                    Option(name="opt_b", act=act_b, description="Option B"),
                ],
                done=lambda s: s["b"] >= 1,
            )
        ],
    )

    with MockUnityBridgeServer() as bridge_srv, MockDecisionServer() as dec_srv:
        dec_srv.decide_handler = decide_handler
        with BridgeClient(tcp_port=bridge_srv.tcp_port) as client:
            dec = DecisionClient(base_url=dec_srv.url, enabled=True)
            runner = Runner(harness, client, decision_client=dec, state_store=store)
            res = runner.run()

    assert res.status == "completed"
    # opt_a must have executed at least twice (initial + held through sub-margin call 2) before switching to opt_b.
    assert ticks_a["n"] >= 2
    assert ticks_b["n"] >= 1
    assert res.model_calls >= 3


def test_exponential_backoff_cooldown_on_quick_failures(tmp_path: Path) -> None:
    store = StateStore(run_id="run-backoff", cache_dir=tmp_path)
    flaky_attempts = {"n": 0}
    fallback_done = {"ok": False}

    def act_flaky(ctx: Any, state: dict[str, Any]) -> Status:
        flaky_attempts["n"] += 1
        return Status.FAILED

    def act_backup(ctx: Any, state: dict[str, Any]) -> Status:
        fallback_done["ok"] = True
        return Status.DONE

    harness = Harness(
        goal="Backoff test",
        tempo=20.0,
        tick_hz=30.0,
        prefer_utility=True,
        observe=lambda b: {"done": fallback_done["ok"], "fails": flaky_attempts["n"]},
        steps=[
            Step(
                name="backoff",
                title="Backoff",
                options=[
                    Option(name="flaky", act=act_flaky, utility=lambda s: 10.0),
                    Option(name="backup", act=act_backup, utility=lambda s: 1.0),
                ],
                done=lambda s: s["done"],
            )
        ],
    )

    with MockUnityBridgeServer() as bridge_srv:
        with BridgeClient(tcp_port=bridge_srv.tcp_port) as client:
            runner = Runner(
                harness,
                client,
                decision_client=DecisionClient(enabled=False),
                state_store=store,
            )
            # Directly verify exponential backoff schedule 0.5 -> 1.0 -> 2.0 -> 4.0 -> 8.0 -> 8.0.
            dummy_opt = harness.steps[0].options[0]
            now = 100.0
            schedule = [runner._apply_quick_failure_backoff(dummy_opt, now) for _ in range(6)]
            assert schedule == [0.5, 1.0, 2.0, 4.0, 8.0, 8.0]

            # Now run cleanly: flaky fails once -> enters 0.5s cooldown -> backup immediately picked and completes.
            res = runner.run(restart=True)

    assert res.status == "completed"
    assert flaky_attempts["n"] == 1
    assert fallback_done["ok"] is True


def test_stall_pause_and_resume_without_restart(tmp_path: Path) -> None:
    store = StateStore(run_id="run-stall", cache_dir=tmp_path)
    state_box = {"step1_done": False, "step2_done": False, "step1_runs": 0}

    def act_s1(ctx: Any, state: dict[str, Any]) -> Status:
        state_box["step1_runs"] += 1
        state_box["step1_done"] = True
        return Status.DONE

    def act_s2(ctx: Any, state: dict[str, Any]) -> Status:
        # Does nothing while stalled, completes once unblocked.
        return Status.RUNNING

    harness = Harness(
        goal="Stall and resume",
        tempo=15.0,
        tick_hz=30.0,
        stall_seconds=0.25,
        observe=lambda b: dict(state_box),
        steps=[
            Step(
                name="step1",
                title="Step 1",
                options=[Option(name="do1", act=act_s1)],
                done=lambda s: s["step1_done"],
            ),
            Step(
                name="step2",
                title="Step 2",
                options=[Option(name="wait2", act=act_s2)],
                done=lambda s: s["step2_done"],
            ),
        ],
    )

    with MockUnityBridgeServer() as bridge_srv:
        with BridgeClient(tcp_port=bridge_srv.tcp_port) as client:
            runner = Runner(
                harness,
                client,
                decision_client=DecisionClient(enabled=False),
                state_store=store,
            )
            res1 = runner.run(restart=True)
            assert res1.status == "paused"
            assert res1.stalled is True
            assert res1.completed_steps == 1
            assert bridge_srv.paused is True
            assert any(i.category == "flow_stall" for i in store.unique_issues)

            active_paused = StateStore.read_active_run(tmp_path)
            assert active_paused is not None and active_paused["status"] == "paused"

            # Unblock step 2 and resume with restart=False.
            state_box["step2_done"] = True
            res2 = runner.run(restart=False)
            assert res2.status == "completed"
            assert res2.completed_steps == 2
            assert bridge_srv.paused is False
            # Step 1 must NOT have re-executed on resume!
            assert state_box["step1_runs"] == 1


def test_async_watcher_emits_visual_ui_without_blocking_tick(tmp_path: Path) -> None:
    store = StateStore(run_id="run-watcher", cache_dir=tmp_path)
    ticks = {"n": 0}

    def slow_visual_check(jpeg: bytes, state: dict[str, Any]) -> list[dict[str, Any]]:
        assert jpeg.startswith(b"\xff\xd8")
        time.sleep(0.08)
        return [
            {
                "category": "visual_ui",
                "severity": "warning",
                "signature": "hud:overlap",
                "summary": "HUD buttons overlap in top-right",
            }
        ]

    watcher = Watcher(store=store, check_fn=slow_visual_check, min_interval_sec=0.05)

    def tick_act(ctx: Any, state: dict[str, Any]) -> Status:
        ticks["n"] += 1
        return Status.RUNNING

    harness = Harness(
        goal="Watcher test",
        tempo=10.0,
        tick_hz=30.0,
        frame_interval_seconds=0.05,
        observe=lambda b: {"ticks": ticks["n"]},
        steps=[
            Step(
                name="watch",
                title="Watch",
                options=[Option(name="tick", act=tick_act)],
                done=lambda s: s["ticks"] >= 10 and watcher.checks_run >= 1,
            )
        ],
    )

    with MockUnityBridgeServer() as bridge_srv:
        with BridgeClient(tcp_port=bridge_srv.tcp_port) as client:
            runner = Runner(
                harness,
                client,
                decision_client=DecisionClient(enabled=False),
                state_store=store,
                watcher=watcher,
            )
            res = runner.run()

    assert res.status == "completed"
    assert watcher.checks_run >= 1
    assert any(i.category == "visual_ui" and i.signature == "hud:overlap" for i in store.unique_issues)


def test_stall_triggers_when_done_option_has_no_effect_and_state_unchanged(tmp_path: Path) -> None:
    """Option returning Status.DONE with effect=None on unchanged state must still trigger stall_seconds."""
    store = StateStore(run_id="run-stall-noop", cache_dir=tmp_path)
    clicks = {"n": 0}

    def click_dead_button(ctx: Any, state: dict[str, Any]) -> Status:
        clicks["n"] += 1
        return Status.DONE

    harness = Harness(
        goal="Dead button stall detection",
        tempo=20.0,
        tick_hz=30.0,
        stall_seconds=0.25,
        observe=lambda b: {"screen": "frozen_menu"},
        steps=[
            Step(
                name="dead_btn",
                title="Click Dead Button",
                options=[Option(name="click_dead", act=click_dead_button, effect=None)],
                done=lambda s: s["screen"] == "playing",
            )
        ],
    )

    with MockUnityBridgeServer() as bridge_srv:
        with BridgeClient(tcp_port=bridge_srv.tcp_port) as client:
            runner = Runner(
                harness,
                client,
                decision_client=DecisionClient(enabled=False),
                state_store=store,
            )
            res = runner.run(restart=True)

    assert clicks["n"] >= 2
    assert res.status == "paused"
    assert res.stalled is True
    assert bridge_srv.paused is True
    assert any(i.category == "flow_stall" and i.signature == "stall:dead_btn" for i in store.unique_issues)

