"""Tests for SASH dual-timescale memory, adaptive reflection triggers, play CLI reflect/memory, and Runner integration."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from localpilot.cli import main as cli_main
from localpilot.runtime.bridge_client import BridgeClient
from localpilot.runtime.decision_client import DecisionClient
from localpilot.runtime.harness import Harness, Option, Status, Step
from localpilot.runtime.memory import SashMemory, compute_state_diff
from localpilot.runtime.runner import Runner
from localpilot.runtime.state_store import StateStore
from tests.mock_servers import MockDecisionServer, MockUnityBridgeServer


def _make_jpeg(rgb: tuple[int, int, int], size: tuple[int, int] = (320, 180)) -> bytes:
    img = Image.new("RGB", size, rgb)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_sash_memory_bounded_window_and_sawtooth_episode_cap() -> None:
    mem = SashMemory(window_size=4, max_episodes=5, reflect_interval=5)
    for i in range(1, 51):
        _, status = mem.record_step(
            "click",
            detail=f"@{i*40 % 900},{i*60 % 900}(left)",
            t=float(i),
            changed_pct=8.0,
            grid_xy=(i * 40 % 900, i * 60 % 900),
        )
        assert len(mem.recent) <= 4
        if status.due:
            mem.reflect(
                summary=f"Completed batch up to step {i}",
                phase=f"phase_{i // 10}",
                next_goal=f"goal_{i}",
                reasons=status.reasons,
                keep_recent=1,
            )
            assert mem.steps_since_reflect == 0
            assert mem.no_progress_streak == 0
            assert len(mem.recent) == 1

    assert mem.total_steps == 50
    assert len(mem.episodes) == 5
    assert mem.episodes[0].episode_id == 6
    assert mem.episodes[-1].episode_id == 10
    brief = mem.brief()
    assert len(brief["episodes"]) <= 4
    assert len(brief["recent"]) <= 4
    assert len(json.dumps(brief)) < 2000


def test_sash_memory_four_reflection_triggers_and_post_reflect_reset() -> None:
    # 1) no_progress ignores passive look, fires after 3 zero-change clicks + spatial oscillation
    mem = SashMemory(window_size=6, reflect_interval=10, no_progress_threshold=3, oscillation_threshold=3)
    _, st0 = mem.record_step("look", t=1.0)
    assert st0.due is False
    assert mem.no_progress_streak == 0

    for idx, xy in enumerate([(250, 500), (255, 504), (248, 498)], start=1):
        _, st = mem.record_step("click", detail=f"@{xy[0]},{xy[1]}(left)", t=float(idx + 1), changed_pct=0.1, grid_xy=xy)
    assert st.due is True
    assert "no_progress" in st.reasons
    assert "oscillation" in st.reasons
    assert st.repeated_target.startswith("click@")

    # Sawtooth reflect resets stale triggers even with keep_recent=1
    mem.reflect(summary="Button at 250,500 is dead", phase="title", dead_ends=["click@250,500"], keep_recent=1)
    after_reflect = mem.check_reflection()
    assert after_reflect.due is False
    assert after_reflect.reasons == []

    # 2) Alternating A-B-A-B oscillation
    mem2 = SashMemory(window_size=6, reflect_interval=20, no_progress_threshold=10, oscillation_threshold=3)
    for act, det in [("key", "w"), ("key", "s"), ("key", "w"), ("key", "s")]:
        _, st2 = mem2.record_step(act, detail=det, changed_pct=5.0)
    assert st2.due is True
    assert "oscillation" in st2.reasons
    assert "<->" in st2.repeated_target

    # 3) phase_shift on >=25% visual change (after step 1, with modal debounce >=2 steps since last reflect)
    mem3 = SashMemory(window_size=6, reflect_interval=20, phase_shift_diff_pct=25.0, phase_shift_min_steps=2)
    _, s1 = mem3.record_step("look", t=0.0)
    assert s1.due is False
    _, s2 = mem3.record_step("click", detail="@114,466(left)", t=1.0, changed_pct=42.5, grid_xy=(114, 466))
    assert s2.due is True
    assert "phase_shift" in s2.reasons
    mem3.reflect(summary="Opened modal", phase="modal", reasons=s2.reasons, keep_recent=1)
    # Immediately closing modal on the very next step (1 step after reflect) is debounced
    _, s3 = mem3.record_step("click", detail="@500,773(left)", t=2.0, changed_pct=95.0, grid_xy=(500, 773))
    assert s3.due is False
    # Subsequent large visual shift once steps_since_reflect >= 2 fires normally
    _, s4 = mem3.record_step("click", detail="@312,955(left)", t=3.0, changed_pct=35.0, grid_xy=(312, 955))
    assert s4.due is True
    assert "phase_shift" in s4.reasons


def test_sash_memory_save_load_roundtrip_and_state_diff(tmp_path: Path) -> None:
    mem_path = tmp_path / "memory.json"
    mem = SashMemory()
    mem.record_step("click", detail="@100,200(left)", t=1.5, changed_pct=0.0, grid_xy=(100, 200))
    mem.reflect(
        summary="Tried start button",
        phase="title",
        next_goal="Try hotkey",
        blocker="button unresponsive",
        dead_ends=["@100,200"],
        bugs=["Start button ignores click"],
    )
    mem.save(mem_path)

    loaded = SashMemory.load(mem_path)
    assert loaded.total_steps == 1
    assert len(loaded.episodes) == 1
    assert loaded.current_phase == "title"
    assert loaded.open_blocker == "button unresponsive"
    assert loaded.dead_ends == ["@100,200"]
    assert len(loaded.bugs) == 1 and loaded.bugs[0]["summary"] == "Start button ignores click"

    diff = compute_state_diff(
        {"page": "title", "alloy": 10, "ui_names": ["a", "b"], "_memory": {"x": 1}},
        {"page": "game", "alloy": 15, "ui_names": ["a", "b", "c", "d"], "_memory": {"x": 2}},
    )
    assert "page:title->game" in diff
    assert "alloy:10->15" in diff
    assert "ui_names:len 2->4" in diff
    assert "_memory" not in diff


def test_play_cli_sash_memory_reflect_and_audit_merge(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    same_jpg = _make_jpeg((120, 100, 85), size=(640, 360))

    with MockUnityBridgeServer() as srv:
        def custom_dispatch(op: str, args: dict):
            if op == "capture":
                return True, {"width": 640, "height": 360, "format": "jpeg", "seq": 1, "bytes": len(same_jpg)}, same_jpg, ""
            if op == "ui_audit":
                return True, {
                    "screenWidth": 1920,
                    "screenHeight": 1080,
                    "elementCount": 8,
                    "totalViolations": 0,
                    "outOfBounds": [],
                    "truncatedText": [],
                    "overlaps": [],
                    "textHygiene": [],
                }, b"", ""
            if op == "bounds_audit":
                return True, {"objectCount": 2, "minClearanceM": 2.0, "violationCount": 0, "violations": []}, b"", ""
            if op == "telemetry" and args.get("includeFindings"):
                return True, {"telemetry": srv.telemetry_data, "findings": []}, b"", ""
            return None  # type: ignore[return-value]

        orig_dispatch = srv._dispatch
        srv._dispatch = lambda op, args: custom_dispatch(op, args) or orig_dispatch(op, args)  # type: ignore[method-assign]

        bridge_json = tmp_path / "standalone.bridge.json"
        bridge_json.write_text(json.dumps({"tcpPort": srv.tcp_port, "pid": 999}), encoding="utf-8")
        out_dir = tmp_path / "play_sash"

        # 1) Look + 3 zero-change clicks near (250, 500) -> triggers no_progress + oscillation
        assert cli_main(["play", "look", "--bridge-json", str(bridge_json), "--out", str(out_dir), "--json"]) == 0
        look_res = json.loads(capsys.readouterr().out)
        assert look_res["reflectionDue"] is False

        last_click = {}
        for x, y in [(250, 500), (254, 502), (248, 499)]:
            assert cli_main([
                "play", "click", str(x), str(y),
                "--bridge-json", str(bridge_json),
                "--out", str(out_dir),
                "--wait", "0.05",
                "--json",
            ]) == 0
            last_click = json.loads(capsys.readouterr().out)

        assert last_click["reflectionDue"] is True
        assert "no_progress" in last_click["reflectionReasons"]
        assert "oscillation" in last_click["reflectionReasons"]
        assert last_click["memoryBrief"]["noProgressStreak"] == 3

        # 2) Offline play reflect (no bridge required!)
        assert cli_main([
            "play", "reflect",
            "--out", str(out_dir),
            "--phase", "title_menu",
            "--summary", "Clicked start button 3x with 0% change; hitbox may be offset",
            "--next-goal", "Try clicking left side of orange CTA at 150,465",
            "--blocker", "Start button center unresponsive",
            "--dead-end", "click@250,500",
            "--bug", "Title CTA center click produces 0% visual response",
            "--json",
        ]) == 0
        refl = json.loads(capsys.readouterr().out)
        assert refl["ok"] is True
        assert refl["episode"]["episode_id"] == 1
        assert refl["memoryBrief"]["stepsSinceReflect"] == 0
        assert refl["memoryBrief"]["noProgressStreak"] == 0

        # 3) Offline play memory inspection
        assert cli_main(["play", "memory", "--out", str(out_dir), "--json"]) == 0
        mem_out = json.loads(capsys.readouterr().out)
        assert mem_out["ok"] is True
        assert mem_out["reflectionStatus"]["due"] is False
        assert len(mem_out["memory"]["episodes"]) == 1
        assert (out_dir / "journal.jsonl").exists()

        # 4) play audit merges playtesterMemory
        assert cli_main(["play", "audit", "--bridge-json", str(bridge_json), "--out", str(out_dir), "--phase", "day", "--json"]) == 0
        audit_out = json.loads(capsys.readouterr().out)
        assert audit_out["passed"] is True
        pm = audit_out["playtesterMemory"]
        assert pm["episodeCount"] == 1
        assert "click@250,500" in pm["deadEnds"]
        assert len(pm["reportedBugs"]) == 1


def test_runner_injects_memory_without_polluting_state_or_prefix_and_fires_on_reflect(tmp_path: Path) -> None:
    store = StateStore(run_id="run-sash-runner", cache_dir=tmp_path)
    seen_act_keys: list[set[str]] = []
    seen_reflect_calls: list[dict[str, Any]] = []
    counter = {"n": 0}

    def act_a(ctx: Any, state: dict[str, Any]) -> Status:
        seen_act_keys.append(set(state.keys()))
        counter["n"] += 1
        return Status.DONE

    def act_b(ctx: Any, state: dict[str, Any]) -> Status:
        seen_act_keys.append(set(state.keys()))
        counter["n"] += 1
        return Status.DONE

    def on_reflect(mem_dict: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
        seen_reflect_calls.append(mem_dict)
        return {
            "summary": "Custom reflection: both options produce no state change",
            "blocker": "missing_alloy_for_build",
            "dead_ends": ["opt_a"],
        }

    harness = Harness(
        goal="Verify Runner SASH memory",
        instructions="Keep static prefix immutable",
        tempo=20.0,
        tick_hz=30.0,
        stall_seconds=0.30,
        observe=lambda b: {"screen": "stalled_build"},
        on_reflect=on_reflect,
        steps=[
            Step(
                name="build_solar",
                title="Build Solar",
                options=[
                    Option(name="opt_a", act=act_a, description="Try A"),
                    Option(name="opt_b", act=act_b, description="Try B"),
                ],
                done=lambda s: s["screen"] == "built",
            )
        ],
    )

    with MockUnityBridgeServer() as bridge_srv, MockDecisionServer() as dec_srv:
        with BridgeClient(tcp_port=bridge_srv.tcp_port) as client:
            dec = DecisionClient(base_url=dec_srv.url, enabled=True)
            runner = Runner(harness, client, decision_client=dec, state_store=store)
            res = runner.run(restart=True)

    assert res.status == "paused"
    assert res.stalled is True
    # opt.act never receives internal `_memory` pollution
    assert seen_act_keys and all("_memory" not in ks for ks in seen_act_keys)
    # Decision server receives `_memory` after step 1 while `static_prefix` stays identical (prefix-cache safe)
    assert len(dec_srv.decide_calls) >= 2
    prefixes = [c["static_prefix"] for c in dec_srv.decide_calls]
    assert all(p == prefixes[0] for p in prefixes)
    assert any(isinstance(c["state"], dict) and "_memory" in c["state"] for c in dec_srv.decide_calls[1:])
    # on_reflect fired before hard pause and enriched flow_stall summary
    assert len(seen_reflect_calls) >= 1
    stall_issues = [i for i in store.unique_issues if i.signature == "stall:build_solar"]
    assert len(stall_issues) == 1
    assert "missing_alloy_for_build" in stall_issues[0].summary
    assert res.memory_summary["openBlocker"] == "missing_alloy_for_build"
    assert "opt_a" in res.memory_summary["deadEnds"]


def test_runner_auto_reflect_records_dead_ends_with_zero_llm_calls(tmp_path: Path) -> None:
    store = StateStore(run_id="run-sash-auto", cache_dir=tmp_path)

    def noop_act(ctx: Any, state: dict[str, Any]) -> Status:
        return Status.DONE

    harness = Harness(
        goal="Auto reflect dead ends",
        tempo=20.0,
        tick_hz=30.0,
        stall_seconds=0.30,
        observe=lambda b: {"screen": "locked"},
        steps=[
            Step(
                name="locked_step",
                title="Locked Step",
                options=[Option(name="dead_opt", act=noop_act)],
                done=lambda s: False,
            )
        ],
    )

    with MockUnityBridgeServer() as bridge_srv:
        with BridgeClient(tcp_port=bridge_srv.tcp_port) as client:
            runner = Runner(harness, client, decision_client=DecisionClient(enabled=False), state_store=store)
            res = runner.run(restart=True)

    assert res.status == "paused"
    assert res.model_calls == 0
    assert res.memory_summary["episodeCount"] >= 1
    assert "dead_opt" in res.memory_summary["deadEnds"]
