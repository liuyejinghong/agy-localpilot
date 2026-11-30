#!/usr/bin/env python3
"""LocalPilot-Bench-50 Shootout Runner.

Runs the 50 curated game decision cases (`cases_50.jsonl`) across real SystemOne tiers:
  - utility : Tier-0 in-process utility baseline (`localpilot/utility-v1`)
  - cloud   : Google GenAI v1beta (`gemini-decision-1`)
  - local4b : Apple Silicon MLX 4-bit (`perplexity-ai/pplx-decider-flash-v1.3`)
  - local9b : Apple Silicon MLX 4-bit (`fastino/GLiDE-9B`)
  - colab   : Colab GPU L4/T4 (`perplexity-ai/pplx-decider-v1.3` 27B or T4 fallback)

Records REAL measured accuracy, per-category accuracy, symmetry pair consistency %,
auxiliary noul/score accuracy, Brier calibration score, P50/P95 latency, prefix cache
hit rate, and peak RAM / GPU VRAM into `results.json` and `RESULTS.md`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure localpilot package is importable when invoked directly.
REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_ROOT = REPO_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from localpilot.decision.types import ensure_ssl_certs, get_peak_rss_bytes, get_process_rss_bytes

ensure_ssl_certs()

from localpilot.decision.cloud_gemini import GeminiCloudDecisionEngine
from localpilot.decision.colab_tunnel import ColabQuotaError, ColabTunnelManager
from localpilot.decision.local_mlx import LocalMlxDecisionEngine
from localpilot.decision.preflight import run_preflight
from localpilot.decision.utility import UtilityDecisionEngine

BENCH_DIR = Path(__file__).resolve().parent
CASES_PATH = BENCH_DIR / "cases_50.jsonl"
RESULTS_JSON_PATH = BENCH_DIR / "results.json"
RESULTS_MD_PATH = BENCH_DIR / "RESULTS.md"


def load_cases(path: Path = CASES_PATH) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cases.append(json.loads(line))
    return cases


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return round(ordered[int(k)], 3)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo), 3)


def evaluate_predictions(
    cases: list[dict[str, Any]],
    per_case_records: list[dict[str, Any]],
) -> dict[str, Any]:
    total = len(cases)
    correct = 0
    by_cat: dict[str, dict[str, int]] = {}
    latencies: list[float] = []
    brier_scores: list[float] = []
    prefix_hits = 0
    noul_total = 0
    noul_correct = 0
    score_total = 0
    score_correct = 0

    # Track symmetry pairs: pair_id -> {variant: (is_correct, chosen_description_matches_canonical)}
    pair_results: dict[str, dict[str, bool]] = {}

    for case, rec in zip(cases, per_case_records):
        cat = case["category"]
        by_cat.setdefault(cat, {"correct": 0, "total": 0})
        by_cat[cat]["total"] += 1

        latencies.append(float(rec["latency_ms"]))
        if rec.get("prefix_cached"):
            prefix_hits += 1

        answers = rec.get("answers") or {}
        pick_ans = answers.get("pick") or {}
        expected_pick = case["expected"]["pick"]
        predicted_pick = pick_ans.get("choice")
        is_ok = predicted_pick == expected_pick
        if is_ok:
            correct += 1
            by_cat[cat]["correct"] += 1

        probs = pick_ans.get("probabilities") or {}
        if probs:
            # Multi-class Brier score over options.
            brier = sum(
                (float(p) - (1.0 if opt == expected_pick else 0.0)) ** 2
                for opt, p in probs.items()
            )
            brier_scores.append(brier)

        if case.get("pair_id"):
            pair_results.setdefault(case["pair_id"], {})[case["pair_variant"]] = is_ok

        # Check auxiliary noul / score questions when present.
        for qid, q in case["questions"].items():
            if qid == "pick":
                continue
            qtype = q["type"]
            ans = answers.get(qid) or {}
            if qtype == "noul" and qid in case["expected"]:
                noul_total += 1
                exp_bool = bool(case["expected"][qid])
                pred_bool = float(ans.get("noul", 0.5)) >= 0.5
                if pred_bool == exp_bool:
                    noul_correct += 1
            elif qtype == "score" and f"{qid}_min" in case["expected"]:
                score_total += 1
                if float(ans.get("score", 0.0)) >= float(case["expected"][f"{qid}_min"]):
                    score_correct += 1

    sym_pairs_total = len(pair_results)
    sym_pairs_consistent_correct = sum(
        1 for variants in pair_results.values() if variants.get("A") and variants.get("B")
    )
    symmetry_pct = round(
        (sym_pairs_consistent_correct / sym_pairs_total) * 100.0 if sym_pairs_total else 0.0,
        2,
    )

    category_accuracy = {
        cat: {
            "correct": d["correct"],
            "total": d["total"],
            "accuracy_pct": round((d["correct"] / d["total"]) * 100.0, 2) if d["total"] else 0.0,
        }
        for cat, d in by_cat.items()
    }

    return {
        "total_cases": total,
        "correct": correct,
        "accuracy_pct": round((correct / total) * 100.0, 2) if total else 0.0,
        "symmetry_pairs_passed": sym_pairs_consistent_correct,
        "symmetry_pairs_total": sym_pairs_total,
        "symmetry_pct": symmetry_pct,
        "aux_noul_correct": noul_correct,
        "aux_noul_total": noul_total,
        "aux_score_correct": score_correct,
        "aux_score_total": score_total,
        "brier_mean": round(statistics.mean(brier_scores), 4) if brier_scores else None,
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "latency_mean_ms": round(statistics.mean(latencies), 3) if latencies else 0.0,
        "prefix_cache_hits": prefix_hits,
        "prefix_cache_hit_pct": round((prefix_hits / total) * 100.0, 2) if total else 0.0,
        "categories": category_accuracy,
    }


def _build_request(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "session_id": case.get("session_id", case["id"]),
        "static_prefix": case.get("static_prefix"),
        "state": case.get("state"),
        "images_b64": [],
        "questions": case["questions"],
    }


def run_utility_tier(cases: list[dict[str, Any]]) -> dict[str, Any]:
    engine = UtilityDecisionEngine()
    records = []
    rss_before = get_process_rss_bytes()
    for case in cases:
        resp = engine.decide(_build_request(case))
        records.append(
            {
                "id": case["id"],
                "latency_ms": resp["latency_ms"],
                "prefix_cached": resp["prefix_cached"],
                "answers": resp["answers"],
            }
        )
    rss_after = get_process_rss_bytes()
    delta_mb = max(0.0, round((rss_after - rss_before) / (1024 * 1024), 2))
    metrics = evaluate_predictions(cases, records)
    return {
        "tier_key": "utility",
        "tier": "utility",
        "host": "inproc",
        "model": engine.model_id,
        "status": "ok",
        "peak_ram_mb": delta_mb,
        "peak_vram_mb": 0.0,
        "metrics": metrics,
        "cases": records,
    }


def run_cloud_tier(cases: list[dict[str, Any]]) -> dict[str, Any]:
    engine = GeminiCloudDecisionEngine()
    records = []
    for idx, case in enumerate(cases, 1):
        resp = engine.decide(_build_request(case))
        records.append(
            {
                "id": case["id"],
                "latency_ms": resp["latency_ms"],
                "prefix_cached": resp["prefix_cached"],
                "answers": resp["answers"],
            }
        )
        if idx % 10 == 0:
            print(f"[cloud] {idx}/{len(cases)} done (last={resp['latency_ms']:.1f}ms)", flush=True)
    metrics = evaluate_predictions(cases, records)
    return {
        "tier_key": "cloud",
        "tier": "cloud",
        "host": "cloud",
        "model": engine.model_id,
        "status": "ok",
        "peak_ram_mb": 0.0,
        "peak_vram_mb": 0.0,
        "metrics": metrics,
        "cases": records,
    }


def run_local_mlx_tier(
    cases: list[dict[str, Any]],
    *,
    tier_key: str,
    model_id: str,
    exact_noncausal: bool = False,
) -> dict[str, Any]:
    """Run an Apple Silicon MLX 4-bit model in an isolated child process so peak RSS is measured cleanly."""
    import subprocess as sp

    # Delegate to --single-local-worker so each MLX model gets an exact clean process RSS & Metal memory reading!
    worker_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--single-local-worker",
        "--model",
        model_id,
        "--tier-key",
        tier_key,
    ]
    if exact_noncausal:
        worker_cmd.append("--exact-noncausal")
    proc = sp.run(worker_cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Local MLX worker failed for {model_id} (rc={proc.returncode}): "
            f"stdout={proc.stdout[-800:]} stderr={proc.stderr[-800:]}"
        )
    marker = "__LP_LOCAL_BENCH_RESULT__"
    if marker not in proc.stdout:
        raise RuntimeError(f"Missing result marker from local worker: {proc.stdout[-800:]}")
    raw = proc.stdout.split(marker, 1)[1].strip()
    return json.loads(raw)


def _exec_single_local_worker(model_id: str, tier_key: str, exact_noncausal: bool) -> int:
    cases = load_cases()
    engine = LocalMlxDecisionEngine(model_id=model_id, exact_noncausal=exact_noncausal)
    t_load0 = time.perf_counter()
    engine.load()
    load_sec = round(time.perf_counter() - t_load0, 2)

    # Warm up Metal kernels with 1 dummy forward (not counted in benchmark cases).
    _ = engine.decide(_build_request(cases[0]))
    engine._prefix_cache.clear()

    import mlx.core as mx

    mx.reset_peak_memory()
    peak_rss_mb = get_process_rss_bytes() / (1024 * 1024)
    records = []
    for idx, case in enumerate(cases, 1):
        resp = engine.decide(_build_request(case))
        rss_now = get_process_rss_bytes() / (1024 * 1024)
        if rss_now > peak_rss_mb:
            peak_rss_mb = rss_now
        records.append(
            {
                "id": case["id"],
                "latency_ms": resp["latency_ms"],
                "prefix_cached": resp["prefix_cached"],
                "answers": resp["answers"],
            }
        )
        if idx % 10 == 0:
            print(
                f"[{tier_key}] {idx}/{len(cases)} done (last={resp['latency_ms']:.1f}ms, rss={rss_now:.0f}MB)",
                file=sys.stderr,
                flush=True,
            )

    mlx_peak_mb = round(mx.get_peak_memory() / (1024 * 1024), 1)
    peak_rss_mb = round(max(peak_rss_mb, get_peak_rss_bytes() / (1024 * 1024)), 1)
    engine.unload()

    metrics = evaluate_predictions(cases, records)
    result = {
        "tier_key": tier_key,
        "tier": "balanced",
        "host": "local",
        "model": model_id,
        "status": "ok",
        "load_sec": load_sec,
        "exact_noncausal": exact_noncausal,
        "peak_ram_mb": peak_rss_mb,
        "mlx_peak_metal_mb": mlx_peak_mb,
        "peak_vram_mb": mlx_peak_mb,
        "metrics": metrics,
        "cases": records,
    }
    print("__LP_LOCAL_BENCH_RESULT__" + json.dumps(result), flush=True)
    return 0


def run_colab_tier(
    cases: list[dict[str, Any]],
    *,
    model_id: str = "perplexity-ai/pplx-decider-v1.3",
    session_name: str = "lp-bench",
    preferred_gpus: tuple[str, ...] = ("L4", "T4"),
) -> dict[str, Any]:
    mgr = ColabTunnelManager(
        model_id=model_id,
        session_name=session_name,
        preferred_gpus=preferred_gpus,
    )
    try:
        t0 = time.perf_counter()
        meta = mgr.start()
        load_sec = round(time.perf_counter() - t0, 2)
        print(
            f"[colab] Provisioned {mgr.allocated_gpu} ({meta.get('gpu')}), model={mgr.model_id}, "
            f"vramLoaded={meta.get('vramLoadedMb')}MB in {load_sec}s",
            flush=True,
        )
        reqs = [_build_request(c) for c in cases]
        # Warmup 1 case first so CUDA kernels compile before timed 50-case batch.
        _ = mgr.decide(reqs[0])
        outs = mgr.decide_batch(reqs)
        records = [
            {
                "id": case["id"],
                "latency_ms": float(out["latency_ms"]),
                "prefix_cached": bool(out.get("prefix_cached", False)),
                "answers": out["answers"],
            }
            for case, out in zip(cases, outs)
        ]
        metrics = evaluate_predictions(cases, records)
        return {
            "tier_key": "colab",
            "tier": "best",
            "host": "colab",
            "model": mgr.model_id,
            "colab_gpu": meta.get("gpu") or mgr.allocated_gpu,
            "status": "ok",
            "load_sec": load_sec,
            "peak_ram_mb": 0.0,
            "peak_vram_mb": round(mgr.remote_vram_mb, 1),
            "metrics": metrics,
            "cases": records,
        }
    except ColabQuotaError as exc:
        return {
            "tier_key": "colab",
            "tier": "best",
            "host": "colab",
            "model": model_id,
            "status": "quota_unavailable",
            "error": str(exc),
            "peak_ram_mb": 0.0,
            "peak_vram_mb": 0.0,
            "metrics": None,
        }
    finally:
        # CRITICAL: Always stop Colab session so zero compute units leak!
        mgr.stop()


def render_results_markdown(report: dict[str, Any]) -> str:
    machine = report["preflight"]["machine"]
    total_ram_gb = machine["totalRamGb"]
    lines = [
        "# LocalPilot-Bench-50 Shootout Results",
        "",
        f"- **Measured at (UTC)**: `{report['timestamp_utc']}`",
        f"- **Host**: `{machine['cpu']}` ({total_ram_gb:.0f} GB unified RAM; 30% cap = `{machine['ramBudget30PctBytes'] / (1024**3):.2f} GB`)",
        f"- **Dataset**: `benchmark/cases_50.jsonl` (50 curated game decision cases: 5 categories × 10, including 5 mirrored symmetry pairs + auxiliary `noul`/`score` questions)",
        "",
        "## Tier Comparison (REAL Measured Numbers)",
        "",
        "| Tier | Host | Model | Accuracy | Symmetry | Aux Noul/Score | Brier ↓ | P50 Latency | P95 Latency | Prefix Cache | Peak Local RAM | Local RAM % | Peak GPU/Metal |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for run in report["runs"]:
        if run["status"] != "ok" or not run.get("metrics"):
            lines.append(
                f"| `{run['tier_key']}` | `{run['host']}` | `{run['model']}` | _{run['status']}_ | — | — | — | — | — | — | 0 MB | 0% | — |"
            )
            continue
        m = run["metrics"]
        ram_mb = float(run.get("peak_ram_mb", 0.0))
        ram_pct = round((ram_mb / (total_ram_gb * 1024.0)) * 100.0, 1) if total_ram_gb > 0 else 0.0
        vram_mb = float(run.get("peak_vram_mb", 0.0))
        aux_str = f"{m['aux_noul_correct']}/{m['aux_noul_total']} noul, {m['aux_score_correct']}/{m['aux_score_total']} score"
        brier_str = f"{m['brier_mean']:.4f}" if m.get("brier_mean") is not None else "—"
        lines.append(
            f"| `{run['tier_key']}` | `{run['host']}` | `{run['model']}` "
            f"| **{m['accuracy_pct']:.1f}%** ({m['correct']}/{m['total_cases']}) "
            f"| **{m['symmetry_pct']:.1f}%** ({m['symmetry_pairs_passed']}/{m['symmetry_pairs_total']}) "
            f"| {aux_str} | {brier_str} "
            f"| {m['latency_p50_ms']:.1f} ms | {m['latency_p95_ms']:.1f} ms "
            f"| {m['prefix_cache_hit_pct']:.0f}% "
            f"| {ram_mb:.1f} MB | {ram_pct:.1f}% | {vram_mb:.1f} MB |"
        )

    lines.extend(["", "## Per-Category Accuracy Breakdown", ""])
    cats = [
        "rts_placement_power",
        "ui_modal_blockers",
        "multi_step_dependencies",
        "combat_movement_timing",
        "symmetry_pairs",
    ]
    header = "| Tier / Model | " + " | ".join(cats) + " |"
    sep = "|---|" + "|".join("---:" for _ in cats) + "|"
    lines.extend([header, sep])
    for run in report["runs"]:
        if run["status"] != "ok" or not run.get("metrics"):
            continue
        c_map = run["metrics"]["categories"]
        vals = [f"{c_map[c]['accuracy_pct']:.0f}% ({c_map[c]['correct']}/{c_map[c]['total']})" for c in cats]
        lines.append(f"| `{run['tier_key']}` (`{run['model']}`) | " + " | ".join(vals) + " |")

    lines.extend([
        "",
        "## 30% Developer-Machine Preflight Rule Verification",
        "",
    ])
    for tname, tinfo in report["preflight"]["tiers"].items():
        lines.append(
            f"- **`{tname}`** (`{tinfo['model']}`): `recommendedHost={tinfo['recommendedHost']}`, "
            f"`localAllowed={tinfo['localAllowed']}`, `estimatedLocalRamPct={tinfo['estimatedLocalRamPct']}%`, "
            f"`estimatedGpuDutyPct={tinfo['estimatedGpuDutyPct']}%` — {tinfo['reason']}"
        )

    notes = [r for r in report["runs"] if r["status"] != "ok"]
    if notes:
        lines.extend(["", "## Skipped / Unavailable Tiers", ""])
        for r in notes:
            lines.append(f"- **`{r['tier_key']}`** (`{r['model']}`): `{r['status']}` — {r.get('error', '')}")

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run LocalPilot-Bench-50 shootout")
    parser.add_argument(
        "--tiers",
        nargs="+",
        default=["utility", "cloud", "local4b", "colab"],
        choices=("utility", "cloud", "local4b", "local4b_exact", "local9b", "colab"),
    )
    parser.add_argument("--colab-model", default="perplexity-ai/pplx-decider-v1.3")
    parser.add_argument("--colab-session", default="lp-bench")
    parser.add_argument("--colab-gpus", nargs="+", default=["L4", "T4"])
    parser.add_argument("--single-local-worker", action="store_true")
    parser.add_argument("--model", default="perplexity-ai/pplx-decider-flash-v1.3")
    parser.add_argument("--tier-key", default="local4b")
    parser.add_argument("--exact-noncausal", action="store_true")
    parser.add_argument("--merge-existing", action="store_true")
    args = parser.parse_args(argv)

    if args.single_local_worker:
        return _exec_single_local_worker(args.model, args.tier_key, args.exact_noncausal)

    cases = load_cases()
    assert len(cases) == 50, f"Expected 50 cases, got {len(cases)}"
    pf = run_preflight()

    existing_runs: dict[str, dict[str, Any]] = {}
    if args.merge_existing and RESULTS_JSON_PATH.exists():
        prev = json.loads(RESULTS_JSON_PATH.read_text(encoding="utf-8"))
        for r in prev.get("runs", []):
            existing_runs[r["tier_key"]] = r

    for t in args.tiers:
        print(f"=== Running tier: {t} ===", flush=True)
        if t == "utility":
            existing_runs[t] = run_utility_tier(cases)
        elif t == "cloud":
            existing_runs[t] = run_cloud_tier(cases)
        elif t == "local4b":
            existing_runs[t] = run_local_mlx_tier(
                cases,
                tier_key="local4b",
                model_id="perplexity-ai/pplx-decider-flash-v1.3",
                exact_noncausal=False,
            )
        elif t == "local4b_exact":
            existing_runs[t] = run_local_mlx_tier(
                cases,
                tier_key="local4b_exact",
                model_id="perplexity-ai/pplx-decider-flash-v1.3",
                exact_noncausal=True,
            )
        elif t == "local9b":
            existing_runs[t] = run_local_mlx_tier(
                cases,
                tier_key="local9b",
                model_id="fastino/GLiDE-9B",
                exact_noncausal=False,
            )
        elif t == "colab":
            existing_runs[t] = run_colab_tier(
                cases,
                model_id=args.colab_model,
                session_name=args.colab_session,
                preferred_gpus=tuple(args.colab_gpus),
            )
        r = existing_runs[t]
        m = r.get("metrics")
        if m:
            print(
                f"  -> {t}: acc={m['accuracy_pct']}% sym={m['symmetry_pct']}% "
                f"p50={m['latency_p50_ms']}ms p95={m['latency_p95_ms']}ms "
                f"ram={r.get('peak_ram_mb')}MB vram={r.get('peak_vram_mb')}MB",
                flush=True,
            )
        else:
            print(f"  -> {t}: status={r.get('status')} error={r.get('error')}", flush=True)

    order = ["colab", "cloud", "local9b", "local4b", "local4b_exact", "utility"]
    ordered_runs = [existing_runs[k] for k in order if k in existing_runs]

    report = {
        "benchmark": "LocalPilot-Bench-50",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cases_file": "benchmark/cases_50.jsonl",
        "case_count": len(cases),
        "preflight": pf,
        "runs": ordered_runs,
    }
    RESULTS_JSON_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    RESULTS_MD_PATH.write_text(render_results_markdown(report), encoding="utf-8")
    print(f"Saved {RESULTS_JSON_PATH} and {RESULTS_MD_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
