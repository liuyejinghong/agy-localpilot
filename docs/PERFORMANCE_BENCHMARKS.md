# Agy LocalPilot — Performance Benchmarks & Methodology

All metrics reported in this repository are **real measured data** collected on `2026-11-30` on an **Apple M3 Pro (36 GB unified RAM, arm64 macOS)** running **Unity `6000.6.6f1`**, **Node `v26.13.1`**, and **Python `3.12+` / `3.14.3`**.

Primary raw evidence files:
- [`benchmark/results.json`](../benchmark/results.json) — full 50-case `LocalPilot-Bench-50` raw outputs, latencies, Brier scores, RAM/VRAM peaks, and preflight snapshot.
- [`benchmark/RESULTS.md`](../benchmark/RESULTS.md) — auto-generated shootout summary table.
- [`benchmark/e2e_yudian_metrics.json`](../benchmark/e2e_yudian_metrics.json) — live unfocused E2E Unity 6 playtest metrics on `Yudian` (`Assets/Yudian/Scenes/Player.unity`).
- [`benchmark/yudian_live_tier_comparison.json`](../benchmark/yudian_live_tier_comparison.json) — live unfocused standalone Yudian v0.0.8 4-tier multi-option playtest shootout.

---

## 1. End-to-End Unity 6 Playtest Overhead (`e2e_yudian_metrics.json`)

### Environment & Scenario
- **Project / Scene**: `<workspace>/yudian-game/repo/unity` (`Unity 6000.6.6f1`, `Assets/Yudian/Scenes/Player.unity`)
- **Harness**: [`examples/yudian_solar_harness.py`](../examples/yudian_solar_harness.py) invoked via `bin/agy-localpilot.mjs run` in Tier-0 `utility` mode (unfocused background PlayMode with isolated `YUDIAN_PLAYER_DATA_ROOT`)
- **Run ID**: `run-1796022218-c314a4`
- **Outcome**: **6/6 steps passed** in **`3.98 s`** (`4.58 s` wall clock):
  1. `home_to_newgame` (Home → New Game)
  2. `select_slot_and_start` (Select Slot & Start)
  3. `open_build_menu` (Open Build Menu)
  4. `select_solar_array` (Select `[4] 太阳能阵列`)
  5. `rotate_orientation` (Unfocused virtual key `R` → `朝向 90°`)
  6. `scan_and_place_solar` (`scan_valid_placement` found legal tile & submitted placement plan)

### Raw Measured Metrics

| Metric | Value | Notes |
| --- | ---: | --- |
| `bridgeOverheadMs` (Idle PlayMode) | **`0.0077 ms/frame`** | Self-measured via `Stopwatch` around bridge `Update` |
| `bridgeOverheadMsRecording4Hz` (4 Hz GPU readback + JPEG ring) | **`0.0558 ms/frame`** | `AsyncGPUReadback.RequestIntoNativeArray` + worker-thread JPG |
| `bridgeOverheadMsActiveBurst15Hz` (15 Hz `ui_snapshot` + 8× `eval_field`) | **`1.4741 ms`** (`2.1452 ms` max) | Active UI tree + reflection observation burst |
| `bridgeGcBytes` (Idle & 4 Hz Capture) | **`0 B`** | Zero managed allocations on main thread |
| `runnerRssMb` | **`22.58 MB`** | Pure-stdlib Python runner (`22.69 MB` in isolated `ru_maxrss` unit test) |
| `fps` / `fps1Low` | **`46.71`** / **`2.45`** | Includes NewGame world-load hitch (`maxHitchMs: 407.43 ms`) |
| `monoUsedMb` / `totalAllocMb` / `goCount` | `957.3 MB` / `4327.93 MB` / `3048` | Sampled via `ProfilerRecorder` at 1 Hz (`4` samples) |
| `framesCaptured` / `latestFrameBytes` | `6` frames / `43,884 B` (`960×540` JPEG) | Visually verified upright with Overlay HUD & toast |
| `issuesLogged` → `issuesDeduplicated` | `3` → `1` | Deduplicated `perf_leak:frame_hitch_gt100ms` |
| Live Sidecar Verification | `/api/state` `200`, `/api/frame` `200` (`43,884 B`), **14 SSE events** | End-to-end Contract C → `fs.watch` → SSE |

---

## 2. Sidecar Dashboard & Decision Server Idle Overhead

### Sidecar Dashboard (`sidecars/dashboard/main.mjs`)
Measured via `ps -o rss=,%cpu=,time=` on Node `v26.13.1` launched with Antigravity's exact `--import sidecar_sdk/register_loader.js`, warmed up with `GET /api/state`, then observed idle for `5.0 s`:

| Process / State | RSS (MB) | %CPU | CPU Time (`ps time`) | Notes |
| --- | ---: | ---: | --- | --- |
| Bare `node -e "setTimeout(()=>{}, 3000)"` | `50.81 MB` | — | — | Node v26.13.1 arm64 baseline |
| `node --import sidecar_sdk/register_loader.js` (empty) | `62.97 MB` | — | — | Loader worker thread baseline |
| `agy-localpilot` Sidecar (warmup + 1 s) | `68.11 MB` | `0.1%` | `0:00.17` | `+5.14 MB` app delta |
| `agy-localpilot` Sidecar (+ 5 s idle) | **`68.09 MB`** | **`0.0%`** | **`0:00.17`** | **`0.00 s` CPU delta**, `+5.12 MB` app delta, zero idle timers |
| Frontend static assets (`index.html` + `styles.css` + `app.js`) | `37,144 B` (`36.3 KB`) | — | — | Pure Vanilla JS + host CSS tokens |

### Decision Service (`127.0.0.1:18910`)
- **Sleeping (default when idle)**: **`0 MB` RAM**, **0 Python processes** (`agy-localpilot doctor` and Sidecar preflight run instantaneously via `core/preflight.mjs`).
- **Awake HTTP server (idle, no model loaded)**: **`26.53 MB` RSS**, `warmupStage: "idle"`.
- **Local model idle auto-unload**: `idleTtlSec = 300` (5 minutes) returns 100% of model RAM to OS.
- **Colab GPU leak guard**: 15-minute VM inactivity watchdog + explicit `colab --auth=oauth2 stop` (`colab --auth=oauth2 sessions` verified 0 active sessions post-benchmark).

---

## 3. `LocalPilot-Bench-50` Decision Shootout (`benchmark/results.json`)

- **Measured at (UTC)**: `2026-11-30T07:23:55.753954+00:00`
- **Dataset**: [`benchmark/cases_50.jsonl`](../benchmark/cases_50.jsonl) — 50 cases across 5 categories (`rts_placement_power`, `ui_modal_blockers`, `multi_step_dependencies`, `combat_movement_timing`, `symmetry_pairs`), 10 cases each, including 5 mirrored symmetry pairs + 7 `noul` and 2 `score` auxiliary questions.
- **Preflight Snapshot at Run Time**: Apple M3 Pro, `36.0 GB` total RAM (`30%` cap = `10.80 GB`), `11.69 GB` available RAM (`50%` cap = `5.84 GB`).

### Overall Tier Comparison

| Tier | Host | Model | Accuracy | Symmetry | Aux Noul / Score | Brier ↓ | P50 Latency | P95 Latency | Prefix Cache | Peak Local RAM | Local RAM % | Peak GPU/Metal |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cloud` | `cloud` | `gemini-decision-1` | **100.0%** (50/50) | **100.0%** (5/5) | 7/7, 2/2 | `0.0001` | `380.0 ms` | `484.6 ms` | 0% | `0.0 MB` | `0.0%` | `0.0 MB` |
| `colab` | `colab` (T4) | `fastino/GLiDE-9B` (4-bit NF4) | **100.0%** (50/50) | **100.0%** (5/5) | 6/7, 2/2 | `0.0017` | `2138.0 ms` | `4200.0 ms` | 0% | `0.0 MB` | `0.0%` | `5616.6 MB` |
| `local4b` | `local` (MLX) | `perplexity-ai/pplx-decider-flash-v1.3` (prefix KV) | **98.0%** (49/50) | **100.0%** (5/5) | 7/7, 2/2 | `0.0163` | `1101.2 ms` | `1722.7 ms` | **82%** | `2711.4 MB` | `7.4%` | `3342.1 MB` |
| `local4b_exact` | `local` (MLX) | `perplexity-ai/pplx-decider-flash-v1.3` (exact) | **100.0%** (50/50) | **100.0%** (5/5) | 6/7, 2/2 | `0.0114` | `1291.0 ms` | `2606.4 ms` | 0% | `2781.6 MB` | `7.5%` | `3290.5 MB` |
| `utility` | `inproc` | `localpilot/utility-v1` | **72.0%** (36/50) | **60.0%** (3/5) | 6/7, 0/2 | `0.4650` | `0.04 ms` | `0.07 ms` | 0% | `0.08 MB` | `0.0%` | `0.0 MB` |

### Per-Category Accuracy Breakdown

| Tier / Model | `rts_placement_power` | `ui_modal_blockers` | `multi_step_dependencies` | `combat_movement_timing` | `symmetry_pairs` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cloud` (`gemini-decision-1`) | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) |
| `colab` (`fastino/GLiDE-9B`) | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) |
| `local4b` (`pplx-decider-flash-v1.3`, KV cached) | 90% (9/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) |
| `local4b_exact` (`pplx-decider-flash-v1.3`, exact) | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) |
| `utility` (`localpilot/utility-v1`) | 70% (7/10) | 100% (10/10) | 80% (8/10) | 40% (4/10) | 70% (7/10) |

---

## 4. Live Yudian v0.0.8 Standalone 4-Tier Playtest Shootout (`benchmark/yudian_live_tier_comparison.json`)

- **Measured at (UTC)**: `2026-11-30T08:32:21.164134+00:00`
- **Build & Scenario**: Standalone Development build of **Yudian v0.0.8** (`e14d9b9`, Unity `6000.6.6f1`, `Assets/Yudian/Scenes/Player.unity`, unfocused background window at `1280×720`)
- **Harness**: [`examples/yudian_multi_tier_eval.py`](../examples/yudian_multi_tier_eval.py) — 6 steps × 4 options/step (1 valid action + 3 distractors per step), `prefer_utility=False`, zero hardcoded `Option.utility`, real `POST http://127.0.0.1:18910/v1/decide` calls.

### 4-Tier Live Standalone Yudian Results

| Tier | Model (Host) | Success | Steps | Elapsed | Calls | Distractors | P50 / P95 Lat (ms) | Avg FPS | Max Hitch (ms) | Bridge OH (ms) | Bridge GC | Local RAM (MB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cloud` | `gemini-decision-1` (cloud) | **PASS** | 6/6 | 8.11s | 6 | **0** | 389.6 / 1037.0 | 27.13 | 10500.3 | 6.7168 | 0 B | 87.17 (0 model) |
| `balanced` | `pplx-decider-flash-v1.3` (local MLX 4-bit) | **PASS** | 6/6 | 20.17s | 6 | **0** | 2613.5 / 2841.1 | 38.09 | 10651.1 | 6.0785 | 0 B | 2559.30 |
| `utility` | `localpilot/utility-v1` (inproc) | **PASS*** | 6/6 | 9.34s | 17 | **14** | 0.87 / 1.46 | 27.73 | 11377.3 | 7.1423 | 0 B | 26.53 (0 model) |
| `colab` | `fastino/GLiDE-9B` (`best/colab`) | **UNAVAIL** | 0/6 | — | 0 | 0 | — | — | — | — | — | 0.0 |

### Key Takeaways & Methodology Notes
- **Vivid contrast (0 vs. 82.4% wrong picks)**: Both **`cloud`** (`gemini-decision-1`, `8.11 s`, `0` model RAM) and **`balanced` local MLX** (`pplx-decider-flash-v1.3`, `20.17 s`, `2559.30 MB` / `2.56 GB` RAM) solved all 6 steps cleanly in **6/6 calls with 0 distractor picks** (`rotated=true`, `yaw 0->1`, `previewSeen=true`, `submitted=true`, `6` frames captured, `0 B` bridge GC). By contrast, **`utility`** picked distractors on **14/17 decisions (82.4% wrong picks)** and only reached 6/6 because `Runner` quick-failure cooldown eliminated failed distractors.
- **What is `utility` (`localpilot/utility-v1`)?** `utility` is the **Tier-0 zero-model in-process keyword/heuristic baseline** (`0 MB` model RAM, `< 1 ms` latency). It exists as a deterministic zero-cost fallback for CI/regression suites (single-option or explicit-utility flows) and as a contrast baseline illustrating why semantic decision models (`balanced` MLX / `cloud`) are essential in multi-option playtesting.
- **Cold-start hitch**: `maxHitchMs` (~`10.5–11.4 s`) reflects the cold-start scene/terrain load frame in the sliding telemetry window.
- **Honest `colab` GPU allocation timeout**: Initial L4 VM hung `>11 min` downloading 27B `baselabs/mammoth-1` (terminated cleanly); subsequent `fastino/GLiDE-9B` allocation timed out across all L4 & T4 attempts (`3×25s` L4, `3×25s` T4, plus direct 45s L4 and 90s T4 probes returning `rc=124`). Recorded honestly in [`benchmark/yudian_live_tier_comparison.json`](../benchmark/yudian_live_tier_comparison.json).

---

## 5. Reproducing the Tests & Benchmarks

```bash
# 1. Plugin, CLI, Contract C store, and Sidecar security/SSE tests (Node v26)
node --test core/__tests__/localpilot.test.mjs

# 2. Pure-stdlib Python runtime, kits, CLI, and <25 MB RSS tests
PYTHONPATH=python pytest -v python/tests

# 3. Decision engine, 30% preflight, and Colab tunnel unit tests
python/.venv/bin/pytest -v python/localpilot/decision/tests

# 4. Re-run LocalPilot-Bench-50
python/.venv/bin/python benchmark/run_bench.py --tiers utility,local4b,cloud
```
