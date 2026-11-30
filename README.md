# Agy LocalPilot

**Zero-idle-overhead automated game playtesting, 3-tier SystemOne decision routing, and real-time Unity 6 telemetry for [Antigravity](https://github.com/liuyejinghong).**

Part of the **`agy-*` Antigravity Plugin Family** (`agy-fast` · `agy-hud` · `agy-pi` · `agy-localpilot`) — built on Node v26 ESM + `sidecar_sdk`, pure-stdlib Python runtime, and a zero-GC Unity 6 UPM package with zero `node_modules` bloat.

---

## Why Agy LocalPilot?

Traditional game playtesting harnesses starve developer laptops or corrupt frame-time telemetry by running heavy local models alongside the editor, encoding Base64 screenshots over HTTP, weaving assemblies with `Mono.Cecil`, piping video through FFmpeg, or stealing OS window focus.

**Agy LocalPilot** replaces that stack end-to-end:

- **Zero-GC Unity 6 Bridge (`com.localpilot.bridge`)**: Binary Unix Domain Socket (`[uint32_be json_len][uint32_be bin_len]`), GPU-downsampled `960×540` `AsyncGPUReadback` + worker-thread JPEG ring buffer, `ProfilerRecorder` telemetry, and `UnityEngine.InputSystem` unfocused virtual devices. **Zero `Mono.Cecil`, zero runtime FFmpeg, `0 B` main-thread GC allocation.**
- **3-Tier Decision Router + 30% Developer-Machine Budget Rule**: Automatically checks total RAM (`<= 30%`), available RAM (`<= 50%`), and GPU duty (`<= 30%`) before permitting local inference (`agy-localpilot doctor`), routing heavier models to Colab GPU (with 15-min deadman watchdog + explicit stop) or Cloud API, and auto-unloading local models after 5 minutes of idle time (`0 MB` idle).
- **Zero-Idle-CPU Sidecar Dashboard**: Event-driven `fs.watch` + `stat`-gated incremental JSONL reader + ETag-gated `/api/state` with visibility-paused sync, light/dark host-themed Vanilla JS (`36.3 KB` total), **0.0% idle CPU**.

---

## Architecture

```mermaid
flowchart LR
    Unity["Unity 6 (com.localpilot.bridge) · GPU Downsample 960x540 · ProfilerRecorder · Virtual Hands · 0 B GC"]
    Runner["Python Playtest Runner · Pure stdlib · 15 Hz Loop · <25 MB RSS"]
    Decision["3-Tier Decision Service (127.0.0.1:18910) · Local MLX (5m Auto-Exit) · Colab GPU · Cloud API"]
    Cache[("~/.cache/agy-localpilot/ · Contract C Store")]
    Sidecar["Antigravity Sidecar Dashboard · Node v26 ESM · fs.watch + ETag · 0.0% Idle CPU"]

    Unity <-->|"Contract A · Binary UDS"| Runner
    Runner <-->|"Contract B · HTTP JSON"| Decision
    Runner -->|"Atomic JSON / JSONL"| Cache
    Cache -->|"fs.watch + Stat Offset"| Sidecar
```

See [docs/PRD_AND_ARCHITECTURE.md](docs/PRD_AND_ARCHITECTURE.md) for the complete system design and Frozen Contracts A, B, and C.

---

## Measured Hardware Overhead & Performance

All numbers below are **real measured results** on an **Apple M3 Pro (36 GB unified RAM, macOS, Unity `6000.6.6f1`)** from [`benchmark/e2e_yudian_metrics.json`](benchmark/e2e_yudian_metrics.json), [`benchmark/results.json`](benchmark/results.json), and live process measurements:

| Component | Metric | Measured Result | Source |
| --- | --- | --- | --- |
| **Unity Bridge (Idle PlayMode)** | Main-thread overhead / GC alloc | **`0.0077 ms/frame`**, **`0 B` GC** | [`benchmark/e2e_yudian_metrics.json`](benchmark/e2e_yudian_metrics.json) |
| **Unity Bridge (4 Hz GPU Readback + JPEG Ring)** | Main-thread overhead / GC alloc | **`0.0558 ms/frame`**, **`0 B` GC** | [`benchmark/e2e_yudian_metrics.json`](benchmark/e2e_yudian_metrics.json) |
| **Unity Bridge (15 Hz `ui_snapshot` + `eval_field` burst)** | Mean / Max frame overhead | **`1.4741 ms`** mean (`2.1452 ms` max) | [`benchmark/e2e_yudian_metrics.json`](benchmark/e2e_yudian_metrics.json) |
| **Python Playtest Runner (UDS + Kits)** | Peak RSS | **`22.58 MB`** (`22.69 MB` isolated test) | [`benchmark/e2e_yudian_metrics.json`](benchmark/e2e_yudian_metrics.json) |
| **Sidecar Dashboard (`main.mjs`)** | Idle CPU (5 s window) | **`0.0%`** (`CPUTIME 0:00.17 -> 0:00.17`, 0 timers) | Live `ps` measurement |
| **Sidecar Dashboard (`main.mjs`)** | RSS (app delta / total on Node v26.13.1 + `sidecar_sdk`) | **`+5.12 MB`** delta (`68.09 MB` total vs `62.97 MB` loader baseline) | Live `ps` measurement |
| **Sidecar Frontend Bundle** | `index.html` + `styles.css` + `app.js` | **`37,144 B`** (`36.3 KB`, zero dependencies) | `wc -c` |
| **Decision Service (Sleeping / Idle HTTP)** | Idle RSS | **`0 MB`** sleeping / **`26.53 MB`** HTTP server idle | Live HTTP smoke test |
| **Local 4-bit MLX (`pplx-decider-flash-v1.3`)** | Peak RSS / RAM % (auto-unloads after 5 min idle) | **`2711.4 MB`** (**`7.4%`** of 36 GB < 30% cap) | [`benchmark/results.json`](benchmark/results.json) |
| **Live Yudian E2E Playtest (`Player.unity`)** | 6/6 steps unfocused (`Home -> NewGame -> Build Solar`) | **`3.98 s`** (`4.58 s` wall), 6 × `960×540` raw JPEGs (`43,884 B`), 14 SSE events | [`benchmark/e2e_yudian_metrics.json`](benchmark/e2e_yudian_metrics.json) |

---

## 3-Tier Decision Router & 30% Developer-Machine Rule

Run `agy-localpilot doctor` at any time (works instantaneously in Node fallback mode with **0 idle Python processes**):

- **30% Rule**: Local execution is greenlit **only** when `estimatedLocalRamBytes <= 30% totalRam`, `<= 50% availRam`, and `estimatedGpuDutyPct <= 30%`.
  - **`best` (`最佳性能 27B`)**: ~16.5 GB (`45.83%` of 36 GB > 30% cap) → auto-routes to **Colab GPU** on 36 GB Mac (allowed locally on `>= 64 GB`).
  - **`balanced` (`均衡性能 9B` / `4B`)**: `<= 5.4 GB` (`15.0%` of 36 GB <= 30% cap; `2.71 GB` actual measured for 4B MLX) → **greenlit locally** on 36 GB Apple Silicon (auto-recommends Colab on 16 GB laptops).
  - **`cloud` (`云端 API`)**: `gemini-decision-1` → **`0%` local RAM / GPU**.

---

## `LocalPilot-Bench-50` Shootout Leaderboard

50 curated game decision cases (5 categories × 10, including 5 mirrored symmetry pairs + auxiliary `noul`/`score` probes), measured on Apple M3 Pro 36 GB + NVIDIA Tesla T4 Colab (`benchmark/results.json`):

| Tier | Host | Model | Accuracy | Symmetry | Aux Noul / Score | Brier ↓ | P50 Latency | P95 Latency | Prefix Cache | Peak Local RAM |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cloud` | `cloud` | `gemini-decision-1` | **100.0%** (50/50) | **100.0%** (5/5) | 7/7, 2/2 | `0.0001` | `380.0 ms` | `484.6 ms` | 0% | `0.0 MB` (0.0%) |
| `colab` | `colab` (T4) | `fastino/GLiDE-9B` (4-bit NF4) | **100.0%** (50/50) | **100.0%** (5/5) | 6/7, 2/2 | `0.0017` | `2138.0 ms` | `4200.0 ms` | 0% | `0.0 MB` (0.0%) |
| `local4b` | `local` (MLX) | `perplexity-ai/pplx-decider-flash-v1.3` (KV cached) | **98.0%** (49/50) | **100.0%** (5/5) | 7/7, 2/2 | `0.0163` | `1101.2 ms` | `1722.7 ms` | **82%** | `2711.4 MB` (7.4%) |
| `local4b_exact` | `local` (MLX) | `perplexity-ai/pplx-decider-flash-v1.3` (exact) | **100.0%** (50/50) | **100.0%** (5/5) | 6/7, 2/2 | `0.0114` | `1291.0 ms` | `2606.4 ms` | 0% | `2781.6 MB` (7.5%) |
| `utility` | `inproc` | `localpilot/utility-v1` (Tier-0) | **72.0%** (36/50) | **60.0%** (3/5) | 6/7, 0/2 | `0.4650` | `0.04 ms` | `0.07 ms` | 0% | `0.08 MB` (0.0%) |

Full methodology, per-category breakdowns, and reproduction commands live in [docs/PERFORMANCE_BENCHMARKS.md](docs/PERFORMANCE_BENCHMARKS.md) and [benchmark/RESULTS.md](benchmark/RESULTS.md).

---

## Live Yudian v0.0.8 Standalone 4-Tier Playtest Shootout

Real unfocused background playtest on standalone **Yudian v0.0.8** (`e14d9b9`, Unity `6000.6.6f1`, `1280×720`) with **6 steps × 4 options/step** (`prefer_utility=False`, zero hardcoded `Option.utility`, real `POST http://127.0.0.1:18910/v1/decide`), from [`benchmark/yudian_live_tier_comparison.json`](benchmark/yudian_live_tier_comparison.json) and [`examples/yudian_multi_tier_eval.py`](examples/yudian_multi_tier_eval.py):

| Tier | Model (Host) | Success | Steps | Elapsed | Calls | Distractors | P50 / P95 Lat (ms) | Avg FPS | Max Hitch (ms) | Bridge OH (ms) | Bridge GC | Local RAM (MB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cloud` | `gemini-decision-1` (cloud) | **PASS** | 6/6 | 8.11s | 6 | **0** | 389.6 / 1037.0 | 27.13 | 10500.3 | 6.7168 | 0 B | 87.17 (0 model) |
| `balanced` | `pplx-decider-flash-v1.3` (local MLX 4-bit) | **PASS** | 6/6 | 20.17s | 6 | **0** | 2613.5 / 2841.1 | 38.09 | 10651.1 | 6.0785 | 0 B | 2559.30 |
| `utility` | `localpilot/utility-v1` (inproc) | **PASS*** | 6/6 | 9.34s | 17 | **14** | 0.87 / 1.46 | 27.73 | 11377.3 | 7.1423 | 0 B | 26.53 (0 model) |
| `colab` | `fastino/GLiDE-9B` (`best/colab`) | **UNAVAIL** | 0/6 | — | 0 | 0 | — | — | — | — | — | 0.0 |

- **Real models vs. keyword baseline**: Both **`cloud`** (`8.11 s`, `0` model RAM) and **`balanced` local MLX** (`20.17 s`, `2.56 GB` RAM — well under the 30% developer-machine cap) solved all 6 steps in **6/6 calls with 0 distractor picks** (`rotated=true`, `yaw 0->1`, `previewSeen=true`, `submitted=true`). By contrast, **`utility`** picked distractors on **14/17 decisions (82.4% wrong picks)** and only reached 6/6 because the `Runner`'s quick-failure cooldown eliminated failed distractors.
- **What is `utility` (`localpilot/utility-v1`)?** It is a **Tier-0 zero-model in-process keyword/heuristic baseline** (`0 MB` model RAM, `< 1 ms` latency). It exists for zero-cost deterministic CI/regression suites (single-option or explicit-utility flows), as an offline fallback when no model is available, and as a contrast baseline demonstrating why real SystemOne decision models are required when navigating multi-option game states.
- **Honest `colab` note**: During this standalone shootout, the initial Colab L4 VM hung `>11 min` downloading 27B `baselabs/mammoth-1` (terminated cleanly), and subsequent `fastino/GLiDE-9B` GPU allocation timed out across all L4 & T4 retries (`3×25s` L4, `3×25s` T4). Recorded honestly as `UNAVAIL` in `benchmark/yudian_live_tier_comparison.json` (while `LocalPilot-Bench-50` above verified `fastino/GLiDE-9B` at 100% accuracy on Tesla T4).

---

## Live Sidecar Dashboard

Open from Antigravity via `[Agy LocalPilot](sidecar://agy-localpilot/dashboard/)` (Aux Pane):

1. **Engine & 30% Preflight Bar**: Switch `最佳性能 27B` / `均衡性能 9B` / `云端 API`, view green `[适合本机]` vs amber `[本机>30% · 推荐Colab]` badges, track 4-step Colab warmup (`分配GPU → 加载权重 → 启动服务 → 隧道就绪`), and one-click `停止 Colab`.
2. **Live Run Progress Card**: Mode badge (`Verify` / `Goal` / `Explore` / `Regress`), elapsed/budget timer, Episode #, step pipeline, current macro action + confidence, and low-frequency live `960×540` JPEG thumbnail.
3. **4-Category Deduplicated Issue Feed**: Filterable by `[脚本报错]`, `[流程卡死]`, `[画面UI异常]`, `[性能劣化]` with `Blocker`/`Warning`/`Notice` severity tags, `×N` dedup count, and `t=` timestamp.
4. **Game Telemetry Sparklines**: Compact `<svg>` sparklines for `FPS & 1% Low`, `Max Hitch ms`, `Memory MB`, and `GameObjects & GC` + `Bridge Overhead ms`.

---

## Quickstart

### 1. Install the Antigravity Plugin

```bash
ln -sfn /path/to/agy-localpilot ~/.gemini/config/plugins/agy-localpilot
```

### 2. Link the Unity 6 Bridge Package

Add to your Unity project's `Packages/manifest.json`:

```json
{
  "dependencies": {
    "com.localpilot.bridge": "file:/path/to/agy-localpilot/unity-package/com.localpilot.bridge"
  }
}
```

### 3. Run Preflight & Playtest Commands

```bash
AGY_LP="$HOME/.gemini/config/plugins/agy-localpilot/bin/agy-localpilot.mjs"

# Check hardware, 30% preflight tiers, Colab OAuth, and plugin status
node "$AGY_LP" doctor

# Switch decision tier / host
node "$AGY_LP" tier balanced --host auto

# Run a harness-driven playtest
node "$AGY_LP" run --harness examples/yudian_solar_harness.py --project /path/to/unity --mode verify --budget 90

# Run a zero-LLM regression suite
node "$AGY_LP" regress --project /path/to/unity --suite path/to/suite.py --budget 120

# Inspect Contract C state & stop Colab sessions when done
node "$AGY_LP" status
node "$AGY_LP" stop --colab
```

---

## License

MIT © [liuyejinghong](https://github.com/liuyejinghong) — see [LICENSE](LICENSE).
