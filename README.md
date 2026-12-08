# Agy LocalPilot (v0.4.0)

**Zero-idle-overhead automated Unity 6 game playtesting, `gemini-decision-1` Before/After feedback & pacing multimodal gates, blind Computer-Use exploratory playtesting with SASH memory, cross-process restart & pure Release smoke checks, and zero-GC telemetry for [Antigravity](https://github.com/liuyejinghong).**

Part of the **`agy-*` Antigravity Plugin Family** (`agy-fast` · `agy-hud` · `agy-pi` · `agy-localpilot`) — built on Node v26 ESM + `sidecar_sdk`, pure-stdlib Python runtime (`< 25 MB` RSS), and a zero-GC Unity 6 UPM package with zero `node_modules` bloat.

---

## Why Agy LocalPilot?

Automated game playtesting typically fails on developer machines for four reasons: running heavy local models starves RAM/GPU and distorts frame-time metrics; polling Base64 screenshots or weaving `Mono.Cecil` hooks introduces GC hitches; OS-level input tools steal window focus; and sending every raw screenshot or clip straight to frontier multimodal models is slow and expensive.

**Agy LocalPilot v0.3.0** solves all four end-to-end:

- **Zero-GC Unity 6 Bridge (`com.localpilot.bridge`)**: Binary Unix Domain Socket (`[uint32_be json_len][uint32_be bin_len]`), GPU-downsampled `960×540` `AsyncGPUReadback` + worker-thread JPEG ring buffer, `ProfilerRecorder` telemetry, `UnityEngine.InputSystem` unfocused virtual devices, and UI/TMP overflow, overlap, and masked-clip probes. **Zero `Mono.Cecil`, zero runtime FFmpeg, `0 B` main-thread GC allocation.**
- **Default `gemini-decision-1` Multimodal Decision Engine (`cloud` tier)**: Zero local RAM/GPU (`0%`), native **text / image / video / audio / PDF** inputs, up to 1,000 calibrated questions per forward pass with **0 output tokens** (`$0.10 / 1M` input tokens, `$0` output), automatic Files API upload & cleanup for large videos, and **100% accuracy** at **380 ms P50** on `LocalPilot-Bench-50`.
- **4-Tier Verification Funnel (Tier 0 → Tier 0.5 → Tier 1 → Tier 2)**:
  - **Tier 0 (Zero-Token Deterministic)**: `play audit` (UI bounds, TMP glyph collisions, masked clipping, copy/IA hygiene incl. `.localpilot/rules.json`, unregistered `DontSave` procedural mesh detection, progress-stall integration, 3D clearance, all-thread hitch attribution) + `play input-smoke` + `play sweep --strict` + `play restart-check` + `release-smoke` + `play flip-gate`.
  - **Tier 0.5 (`gemini-decision-1` Fast Multimodal Gate)**: `play aesthetic-pack` visual slot classifier & suspicion/low-confidence Layer T triage (`--triage auto`); `play gate` supporting `visual-redlines` (atomic UI/craft matrix + `--reference` grounding), `clip-plausibility`, `action-feedback` (Before/After silent-failure & contradiction check), and `pacing-flow` (long-form MP4 dead-wait & core-loop tension checks); plus cumulative usage tracking in `decision_usage.jsonl` (`status`).
  - **Tier 1 / Tier 2 (Blind Deep Critique)**: Clean blind `frame-describer` subagent + `Claude Opus 5.5` / `agy-pi play critique` for high-leverage aesthetic, UX, and release sign-off.
- **Unfocused Blind Computer-Use Playtester (`play`) + SASH Memory**: Lets a multimodal agent play standalone Development builds without stealing OS focus (`look`, `click`, `hover`, `drag`, `scroll`, `key`, `sweep`, `clip`) with dual-timescale SASH episodic memory and adaptive reflection triggers.
- **Zero-Idle-CPU Sidecar Dashboard**: Event-driven `fs.watch` + incremental JSONL reader + ETag-gated `/api/state`, `36.3 KB` Vanilla JS, **`0.0%` idle CPU**.

---

## Architecture

```mermaid
flowchart LR
    Unity["Unity 6 (com.localpilot.bridge)\nGPU Downsample 960x540 · ProfilerRecorder · Virtual Hands · UI/TMP Probes · 0 B GC"]
    Runner["Python Playtest Runtime (Pure stdlib, <25 MB RSS)\n15 Hz Harness Runner · Blind play CLI · SASH Memory · Hygiene Audit"]
    Decision["Multimodal Decision Engine (Default: cloud / gemini-decision-1)\nText · Image · Video (MP4) · Audio · PDF · Local MLX & Colab Fallback"]
    Gates["Tier-0 / Tier-0.5 / Tier-2 Gates\nFLIP Pixel Gate · Decision 1 Clip/Visual Gate · Aesthetic Pack · agy-pi Critique"]
    Cache[("~/.cache/agy-localpilot/\nContract C Store")]
    Sidecar["Antigravity Sidecar Dashboard\nNode v26 ESM · fs.watch + ETag · 0.0% Idle CPU"]

    Unity <-->|"Contract A · Binary UDS"| Runner
    Runner <-->|"Contract B · HTTP JSON"| Decision
    Runner -->|"MP4 / Frames / Manifest"| Gates
    Gates <-->|"Zero-Output Calibrated Checks"| Decision
    Runner -->|"Atomic JSON / JSONL"| Cache
    Cache -->|"fs.watch + Stat Offset"| Sidecar
```

See [docs/PRD_AND_ARCHITECTURE.md](docs/PRD_AND_ARCHITECTURE.md) for Frozen Contracts A, B, and C.

---

## Default Engine: `gemini-decision-1` & 30% Developer-Machine Rule

`cloud` (`gemini-decision-1`) is the **default tier** whenever `GOOGLE_API_KEY` or `GEMINI_API_KEY` is configured (`0%` local RAM, `0%` local GPU, zero idle processes). When running offline without an API key, `agy-localpilot doctor` enforces the **30% Developer-Machine Budget Rule** (`<= 30%` total RAM, `<= 50%` available RAM, `<= 30%` GPU duty at 1.2 Hz):

| Tier | Host | Model | Local RAM | Local GPU | Role |
| --- | --- | --- | ---: | ---: | --- |
| **`cloud` (Default)** | `cloud` | `gemini-decision-1` | **0 MB (0%)** | **0%** | Default action router, `aesthetic-pack` visual slot classifier, and Tier-0.5 `play gate` (MP4 & screenshots) |
| **`balanced`** | `local` (MLX) | `pplx-decider-flash-v1.3` (4B) / `elephant-1` (9B) | `2.7–5.4 GB` | `12.5–14%` | Offline Apple Silicon fallback (`<= 30%` on 36 GB Macs; auto-exits after 5 min idle) |
| **`best`** | `colab` (L4/T4) | `baselabs/mammoth-1` (27B) / `GLiDE-9B` | `0 MB` | `0%` | Remote Colab GPU with 15-min deadman watchdog & explicit stop |
| **`utility`** | `inproc` | `localpilot/utility-v1` | `0 MB` | `0%` | Tier-0 zero-LLM deterministic shortcut for `regress` suites and offline fallback |

---

## Measured Hardware Overhead & Benchmarks

All metrics below are **real measured data** on an **Apple M3 Pro (36 GB unified RAM, macOS, Unity `6000.6.6f1`)** from [`benchmark/e2e_yudian_metrics.json`](benchmark/e2e_yudian_metrics.json), [`benchmark/results.json`](benchmark/results.json), [`benchmark/yudian_live_tier_comparison.json`](benchmark/yudian_live_tier_comparison.json), and live `gemini-decision-1` end-to-end runs:

### 1. Runtime & Sidecar Overhead

| Component | Metric | Measured Result |
| --- | --- | --- |
| **Unity Bridge (Idle PlayMode)** | Main-thread overhead / GC | **`0.0077 ms/frame`**, **`0 B` GC** |
| **Unity Bridge (4 Hz GPU Readback + JPEG Ring)** | Main-thread overhead / GC | **`0.0558 ms/frame`**, **`0 B` GC** |
| **Unity Bridge (15 Hz `ui_snapshot` + `eval_field`)** | Mean / Max frame overhead | **`1.4741 ms`** mean (`2.1452 ms` max) |
| **Python Playtest Runtime (Pure stdlib)** | Peak RSS | **`22.58 MB`** (`< 25 MB` CI-enforced) |
| **Sidecar Dashboard (`main.mjs`)** | Idle CPU / App RSS delta | **`0.0%` CPU**, **`+5.12 MB`** (`36.3 KB` frontend) |
| **Tier-0.5 `play gate` (Live `gemini-decision-1`)** | Native MP4 (10 checks) / Image (9 checks) | **`~1.0 s`**, **`952–971` input tokens** (**`< $0.0001`/call**, 0 output tokens) |

### 2. `LocalPilot-Bench-50` Decision Shootout

50 curated game decision cases (5 categories × 10, including 5 mirrored symmetry pairs + auxiliary `noul`/`score` probes):

| Tier | Host | Model | Accuracy | Symmetry | Aux Noul / Score | Brier ↓ | P50 Latency | P95 Latency | Peak Local RAM |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`cloud` (Default)** | `cloud` | `gemini-decision-1` | **100.0%** (50/50) | **100.0%** (5/5) | 7/7, 2/2 | **`0.0001`** | **`380.0 ms`** | **`484.6 ms`** | **`0.0 MB` (0.0%)** |
| `colab` | `colab` (T4) | `fastino/GLiDE-9B` (4-bit NF4) | **100.0%** (50/50) | **100.0%** (5/5) | 6/7, 2/2 | `0.0017` | `2138.0 ms` | `4200.0 ms` | `0.0 MB` (0.0%) |
| `local4b` | `local` (MLX) | `pplx-decider-flash-v1.3` (KV cached) | **98.0%** (49/50) | **100.0%** (5/5) | 7/7, 2/2 | `0.0163` | `1101.2 ms` | `1722.7 ms` | `2711.4 MB` (7.4%) |
| `local4b_exact` | `local` (MLX) | `pplx-decider-flash-v1.3` (exact) | **100.0%** (50/50) | **100.0%** (5/5) | 6/7, 2/2 | `0.0114` | `1291.0 ms` | `2606.4 ms` | `2781.6 MB` (7.5%) |
| `utility` | `inproc` | `localpilot/utility-v1` (Tier-0) | **72.0%** (36/50) | **60.0%** (3/5) | 6/7, 0/2 | `0.4650` | `0.04 ms` | `0.07 ms` | `0.08 MB` (0.0%) |

### 3. Live Standalone Unity 6 Four-Tier Shootout (`Yudian` 6 Steps × 4 Options/Step)

| Tier | Model (Host) | Success | Steps | Elapsed | Calls | Distractors | P50 / P95 Lat (ms) | Bridge GC | Local RAM (MB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`cloud`** | `gemini-decision-1` (cloud) | **PASS** | 6/6 | **8.11 s** | 6 | **0** | 389.6 / 1037.0 | 0 B | 87.17 (0 model) |
| `balanced` | `pplx-decider-flash-v1.3` (local MLX) | **PASS** | 6/6 | 20.17 s | 6 | **0** | 2613.5 / 2841.1 | 0 B | 2559.30 |
| `utility` | `localpilot/utility-v1` (inproc) | **PASS*** | 6/6 | 9.34 s | 17 | **14** | 0.87 / 1.46 | 0 B | 26.53 (0 model) |
| `colab` | `fastino/GLiDE-9B` (`best/colab`) | **UNAVAIL** | 0/6 | — | 0 | 0 | — | — | 0.0 |

Full methodology and per-category breakdowns live in [docs/PERFORMANCE_BENCHMARKS.md](docs/PERFORMANCE_BENCHMARKS.md) and [benchmark/RESULTS.md](benchmark/RESULTS.md).

---

## Core Workflows

| Workflow | Command Family | Purpose |
| --- | --- | --- |
| **Preflight & Tier Control** | `doctor`, `tier`, `start`, `stop`, `status` | 30% machine preflight, default `cloud` (`gemini-decision-1`) routing, on-demand server & Colab cleanup |
| **Harness Automation** | `run`, `probe`, `regress` | 15 Hz unfocused Unity playtests with multi-option decision routing, stall pause/resume, and zero-LLM CI regression |
| **Blind Computer-Use Playtester** | `play look/click/hover/drag/scroll/key/type/wait/sweep/input-smoke/restart-check/clip` | Unfocused visual playtesting (`--expect`, `--watch-feedback`), camera/hotkey smoke checks, cold-restart save verification, sweeps & MP4 clips |
| **Release Bundle Smoke** | `release-smoke` | Zero-focus pure Release bundle audit (no Bridge DLL leak), clean Finder launch, sidecar lifecycle, and `Player.log` hygiene |
| **SASH Memory & Reflection** | `play reflect`, `play memory` | Dual-timescale episodic ledger with automatic `periodic` / `no_progress` / `oscillation` / `phase_shift` reflection triggers |
| **Tier-0 Deterministic Audits** | `play audit`, `play profile-hitches`, `play flip-gate` | UI/TMP overflow, overlap & masked-clip checks, copy/IA hygiene, 3D clearance, all-thread hitch attribution, and NVlabs FLIP pixel gate |
| **Tier-0.5 Decision 1 Pre-Gates** | `play aesthetic-pack`, `play gate` | Automatic visual slot classification (`--classifier auto`) and fast zero-spoiler MP4 physical-causality / visual-redline gating |
| **Tier-2 External Blind Critique** | `play critique` | Zero-context external multimodal critique via `agy-pi` (`full-director`, `hud-slop`, `terrain-3d`, `diegetic-plausibility`) |

---

## Quickstart

### 1. Install the Antigravity Plugin

```bash
git clone https://github.com/liuyejinghong/agy-localpilot.git
ln -sfn "$(pwd)/agy-localpilot" ~/.gemini/config/plugins/agy-localpilot
```

### 2. Set Up the Python Environment & API Key

```bash
cd agy-localpilot/python
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,cloud]"
export GOOGLE_API_KEY="your-gemini-api-key"
```

### 3. Link the Unity 6 Bridge Package

Add to your Unity project's `Packages/manifest.json`:

```json
{
  "dependencies": {
    "com.localpilot.bridge": "file:/path/to/agy-localpilot/unity-package/com.localpilot.bridge"
  }
}
```

### 4. Run Tests

```bash
PYTHONPATH=python python/.venv/bin/pytest -v python/localpilot/decision/tests
PYTHONPATH=python python/.venv/bin/pytest -v python/tests
node --test core/__tests__/localpilot.test.mjs
```

---

## Repository Layout

- `unity-package/com.localpilot.bridge/` — Zero-GC Unity 6 UPM bridge (UDS/TCP, GPU readback JPEG ring, ProfilerRecorder, InputSystem virtual devices, UI/TMP probes)
- `python/localpilot/decision/` — 3-tier SystemOne Decision Service (`cloud_gemini.py` 5-modality engine, `local_mlx.py`, `colab_tunnel.py`, `utility.py`, `preflight.py`, `server.py`)
- `python/localpilot/runtime/` — Pure-stdlib 15 Hz Runner, SASH memory, temporal `play clip`, `hygiene.py`, `aesthetic.py`, `decision_gate.py`, `flip_gate.py`, `hitch_csv.py`
- `bin/agy-localpilot.mjs` & `core/` — Zero-dependency Node v26 CLI, preflight fallback, and Contract C store
- `sidecars/dashboard/` — Zero-idle-CPU Antigravity Aux Pane Dashboard
- `skills/localpilot/SKILL.md` — Agent execution protocol & 4-tier verification funnel
- `benchmark/` & `docs/` — Measured benchmarks, `LocalPilot-Bench-50`, and PRD/architecture specs

---

## License

MIT © [liuyejinghong](https://github.com/liuyejinghong) — see [LICENSE](LICENSE).
