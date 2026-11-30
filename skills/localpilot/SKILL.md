---
name: localpilot
description: Run zero-idle-overhead automated Unity game playtesting, 30% developer-machine preflight checks, live telemetry capture, and blind visual verification via `agy-localpilot` and the Agy LocalPilot sidecar dashboard.
---

# Agy LocalPilot — Automated Game Playtesting & Telemetry Skill

Use `agy-localpilot` to execute real-time Unity playtests (`Verify` / `Goal` / `Explore` / `Regress`), monitor 4-category deduplicated issues (`script_error`, `flow_stall`, `visual_ui`, `perf_leak`), and capture zero-GC-overhead FPS / Hitch / Memory / GameObject telemetry.

## 1. Surface the Sidecar Dashboard Pill

Whenever you start a playtest, run preflight diagnostics, or ask the user to inspect live telemetry, include the one-click sidecar pill in your chat reply so the user can open the Aux Pane immediately:

```markdown
[Agy LocalPilot](sidecar://agy-localpilot/dashboard/)
```

## 2. CLI Reference

Binary path:

```bash
AGY_LP="$HOME/.gemini/config/plugins/agy-localpilot/bin/agy-localpilot.mjs"
```

### Preflight & 30% Developer-Machine Rule

Always check machine readiness before launching a local model:

```bash
node "$AGY_LP" doctor [--json]
```

- **30% Rule**: A tier is allowed on the developer's local machine **only** if `estimatedLocalRamBytes <= 30% totalRam`, `<= 50% availRam`, and `estimatedGpuDutyPct <= 30%`.
  - `best` (27B, ~16.5 GB): requires `>= 64 GB` RAM locally; on 36 GB Mac (`46% > 30%`) it automatically recommends **Colab GPU**.
  - `balanced` (9B/4B, `<= 5.4 GB`): greenlit locally on 36 GB Apple Silicon (`~15% <= 30%`).
  - `cloud` (`gemini-decision-1`): `0%` local RAM.

Switch tier or execution host (persisted to `~/.cache/agy-localpilot/config.json`):

```bash
node "$AGY_LP" tier balanced --host auto [--json]
node "$AGY_LP" tier best --host colab [--json]
```

### Running Playtests & Checking Status

```bash
# Inspect current Contract C state (active_run.json, deduplicated issues, latest telemetry)
node "$AGY_LP" status [--json]

# Start the on-demand Python decision server (auto-exits after 5 min idle)
node "$AGY_LP" start [--json]

# Run a harness-driven playtest (Verify / Goal / Explore)
node "$AGY_LP" run --harness <harness.py[:symbol]> --project <unity-project-dir> --mode verify --budget 90 [--resume] [--no-decision] [--json]

# Run an interactive playtest probe
node "$AGY_LP" probe --project <unity-project-dir> --mode verify --budget 90 [--json]

# Run a zero-LLM regression suite
node "$AGY_LP" regress --project <unity-project-dir> --suite <suite.py[:symbol]> --budget 120 [--json]

# Stop Colab GPU sessions (prevent compute-unit leaks!) and optional local server
node "$AGY_LP" stop --colab [--json]
```

## 3. Mandatory Blind `frame-describer` Subagent Visual Verification

Never self-grade game screenshots in your main context where your own expectations cause confirmation bias. Whenever a playtest finishes or flags a `visual_ui` issue:

1. Collect the captured keyframe paths from `~/.cache/agy-localpilot/runs/<runId>/` (or `active_run.json`'s `latestFramePath` and issue `framePath` entries).
2. Spawn a clean, **blind** `frame-describer` subagent passing **only** the image path(s) and a neutral prompt — **do NOT tell the subagent what the feature is supposed to look like or what bug you think you fixed**:
   - Prompt template:
     > Inspect ONLY the attached game screenshot(s). Return a concise, factual text-only inventory of: (1) visible scene objects and layout, (2) HUD/UI panels, text legibility, clipping, or overlapping elements, (3) obvious visual defects (missing textures, floating geometry, black screen, z-fighting, broken overlays). Do not speculate on game code.
3. Compare the blind `frame-describer` text findings against your expected player `object -> action -> feedback` chain in the main turn.
4. Keep the main context clean: delegate bulk screenshot inspection (`> 2` images) to the subagent and retain only its text-only summary.

## 4. Safety & Zero-Idle Guardrails

- **Zero-Idle Overhead**: Do not leave Colab GPU sessions running after a playtest. Always run `node "$AGY_LP" stop --colab` (or click **停止 Colab** in the dashboard) when finished.
- **Formal Save Protection**: Never read, open, or write `~/Library/Application Support/Yudian/Yudian/` or `~/Library/Application Support/Godot/`. Always pass isolated `YUDIAN_PLAYER_DATA_ROOT` / `CLAUDE_JOB_DIR` roots when playtesting Yudian.
- **No Unverified Claims**: Every reported FPS, hitch, memory, or issue count must come directly from `~/.cache/agy-localpilot/runs/<runId>/telemetry.jsonl` and `issues.jsonl`.
