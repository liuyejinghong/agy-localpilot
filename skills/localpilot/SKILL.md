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

### Preflight & Default Decision Engine (`gemini-decision-1`)

- **Default Tier**: `cloud` (`gemini-decision-1`) is the default engine across `run`, `aesthetic-pack`, and `gate` (**0% local RAM / 0% local GPU**, 100% benchmark accuracy, ~380 ms latency, native image/video/audio/PDF support, `$0.10 / 1M` input tokens & `$0` output). You do **not** need to switch tiers manually unless working fully offline.
- **30% Rule (when using local/Colab tiers)**: Always check machine readiness via `node "$AGY_LP" doctor [--json]` before enabling a local model (`estimatedLocalRamBytes <= 30% totalRam`, `<= 50% availRam`, `estimatedGpuDutyPct <= 30%`):
  - `cloud` (`gemini-decision-1`, **default**): `0%` local RAM / GPU.
  - `balanced` (9B/4B, `<= 5.4 GB`): offline local fallback on 36 GB Apple Silicon (`~15% <= 30%`).
  - `best` (27B, ~16.5 GB): requires `>= 64 GB` RAM locally; auto-routes to **Colab GPU** on 36 GB Mac.

Switch tier or execution host only when overriding the default (persisted to `~/.cache/agy-localpilot/config.json`):

```bash
node "$AGY_LP" tier cloud --host auto [--json]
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

## 3. Four-Tier Mandatory Blind Verification Funnel

Never self-grade game screenshots in your main context where your own expectations cause confirmation bias. Execute verification in funnel order so cheap deterministic & Decision 1 checks filter routine iterations before escalating to scarce Opus / external critics:

### Tier 0 — Deterministic Hygiene & Lifecycle Gates (Zero Token)
- Run `play audit` (routes `blocker`-severity copy/IA defects cleanly into `blockers[]`, loads `.localpilot/rules.json`, flags unregistered `DontSave` procedural meshes via `proceduralDontSaveMeshCount`, consumes `sweep` / `input-smoke` / `action-feedback` / `restart-check` / `detect_progress_stall` signals, and performs pixel + 3D + hitch attribution), `play sweep --strict`, `play input-smoke --strict`, `play restart-check` (cross-process kill + cold relaunch + save load audit), `release-smoke` (pure Release bundle & `Player.log` hygiene without Bridge DLL), and `play flip-gate`.

### Tier 0.5 — `gemini-decision-1` Multimodal Gates (`play aesthetic-pack` + `play gate`)
- `play aesthetic-pack` defaults to `--classifier auto` and `--triage auto`, packing high-suspicion / low-confidence frames into Layer T (`triage_suspects`) when `gate_visual/decision_gate_report.json` or classifier uncertainty flags issues.
- Run `play gate` across 4 presets (`decision_usage.jsonl` logs cumulative input tokens & USD cost surfaced in `agy-localpilot status`):
  - `--preset clip-plausibility`: native `clip_*.mp4` / `clip_*_meta.json` Layer D physical causality;
  - `--preset visual-redlines [--reference <golden.png>]`: atomic UI/craft redlines + optional reference style/layout anchoring;
  - `--preset action-feedback <before.jpg> <after.jpg> --action-desc "..."` (or `--watch-feedback` on `click`/`key`/`drag`): catches silent no-response, unexpected panel vanish, and preview-vs-outcome contradictions;
  - `--preset pacing-flow <clip.mp4> [--timeline journal.jsonl]`: checks sped-up gameplay video for dead waits, `100%` stuck indicators, and tension drops.

### Tier 1 — Fast Defect Check (`frame-describer` Subagent)
1. Collect the captured keyframe paths from `~/.cache/agy-localpilot/runs/<runId>/` (or `active_run.json`'s `latestFramePath` and issue `framePath` entries).
2. Spawn a clean, **blind** `frame-describer` subagent passing **only** the image path(s) and a neutral prompt — **do NOT tell the subagent what the feature is supposed to look like or what bug you think you fixed**:
   - Prompt template:
     > Inspect ONLY the attached game screenshot(s). Return a concise, factual text-only inventory of: (1) visible scene objects and layout, (2) HUD/UI panels, text legibility, clipping, or overlapping elements, (3) obvious visual defects (missing textures, floating geometry, black screen, z-fighting, broken overlays). Do not speculate on game code.
3. Compare the blind `frame-describer` text findings against your expected player `object -> action -> feedback` chain in the main turn, keeping bulk screenshot inspection (`> 2` images) out of main context.

### Tier 2 — Mandatory External Game Director Blind Critique (`agy-pi`)
Before signing off any release or human playtest handoff, run a **strictly blind external multimodal critique** via `agy-localpilot play critique` (wraps `agy-pi review --no-context-files --allow-images`; resolves `defaultReviewer` dynamically from `~/.config/agy-pi/profiles.json` when `--model` is omitted, or accepts an explicit runtime `--model <id>` for any user-authorized enabled external model — never hardcode personal model IDs or channel names in committed files):

```bash
node "$AGY_LP" play critique <screenshot_1> <sweep_contact_sheet> \
  --preset full-director [--model <id>] --json
```

Presets: `full-director` (all 4 dimensions), `hud-slop` (anti-AI-slop HUD & icon/prose/button audit), `terrain-3d` (multi-angle terrain seams, Z-fighting, lighting, and ground rings), `diegetic-plausibility` (zero-spoiler chronological filmstrip + close-up ROI physical-causality critique with automatic filename scrubbing).

- **Hard Release Blocker**: Any **P0** visual, UX, VFX-plausibility, or comprehension finding from Tier 2 **BLOCKS release** until fixed and re-verified on fresh screenshots.

## 4. Safety, Performance & Zero-Idle Guardrails

- **Anti-Cherry-Picking Full-Cycle Perf Gate**: NEVER claim a performance pass from an 8-second small-window idle slice! Always record:
  - Actual render resolution (`Screen.width x Screen.height`, including native/Retina desktop resolution when testing standalone `.app`);
  - Worst 10s sustained FPS, `1% low`, and `maxHitchMs` broken down across **ALL** gameplay phases: **Day**, **Dusk/Night**, **Weather Warning**, **DustStorm**, and **active local AI inference**.
  - **Hard Fail Thresholds**: Explicitly **FAIL** the perf gate if **any** sustained phase drops `< 30 FPS` or exhibits periodic hitches `> 120 ms`.
- **3D Geometric Clearance / Clipping Gate**: For 3D games, playtest harnesses MUST sample runtime pairwise center distances against real visual bounding-box radii (`rover-rover`, `rover-lander`, `rover-facility`) during active navigation, fetching, and building, and report any visual interpenetration (`center_dist < r_a + r_b`) as a clipping violation.
- **Zero-CLI Self-Sufficiency Gate (Bundled Game Sidecars)**: When verifying a shipping `.app` that relies on a local AI or helper sidecar (such as Yudian's `pilot_agent_server.py`), **NEVER pre-start the game's own sidecar externally in bash before launching the app** — doing so masks broken double-click packaging and leaves end users needing terminal commands. Always assert beforehand that the sidecar port (e.g. `127.0.0.1:8765`) is closed with `0` running sidecar processes, launch the shipping `.app` under a minimal Finder-like `PATH=/usr/bin:/bin:/usr/sbin:/sbin`, prove the app self-spawns its bundled sidecar (`health.parent_pid == app_pid`) and serves live inference, and confirm `0` orphan processes remain within 5 seconds of app quit.
- **Zero-Idle Overhead**: Do not leave Colab GPU sessions running after a playtest. Always run `node "$AGY_LP" stop --colab` (or click **停止 Colab** in the dashboard) when finished.
- **Formal Save Protection**: Never read, open, or write `~/Library/Application Support/Yudian/Yudian/` or `~/Library/Application Support/Godot/`. Always pass isolated `YUDIAN_PLAYER_DATA_ROOT` / `CLAUDE_JOB_DIR` roots when playtesting Yudian.
- **No Unverified Claims**: Every reported FPS, hitch, memory, clearance, or issue count must come directly from `~/.cache/agy-localpilot/runs/<runId>/telemetry.jsonl`, `issues.jsonl`, and harness metric outputs.

## 5. Background Blind Playtester (`agy-localpilot play`) & Standalone Dev Build Workflow

Use `agy-localpilot play` to let a multimodal LLM play a background standalone Development `.app` **without stealing host cursor or window focus**, and **without peeking at source code or internal C# memory (`eval_field`)**:

```bash
# 1. Look (captures 1920x1080 HD frame + optional 0..1000 coordinate grid overlay)
node "$AGY_LP" play look --bridge-json "$BRIDGE_JSON" --out "$PLAY_DIR" --grid --json

# 2. Player actions (coordinates accept 0..1000 grid integers or 0..1 normalized floats)
node "$AGY_LP" play click 114 466 --expect "Opens build menu" --watch-feedback --bridge-json "$BRIDGE_JSON" --out "$PLAY_DIR" --grid --json
node "$AGY_LP" play hover 500 500 --bridge-json "$BRIDGE_JSON" --out "$PLAY_DIR" --grid --json
node "$AGY_LP" play drag 500 500 350 450 --button right --bridge-json "$BRIDGE_JSON" --out "$PLAY_DIR" --grid --json
node "$AGY_LP" play scroll 500 500 -2.0 --bridge-json "$BRIDGE_JSON" --out "$PLAY_DIR" --grid --json
node "$AGY_LP" play key space --bridge-json "$BRIDGE_JSON" --out "$PLAY_DIR" --grid --json
node "$AGY_LP" play wait 15.0 --expect "Mining finishes and unloads" --bridge-json "$BRIDGE_JSON" --out "$PLAY_DIR" --grid --json
node "$AGY_LP" play input-smoke --hotkeys b --strict --bridge-json "$BRIDGE_JSON" --out "$PLAY_DIR" --json
node "$AGY_LP" play restart-check --save-dir "$RUN_DIR/allowed/run-data/saves" --app "$DEV_APP" --data-root "$RUN_DIR/allowed/run-data" --allowed-root "$RUN_DIR/allowed" --continue-text "继续任务" --bridge-json "$BRIDGE_JSON" --out "$PLAY_DIR" --json
node "$AGY_LP" release-smoke --app "<Release.app>" --inspect-log-only "<Player.log>" --json

# 3. Multi-angle camera sweep + comparison contact sheet (exposes terrain seams & Z-fighting)
node "$AGY_LP" play sweep --pattern full --strict --bridge-json "$BRIDGE_JSON" --out "$PLAY_DIR" --json

# 3b. Continuous temporal action clip (full-frame filmstrip + zoomed native-res ROI close-up + optional MP4)
node "$AGY_LP" play clip --label build_site --source hd --fps 1.5 --duration 35 --tiles 12 --click 520 480 --bridge-json "$BRIDGE_JSON" --out "$PLAY_DIR" --json

# 4. SASH dual-timescale memory & active reflection (offline, no Unity connection required)
node "$AGY_LP" play reflect --out "$PLAY_DIR" --phase "build_solar" --summary "Placed solar array; waiting for alloy delivery" --next-goal "Verify power grid rises before dusk" [--blocker "..."] [--dead-end "..."] [--bug "..."] --json
node "$AGY_LP" play memory --out "$PLAY_DIR" --json

# 5. Coordinator post-run deterministic hygiene audit (UI bounds/TMP rendered-bounds overflows & glyph/sibling overlaps/truncation/text tokens + UI/UX prose-wall, sibling overlap & duplicate disabled buttons + pixel luminance/blowout/magenta + 3D clearance + FPS/hitch auto-attribution from frames.csv + journal.jsonl + playtesterMemory)
node "$AGY_LP" play audit --phase day --bridge-json "$BRIDGE_JSON" --out "$PLAY_DIR" [--frames-csv <frames.csv>] --json

# 6. Offline 5-layer aesthetic review pack bundler (defaults to --classifier auto using gemini-decision-1 visual slot classification; falls back cleanly to heuristic if no API key)
node "$AGY_LP" play aesthetic-pack --out "$PLAY_DIR" [--style-bible <style.md>] [--stage p0|p1|p2|release] [--assets <2x2.png> ...] --json

# 6b. Offline Tier-0.5 fast Gemini Decision 1 pre-gate (native MP4 Layer D physical-causality OR aesthetic_pack visual redlines; skips deep Opus/agy-pi critique when high-confidence clean)
node "$AGY_LP" play gate "$PLAY_DIR/clip_step_006_clip_build_site_meta.json" --preset clip-plausibility --json
node "$AGY_LP" play gate "$PLAY_DIR/aesthetic_pack" --preset visual-redlines --json

# 7. Offline Tier-2 blind multimodal critique (via agy-pi, no Unity connection required)
node "$AGY_LP" play critique "$PLAY_DIR/step_001_look.jpg" "$PLAY_DIR/step_005_sweep_full_sheet.jpg" --preset full-director --json
node "$AGY_LP" play critique "$PLAY_DIR/clip_step_006_clip_build_site_filmstrip.jpg" "$PLAY_DIR/clip_step_006_clip_build_site_roi.jpg" --preset diegetic-plausibility --json
```

### Subagent Model Routing (Antigravity Orchestrator/Executor vs `/swarm`)
- **Default (Standard Execution Turn)**: In Antigravity **Orchestrator / Executor** mode (where the user configures the Executor model, e.g. `Gemini 4 Neon Medium`), spawn blind playtesters with `invoke_subagent(..., Model: "inherit")` (or omit `Model`) so the subagent natively inherits the user's Executor model. **Never force `Model: "flash"` when `inherit` already targets the desired Executor tier.**
- **Model Requirements & Sweet Spot**: Blind playtesting via `play` requires multimodal vision + reliable `0..1000` grid grounding. **`Gemini 4 Neon (Medium)`** is the recommended speed/cost sweet spot because SASH `memoryBrief`, `deadEnds`, and `reflectionDue` directly offset medium-tier forgetting and zero-diff hallucinations. Avoid ultra-light models (`Hydrogen Low` / `flash_lite`) for blind playtesting; escalate to `Neon High` / `Carbon High` if subtle multi-system deadlocks repeat; keep Tier-2 `play critique` independent via `agy-pi`.
- **Multi-Model A/B Contrast (`/swarm`)**: Reserve `swarm{action:"add", model:"..."}` strictly for explicit user-triggered `/swarm` sessions when pinning distinct models in parallel (e.g., comparing two specific model tiers on the same build).

### Mandatory Blind-Playtester Rules (Flywheel Checklist)
1. **SASH Dual-Timescale Memory & Active Reflection**: Every `play` action automatically updates `<PLAY_DIR>/memory.json` and returns `reflectionDue`, `reflectionReasons` (`periodic`, `no_progress`, `oscillation`, `phase_shift`), and `memoryBrief`. Whenever `reflectionDue: true`, STOP clicking for 1 turn, diagnose cause/effect from the latest frame + `memoryBrief`, and run `play reflect` (recording `--dead-end` for ineffective clicks/buttons and `--bug` for observed defects) before continuing. Keep only the latest 1–2 screenshots in active attention and rely on `memoryBrief` / `play memory` for long-horizon continuity.
2. **Multi-Angle Camera Sweep**: Always run `play sweep` and visually inspect `contactSheet` for terrain/collar seams, UV/normal breaks, Z-fighting, and angle-dependent lighting shifts.
3. **Visual Symbol Zero-Guesswork Rule**: Every visible ground ring, tether, icon, or status badge must explain its meaning and gameplay impact within 3 seconds and stay consistent with inspector copy; unexplained, D-clipped, or contradictory shapes = automatic **P1**.
4. **Anti-AI-Slop HUD Redlines**: Explicitly flag mixed 2D/3D icon styles, SaaS pricing-card chrome, green online status dots, permanent HUD prose walls, oversized bright yellow CTAs, progress-bar dividers slicing text, and duplicate disabled buttons.
5. **Milestone Stall Attribution**: Never stop at "chapter goal incomplete" — classify whether the failure stems from a hard mechanic/code freeze (e.g. blackout halting queued builds), UI/UX misdirection, or overtuned countdown/economy.
6. **Post-Run Merge**: After the playtester finishes, the coordinator runs `agy-localpilot play audit` (and `play critique` for Tier 2 sign-off) and merges deterministic findings + `playtesterMemory` with the playtester's first-person UX report.
