# Agy LocalPilot — PRD & System Architecture

> **Zero-idle-overhead automated game playtesting, 3-tier SystemOne decision routing, and real-time Unity 6 telemetry for Antigravity.**

---

## 1. Product Positioning in the `agy-*` Family

The `agy-*` plugin ecosystem follows a shared engineering philosophy: **zero `node_modules` bloat, zero idle CPU, host-native theming, and strict separation of concerns**. Each plugin owns one high-leverage developer workflow:

| Plugin | Role in Antigravity | Primary Surface |
| --- | --- | --- |
| **`agy-fast`** | Batched workspace search, edit, and verification primitives | CLI / MCP |
| **`agy-hud`** | Real-time agent observability: token speed, context window, cache TTL, quota pools | Aux Pane Sidecar |
| **`agy-pi`** | Clean-room adversarial code/plan reviewer & closed-book multi-model benchmark runner | Aux Pane Sidecar + CLI + Skill |
| **`agy-localpilot`** | **Automated game playtesting pilot**: unfocused Unity 6 control, 3-tier SystemOne decision routing under a 30% host budget, deduplicated 4-category issue feed, and zero-GC telemetry | Aux Pane Sidecar + CLI + Skill + UPM Package |

### Core Problem Solved

Automated game testing typically fails on developer laptops for three reasons:
1. **Host Starvation**: Running a 27B multimodal model locally alongside Unity Editor, IDE, and browser exhausts unified memory and throttles the GPU, corrupting the very frame-time metrics being measured.
2. **Observer Distortion**: Polling screenshots via Base64 over HTTP, injecting `Mono.Cecil` hooks, or piping live video through FFmpeg adds multi-millisecond GC spikes and hitching.
3. **Window-Focus Lockout**: OS-level synthetic mouse/keyboard tools steal focus, preventing the developer from using their machine while tests run.

`agy-localpilot` solves all three with a **three-layer architecture**: a zero-GC Unity 6 UPM bridge, a pure-stdlib Python runner + on-demand 3-tier Decision Engine, and an event-driven Node Sidecar Dashboard (`0.0%` idle CPU).

---

## 2. System Architecture Overview

```mermaid
flowchart LR
    subgraph Unity["Unity 6 Editor / Dev Build (com.localpilot.bridge)"]
        U_Cap["MediaCapture · GPU Downsample 960x540 · AsyncGPUReadback + Worker JPG"]
        U_Tel["TelemetrySampler · ProfilerRecorder (0 B GC)"]
        U_Hands["VirtualHands · InputSystem Virtual Devices"]
        U_Srv["LocalBridgeServer · UDS + TCP Fallback"]
    end

    subgraph Runner["Python Playtest Runner (pure stdlib, <25 MB RSS)"]
        R_Loop["15 Hz Tick Loop + Observer Thread · Hysteresis / Backoff / Stall Detector"]
        R_Kit["Controller Kits · Core / RTS / Character"]
        R_Store["Contract C Writer · Atomic JSON + JSONL"]
    end

    subgraph Decision["3-Tier Decision Service (127.0.0.1:18910, On-Demand)"]
        D_Preflight["30% Preflight Doctor"]
        D_Local["Local MLX (9B/4B) · 5m Idle Auto-Exit"]
        D_Colab["Colab GPU Tunnel (27B) · 15m Watchdog + Stop"]
        D_Cloud["Cloud API (gemini-decision-1)"]
    end

    subgraph Plugin["Antigravity Plugin (Node v26 ESM, 0.0% Idle CPU)"]
        P_Dash["Sidecar Dashboard · fs.watch + ETag /api/state"]
        P_CLI["bin/agy-localpilot.mjs · doctor / tier / run / probe / regress / stop"]
        P_Skill["skills/localpilot/SKILL.md · Blind frame-describer protocol"]
    end

    Cache[("~/.cache/agy-localpilot/ · Contract C Store")]

    U_Srv <-->|"Contract A · Binary UDS Framing"| R_Loop
    R_Loop <-->|"Contract B · HTTP JSON (1.2 Hz)"| Decision
    R_Store -->|"Atomic Write"| Cache
    Cache -->|"fs.watch + Stat Offset"| P_Dash
    P_CLI --> Cache
    P_CLI -.->|"Delegates"| R_Loop
    P_Dash -.->|"Lazy Preflight / Stop"| Decision
```

---

## 3. Three-Tier Decision Router & The 30% Developer-Machine Rule

To protect the developer's active workstation (Unity Editor + IDE + browser), `agy-localpilot` enforces a hard **30% Developer-Machine Resource Budget** before allowing any model to execute locally.

### 3.1 The 30% Rule Formula

Local execution of a tier is greenlit **if and only if** all three conditions hold:

```text
localAllowed =
    (estimatedLocalRamBytes <= 0.30 * totalRamBytes)
 && (estimatedLocalRamBytes <= 0.50 * availRamBytes)
 && (estimatedGpuDutyPct    <= 30.0)   // at 1.2 Hz decision tempo
```

- `exceeds30PctRule = (estimatedLocalRamPct > 30.0) || (estimatedGpuDutyPct > 30.0)`
- When `localAllowed == false`, the preflight router automatically recommends `"colab"` (when `~/.local/bin/colab --auth=oauth2 whoami` is authenticated) or `"cloud"` otherwise.

### 3.2 Tier Matrix (Calibrated on Apple M3 Pro 36 GB Baseline)

| Tier | UI Label | Target Model(s) | Est. Local RAM | Est. GPU Duty (1.2 Hz) | 36 GB M3 Pro Result | 16 GB Laptop | >= 64 GB Workstation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`best`** | `最佳性能 27B` | `baselabs/mammoth-1` / `pplx-decider-v1.3` (27B 4-bit) | ~16.5 GB | 38% (24% on >=64 GB) | **45.8% > 30%** → `[本机>30% · 推荐Colab]` | Colab / Cloud | `[适合本机]` (25.8%) |
| **`balanced`** | `均衡性能 9B` | `baselabs/elephant-1` (9B 4-bit) / `pplx-decider-flash-v1.3` (4B) | ~5.4 GB | 14% | **15.0% <= 30%** → `[适合本机]` (if avail RAM >= 10.8 GB) | **33.8% > 30%** → Colab | `[适合本机]` (8.4%) |
| **`cloud`** | `云端 API` | `gemini-decision-1` | 0 GB (0%) | 0% | `[云端 0% 本机]` | `[云端 0% 本机]` | `[云端 0% 本机]` |

### 3.3 Zero-Idle Lifecycle & Instant Node Fallback

- **Zero Idle Python Processes**: The Python Decision Service (`127.0.0.1:18910`) is **not** kept resident when idle. `core/preflight.mjs` queries `/v1/preflight` with a 500 ms timeout and falls back instantaneously to pure Node (`os.totalmem()`, `vm_stat`, `sysctl`, `colab --auth=oauth2 whoami`, `GOOGLE_API_KEY`/`GEMINI_API_KEY`).
- **5-Minute Local Model Auto-Unload**: When spawned locally, the model process auto-exits after `idleTtlSec = 300`, returning 100% of RAM to the OS.
- **Colab Leak Prevention**: Colab GPU runtimes execute an internal 15-minute inactivity self-shutdown watchdog AND are explicitly terminated via `colab --auth=oauth2 stop` on CLI `stop`, Dashboard `停止 Colab`, or runner exit.
- **Tier-0 Deterministic Shortcut**: Single-option states and regression suites (`regress`) bypass the LLM entirely (`Option.utility` softmax), ensuring zero inference latency and deterministic CI/regression checks.

---

## 4. Zero-GC Unity 6 Bridge Architecture (`com.localpilot.bridge`)

The UPM package (`unity-package/com.localpilot.bridge`) targets **Unity 6000.0+** and is compiled exclusively under `#if UNITY_EDITOR || DEVELOPMENT_BUILD` so shipping release builds contain zero bridge code.

### Design Principles

1. **Zero `Mono.Cecil` / Zero `ILPostProcessor`**: No assembly weaving, no domain-reload compile tax, and zero external JSON/NuGet dependencies (`BridgeJson.cs` uses pooled `StringBuilder` and fixed-decimal formatting).
2. **Zero Runtime FFmpeg**: Captures are encoded directly into raw JPEG frames inside Unity via GPU-assisted readback + worker-thread encoding.
3. **Zero Main-Thread GC Allocation**:
   - **Capture Pipeline (`MediaCapture.cs`)**: `WaitForEndOfFrame` → `ScreenCapture.CaptureScreenshotIntoRenderTexture` → GPU blit downsample to `960×540` (with Metal UV flip handling) → double-buffered `NativeArray<byte>` via `AsyncGPUReadback.RequestIntoNativeArray` → background worker thread `ImageConversion.EncodeNativeArrayToJPG` → 60-frame raw JPEG ring buffer.
   - **Telemetry (`TelemetrySampler.cs`)**: Uses `Unity.Profiling.ProfilerRecorder` (`Main Thread`, `GC Used Memory`, `Total Reserved Memory`, `SetPass Calls Count`), 120-frame sliding window (`fps`, `fps1Low`, `frameMsMedian`, `maxHitchMs`), zero-GC scene traversal for `goCount`, and self-measured `bridgeOverheadMs` & `bridgeGcBytes`.
   - **Virtual Input (`VirtualHands.cs`)**: Uses `UnityEngine.InputSystem` (`InputSystem.AddDevice` + `QueueStateEvent`) for virtual Mouse, Keyboard, and Gamepad. Supports unfocused background playtesting when explicitly opted in via isolated data roots, with guaranteed `ReleaseAll()` and `RemoveDevice()` on disconnect, PlayMode exit, or assembly reload.
   - **UI & Scene Probe (`UiSceneProbe.cs`)**: Enumerates active uGUI and UI Toolkit elements with normalized top-left coordinates (`nx`, `ny`, `cx`, `cy`), semantic `ui_act` (`ExecuteEvents` / `ClickEvent`), and read-only `eval_field`.
   - **Anomaly Detectors (`AnomalyDetectors.cs`)**: Thread-safe `Application.logMessageReceivedThreaded` hook for Error/Exception/Assert, 0.5 Hz zero-GC NaN transform scan, and >100 ms frame-hitch detection, deduplicated by `signature`.
4. **Deterministic Resource Disposal**: Every `NativeArray`, `RenderTexture`, `ProfilerRecorder`, virtual input device, socket, and `Library/LocalPilot/bridge.json` is disposed on `ExitingPlayMode` and `AssemblyReloadEvents.beforeAssemblyReload`.

---

## 5. Zero-Idle-CPU Sidecar Dashboard

Modeled directly after `agy-hud` and `agy-pi` (`Node v26 ESM` + `sidecar_sdk`, zero `node_modules`, `< 40 KB` total frontend assets, `0.0%` idle CPU):

### 5.1 Backend (`sidecars/dashboard/main.mjs` & `core/store.mjs`)

- **No Idle Polling Timers**: Uses `fs.watch` on `~/.cache/agy-localpilot/{,state,runs,runs/<runId>}` with 60 ms event-driven debounce and `statSync().size`-gated incremental byte-offset reading of `issues.jsonl` and `telemetry.jsonl`. When no playtest is writing files, CPU time delta is `0.00s` (`0.0%`).
- **ETag-Gated State Sync (`/api/state`)**: Uses pure `SidecarApp` finite request/response routes (100% compatible with Antigravity's per-sidecar HTTP gateway), returning a 35-byte `{ unchanged: true, etag }` response when unchanged and pausing client polls completely while the tab is hidden (`0.0%` idle CPU).
- **Hardened Endpoints**:
  - `GET /api/frame`: Resolves `realpathSync(framePath)` and `realpathSync(CACHE_DIR)`, enforces strict cache-directory containment (blocking `..` and symlink escapes with `403`), checks extension on the resolved path, and validates JPEG/PNG/WEBP magic bytes (`400` on mismatch).
  - `POST /api/colab/stop`: Validates `sessionName` against `/^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/` (`400` on flag injection).
  - `POST /api/tier`: Validates `selectedTier` and `executionHost` against closed allowlists and writes `config.json` atomically.

### 5.2 Four-Section Frontend Layout (`index.html`, `styles.css`, `app.js` — 36.3 KB total)

Adapts automatically to Antigravity light/dark host themes via `--color-*` / `--background` / `--foreground` CSS variables:

1. **Section 1 — Engine & 30% Preflight Bar**:
   - 3-tier selector (`最佳性能 27B` / `均衡性能 9B` / `云端 API`)
   - Live 30% rule badges: green `[适合本机]` vs amber `[本机>30% · 推荐Colab]` vs blue `[云端 0% 本机]`
   - 4-step Colab warmup progress bar (`分配GPU → 加载权重 → 启动服务 → 隧道就绪`) + one-click `停止 Colab` button
2. **Section 2 — Live Run Progress Card**:
   - Mode badge (`Verify` / `Goal` / `Explore` / `Regress`), elapsed/budget timer, Episode #
   - Step pipeline chips (`done` / `active` / `pending` / `failed`), current macro action + confidence + hold duration
   - Low-frequency live frame thumbnail streamed from `/api/frame`
3. **Section 3 — 4-Category Deduplicated Issue Summary Feed**:
   - Filterable by `[脚本报错]` (`script_error`), `[流程卡死]` (`flow_stall`), `[画面UI异常]` (`visual_ui`), `[性能劣化]` (`perf_leak`)
   - Deduplicated by `${category}:${signature}` with severity badges (`Blocker` / `Warning` / `Notice`), occurrence counter `×N`, and `t=` timestamp
4. **Section 4 — Game Telemetry Sparklines**:
   - 4 compact `<svg>` sparkline cards: `FPS & 1% Low`, `Max Hitch ms`, `Memory MB` (`monoUsedMb` / `totalAllocMb`), and `GameObjects & GC` + `Bridge Overhead ms`

### 5.3 Blind `frame-describer` Visual Verification Protocol

Encoded in `skills/localpilot/SKILL.md`: agents never self-grade game screenshots inside the main conversation context (which introduces confirmation bias). Instead, captured keyframes are passed to a clean, blind `frame-describer` subagent with a neutral inventory prompt, and only its factual text-only findings are compared against the expected `object → action → feedback` chain.

---

## 6. Frozen Wire & Data Contracts

### Contract A — Unity Bridge ↔ Python Runner (Binary UDS / TCP)

- **Discovery**: `<UnityProject>/Library/LocalPilot/bridge.json` (atomic write on start, deleted on shutdown):
  ```json
  {
    "socket": "/tmp/agy-localpilot-<hash8>.sock",
    "tcpPort": 53566,
    "pid": 12345,
    "unityVersion": "6000.6.6f1",
    "productName": "Yudian",
    "startedAt": 1796020000
  }
  ```
- **Framing**: Every request, response, and server push frame uses a fixed 8-byte big-endian header:
  ```text
  [uint32_be json_len][uint32_be bin_len][json_bytes (UTF-8)][bin_bytes (raw JPEG / binary)]
  ```
- **Supported Operations (12)**:
  - `hello`, `session`, `eval_field`, `telemetry`, `ui_snapshot`, `ui_act`, `capture`, `record`, `input`, `pointer`, `pause`, `batch`
- **Asynchronous Server Push Events**:
  - `{"id": 0, "event": "telemetry", "t": 12.345, "data": { ... }}` (1 Hz)
  - `{"id": 0, "event": "finding", "t": 12.345, "data": { "category", "severity", "signature", "summary", "count" }}`

### Contract B — Decision Service HTTP (`http://127.0.0.1:18910`)

- **`GET /v1/preflight`**:
  Returns hardware metrics (`cpu`, `totalRamBytes`, `availRamBytes`), Colab OAuth status, Cloud API key presence, and per-tier evaluations (`best`, `balanced`, `cloud`), each containing:
  ```json
  {
    "recommendedHost": "local | colab | cloud",
    "localAllowed": true,
    "estimatedLocalRamBytes": 5798205850,
    "estimatedLocalRamPct": 15.0,
    "estimatedGpuDutyPct": 14.0,
    "exceeds30PctRule": false,
    "reason": "..."
  }
  ```
- **`GET /v1/health`**:
  ```json
  {
    "ok": true,
    "tier": "best | balanced | cloud | utility",
    "host": "colab | local | cloud | inproc",
    "model": "<model-id>",
    "warmupStage": "idle | allocating_gpu | loading_weights | starting_server | ready",
    "ramMb": 0.0,
    "ramPct": 0.0,
    "idleTtlSec": 300
  }
  ```
- **`POST /v1/decide`**:
  - Request: `{"session_id", "static_prefix": {"goal", "instructions"}, "state", "images_b64": [...], "questions": {"<id>": {"type": "choice|noul|score", "instructions", "criteria"}}}`
  - Response: `{"model", "tier", "latency_ms", "prefix_cached", "answers": {"<id>": {"type", "choice", "probabilities"}}}`

### Contract C — Local State & Telemetry Store (`~/.cache/agy-localpilot/`)

Overridable via `AGY_LOCALPILOT_CACHE_DIR`. All `runId` values must match `/^[A-Za-z0-9._-]{1,128}$/` (no `..` or path separators).

- **`config.json`** (atomic write):
  ```json
  {
    "selectedTier": "best | balanced | cloud",
    "executionHost": "auto | local | colab | cloud"
  }
  ```
- **`state/active_run.json`** (atomic write):
  ```json
  {
    "runId": "run-20261130-001",
    "project": "yudian",
    "kind": "Verify | Goal | Explore | Regress",
    "status": "running | passed | failed | stopped",
    "warmupStage": "idle | allocating_gpu | loading_weights | starting_server | ready",
    "startedAt": "2026-11-30T06:00:00Z",
    "budgetSec": 90,
    "elapsedSec": 14.2,
    "episode": 1,
    "steps": [{"name": "boot", "title": "Boot Scene", "state": "done"}],
    "currentAction": {"name": "place_solar", "confidence": 0.91, "forSec": 1.2},
    "tierInfo": {},
    "latestFramePath": "/Users/<user>/.cache/agy-localpilot/runs/run-20261130-001/latest_frame.jpg"
  }
  ```
- **`runs/<runId>/issues.jsonl`** (append-only JSONL, dedup key `${category}:${signature}`):
  ```json
  {"ts":"...","t":12.4,"category":"script_error|flow_stall|visual_ui|perf_leak","severity":"blocker|warning|notice","signature":"...","summary":"...","count":1,"framePath":"..."}
  ```
- **`runs/<runId>/telemetry.jsonl`** (append-only 1 Hz JSONL):
  ```json
  {"ts":"...","t":12.0,"fps":60.0,"fps1Low":52.4,"maxHitchMs":18.2,"monoUsedMb":120.5,"totalAllocMb":412.0,"goCount":1520,"gcCount":2,"bridgeOverheadMs":0.05,"decisionLatencyMs":42.0}
  ```
