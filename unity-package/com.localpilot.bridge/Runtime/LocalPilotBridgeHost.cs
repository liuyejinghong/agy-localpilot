#pragma warning disable UAC0009
#if UNITY_EDITOR || DEVELOPMENT_BUILD
#pragma warning restore UAC0009
#nullable enable
using System;
using System.Diagnostics;
using UnityEngine;
using UnityEngine.SceneManagement;
#if UNITY_EDITOR
using UnityEditor;
#endif

namespace LocalPilot.Bridge
{
    /// <summary>
    /// Main-thread host for com.localpilot.bridge.
    /// Auto-bootstraps in Editor PlayMode and Development Builds unless LOCALPILOT_DISABLE=1.
    /// Measures exact per-frame bridgeOverheadMs and bridgeGcBytes via Stopwatch + GC.GetAllocatedBytesForCurrentThread().
    /// </summary>
    [DisallowMultipleComponent]
    public sealed class LocalPilotBridgeHost : MonoBehaviour
    {
        private const int MaxRequestsPerFrame = 32;

        private static LocalPilotBridgeHost? _instance;
        private static readonly double TicksToMs = 1000.0 / Stopwatch.Frequency;

        private LocalBridgeServer? _server;
        private MediaCapture? _media;
        private TelemetrySampler? _telemetry;
        private VirtualHands? _hands;
        private UiSceneProbe? _uiProbe;
        private AnomalyDetectors? _anomalies;

        private readonly BridgeJsonWriter _pushWriter = new BridgeJsonWriter(1024);
        private readonly BridgeJsonWriter _respWriter = new BridgeJsonWriter(4096);

        private float _oneHzAccum;
        private int _oneHzTickCount;
        private bool _paused;
        private float _savedTimeScale = 1f;
        private bool _disposed;
        private bool _profilerRecordingActive;
        private string _profilerLogPath = string.Empty;

        public static LocalPilotBridgeHost? Instance => _instance;

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
        private static void AutoBootstrap()
        {
            if (string.Equals(Environment.GetEnvironmentVariable("LOCALPILOT_DISABLE"), "1", StringComparison.Ordinal))
                return;
            if (_instance != null) return;

            var go = new GameObject("[LocalPilotBridge]");
            DontDestroyOnLoad(go);
            _instance = go.AddComponent<LocalPilotBridgeHost>();
        }

        private void Awake()
        {
            if (_instance != null && _instance != this)
            {
                Destroy(gameObject);
                return;
            }
            _instance = this;
            DontDestroyOnLoad(gameObject);

            _telemetry = new TelemetrySampler();
            _anomalies = new AnomalyDetectors();
            _hands = new VirtualHands();
            _uiProbe = new UiSceneProbe();
            _media = new MediaCapture(MediaCapture.DefaultWidth, MediaCapture.DefaultHeight);
            _server = new LocalBridgeServer();

            _server.Start();
            _media.Start(this);

            string? envProfLog = Environment.GetEnvironmentVariable("LOCALPILOT_PROFILER_LOG");
            if (!string.IsNullOrWhiteSpace(envProfLog))
            {
                if (!TryStartProfilerBinaryLog(envProfLog.Trim(), out string? profErr))
                    UnityEngine.Debug.LogWarning("[LocalPilot] Failed to start LOCALPILOT_PROFILER_LOG: " + profErr);
            }

#if UNITY_EDITOR
            AssemblyReloadEvents.beforeAssemblyReload += OnBeforeAssemblyReload;
            EditorApplication.playModeStateChanged += OnPlayModeStateChanged;
#endif
        }

        private void Update()
        {
            if (_disposed) return;

            long gcBefore = GC.GetAllocatedBytesForCurrentThread();
            long swStart = Stopwatch.GetTimestamp();

            float unscaledDt = Time.unscaledDeltaTime;
            float gameTime = Time.unscaledTime;
            int frameCount = Time.frameCount;

            // 1. Frame timing sample (0 B GC)
            _telemetry!.RecordFrame(unscaledDt, frameCount, gameTime);

            // 2. Release virtual inputs immediately if all clients disconnected (0 B GC)
            if (_server != null && _server.ConsumeAllClientsDisconnected())
                _hands!.ReleaseAll();

            // 3. Drain incoming requests (0 B GC when queue empty)
            if (_server != null && _server.HasPendingRequests)
            {
                int processed = 0;
                while (processed < MaxRequestsPerFrame && _server.TryDequeueRequest(out BridgeIncomingRequest req))
                {
                    DispatchRequest(req, gameTime, frameCount);
                    processed++;
                }
            }

            // 4. Tick virtual hands scheduled actions (0 B GC when idle)
            if (_hands != null && _hands.HasActiveSchedules)
                _hands.Tick(unscaledDt);

            // 5. Anomaly detectors tick (0 B GC when no hitch & no errors)
            _anomalies!.Tick(unscaledDt * 1000f, gameTime, frameCount);
            if (_anomalies.HasPendingEmits && _server != null)
                _anomalies.FlushEmits(_server, _pushWriter);

            // 6. Complete pending async capture requests (0 B GC when none pending)
            if (_media != null && _media.HasPendingCaptureRequests)
                _media.CompletePendingRequests(gameTime, frameCount);

            // 7. 1 Hz telemetry push & 0.5 Hz NaN transform scan
            _oneHzAccum += unscaledDt;
            if (_oneHzAccum >= 1.0f)
            {
                _oneHzAccum -= 1.0f;
                if (_oneHzAccum > 1.0f) _oneHzAccum = 0f;
                RunOneHzTick(gameTime);
            }

            long swEnd = Stopwatch.GetTimestamp();
            long gcAfter = GC.GetAllocatedBytesForCurrentThread();

            double elapsedMs = (swEnd - swStart) * TicksToMs;
            long gcDelta = gcAfter - gcBefore;
            if (gcDelta < 0) gcDelta = 0;
            _telemetry.RecordBridgeMeasurement(elapsedMs, gcDelta);
        }

        private void RunOneHzTick(float gameTime)
        {
            _oneHzTickCount++;
            // NaN transform scan at 0.5 Hz (every 2nd tick), scene GO count at 1 Hz (both 0 B GC)
            AnomalyDetectors? nanCheck = (_oneHzTickCount & 1) == 0 ? _anomalies : null;
            _telemetry!.RefreshSceneObjectCount(nanCheck, gameTime);

            if (_server != null && _server.ConnectedClientCount > 0)
            {
                TelemetrySnapshot snap = _telemetry.CaptureSnapshot(resetPeriodHitch: true);
                _pushWriter.Clear();
                _pushWriter.BeginObject();
                _pushWriter.WriteKeyInt("id", 0, false);
                _pushWriter.WriteKeyString("event", "telemetry", true);
                _pushWriter.WriteKeyNumber("t", gameTime, true, 3);
                _pushWriter.Comma();
                _pushWriter.WriteKey("data");
                TelemetrySampler.WriteTelemetryJson(_pushWriter, in snap);
                _pushWriter.EndObject();
                _server.BroadcastPushJsonZeroGc(_pushWriter);
            }
        }

        private void DispatchRequest(BridgeIncomingRequest req, float gameTime, int frameCount)
        {
            int reqId = 0;
            try
            {
                JsonNode root = BridgeJsonParser.Parse(req.JsonText);
                reqId = root.GetInt("id", 0);
                string op = root.GetString("op", string.Empty);
                JsonNode args = root.TryGet("args", out var a) && a.IsObject ? a : JsonNode.Null;

                if (op == "capture")
                {
                    bool fresh = args.GetBool("fresh", true);
                    int seq = args.GetInt("seq", 0);
                    int quality = args.GetInt("quality", 75);
                    bool fullRes = args.GetBool("fullRes", false);
                    int maxWidth = args.GetInt("maxWidth", args.GetInt("width", 0));
                    int maxHeight = args.GetInt("maxHeight", args.GetInt("height", 0));
                    string format = args.GetString("format", "jpeg");
                    _media!.EnqueueCaptureRequest(req.Client, reqId, fresh, seq, quality, fullRes, maxWidth, maxHeight, format);
                    return;
                }

                _respWriter.Clear();
                _respWriter.BeginObject();
                _respWriter.WriteKeyInt("id", reqId, false);

                var dataWriter = new BridgeJsonWriter(1024);
                bool ok = ExecuteOp(op, args, gameTime, frameCount, dataWriter, out string? error);

                _respWriter.WriteKeyBool("ok", ok, true);
                _respWriter.WriteKeyNumber("t", gameTime, true, 3);
                _respWriter.WriteKeyInt("frame", frameCount, true);
                if (ok)
                {
                    _respWriter.Comma();
                    _respWriter.WriteKey("data");
                    _respWriter.WriteRaw(dataWriter.Builder.Length > 0 ? dataWriter.Builder.ToString() : "{}");
                }
                else
                {
                    _respWriter.WriteKeyString("error", error ?? "Operation failed.", true);
                }
                _respWriter.EndObject();

                byte[] jsonBytes = _respWriter.ToUtf8Bytes();
                req.Client.EnqueueFrame(jsonBytes, jsonBytes.Length, null, 0, 0);
            }
            catch (Exception ex)
            {
                SendError(req.Client, reqId, gameTime, frameCount, ex.Message);
            }
        }

        private bool ExecuteOp(string op, JsonNode args, float gameTime, int frameCount, BridgeJsonWriter data, out string? error)
        {
            error = null;
            switch (op)
            {
                case "hello":
                    WriteHelloData(data);
                    return true;

                case "telemetry":
                {
                    _telemetry!.RefreshSceneObjectCount(null, gameTime);
                    TelemetrySnapshot snap = _telemetry.CaptureSnapshot(resetPeriodHitch: false);
                    if (args.GetBool("includeFindings", false))
                    {
                        data.BeginObject();
                        data.WriteKey("telemetry");
                        TelemetrySampler.WriteTelemetryJson(data, in snap);
                        data.Comma();
                        data.WriteKey("findings");
                        _anomalies!.WriteAllFindingsArray(data);
                        data.Comma();
                        data.WriteKey("hitchFrames");
                        _telemetry.WriteHitchFramesJson(data);
                        data.EndObject();
                    }
                    else
                    {
                        TelemetrySampler.WriteTelemetryJson(data, in snap);
                    }
                    return true;
                }

                case "profiler":
                    return HandleProfilerOp(args, data, out error);

                case "input":
                {
                    bool ok = _hands!.HandleInputOp(args, out string summary, out error);
                    if (ok)
                    {
                        data.BeginObject();
                        data.WriteKeyString("status", summary, false);
                        data.EndObject();
                    }
                    return ok;
                }

                case "pointer":
                {
                    bool ok = _hands!.HandlePointerOp(args, out Vector2 px, out error);
                    if (ok)
                    {
                        data.BeginObject();
                        data.WriteKeyNumber("px", px.x, false, 1);
                        data.WriteKeyNumber("py", px.y, true, 1);
                        data.EndObject();
                    }
                    return ok;
                }

                case "ui_snapshot":
                    _uiProbe!.WriteUiSnapshot(data, args);
                    return true;

                case "ui_audit":
                    _uiProbe!.WriteUiAudit(data, args);
                    return true;

                case "bounds_audit":
                    _uiProbe!.WriteBoundsAudit(data, args);
                    return true;

                case "ui_act":
                {
                    bool ok = _uiProbe!.ExecuteUiAct(args, _hands!, out string summary, out error);
                    if (ok)
                    {
                        data.BeginObject();
                        data.WriteKeyString("status", summary, false);
                        data.EndObject();
                    }
                    return ok;
                }

                case "record":
                    return HandleRecordOp(args, data, out error);

                case "eval_field":
                    return _uiProbe!.EvaluateField(args, data, out error);

                case "pause":
                    return HandlePauseOp(args, data);

                case "session":
                    return HandleSessionOp(args, gameTime, data);

                case "batch":
                    return HandleBatchOp(args, gameTime, frameCount, data, out error);

                default:
                    error = "Unknown op: " + op;
                    return false;
            }
        }

        private void WriteHelloData(BridgeJsonWriter w)
        {
            Scene active = SceneManager.GetActiveScene();
            w.BeginObject();
            w.WriteKeyString("protocol", "localpilot-bridge/1", false);
            w.WriteKeyString("unityVersion", Application.unityVersion, true);
            w.WriteKeyString("productName", Application.productName, true);
            w.WriteKeyString("sceneName", active.IsValid() ? active.name : string.Empty, true);
            w.WriteKeyString("platform", Application.platform.ToString(), true);
            w.WriteKeyBool("isEditor", Application.isEditor, true);
            w.WriteKeyInt("screenWidth", Screen.width, true);
            w.WriteKeyInt("screenHeight", Screen.height, true);
            w.WriteKeyInt("pid", Process.GetCurrentProcess().Id, true);
            w.WriteKeyString("socket", _server?.SocketPath ?? string.Empty, true);
            w.WriteKeyInt("tcpPort", _server?.TcpPort ?? 0, true);
            w.Comma();
            w.WriteKey("capabilities");
            w.WriteRaw("[\"uds\",\"tcp\",\"capture_jpeg\",\"hd_capture\",\"ring_buffer\",\"telemetry\",\"virtual_hands\",\"ui_probe\",\"ui_audit\",\"bounds_audit\",\"raycast_ui_act\",\"anomaly_detectors\",\"eval_field\",\"pause\",\"batch\",\"session\",\"profiler_raw\",\"hitch_snapshots\"]");
            w.EndObject();
        }

        private bool HandleRecordOp(JsonNode args, BridgeJsonWriter data, out string? error)
        {
            error = null;
            string action = args.GetString("action", "status").ToLowerInvariant();
            if (action == "start")
            {
                float fps = args.GetFloat("fps", 4f);
                int quality = args.GetInt("quality", 75);
                _media!.SetRecording(true, fps, quality);
            }
            else if (action == "stop")
            {
                _media!.SetRecording(false);
            }
            else if (action == "dump")
            {
                string dir = args.GetString("dir", args.GetString("path", string.Empty));
                if (!_media!.TryDumpRingToDirectory(dir, out int written, out error))
                    return false;
                data.BeginObject();
                data.WriteKeyInt("written", written, false);
                data.WriteKeyString("dir", dir, true);
                data.EndObject();
                return true;
            }
            else if (args.HasKey("enabled"))
            {
                _media!.SetRecording(args.GetBool("enabled", false), args.GetFloat("fps", 4f), args.GetInt("quality", 75));
            }

            _media!.WriteRecordStatus(data);
            return true;
        }

        private bool HandlePauseOp(JsonNode args, BridgeJsonWriter data)
        {
            string action = args.GetString("action", string.Empty).ToLowerInvariant();
            bool targetPaused = _paused;
            if (action == "pause") targetPaused = true;
            else if (action == "resume") targetPaused = false;
            else if (action == "toggle") targetPaused = !_paused;
            else if (args.HasKey("paused")) targetPaused = args.GetBool("paused", _paused);

            if (targetPaused && !_paused)
            {
                _savedTimeScale = Time.timeScale > 0f ? Time.timeScale : 1f;
                Time.timeScale = 0f;
                _paused = true;
            }
            else if (!targetPaused && _paused)
            {
                Time.timeScale = args.HasKey("timeScale") ? args.GetFloat("timeScale", _savedTimeScale) : _savedTimeScale;
                _paused = false;
            }
            else if (!targetPaused && args.HasKey("timeScale"))
            {
                Time.timeScale = Math.Max(0f, args.GetFloat("timeScale", 1f));
            }

            data.BeginObject();
            data.WriteKeyBool("paused", _paused, false);
            data.WriteKeyNumber("timeScale", Time.timeScale, true, 3);
            data.EndObject();
            return true;
        }

        private bool HandleSessionOp(JsonNode args, float gameTime, BridgeJsonWriter data)
        {
            string action = args.GetString("action", "status").ToLowerInvariant();
            if (action == "start")
            {
                if (args.GetBool("resetFindings", true))
                    _anomalies!.Clear();
                if (args.GetBool("record", false))
                    _media!.SetRecording(true, args.GetFloat("fps", 4f), args.GetInt("quality", 75));
            }
            else if (action == "stop" || action == "release_inputs" || action == "reset")
            {
                _hands!.ReleaseAll();
                if (_paused)
                {
                    Time.timeScale = _savedTimeScale > 0f ? _savedTimeScale : 1f;
                    _paused = false;
                }
                if (action == "stop" || action == "reset")
                    _media!.SetRecording(false);
                if (action == "reset")
                {
                    _anomalies!.Clear();
                    _telemetry?.ResetHitchBuffer();
                }
            }

            data.BeginObject();
            data.WriteKeyString("action", action, false);
            data.WriteKeyInt("clients", _server?.ConnectedClientCount ?? 0, true);
            data.WriteKeyBool("recording", _media?.IsRecording ?? false, true);
            data.WriteKeyBool("paused", _paused, true);
            data.WriteKeyInt("uniqueFindings", _anomalies?.TotalUniqueFindings ?? 0, true);
            data.WriteKeyNumber("t", gameTime, true, 3);
            data.EndObject();
            return true;
        }

        private bool HandleBatchOp(JsonNode args, float gameTime, int frameCount, BridgeJsonWriter data, out string? error)
        {
            error = null;
            JsonNode opsNode = args.TryGet("ops", out var o1) && o1.IsArray ? o1
                             : (args.TryGet("commands", out var o2) && o2.IsArray ? o2 : JsonNode.Null);
            if (!opsNode.IsArray || opsNode.ArrayValue == null)
            {
                error = "batch requires 'ops' array.";
                return false;
            }

            data.BeginObject();
            data.WriteKey("results");
            data.BeginArray();
            var subWriter = new BridgeJsonWriter(512);

            for (int i = 0; i < opsNode.ArrayValue.Count; i++)
            {
                if (i > 0) data.Comma();
                JsonNode item = opsNode.ArrayValue[i];
                string subOp = item.GetString("op", string.Empty);
                JsonNode subArgs = item.TryGet("args", out var sa) && sa.IsObject ? sa : JsonNode.Null;

                subWriter.Clear();
                bool subOk;
                string? subErr;
                if (subOp == "batch" || subOp == "capture")
                {
                    subOk = false;
                    subErr = "Op '" + subOp + "' cannot be nested inside batch.";
                }
                else
                {
                    subOk = ExecuteOp(subOp, subArgs, gameTime, frameCount, subWriter, out subErr);
                }

                data.BeginObject();
                data.WriteKeyString("op", subOp, false);
                data.WriteKeyBool("ok", subOk, true);
                if (subOk)
                {
                    data.Comma();
                    data.WriteKey("data");
                    data.WriteRaw(subWriter.Builder.Length > 0 ? subWriter.Builder.ToString() : "{}");
                }
                else
                {
                    data.WriteKeyString("error", subErr ?? "failed", true);
                }
                data.EndObject();
            }

            data.EndArray();
            data.EndObject();
            return true;
        }

        private void SendError(BridgeClientSession client, int reqId, float gameTime, int frameCount, string message)
        {
            _respWriter.Clear();
            _respWriter.BeginObject();
            _respWriter.WriteKeyInt("id", reqId, false);
            _respWriter.WriteKeyBool("ok", false, true);
            _respWriter.WriteKeyNumber("t", gameTime, true, 3);
            _respWriter.WriteKeyInt("frame", frameCount, true);
            _respWriter.WriteKeyString("error", message, true);
            _respWriter.EndObject();

            byte[] jsonBytes = _respWriter.ToUtf8Bytes();
            client.EnqueueFrame(jsonBytes, jsonBytes.Length, null, 0, 0);
        }

        /// <summary>Public diagnostic helper for PlayMode verification scripts.</summary>
        public void GetLatestBridgeMetrics(out float bridgeOverheadMs, out long bridgeGcBytes, out string socketPath, out int tcpPort)
        {
            if (_telemetry != null)
            {
                TelemetrySnapshot snap = _telemetry.CaptureSnapshot(resetPeriodHitch: false);
                bridgeOverheadMs = snap.BridgeOverheadMs;
                bridgeGcBytes = snap.BridgeGcBytes;
            }
            else
            {
                bridgeOverheadMs = 0f;
                bridgeGcBytes = 0;
            }
            socketPath = _server?.SocketPath ?? string.Empty;
            tcpPort = _server?.TcpPort ?? 0;
        }

#if UNITY_EDITOR
        private void OnBeforeAssemblyReload() => ShutdownCleanly();

        private void OnPlayModeStateChanged(PlayModeStateChange state)
        {
            if (state == PlayModeStateChange.ExitingPlayMode)
                ShutdownCleanly();
        }
#endif

        private bool _priorProfilerEnabled;

        private bool TryStartProfilerBinaryLog(string rawPath, out string? error)
        {
            error = null;
            try
            {
                if (_profilerRecordingActive)
                    StopProfilerBinaryLog();

                string fullPath = System.IO.Path.GetFullPath(rawPath);
                if (!fullPath.EndsWith(".raw", StringComparison.OrdinalIgnoreCase))
                    fullPath += ".raw";
                string? dir = System.IO.Path.GetDirectoryName(fullPath);
                if (!string.IsNullOrEmpty(dir))
                    System.IO.Directory.CreateDirectory(dir);
                _priorProfilerEnabled = UnityEngine.Profiling.Profiler.enabled;
                UnityEngine.Profiling.Profiler.logFile = fullPath;
                UnityEngine.Profiling.Profiler.enableBinaryLog = true;
                UnityEngine.Profiling.Profiler.enabled = true;
                _profilerRecordingActive = true;
                _profilerLogPath = fullPath;
                return true;
            }
            catch (Exception ex)
            {
                error = ex.Message;
                _profilerRecordingActive = false;
                return false;
            }
        }

        private void StopProfilerBinaryLog()
        {
            if (!_profilerRecordingActive) return;
            try
            {
                UnityEngine.Profiling.Profiler.enableBinaryLog = false;
                UnityEngine.Profiling.Profiler.logFile = string.Empty;
                UnityEngine.Profiling.Profiler.enabled = _priorProfilerEnabled;
            }
            catch (Exception ex)
            {
                UnityEngine.Debug.LogWarning("[LocalPilot] StopProfilerBinaryLog warning: " + ex.Message);
            }
            finally
            {
                _profilerRecordingActive = false;
            }
        }

        private bool HandleProfilerOp(JsonNode args, BridgeJsonWriter data, out string? error)
        {
            error = null;
            string action = args.GetString("action", "status").ToLowerInvariant();
            if (action == "start")
            {
                string path = args.GetString("path", string.Empty);
                if (string.IsNullOrWhiteSpace(path))
                {
                    error = "profiler start requires non-empty 'path'";
                    return false;
                }
                if (!TryStartProfilerBinaryLog(path, out error))
                    return false;
            }
            else if (action == "stop")
            {
                StopProfilerBinaryLog();
            }
            else if (action != "status")
            {
                error = "Unknown profiler action: " + action;
                return false;
            }

            data.BeginObject();
            data.WriteKeyBool("active", _profilerRecordingActive, false);
            data.WriteKeyString("path", _profilerLogPath, true);
            data.EndObject();
            return true;
        }

        private void OnApplicationQuit() => ShutdownCleanly();
        private void OnDestroy() => ShutdownCleanly();

        private void ShutdownCleanly()
        {
            if (_disposed) return;
            _disposed = true;

#if UNITY_EDITOR
            AssemblyReloadEvents.beforeAssemblyReload -= OnBeforeAssemblyReload;
            EditorApplication.playModeStateChanged -= OnPlayModeStateChanged;
#endif

            if (_paused)
            {
                Time.timeScale = _savedTimeScale > 0f ? _savedTimeScale : 1f;
                _paused = false;
            }

            StopProfilerBinaryLog();

            try { _hands?.Dispose(); } catch { }
            try { _media?.Dispose(); } catch { }
            try { _anomalies?.Dispose(); } catch { }
            try { _telemetry?.Dispose(); } catch { }
            try { _server?.Dispose(); } catch { }

            _hands = null;
            _media = null;
            _anomalies = null;
            _telemetry = null;
            _server = null;

            if (_instance == this) _instance = null;
        }
    }
}
#endif
