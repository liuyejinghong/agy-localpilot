#pragma warning disable UAC0009
#if UNITY_EDITOR || DEVELOPMENT_BUILD
#pragma warning restore UAC0009
#nullable enable
using System;
using System.Collections.Generic;
using Unity.Profiling;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace LocalPilot.Bridge
{
    internal struct TelemetrySnapshot
    {
        public float Fps;
        public float Fps1Low;
        public float FrameMsMedian;
        public float MaxHitchMs;
        public float MonoUsedMb;
        public float TotalAllocMb;
        public int GoCount;
        public int GcCount;
        public float BridgeOverheadMs;
        public long BridgeGcBytes;
        public int SetPassCalls;
        public float MainThreadMs;
        public float RenderThreadMs;
        public long GcAllocFrameBytes;
        public int DrawCalls;
    }

    internal struct HitchFrameRecord
    {
        public int Frame;
        public float TimeSec;
        public float FrameMs;
        public float MainThreadMs;
        public float RenderThreadMs;
        public long GcAllocBytes;
        public int GcCollectDelta;
        public int DrawCalls;
        public int SetPassCalls;
        public float MonoUsedMb;
    }

    /// <summary>
    /// Zero-GC telemetry sampler using Unity.Profiling.ProfilerRecorder and fixed-size sliding windows.
    /// </summary>
    internal sealed class TelemetrySampler : IDisposable
    {
        private const int WindowSize = 120;
        private const int HitchRingCapacity = 64;
        private const int HitchWarmupFrames = 10;
        private const float HitchThresholdMs = 100f;

        private readonly float[] _frameMs = new float[WindowSize];
        private readonly float[] _frameMsScratch = new float[WindowSize];
        private readonly double[] _bridgeOverheadMs = new double[WindowSize];
        private readonly long[] _bridgeGcBytes = new long[WindowSize];
        private readonly HitchFrameRecord[] _hitchRing = new HitchFrameRecord[HitchRingCapacity];
        private readonly List<GameObject> _rootCache = new List<GameObject>(256);

        private ProfilerRecorder _mainThreadRecorder;
        private ProfilerRecorder _renderThreadRecorder;
        private ProfilerRecorder _gcUsedMemoryRecorder;
        private ProfilerRecorder _gcAllocFrameRecorder;
        private ProfilerRecorder _totalReservedMemoryRecorder;
        private ProfilerRecorder _setPassCallsRecorder;
        private ProfilerRecorder _drawCallsRecorder;

        private int _frameCursor;
        private int _frameCount;
        private int _totalFramesSeen;
        private int _lastGcGen0Count;
        private int _hitchCursor;
        private int _hitchCount;
        private int _bridgeCursor;
        private int _bridgeCount;
        private float _periodMaxHitchMs;
        private int _lastGoCount;
        private bool _disposed;

        public TelemetrySampler()
        {
            _mainThreadRecorder = StartRecorderSafe(ProfilerCategory.Internal, "Main Thread", 15);
            _renderThreadRecorder = StartRecorderSafe(ProfilerCategory.Internal, "Render Thread", 15);
            _gcUsedMemoryRecorder = StartRecorderSafe(ProfilerCategory.Memory, "GC Used Memory", 1);
            _gcAllocFrameRecorder = StartRecorderSafe(ProfilerCategory.Memory, "GC Allocated In Frame", 1);
            _totalReservedMemoryRecorder = StartRecorderSafe(ProfilerCategory.Memory, "Total Reserved Memory", 1);
            _setPassCallsRecorder = StartRecorderSafe(ProfilerCategory.Render, "SetPass Calls Count", 1);
            _drawCallsRecorder = StartRecorderSafe(ProfilerCategory.Render, "Draw Calls Count", 1);
            _lastGcGen0Count = GC.CollectionCount(0);
        }

        private static ProfilerRecorder StartRecorderSafe(ProfilerCategory category, string name, int capacity)
        {
            try
            {
                return ProfilerRecorder.StartNew(category, name, capacity);
            }
            catch
            {
                return default;
            }
        }

        private static long ReadRecorderNonNegative(ref ProfilerRecorder r)
            => (r.Valid && r.Count > 0 && r.LastValue >= 0) ? r.LastValue : 0L;

        public void ResetHitchBuffer()
        {
            _hitchCursor = 0;
            _hitchCount = 0;
            _periodMaxHitchMs = 0f;
        }

        /// <summary>Backward-compatible overload. Strictly 0 bytes managed allocation.</summary>
        public void RecordFrame(float unscaledDeltaTimeSec) => RecordFrame(unscaledDeltaTimeSec, 0, 0f);

        /// <summary>Called once per Update(). Strictly 0 bytes managed allocation.</summary>
        public void RecordFrame(float unscaledDeltaTimeSec, int frameCount, float gameTime)
        {
            float ms = unscaledDeltaTimeSec * 1000f;
            if (!float.IsFinite(ms) || ms < 0f) ms = 0f;
            _frameMs[_frameCursor] = ms;
            _frameCursor = (_frameCursor + 1) % WindowSize;
            if (_frameCount < WindowSize) _frameCount++;

            _totalFramesSeen++;
            if (_totalFramesSeen > HitchWarmupFrames && ms > _periodMaxHitchMs)
                _periodMaxHitchMs = ms;

            int gcNow = GC.CollectionCount(0);
            int gcDelta = gcNow - _lastGcGen0Count;
            if (gcDelta < 0) gcDelta = 0;
            _lastGcGen0Count = gcNow;

            if (_totalFramesSeen > HitchWarmupFrames && ms > HitchThresholdMs)
            {
                long gcUsed = ReadRecorderNonNegative(ref _gcUsedMemoryRecorder);
                _hitchRing[_hitchCursor] = new HitchFrameRecord
                {
                    Frame = frameCount,
                    TimeSec = gameTime,
                    FrameMs = ms,
                    MainThreadMs = (float)(ReadRecorderNonNegative(ref _mainThreadRecorder) * 1e-6),
                    RenderThreadMs = (float)(ReadRecorderNonNegative(ref _renderThreadRecorder) * 1e-6),
                    GcAllocBytes = ReadRecorderNonNegative(ref _gcAllocFrameRecorder),
                    GcCollectDelta = gcDelta,
                    DrawCalls = (int)ReadRecorderNonNegative(ref _drawCallsRecorder),
                    SetPassCalls = (int)ReadRecorderNonNegative(ref _setPassCallsRecorder),
                    MonoUsedMb = gcUsed > 0 ? gcUsed / (1024f * 1024f) : 0f
                };
                _hitchCursor = (_hitchCursor + 1) % HitchRingCapacity;
                if (_hitchCount < HitchRingCapacity) _hitchCount++;
            }
        }

        /// <summary>Called at the end of bridge Update(). Strictly 0 bytes managed allocation.</summary>
        public void RecordBridgeMeasurement(double elapsedMs, long gcBytes)
        {
            _bridgeOverheadMs[_bridgeCursor] = elapsedMs;
            _bridgeGcBytes[_bridgeCursor] = gcBytes;
            _bridgeCursor = (_bridgeCursor + 1) % WindowSize;
            if (_bridgeCount < WindowSize) _bridgeCount++;
        }

        /// <summary>
        /// Zero-GC scene traversal counting active/loaded GameObjects and optionally checking transforms for NaN.
        /// </summary>
        public int RefreshSceneObjectCount(AnomalyDetectors? anomalies, float gameTime)
        {
            int total = 0;
            int sceneCount = SceneManager.sceneCount;
            for (int s = 0; s < sceneCount; s++)
            {
                Scene scene = SceneManager.GetSceneAt(s);
                if (!scene.isLoaded) continue;
                _rootCache.Clear();
                scene.GetRootGameObjects(_rootCache);
                int rootCount = _rootCache.Count;
                for (int r = 0; r < rootCount; r++)
                {
                    GameObject root = _rootCache[r];
                    if (root != null)
                        total += TraverseTransform(root.transform, anomalies, gameTime);
                }
            }
            _lastGoCount = total;
            return total;
        }

        private static int TraverseTransform(Transform t, AnomalyDetectors? anomalies, float gameTime)
        {
            if (anomalies != null)
                anomalies.CheckTransformFinite(t, gameTime);

            int count = 1;
            int childCount = t.childCount;
            for (int i = 0; i < childCount; i++)
            {
                Transform child = t.GetChild(i);
                if (child != null)
                    count += TraverseTransform(child, anomalies, gameTime);
            }
            return count;
        }

        /// <summary>Computes a telemetry snapshot using preallocated scratch buffers (0 B GC).</summary>
        public TelemetrySnapshot CaptureSnapshot(bool resetPeriodHitch)
        {
            TelemetrySnapshot snap = default;
            int count = _frameCount;
            if (count > 0)
            {
                Array.Copy(_frameMs, 0, _frameMsScratch, 0, count);
                Array.Sort(_frameMsScratch, 0, count);

                double sum = 0.0;
                for (int i = 0; i < count; i++) sum += _frameMsScratch[i];
                double avgMs = sum / count;
                float medianMs = _frameMsScratch[count / 2];

                // 1% low FPS from worst 1% of frames in sliding window
                int worstStart = Math.Max(0, count - Math.Max(1, count / 100));
                double worstSum = 0.0;
                int worstN = 0;
                for (int i = worstStart; i < count; i++)
                {
                    worstSum += _frameMsScratch[i];
                    worstN++;
                }
                double p99Ms = worstN > 0 ? worstSum / worstN : medianMs;

                snap.Fps = avgMs > 0.001 ? (float)(1000.0 / avgMs) : 0f;
                snap.Fps1Low = p99Ms > 0.001 ? (float)(1000.0 / p99Ms) : 0f;
                snap.FrameMsMedian = medianMs;
                snap.MaxHitchMs = Math.Max(_periodMaxHitchMs, _frameMsScratch[count - 1]);
            }

            if (resetPeriodHitch)
                _periodMaxHitchMs = 0f;

            long gcUsed = ReadRecorderNonNegative(ref _gcUsedMemoryRecorder);
            if (gcUsed <= 0) gcUsed = GC.GetTotalMemory(false);
            snap.MonoUsedMb = gcUsed / (1024f * 1024f);

            long totalRes = ReadRecorderNonNegative(ref _totalReservedMemoryRecorder);
            if (totalRes <= 0) totalRes = UnityEngine.Profiling.Profiler.GetTotalAllocatedMemoryLong();
            snap.TotalAllocMb = totalRes / (1024f * 1024f);

            snap.SetPassCalls = (int)ReadRecorderNonNegative(ref _setPassCallsRecorder);
            snap.DrawCalls = (int)ReadRecorderNonNegative(ref _drawCallsRecorder);
            snap.MainThreadMs = (float)(ReadRecorderNonNegative(ref _mainThreadRecorder) * 1e-6);
            snap.RenderThreadMs = (float)(ReadRecorderNonNegative(ref _renderThreadRecorder) * 1e-6);
            snap.GcAllocFrameBytes = ReadRecorderNonNegative(ref _gcAllocFrameRecorder);

            snap.GoCount = _lastGoCount;
            snap.GcCount = GC.CollectionCount(0);

            int bCount = _bridgeCount;
            if (bCount > 0)
            {
                double ohSum = 0.0;
                long gcSum = 0;
                for (int i = 0; i < bCount; i++)
                {
                    ohSum += _bridgeOverheadMs[i];
                    gcSum += _bridgeGcBytes[i];
                }
                snap.BridgeOverheadMs = (float)(ohSum / bCount);
                // Report average per-frame bridge GC bytes over window (0 when all frames allocate 0 B).
                snap.BridgeGcBytes = gcSum / bCount;
            }

            return snap;
        }

        public static void WriteTelemetryJson(BridgeJsonWriter w, in TelemetrySnapshot snap)
        {
            w.BeginObject();
            w.WriteKeyNumber("fps", snap.Fps, false, 2);
            w.WriteKeyNumber("fps1Low", snap.Fps1Low, true, 2);
            w.WriteKeyNumber("frameMsMedian", snap.FrameMsMedian, true, 3);
            w.WriteKeyNumber("maxHitchMs", snap.MaxHitchMs, true, 2);
            w.WriteKeyNumber("monoUsedMb", snap.MonoUsedMb, true, 2);
            w.WriteKeyNumber("totalAllocMb", snap.TotalAllocMb, true, 2);
            w.WriteKeyInt("goCount", snap.GoCount, true);
            w.WriteKeyInt("gcCount", snap.GcCount, true);
            w.WriteKeyNumber("bridgeOverheadMs", snap.BridgeOverheadMs, true, 4);
            w.WriteKeyInt("bridgeGcBytes", snap.BridgeGcBytes, true);
            w.WriteKeyInt("setPassCalls", snap.SetPassCalls, true);
            w.WriteKeyNumber("mainThreadMs", snap.MainThreadMs, true, 3);
            w.WriteKeyNumber("renderThreadMs", snap.RenderThreadMs, true, 3);
            w.WriteKeyInt("gcAllocFrameBytes", snap.GcAllocFrameBytes, true);
            w.WriteKeyInt("drawCalls", snap.DrawCalls, true);
            w.EndObject();
        }

        public void WriteHitchFramesJson(BridgeJsonWriter w)
        {
            w.BeginArray();
            int count = _hitchCount;
            int start = (_hitchCursor - count + HitchRingCapacity) % HitchRingCapacity;
            for (int i = 0; i < count; i++)
            {
                if (i > 0) w.Comma();
                ref readonly HitchFrameRecord r = ref _hitchRing[(start + i) % HitchRingCapacity];
                w.BeginObject();
                w.WriteKeyInt("frame", r.Frame, false);
                w.WriteKeyNumber("timeSec", r.TimeSec, true, 3);
                w.WriteKeyNumber("frameMs", r.FrameMs, true, 2);
                w.WriteKeyNumber("mainThreadMs", r.MainThreadMs, true, 2);
                w.WriteKeyNumber("renderThreadMs", r.RenderThreadMs, true, 2);
                w.WriteKeyInt("gcAllocBytes", r.GcAllocBytes, true);
                w.WriteKeyInt("gcCollectDelta", r.GcCollectDelta, true);
                w.WriteKeyInt("drawCalls", r.DrawCalls, true);
                w.WriteKeyInt("setPassCalls", r.SetPassCalls, true);
                w.WriteKeyNumber("monoUsedMb", r.MonoUsedMb, true, 2);
                w.EndObject();
            }
            w.EndArray();
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            if (_mainThreadRecorder.Valid) _mainThreadRecorder.Dispose();
            if (_renderThreadRecorder.Valid) _renderThreadRecorder.Dispose();
            if (_gcUsedMemoryRecorder.Valid) _gcUsedMemoryRecorder.Dispose();
            if (_gcAllocFrameRecorder.Valid) _gcAllocFrameRecorder.Dispose();
            if (_totalReservedMemoryRecorder.Valid) _totalReservedMemoryRecorder.Dispose();
            if (_setPassCallsRecorder.Valid) _setPassCallsRecorder.Dispose();
            if (_drawCallsRecorder.Valid) _drawCallsRecorder.Dispose();
            _rootCache.Clear();
        }
    }
}
#endif
