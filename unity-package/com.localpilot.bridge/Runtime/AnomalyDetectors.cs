#pragma warning disable UAC0009
#if UNITY_EDITOR || DEVELOPMENT_BUILD
#pragma warning restore UAC0009
#nullable enable
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Threading;
using UnityEngine;

namespace LocalPilot.Bridge
{
    internal sealed class FindingRecord
    {
        public string Category = string.Empty;
        public string Severity = "warning";
        public string Signature = string.Empty;
        public string Summary = string.Empty;
        public int Count;
        public float LastTime;
        public float LastEmitTime = -999f;
    }

    /// <summary>
    /// Detects script errors/exceptions/asserts (via Application.logMessageReceivedThreaded),
    /// NaN/Infinity transforms, and frame hitches > 100ms, deduplicated by signature.
    /// Zero GC allocation on clean frames.
    /// </summary>
    internal sealed class AnomalyDetectors : IDisposable
    {
        public const float HitchThresholdMs = 100f;
        private const int WarmupFrames = 10;
        private const float RepeatEmitIntervalSec = 5f;
        private static readonly char[] NewlineChars = { '\r', '\n' };

        private readonly struct PendingLogFinding
        {
            public readonly string Category;
            public readonly string Severity;
            public readonly string Signature;
            public readonly string Summary;

            public PendingLogFinding(string category, string severity, string signature, string summary)
            {
                Category = category;
                Severity = severity;
                Signature = signature;
                Summary = summary;
            }
        }

        private readonly ConcurrentQueue<PendingLogFinding> _threadedQueue = new ConcurrentQueue<PendingLogFinding>();
        private readonly Dictionary<string, FindingRecord> _dedup = new Dictionary<string, FindingRecord>(64, StringComparer.Ordinal);
        private readonly List<FindingRecord> _orderedRecords = new List<FindingRecord>(64);
        private readonly Queue<FindingRecord> _pendingEmit = new Queue<FindingRecord>(16);

        private int _threadedCount;
        private int _framesSeen;
        private bool _disposed;

        public int TotalUniqueFindings => _orderedRecords.Count;

        public AnomalyDetectors()
        {
            Application.logMessageReceivedThreaded += OnLogMessageThreaded;
        }

        private static bool ContainsOrdinalIgnoreCase(string haystack, string needle)
            => haystack.IndexOf(needle, StringComparison.OrdinalIgnoreCase) >= 0;

        private void OnLogMessageThreaded(string condition, string stackTrace, LogType type)
        {
            if (type != LogType.Error && type != LogType.Exception && type != LogType.Assert && type != LogType.Warning)
                return;

            string firstLine = ExtractFirstLine(condition, 180);
            if (firstLine.StartsWith("[LocalPilot.Bridge]", StringComparison.Ordinal))
                return;

            if (type == LogType.Warning)
            {
                bool criticalWarning = ContainsOrdinalIgnoreCase(firstLine, "missing glyph")
                    || ContainsOrdinalIgnoreCase(firstLine, "not found in font")
                    || ContainsOrdinalIgnoreCase(firstLine, "ConfigHash")
                    || ContainsOrdinalIgnoreCase(firstLine, "MissingReference")
                    || ContainsOrdinalIgnoreCase(firstLine, "Fallback")
                    || ContainsOrdinalIgnoreCase(firstLine, "Shader");
                if (!criticalWarning)
                    return;

                string warnSig = "script_warning:" + ComputeFastHash(firstLine);
                string warnSummary = "[Warning] " + firstLine;
                if (Volatile.Read(ref _threadedCount) < 256)
                {
                    _threadedQueue.Enqueue(new PendingLogFinding("script_error", "warning", warnSig, warnSummary));
                    Interlocked.Increment(ref _threadedCount);
                }
                return;
            }

            string topFrame = ExtractFirstLine(stackTrace, 120);
            string severity = (type == LogType.Exception || type == LogType.Assert) ? "blocker" : "warning";
            if (severity == "warning" &&
                (ContainsOrdinalIgnoreCase(firstLine, "Exception")
                 || ContainsOrdinalIgnoreCase(firstLine, "NullReference")
                 || ContainsOrdinalIgnoreCase(firstLine, "Shader")
                 || ContainsOrdinalIgnoreCase(firstLine, "stripped")
                 || ContainsOrdinalIgnoreCase(firstLine, "Hidden/")
                 || ContainsOrdinalIgnoreCase(firstLine, "Unable to load")
                 || ContainsOrdinalIgnoreCase(firstLine, "Corrupt")))
            {
                severity = "blocker";
            }

            string sigKey = "script_error:" + type + ":" + ComputeFastHash(firstLine + "|" + topFrame);
            string summary = "[" + type + "] " + firstLine;

            if (Volatile.Read(ref _threadedCount) < 256)
            {
                _threadedQueue.Enqueue(new PendingLogFinding("script_error", severity, sigKey, summary));
                Interlocked.Increment(ref _threadedCount);
            }
        }

        /// <summary>Called once per Update(). Strictly 0 B GC when no hitch and no queued errors.</summary>
        public void Tick(float unscaledDtMs, float gameTime, int frameCount)
        {
            _framesSeen++;
            if (_framesSeen > WarmupFrames && unscaledDtMs > HitchThresholdMs)
            {
                string severity = unscaledDtMs >= 250f ? "blocker" : "warning";
                string summary = "Frame hitch >100ms (" + ((int)Math.Round(unscaledDtMs)) + "ms at frame " + frameCount + ")";
                RecordFinding("perf_leak", severity, "perf_leak:frame_hitch_gt100ms", summary, gameTime);
            }

            if (Volatile.Read(ref _threadedCount) > 0)
            {
                int drained = 0;
                while (drained < 16 && _threadedQueue.TryDequeue(out PendingLogFinding item))
                {
                    Interlocked.Decrement(ref _threadedCount);
                    RecordFinding(item.Category, item.Severity, item.Signature, item.Summary, gameTime);
                    drained++;
                }
            }
        }

        /// <summary>Zero-GC transform check invoked during periodic scene traversal.</summary>
        public void CheckTransformFinite(Transform t, float gameTime)
        {
            Vector3 p = t.position;
            Quaternion r = t.rotation;
            Vector3 s = t.localScale;

            if (IsFinite(p.x) && IsFinite(p.y) && IsFinite(p.z) &&
                IsFinite(r.x) && IsFinite(r.y) && IsFinite(r.z) && IsFinite(r.w) &&
                IsFinite(s.x) && IsFinite(s.y) && IsFinite(s.z))
            {
                return;
            }

            string name = t.gameObject != null ? t.gameObject.name : "<null>";
            string sig = "visual_ui:nan_transform:" + name;
            RecordFinding("visual_ui", "blocker", sig, "Non-finite transform on GameObject '" + name + "'", gameTime);
        }

        public void RecordFinding(string category, string severity, string signature, string summary, float gameTime)
        {
            if (!_dedup.TryGetValue(signature, out FindingRecord? rec))
            {
                rec = new FindingRecord
                {
                    Category = category,
                    Severity = severity,
                    Signature = signature,
                    Summary = summary,
                    Count = 1,
                    LastTime = gameTime,
                    LastEmitTime = gameTime
                };
                _dedup[signature] = rec;
                _orderedRecords.Add(rec);
                _pendingEmit.Enqueue(rec);
                return;
            }

            rec.Count++;
            rec.LastTime = gameTime;
            rec.Summary = summary;
            if (severity == "blocker") rec.Severity = "blocker";

            bool powerOfTwo = (rec.Count & (rec.Count - 1)) == 0;
            if (powerOfTwo || (gameTime - rec.LastEmitTime) >= RepeatEmitIntervalSec)
            {
                rec.LastEmitTime = gameTime;
                _pendingEmit.Enqueue(rec);
            }
        }

        public bool HasPendingEmits => _pendingEmit.Count > 0;

        public void FlushEmits(LocalBridgeServer server, BridgeJsonWriter writer)
        {
            while (_pendingEmit.Count > 0)
            {
                FindingRecord rec = _pendingEmit.Dequeue();
                writer.Clear();
                writer.BeginObject();
                writer.WriteKeyInt("id", 0, false);
                writer.WriteKeyString("event", "finding", true);
                writer.WriteKeyNumber("t", rec.LastTime, true, 3);
                writer.Comma();
                writer.WriteKey("data");
                WriteFindingRecord(writer, rec);
                writer.EndObject();
                server.BroadcastPushJsonZeroGc(writer);
            }
        }

        public void WriteAllFindingsArray(BridgeJsonWriter writer)
        {
            writer.BeginArray();
            for (int i = 0; i < _orderedRecords.Count; i++)
            {
                if (i > 0) writer.Comma();
                WriteFindingRecord(writer, _orderedRecords[i]);
            }
            writer.EndArray();
        }

        public void Clear()
        {
            _dedup.Clear();
            _orderedRecords.Clear();
            _pendingEmit.Clear();
            while (_threadedQueue.TryDequeue(out _)) { }
            Volatile.Write(ref _threadedCount, 0);
        }

        private static void WriteFindingRecord(BridgeJsonWriter w, FindingRecord r)
        {
            w.BeginObject();
            w.WriteKeyString("category", r.Category, false);
            w.WriteKeyString("severity", r.Severity, true);
            w.WriteKeyString("signature", r.Signature, true);
            w.WriteKeyString("summary", r.Summary, true);
            w.WriteKeyInt("count", r.Count, true);
            w.WriteKeyNumber("t", r.LastTime, true, 3);
            w.EndObject();
        }

        private static bool IsFinite(float v) => !float.IsNaN(v) && !float.IsInfinity(v);

        private static string ExtractFirstLine(string? text, int maxLen)
        {
            if (string.IsNullOrEmpty(text)) return string.Empty;
            int nl = text!.IndexOfAny(NewlineChars);
            int len = nl >= 0 ? nl : text.Length;
            if (len > maxLen) len = maxLen;
            return text.Substring(0, len).Trim();
        }

        private static string ComputeFastHash(string input)
        {
            unchecked
            {
                uint hash = 2166136261u;
                for (int i = 0; i < input.Length; i++)
                {
                    hash ^= input[i];
                    hash *= 16777619u;
                }
                return hash.ToString("x8");
            }
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            Application.logMessageReceivedThreaded -= OnLogMessageThreaded;
            Clear();
        }
    }
}
#endif
