#pragma warning disable UAC0009
#if UNITY_EDITOR || DEVELOPMENT_BUILD
#pragma warning restore UAC0009
#nullable enable
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;

namespace LocalPilot.Bridge
{
    internal sealed class RingFrame
    {
        public byte[] Bytes = new byte[65536];
        public int Length;
        public int Seq;
        public float GameTime;
        public int FrameCount;
        public int Width;
        public int Height;
    }

    internal struct PendingCaptureRequest
    {
        public BridgeClientSession Client;
        public int RequestId;
        public int MinSeq;
        public float EnqueuedTime;
    }

    /// <summary>
    /// Zero-GC EndOfFrame GPU downsample + AsyncGPUReadback double-buffered NativeArray pool
    /// + background worker-thread JPEG encoder into a 60-frame ring buffer.
    /// </summary>
    internal sealed class MediaCapture : IDisposable
    {
        public const int DefaultWidth = 960;
        public const int DefaultHeight = 540;
        public const int RingCapacity = 60;
        private const int PoolCount = 2;

        private sealed class ReadbackSlot
        {
            public NativeArray<byte> Buffer;
            // 0 = Free, 1 = ReadingGpu, 2 = ReadyToEncode, 3 = Encoding
            public int State;
            public float GameTime;
            public int FrameCount;
            public Action<AsyncGPUReadbackRequest>? Callback;
        }

        private readonly int _width;
        private readonly int _height;
        private readonly ReadbackSlot[] _slots = new ReadbackSlot[PoolCount];
        private readonly RingFrame[] _ring = new RingFrame[RingCapacity];
        private readonly object _ringLock = new object();
        private readonly AutoResetEvent _encodeSignal = new AutoResetEvent(false);
        private readonly WaitForEndOfFrame _waitForEndOfFrame = new WaitForEndOfFrame();
        private readonly List<PendingCaptureRequest> _pendingRequests = new List<PendingCaptureRequest>(4);
        private readonly BridgeJsonWriter _respWriter = new BridgeJsonWriter(256);

        private RenderTexture? _fullResRt;
        private RenderTexture? _downsampleRt;
        private int _fullW;
        private int _fullH;

        private Thread? _encoderThread;
        private Coroutine? _coroutine;
        private MonoBehaviour? _host;

        private volatile bool _running;
        private volatile bool _recording;
        private volatile bool _captureRequested;
        private volatile int _jpegQuality = 75;
        private volatile int _latestSeq;
        private int _ringHead;
        private int _ringCount;
        private float _recordIntervalSec = 0.25f; // 4 Hz default when recording
        private float _lastCaptureTime = -999f;
        private bool _disposed;

        public bool IsRecording => _recording;
        public float RecordFps => _recordIntervalSec > 0.001f ? 1f / _recordIntervalSec : 0f;
        public int LatestSeq => _latestSeq;
        public int Width => _width;
        public int Height => _height;
        public bool HasPendingCaptureRequests => _pendingRequests.Count > 0;

        public MediaCapture(int width = DefaultWidth, int height = DefaultHeight)
        {
            _width = width;
            _height = height;

            int byteSize = _width * _height * 4;
            for (int i = 0; i < PoolCount; i++)
            {
                int slotIndex = i;
                var slot = new ReadbackSlot
                {
                    Buffer = new NativeArray<byte>(byteSize, Allocator.Persistent, NativeArrayOptions.UninitializedMemory),
                    State = 0
                };
                slot.Callback = req => OnReadbackComplete(slotIndex, req);
                _slots[i] = slot;
            }

            for (int i = 0; i < RingCapacity; i++)
                _ring[i] = new RingFrame();
        }

        public void Start(MonoBehaviour host)
        {
            if (_running || _disposed) return;
            _host = host;
            _running = true;

            EnsureDownsampleRt();

            _encoderThread = new Thread(EncoderLoop)
            {
                Name = "LocalPilot-JpegEncoder",
                IsBackground = true
            };
            _encoderThread.Start();

            _coroutine = host.StartCoroutine(EndOfFrameLoop());
        }

        public void SetRecording(bool enabled, float fps = 4f, int quality = 75)
        {
            if (fps > 0.1f)
            {
                float clamped = Mathf.Clamp(fps, 0.2f, 30f);
                _recordIntervalSec = 1f / clamped;
            }
            if (quality >= 10 && quality <= 100)
                _jpegQuality = quality;
            _recording = enabled;
        }

        public void RequestImmediateCapture()
        {
            _captureRequested = true;
        }

        public void EnqueueCaptureRequest(BridgeClientSession client, int requestId, bool fresh, int requestedSeq, int quality)
        {
            if (quality >= 10 && quality <= 100)
                _jpegQuality = quality;

            if (!fresh)
            {
                if (TrySendRingFrame(client, requestId, requestedSeq))
                    return;
            }

            // Need a freshly encoded frame; trigger EndOfFrame capture and respond asynchronously.
            int minSeq = fresh ? (_latestSeq + 1) : Math.Max(1, _latestSeq);
            _pendingRequests.Add(new PendingCaptureRequest
            {
                Client = client,
                RequestId = requestId,
                MinSeq = minSeq,
                EnqueuedTime = Time.unscaledTime
            });
            _captureRequested = true;
        }

        /// <summary>Called in Update() ONLY when HasPendingCaptureRequests is true.</summary>
        public void CompletePendingRequests(float gameTime, int frameCount)
        {
            if (_pendingRequests.Count == 0) return;

            int latest = _latestSeq;
            for (int i = _pendingRequests.Count - 1; i >= 0; i--)
            {
                PendingCaptureRequest req = _pendingRequests[i];
                if (req.Client.IsClosed)
                {
                    _pendingRequests.RemoveAt(i);
                    continue;
                }
                if (latest >= req.MinSeq)
                {
                    if (TrySendRingFrame(req.Client, req.RequestId, 0))
                    {
                        _pendingRequests.RemoveAt(i);
                        continue;
                    }
                }
                else if (gameTime - req.EnqueuedTime > 2.5f)
                {
                    // Timeout safeguard if Game view is not rendering.
                    SendCaptureError(req.Client, req.RequestId, gameTime, frameCount,
                        "Capture timed out waiting for EndOfFrame/GPU readback.");
                    _pendingRequests.RemoveAt(i);
                }
            }
        }

        public void WriteRecordStatus(BridgeJsonWriter w)
        {
            int count;
            int oldestSeq = 0;
            int latestSeq;
            lock (_ringLock)
            {
                count = _ringCount;
                latestSeq = _latestSeq;
                if (count > 0)
                {
                    int oldestIdx = (_ringHead - count + RingCapacity) % RingCapacity;
                    oldestSeq = _ring[oldestIdx].Seq;
                }
            }

            w.BeginObject();
            w.WriteKeyBool("recording", _recording, false);
            w.WriteKeyNumber("fps", RecordFps, true, 2);
            w.WriteKeyInt("quality", _jpegQuality, true);
            w.WriteKeyInt("width", _width, true);
            w.WriteKeyInt("height", _height, true);
            w.WriteKeyInt("count", count, true);
            w.WriteKeyInt("capacity", RingCapacity, true);
            w.WriteKeyInt("oldestSeq", oldestSeq, true);
            w.WriteKeyInt("latestSeq", latestSeq, true);
            w.EndObject();
        }

        public bool TryDumpRingToDirectory(string dirPath, out int written, out string? error)
        {
            written = 0;
            error = null;
            if (!TryValidateDumpDirectory(dirPath, out string resolvedDir, out error))
                return false;

            if (!Directory.Exists(resolvedDir)) Directory.CreateDirectory(resolvedDir);

            lock (_ringLock)
            {
                int count = _ringCount;
                int startIdx = (_ringHead - count + RingCapacity) % RingCapacity;
                for (int i = 0; i < count; i++)
                {
                    RingFrame rf = _ring[(startIdx + i) % RingCapacity];
                    if (rf.Length <= 0) continue;
                    string path = Path.Combine(resolvedDir, "frame_" + rf.Seq.ToString("D6") + ".jpg");
                    using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.Read);
                    fs.Write(rf.Bytes, 0, rf.Length);
                    written++;
                }
            }
            return true;
        }

        internal static bool TryValidateDumpDirectory(string dirPath, out string resolvedDir, out string? error)
        {
            resolvedDir = string.Empty;
            error = null;
            if (string.IsNullOrWhiteSpace(dirPath))
            {
                error = "record dump requires a non-empty 'dir' path.";
                return false;
            }

            string full;
            try
            {
                full = Path.GetFullPath(dirPath).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
            }
            catch (Exception ex)
            {
                error = "Invalid dump directory path: " + ex.Message;
                return false;
            }

            string slashNorm = full.Replace('\\', '/');
            if (slashNorm.IndexOf("Application Support/Yudian", StringComparison.OrdinalIgnoreCase) >= 0 ||
                slashNorm.IndexOf("Application Support/Godot", StringComparison.OrdinalIgnoreCase) >= 0)
            {
                error = "Dump directory is inside a protected application data path.";
                return false;
            }

            var allowedRoots = new List<string>(5);
            allowedRoots.Add("/tmp");
            allowedRoots.Add("/private/tmp");
            string sysTemp = Path.GetFullPath(Path.GetTempPath()).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
            if (!string.IsNullOrEmpty(sysTemp)) allowedRoots.Add(sysTemp);
            string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            if (!string.IsNullOrEmpty(home))
                allowedRoots.Add(Path.GetFullPath(Path.Combine(home, ".cache", "agy-localpilot")).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
#if UNITY_EDITOR
            DirectoryInfo? proj = Directory.GetParent(Application.dataPath);
            if (proj != null)
                allowedRoots.Add(Path.GetFullPath(Path.Combine(proj.FullName, "Library", "LocalPilot")).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
#endif

            string? matchedRoot = null;
            for (int i = 0; i < allowedRoots.Count; i++)
            {
                string root = allowedRoots[i];
                if (string.Equals(full, root, StringComparison.Ordinal) ||
                    full.StartsWith(root + Path.DirectorySeparatorChar, StringComparison.Ordinal))
                {
                    matchedRoot = root;
                    break;
                }
            }

            if (matchedRoot == null)
            {
                error = "Dump directory must be under /tmp, system temp, ~/.cache/agy-localpilot, or <Project>/Library/LocalPilot.";
                return false;
            }

            // Reject symlink traversal inside the matched root
            if (full.Length > matchedRoot.Length)
            {
                string rel = full.Substring(matchedRoot.Length).TrimStart(Path.DirectorySeparatorChar);
                string cur = matchedRoot;
                string[] parts = rel.Split(Path.DirectorySeparatorChar);
                for (int i = 0; i < parts.Length; i++)
                {
                    if (string.IsNullOrEmpty(parts[i])) continue;
                    cur = Path.Combine(cur, parts[i]);
                    if (Directory.Exists(cur) || File.Exists(cur))
                    {
                        FileAttributes attrs = File.GetAttributes(cur);
                        if ((attrs & FileAttributes.ReparsePoint) != 0)
                        {
                            error = "Dump directory rejects symlink segments: " + cur;
                            return false;
                        }
                    }
                    else
                    {
                        break;
                    }
                }
            }

            resolvedDir = full;
            return true;
        }

        private bool TrySendRingFrame(BridgeClientSession client, int requestId, int requestedSeq)
        {
            byte[]? copyBuf = null;
            int len = 0;
            int seq = 0;
            int w = _width;
            int h = _height;
            float t = 0f;
            int frame = 0;

            lock (_ringLock)
            {
                if (_ringCount == 0) return false;
                RingFrame? found = null;
                if (requestedSeq <= 0)
                {
                    int latestIdx = (_ringHead - 1 + RingCapacity) % RingCapacity;
                    found = _ring[latestIdx];
                }
                else
                {
                    int startIdx = (_ringHead - _ringCount + RingCapacity) % RingCapacity;
                    for (int i = 0; i < _ringCount; i++)
                    {
                        RingFrame rf = _ring[(startIdx + i) % RingCapacity];
                        if (rf.Seq == requestedSeq) { found = rf; break; }
                    }
                }

                if (found == null || found.Length <= 0) return false;
                len = found.Length;
                seq = found.Seq;
                w = found.Width;
                h = found.Height;
                t = found.GameTime;
                frame = found.FrameCount;
                copyBuf = new byte[len];
                Buffer.BlockCopy(found.Bytes, 0, copyBuf, 0, len);
            }

            _respWriter.Clear();
            _respWriter.BeginObject();
            _respWriter.WriteKeyInt("id", requestId, false);
            _respWriter.WriteKeyBool("ok", true, true);
            _respWriter.WriteKeyNumber("t", t, true, 3);
            _respWriter.WriteKeyInt("frame", frame, true);
            _respWriter.Comma();
            _respWriter.WriteKey("data");
            _respWriter.BeginObject();
            _respWriter.WriteKeyInt("width", w, false);
            _respWriter.WriteKeyInt("height", h, true);
            _respWriter.WriteKeyString("format", "jpeg", true);
            _respWriter.WriteKeyInt("seq", seq, true);
            _respWriter.WriteKeyInt("bytes", len, true);
            _respWriter.EndObject();
            _respWriter.EndObject();

            byte[] jsonBytes = _respWriter.ToUtf8Bytes();
            client.EnqueueFrame(jsonBytes, jsonBytes.Length, copyBuf, 0, len);
            return true;
        }

        private void SendCaptureError(BridgeClientSession client, int requestId, float gameTime, int frameCount, string message)
        {
            _respWriter.Clear();
            _respWriter.BeginObject();
            _respWriter.WriteKeyInt("id", requestId, false);
            _respWriter.WriteKeyBool("ok", false, true);
            _respWriter.WriteKeyNumber("t", gameTime, true, 3);
            _respWriter.WriteKeyInt("frame", frameCount, true);
            _respWriter.WriteKeyString("error", message, true);
            _respWriter.EndObject();

            byte[] jsonBytes = _respWriter.ToUtf8Bytes();
            client.EnqueueFrame(jsonBytes, jsonBytes.Length, null, 0, 0);
        }

        private IEnumerator EndOfFrameLoop()
        {
            while (_running)
            {
                yield return _waitForEndOfFrame;
                if (!_running) yield break;

                bool doCapture = _captureRequested;
                float now = Time.unscaledTime;
                if (!doCapture && _recording && (now - _lastCaptureTime) >= _recordIntervalSec)
                    doCapture = true;

                if (!doCapture) continue;

                _captureRequested = false;
                _lastCaptureTime = now;
                CaptureFrameZeroGc(now, Time.frameCount);
            }
        }

        private void CaptureFrameZeroGc(float gameTime, int frameCount)
        {
            int sw = Screen.width;
            int sh = Screen.height;
            if (sw <= 0 || sh <= 0) return;

            int freeIdx = -1;
            for (int i = 0; i < PoolCount; i++)
            {
                if (Interlocked.CompareExchange(ref _slots[i].State, 1, 0) == 0)
                {
                    freeIdx = i;
                    break;
                }
            }
            if (freeIdx < 0) return; // Backpressure: both slots busy

            ReadbackSlot slot = _slots[freeIdx];
            slot.GameTime = gameTime;
            slot.FrameCount = frameCount;

            try
            {
                EnsureFullResRt(sw, sh);
                EnsureDownsampleRt();

                ScreenCapture.CaptureScreenshotIntoRenderTexture(_fullResRt);
                if (SystemInfo.graphicsUVStartsAtTop)
                    Graphics.Blit(_fullResRt, _downsampleRt, new Vector2(1f, -1f), new Vector2(0f, 1f));
                else
                    Graphics.Blit(_fullResRt, _downsampleRt);

                AsyncGPUReadback.RequestIntoNativeArray(
                    ref slot.Buffer,
                    _downsampleRt,
                    0,
                    GraphicsFormat.R8G8B8A8_UNorm,
                    slot.Callback!);
            }
            catch
            {
                Volatile.Write(ref slot.State, 0);
            }
        }

        private void OnReadbackComplete(int slotIndex, AsyncGPUReadbackRequest req)
        {
            ReadbackSlot slot = _slots[slotIndex];
            if (!_running || req.hasError || !slot.Buffer.IsCreated)
            {
                Volatile.Write(ref slot.State, 0);
                return;
            }

            Volatile.Write(ref slot.State, 2);
            _encodeSignal.Set();
        }

        private void EncoderLoop()
        {
            while (_running)
            {
                _encodeSignal.WaitOne(100);
                if (!_running) break;

                for (int i = 0; i < PoolCount; i++)
                {
                    if (!_running) break;
                    ReadbackSlot slot = _slots[i];
                    if (Interlocked.CompareExchange(ref slot.State, 3, 2) != 2)
                        continue;

                    try
                    {
                        if (!slot.Buffer.IsCreated) continue;
                        int quality = _jpegQuality;
                        NativeArray<byte> jpg = ImageConversion.EncodeNativeArrayToJPG(
                            slot.Buffer,
                            GraphicsFormat.R8G8B8A8_UNorm,
                            (uint)_width,
                            (uint)_height,
                            0u,
                            quality);

                        try
                        {
                            int len = jpg.Length;
                            if (len > 0)
                            {
                                lock (_ringLock)
                                {
                                    int nextSeq = _latestSeq + 1;
                                    RingFrame rf = _ring[_ringHead];
                                    if (rf.Bytes.Length < len)
                                        rf.Bytes = new byte[Math.Max(len, rf.Bytes.Length * 2)];
                                    NativeArray<byte>.Copy(jpg, 0, rf.Bytes, 0, len);
                                    rf.Length = len;
                                    rf.Seq = nextSeq;
                                    rf.GameTime = slot.GameTime;
                                    rf.FrameCount = slot.FrameCount;
                                    rf.Width = _width;
                                    rf.Height = _height;

                                    _ringHead = (_ringHead + 1) % RingCapacity;
                                    if (_ringCount < RingCapacity) _ringCount++;
                                    _latestSeq = nextSeq;
                                }
                            }
                        }
                        finally
                        {
                            if (jpg.IsCreated) jpg.Dispose();
                        }
                    }
                    catch
                    {
                        // Guard worker thread from terminating on unexpected native error
                    }
                    finally
                    {
                        Volatile.Write(ref slot.State, 0);
                    }
                }
            }
        }

        private void EnsureFullResRt(int sw, int sh)
        {
            if (_fullResRt != null && _fullW == sw && _fullH == sh && _fullResRt.IsCreated())
                return;

            ReleaseRt(ref _fullResRt);
            var desc = new RenderTextureDescriptor(sw, sh, GraphicsFormat.R8G8B8A8_UNorm, 0)
            {
                msaaSamples = 1,
                useMipMap = false,
                autoGenerateMips = false
            };
            _fullResRt = new RenderTexture(desc) { name = "LocalPilot_FullResCapture" };
            _fullResRt.Create();
            _fullW = sw;
            _fullH = sh;
        }

        private void EnsureDownsampleRt()
        {
            if (_downsampleRt != null && _downsampleRt.IsCreated())
                return;

            ReleaseRt(ref _downsampleRt);
            var desc = new RenderTextureDescriptor(_width, _height, GraphicsFormat.R8G8B8A8_UNorm, 0)
            {
                msaaSamples = 1,
                useMipMap = false,
                autoGenerateMips = false
            };
            _downsampleRt = new RenderTexture(desc) { name = "LocalPilot_DownsampleCapture" };
            _downsampleRt.Create();
        }

        private static void ReleaseRt(ref RenderTexture? rt)
        {
            if (rt == null) return;
            try
            {
                rt.Release();
                if (Application.isPlaying) UnityEngine.Object.Destroy(rt);
                else UnityEngine.Object.DestroyImmediate(rt);
            }
            catch { }
            rt = null;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _running = false;
            _recording = false;
            _captureRequested = false;

            if (_host != null && _coroutine != null)
            {
                try { _host.StopCoroutine(_coroutine); } catch { }
                _coroutine = null;
            }
            _host = null;

            try { _encodeSignal.Set(); } catch { }
            if (_encoderThread != null && _encoderThread.IsAlive)
            {
                try { _encoderThread.Join(500); } catch { }
            }
            _encoderThread = null;

            // Ensure all GPU readbacks targeting NativeArrays finish before disposing NativeArrays.
            try { AsyncGPUReadback.WaitAllRequests(); } catch { }

            for (int i = 0; i < PoolCount; i++)
            {
                if (_slots[i].Buffer.IsCreated)
                    _slots[i].Buffer.Dispose();
                Volatile.Write(ref _slots[i].State, 0);
            }

            ReleaseRt(ref _fullResRt);
            ReleaseRt(ref _downsampleRt);

            try { _encodeSignal.Dispose(); } catch { }
            _pendingRequests.Clear();
        }
    }
}
#endif
