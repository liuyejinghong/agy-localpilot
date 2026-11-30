#pragma warning disable UAC0009
#if UNITY_EDITOR || DEVELOPMENT_BUILD
#pragma warning restore UAC0009
#nullable enable
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using UnityEngine;

namespace LocalPilot.Bridge
{
    internal sealed class BridgeIncomingRequest
    {
        public readonly BridgeClientSession Client;
        public readonly string JsonText;
        public readonly byte[]? BinaryPayload;

        public BridgeIncomingRequest(BridgeClientSession client, string jsonText, byte[]? binaryPayload)
        {
            Client = client;
            JsonText = jsonText;
            BinaryPayload = binaryPayload;
        }
    }

    internal sealed class BridgeClientSession : IDisposable
    {
        private readonly Socket _socket;
        private readonly LocalBridgeServer _server;
        private readonly object _sendLock = new object();
        private readonly Queue<OutboundFrame> _sendQueue = new Queue<OutboundFrame>(16);
        private readonly AutoResetEvent _sendSignal = new AutoResetEvent(false);
        private readonly Thread _readThread;
        private readonly Thread _writeThread;
        private volatile bool _closed;

        public bool IsClosed => _closed;

        internal readonly struct OutboundFrame
        {
            public readonly byte[] Data;
            public readonly int Length;
            public readonly Action<byte[]>? ReturnBuffer;

            public OutboundFrame(byte[] data, int length, Action<byte[]>? returnBuffer)
            {
                Data = data;
                Length = length;
                ReturnBuffer = returnBuffer;
            }
        }

        public BridgeClientSession(Socket socket, LocalBridgeServer server, int id)
        {
            _socket = socket;
            _server = server;
            try { _socket.NoDelay = true; } catch { /* UDS does not support TCP_NODELAY */ }

            _readThread = new Thread(ReadLoop)
            {
                Name = "LocalPilot-ClientRead-" + id,
                IsBackground = true
            };
            _writeThread = new Thread(WriteLoop)
            {
                Name = "LocalPilot-ClientWrite-" + id,
                IsBackground = true
            };
            _readThread.Start();
            _writeThread.Start();
        }

        public void EnqueueFrame(byte[] jsonUtf8, int jsonLen, byte[]? bin, int binOffset, int binLen)
        {
            if (_closed) return;
            int total = 8 + jsonLen + binLen;
            byte[] packet = new byte[total];
            WriteUInt32BE(packet, 0, (uint)jsonLen);
            WriteUInt32BE(packet, 4, (uint)binLen);
            if (jsonLen > 0) Buffer.BlockCopy(jsonUtf8, 0, packet, 8, jsonLen);
            if (bin != null && binLen > 0) Buffer.BlockCopy(bin, binOffset, packet, 8 + jsonLen, binLen);
            EnqueuePrebuiltPacket(packet, total, null);
        }

        public void EnqueuePrebuiltPacket(byte[] packet, int totalLen, Action<byte[]>? returnBuffer)
        {
            if (_closed)
            {
                returnBuffer?.Invoke(packet);
                return;
            }
            lock (_sendLock)
            {
                if (_closed)
                {
                    returnBuffer?.Invoke(packet);
                    return;
                }
                // Drop oldest push/outbound frame if client is hopelessly stalled (>128 queued).
                if (_sendQueue.Count >= 128)
                {
                    var dropped = _sendQueue.Dequeue();
                    dropped.ReturnBuffer?.Invoke(dropped.Data);
                }
                _sendQueue.Enqueue(new OutboundFrame(packet, totalLen, returnBuffer));
            }
            _sendSignal.Set();
        }

        private void ReadLoop()
        {
            byte[] header = new byte[8];
            try
            {
                while (!_closed)
                {
                    if (!ReadExact(_socket, header, 0, 8)) break;
                    uint jsonLen = ReadUInt32BE(header, 0);
                    uint binLen = ReadUInt32BE(header, 4);
                    if (jsonLen > 16 * 1024 * 1024 || binLen > 32 * 1024 * 1024)
                        break;

                    string jsonText = string.Empty;
                    if (jsonLen > 0)
                    {
                        byte[] jsonBytes = new byte[jsonLen];
                        if (!ReadExact(_socket, jsonBytes, 0, (int)jsonLen)) break;
                        jsonText = Encoding.UTF8.GetString(jsonBytes);
                    }

                    byte[]? binBytes = null;
                    if (binLen > 0)
                    {
                        binBytes = new byte[binLen];
                        if (!ReadExact(_socket, binBytes, 0, (int)binLen)) break;
                    }

                    _server.PushIncoming(new BridgeIncomingRequest(this, jsonText, binBytes));
                }
            }
            catch
            {
                // Disconnect or shutdown
            }
            finally
            {
                Dispose();
                _server.OnClientClosed(this);
            }
        }

        private void WriteLoop()
        {
            try
            {
                while (!_closed)
                {
                    _sendSignal.WaitOne(200);
                    while (!_closed)
                    {
                        OutboundFrame frame;
                        lock (_sendLock)
                        {
                            if (_sendQueue.Count == 0) break;
                            frame = _sendQueue.Dequeue();
                        }
                        try
                        {
                            SendAll(_socket, frame.Data, 0, frame.Length);
                        }
                        finally
                        {
                            frame.ReturnBuffer?.Invoke(frame.Data);
                        }
                    }
                }
            }
            catch
            {
                // Disconnect or shutdown
            }
            finally
            {
                Dispose();
                _server.OnClientClosed(this);
            }
        }

        private static bool ReadExact(Socket sock, byte[] buf, int offset, int count)
        {
            int readTotal = 0;
            while (readTotal < count)
            {
                int n = sock.Receive(buf, offset + readTotal, count - readTotal, SocketFlags.None);
                if (n <= 0) return false;
                readTotal += n;
            }
            return true;
        }

        private static void SendAll(Socket sock, byte[] buf, int offset, int count)
        {
            int sentTotal = 0;
            while (sentTotal < count)
            {
                int n = sock.Send(buf, offset + sentTotal, count - sentTotal, SocketFlags.None);
                if (n <= 0) throw new IOException("Socket closed during send.");
                sentTotal += n;
            }
        }

        public static void WriteUInt32BE(byte[] buf, int offset, uint val)
        {
            buf[offset] = (byte)(val >> 24);
            buf[offset + 1] = (byte)(val >> 16);
            buf[offset + 2] = (byte)(val >> 8);
            buf[offset + 3] = (byte)(val & 0xFF);
        }

        public static uint ReadUInt32BE(byte[] buf, int offset)
        {
            return ((uint)buf[offset] << 24)
                 | ((uint)buf[offset + 1] << 16)
                 | ((uint)buf[offset + 2] << 8)
                 | buf[offset + 3];
        }

        public void Dispose()
        {
            if (_closed) return;
            _closed = true;
            try { _socket.Shutdown(SocketShutdown.Both); } catch { }
            try { _socket.Close(); } catch { }
            try { _socket.Dispose(); } catch { }
            lock (_sendLock)
            {
                while (_sendQueue.Count > 0)
                {
                    var dropped = _sendQueue.Dequeue();
                    dropped.ReturnBuffer?.Invoke(dropped.Data);
                }
            }
            try { _sendSignal.Set(); } catch { }
            try { _sendSignal.Dispose(); } catch { }
        }
    }

    /// <summary>
    /// Non-blocking UDS + TCP loopback binary-framed server per Frozen Contract A.
    /// Runs accept/read/write loops on background threads so the Unity main thread never blocks.
    /// </summary>
    internal sealed class LocalBridgeServer : IDisposable
    {
        private const int PushPoolSize = 8;
        private const int PushBufferCapacity = 4096;

        private readonly ConcurrentQueue<BridgeIncomingRequest> _incoming = new ConcurrentQueue<BridgeIncomingRequest>();
        private readonly object _clientsLock = new object();
        private readonly List<BridgeClientSession> _clients = new List<BridgeClientSession>(4);

        // Preallocated buffer pool for 0-GC 1Hz push broadcasts.
        private readonly ConcurrentQueue<byte[]> _pushBufferPool = new ConcurrentQueue<byte[]>();
        private readonly Action<byte[]> _returnPushBufferDelegate;
        private readonly char[] _utf8CharScratch = new char[512];

        private Socket? _udsListener;
        private Socket? _tcpListener;
        private Thread? _udsAcceptThread;
        private Thread? _tcpAcceptThread;

        private volatile bool _running;
        private int _pendingCount;
        private int _clientCount;
        private int _nextClientId;
        private int _allDisconnectedFlag;

        public string SocketPath { get; private set; } = string.Empty;
        public int TcpPort { get; private set; }
        public string DiscoveryPath { get; private set; } = string.Empty;
        public long StartedAtUnixSec { get; private set; }
        public bool IsRunning => _running;
        public bool HasPendingRequests => Volatile.Read(ref _pendingCount) > 0;
        public int ConnectedClientCount => Volatile.Read(ref _clientCount);

        public LocalBridgeServer()
        {
            for (int i = 0; i < PushPoolSize; i++)
                _pushBufferPool.Enqueue(new byte[PushBufferCapacity]);
            _returnPushBufferDelegate = ReturnPushBuffer;
        }

        public void Start()
        {
            if (_running) return;
            _running = true;
            StartedAtUnixSec = DateTimeOffset.UtcNow.ToUnixTimeSeconds();

            string projectRoot = ResolveProjectRoot();
            string hash8 = ComputeHash8(projectRoot);
            SocketPath = Path.Combine("/tmp", "agy-localpilot-" + hash8 + ".sock");
            DiscoveryPath = ResolveDiscoveryPath(projectRoot);

            StartTcpFallback();
            StartUdsListener();
            WriteDiscoveryFile();
        }

        public bool TryDequeueRequest(out BridgeIncomingRequest request)
        {
            if (_incoming.TryDequeue(out request!))
            {
                Interlocked.Decrement(ref _pendingCount);
                return true;
            }
            return false;
        }

        public bool ConsumeAllClientsDisconnected()
        {
            return Interlocked.Exchange(ref _allDisconnectedFlag, 0) != 0;
        }

        internal void PushIncoming(BridgeIncomingRequest req)
        {
            if (!_running) return;
            _incoming.Enqueue(req);
            Interlocked.Increment(ref _pendingCount);
        }

        internal void OnClientClosed(BridgeClientSession session)
        {
            bool nowEmpty = false;
            lock (_clientsLock)
            {
                if (_clients.Remove(session))
                {
                    int remaining = _clients.Count;
                    Volatile.Write(ref _clientCount, remaining);
                    if (remaining == 0) nowEmpty = true;
                }
            }
            if (nowEmpty)
                Interlocked.Exchange(ref _allDisconnectedFlag, 1);
        }

        /// <summary>
        /// Zero-GC broadcast of a small JSON push event (e.g. 1 Hz telemetry) to connected clients.
        /// Does nothing when no clients are connected.
        /// </summary>
        public void BroadcastPushJsonZeroGc(BridgeJsonWriter writer)
        {
            if (Volatile.Read(ref _clientCount) == 0 || !_running) return;

            lock (_clientsLock)
            {
                int n = _clients.Count;
                if (n == 0) return;

                for (int i = 0; i < n; i++)
                {
                    BridgeClientSession client = _clients[i];
                    if (client.IsClosed) continue;

                    int estimatedMax = Encoding.UTF8.GetMaxByteCount(writer.Builder.Length);
                    if (estimatedMax + 8 <= PushBufferCapacity && _pushBufferPool.TryDequeue(out byte[]? pooled))
                    {
                        int jsonLen = writer.CopyUtf8To(pooled, 8, _utf8CharScratch);
                        BridgeClientSession.WriteUInt32BE(pooled, 0, (uint)jsonLen);
                        BridgeClientSession.WriteUInt32BE(pooled, 4, 0u);
                        client.EnqueuePrebuiltPacket(pooled, 8 + jsonLen, _returnPushBufferDelegate);
                    }
                    else
                    {
                        byte[] utf8 = writer.ToUtf8Bytes();
                        client.EnqueueFrame(utf8, utf8.Length, null, 0, 0);
                    }
                }
            }
        }

        private void ReturnPushBuffer(byte[] buf)
        {
            if (buf != null && buf.Length == PushBufferCapacity && _pushBufferPool.Count < PushPoolSize)
                _pushBufferPool.Enqueue(buf);
        }

        private void StartUdsListener()
        {
            if (Application.platform == RuntimePlatform.WindowsEditor || Application.platform == RuntimePlatform.WindowsPlayer)
            {
                // UDS is available on Win10+ too, try it inside temp dir if /tmp doesn't exist.
                if (!Directory.Exists("/tmp"))
                    SocketPath = Path.Combine(Path.GetTempPath(), Path.GetFileName(SocketPath));
            }
            try
            {
                if (File.Exists(SocketPath))
                {
                    try { File.Delete(SocketPath); } catch { }
                }
                var endpoint = new UnixDomainSocketEndPoint(SocketPath);
                var sock = new Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified);
                sock.Bind(endpoint);
                sock.Listen(16);
                _udsListener = sock;
                _udsAcceptThread = new Thread(() => AcceptLoop(sock))
                {
                    Name = "LocalPilot-UdsAccept",
                    IsBackground = true
                };
                _udsAcceptThread.Start();
            }
            catch (Exception ex)
            {
                SocketPath = string.Empty;
                UnityEngine.Debug.LogWarning("[LocalPilot.Bridge] UDS bind failed, using TCP fallback: " + ex.Message);
            }
        }

        private void StartTcpFallback()
        {
            try
            {
                int requestedPort = 0;
                string? portEnv = Environment.GetEnvironmentVariable("LOCALPILOT_TCP_PORT");
                if (!string.IsNullOrEmpty(portEnv) && int.TryParse(portEnv, out int p) && p > 0 && p < 65536)
                    requestedPort = p;

                var sock = new Socket(AddressFamily.InterNetwork, SocketType.Stream, ProtocolType.Tcp);
                sock.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.ReuseAddress, true);
                sock.Bind(new IPEndPoint(IPAddress.Loopback, requestedPort));
                sock.Listen(16);
                TcpPort = ((IPEndPoint)sock.LocalEndPoint).Port;
                _tcpListener = sock;
                _tcpAcceptThread = new Thread(() => AcceptLoop(sock))
                {
                    Name = "LocalPilot-TcpAccept",
                    IsBackground = true
                };
                _tcpAcceptThread.Start();
            }
            catch (Exception ex)
            {
                TcpPort = 0;
                UnityEngine.Debug.LogWarning("[LocalPilot.Bridge] TCP fallback bind failed: " + ex.Message);
            }
        }

        private void AcceptLoop(Socket listener)
        {
            while (_running)
            {
                try
                {
                    Socket clientSock = listener.Accept();
                    if (!_running)
                    {
                        try { clientSock.Close(); } catch { }
                        break;
                    }
                    int id = Interlocked.Increment(ref _nextClientId);
                    var session = new BridgeClientSession(clientSock, this, id);
                    lock (_clientsLock)
                    {
                        _clients.Add(session);
                        Volatile.Write(ref _clientCount, _clients.Count);
                    }
                }
                catch
                {
                    if (!_running) break;
                    Thread.Sleep(50);
                }
            }
        }

        private void WriteDiscoveryFile()
        {
            if (string.IsNullOrEmpty(DiscoveryPath)) return;
            try
            {
                string? dir = Path.GetDirectoryName(DiscoveryPath);
                if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir))
                    Directory.CreateDirectory(dir);

                var w = new BridgeJsonWriter(256);
                w.BeginObject();
                w.WriteKeyString("socket", SocketPath, false);
                w.WriteKeyInt("tcpPort", TcpPort, true);
                w.WriteKeyInt("pid", Process.GetCurrentProcess().Id, true);
                w.WriteKeyString("unityVersion", Application.unityVersion, true);
                w.WriteKeyString("productName", Application.productName, true);
                w.WriteKeyInt("startedAt", StartedAtUnixSec, true);
                w.EndObject();

                string tmpPath = DiscoveryPath + ".tmp." + Process.GetCurrentProcess().Id;
                File.WriteAllText(tmpPath, w.Builder.ToString(), new UTF8Encoding(false));
                if (File.Exists(DiscoveryPath))
                    File.Delete(DiscoveryPath);
                File.Move(tmpPath, DiscoveryPath);
            }
            catch (Exception ex)
            {
                UnityEngine.Debug.LogWarning("[LocalPilot.Bridge] Failed to write bridge.json: " + ex.Message);
            }
        }

        private static string ResolveProjectRoot()
        {
#if UNITY_EDITOR
            DirectoryInfo? parent = Directory.GetParent(Application.dataPath);
            if (parent != null) return parent.FullName;
#endif
            return Path.GetFullPath(Application.dataPath);
        }

        private static string ResolveDiscoveryPath(string projectRoot)
        {
            string? overridePath = Environment.GetEnvironmentVariable("LOCALPILOT_DISCOVERY_PATH");
            if (!string.IsNullOrWhiteSpace(overridePath))
                return overridePath;
#if UNITY_EDITOR
            return Path.Combine(projectRoot, "Library", "LocalPilot", "bridge.json");
#else
            return Path.Combine(Path.GetTempPath(), "agy-localpilot-" + ComputeHash8(projectRoot) + ".bridge.json");
#endif
        }

        private static string ComputeHash8(string input)
        {
            using var sha = SHA256.Create();
            byte[] hash = sha.ComputeHash(Encoding.UTF8.GetBytes(input));
            var sb = new StringBuilder(8);
            for (int i = 0; i < 4; i++)
                sb.Append(hash[i].ToString("x2"));
            return sb.ToString();
        }

        public void Dispose()
        {
            if (!_running) return;
            _running = false;

            try { _udsListener?.Close(); } catch { }
            try { _udsListener?.Dispose(); } catch { }
            _udsListener = null;

            try { _tcpListener?.Close(); } catch { }
            try { _tcpListener?.Dispose(); } catch { }
            _tcpListener = null;

            BridgeClientSession[] snapshot;
            lock (_clientsLock)
            {
                snapshot = _clients.ToArray();
                _clients.Clear();
                Volatile.Write(ref _clientCount, 0);
            }
            for (int i = 0; i < snapshot.Length; i++)
                snapshot[i].Dispose();

            while (_incoming.TryDequeue(out _)) { }
            Volatile.Write(ref _pendingCount, 0);

            if (!string.IsNullOrEmpty(SocketPath))
            {
                try { if (File.Exists(SocketPath)) File.Delete(SocketPath); } catch { }
            }
            if (!string.IsNullOrEmpty(DiscoveryPath))
            {
                try { if (File.Exists(DiscoveryPath)) File.Delete(DiscoveryPath); } catch { }
            }
        }
    }
}
#endif
