#pragma warning disable UAC0009
#if UNITY_EDITOR || DEVELOPMENT_BUILD
#pragma warning restore UAC0009
#nullable enable
using System;
using System.Collections.Generic;
using UnityEngine;
#if LOCALPILOT_INPUT_SYSTEM
using UnityEngine.InputSystem;
using UnityEngine.InputSystem.LowLevel;
#endif

namespace LocalPilot.Bridge
{
    /// <summary>
    /// Virtual InputSystem Mouse / Keyboard / Gamepad controller.
    /// Zero GC during idle frames; guarantees ReleaseAll() and RemoveDevice on disconnect/stop/reload.
    /// </summary>
    internal sealed class VirtualHands : IDisposable
    {
        private const int MaxScheduledActions = 32;

        private enum ScheduledKind : byte
        {
            None = 0,
            KeyRelease = 1,
            MouseButtonRelease = 2,
            MouseDrag = 3,
            ScrollClear = 4,
            DeltaClear = 5,
            MouseButtonPress = 6
        }

        private struct ScheduledAction
        {
            public ScheduledKind Kind;
            public float RemainingSec;
            public float DurationSec;
            public int KeyOrButton;
            public ushort ClickCount;
            public Vector2 StartPos;
            public Vector2 EndPos;
        }

        private readonly ScheduledAction[] _schedules = new ScheduledAction[MaxScheduledActions];
        private int _activeScheduleCount;
        private bool _disposed;

#if LOCALPILOT_INPUT_SYSTEM
        private Mouse? _mouse;
        private Keyboard? _keyboard;
        private Gamepad? _gamepad;
        private MouseState _mouseState;
        private KeyboardState _keyboardState;
        private GamepadState _gamepadState;
        private Vector2 _lastPointerPos;
        private bool _hasPointerPos;
        private bool _backgroundInputOverridden;
        private InputSettings.BackgroundBehavior _savedBackgroundBehavior;
        private bool _savedRunInBackground;

        private static readonly Dictionary<string, Key> KeyAliases = BuildKeyMap();
#endif

        public bool HasActiveSchedules => _activeScheduleCount > 0;

        /// <summary>Called in Update() ONLY when HasActiveSchedules is true. Zero GC.</summary>
        public void Tick(float unscaledDt)
        {
            if (_activeScheduleCount == 0) return;

#if LOCALPILOT_INPUT_SYSTEM
            bool mouseDirty = false;
            bool keyDirty = false;
            int pendingReleaseBtn = -1;
            float pendingReleaseDur = 0f;
            Vector2 pendingReleasePos = Vector2.zero;

            for (int i = 0; i < MaxScheduledActions; i++)
            {
                if (_schedules[i].Kind == ScheduledKind.None) continue;

                _schedules[i].RemainingSec -= unscaledDt;
                ScheduledKind kind = _schedules[i].Kind;

                if (kind == ScheduledKind.MouseDrag)
                {
                    float dur = _schedules[i].DurationSec;
                    float t = dur > 0.0001f ? Mathf.Clamp01(1f - (_schedules[i].RemainingSec / dur)) : 1f;
                    Vector2 pos = Vector2.Lerp(_schedules[i].StartPos, _schedules[i].EndPos, t);
                    UpdateMousePos(pos);
                    mouseDirty = true;

                    if (_schedules[i].RemainingSec <= 0f)
                    {
                        SetMouseButton((MouseButton)_schedules[i].KeyOrButton, false);
                        _schedules[i].Kind = ScheduledKind.None;
                        _activeScheduleCount--;
                    }
                }
                else if (_schedules[i].RemainingSec <= 0f)
                {
                    if (kind == ScheduledKind.KeyRelease)
                    {
                        _keyboardState.Set((Key)_schedules[i].KeyOrButton, false);
                        keyDirty = true;
                    }
                    else if (kind == ScheduledKind.MouseButtonPress)
                    {
                        _lastPointerPos = _schedules[i].StartPos;
                        _hasPointerPos = true;
                        _mouseState.position = _schedules[i].StartPos;
                        _mouseState.delta = Vector2.zero;
                        SetMouseButton((MouseButton)_schedules[i].KeyOrButton, true);
                        _mouseState.clickCount = _schedules[i].ClickCount > 0 ? _schedules[i].ClickCount : (ushort)1;
                        mouseDirty = true;
                        pendingReleaseBtn = _schedules[i].KeyOrButton;
                        pendingReleaseDur = Math.Max(0.03f, _schedules[i].DurationSec);
                        pendingReleasePos = _schedules[i].StartPos;
                    }
                    else if (kind == ScheduledKind.MouseButtonRelease)
                    {
                        SetMouseButton((MouseButton)_schedules[i].KeyOrButton, false);
                        _mouseState.clickCount = 0;
                        mouseDirty = true;
                    }
                    else if (kind == ScheduledKind.ScrollClear)
                    {
                        _mouseState.scroll = Vector2.zero;
                        mouseDirty = true;
                    }
                    else if (kind == ScheduledKind.DeltaClear)
                    {
                        _mouseState.delta = Vector2.zero;
                        mouseDirty = true;
                    }

                    _schedules[i].Kind = ScheduledKind.None;
                    _activeScheduleCount--;
                }
            }

            if (pendingReleaseBtn >= 0)
                Schedule(ScheduledKind.MouseButtonRelease, pendingReleaseDur, pendingReleaseBtn, pendingReleasePos, pendingReleasePos);

            if (keyDirty && _keyboard != null && _keyboard.added)
                InputSystem.QueueStateEvent(_keyboard, _keyboardState);
            if (mouseDirty && _mouse != null && _mouse.added)
                InputSystem.QueueStateEvent(_mouse, _mouseState);
#else
            ClearSchedules();
#endif
        }

        public bool HandleInputOp(JsonNode args, out string summary, out string? error)
        {
            error = null;
            summary = "ok";
#if !LOCALPILOT_INPUT_SYSTEM
            error = "com.unity.inputsystem is not installed.";
            return false;
#else
            string action = args.GetString("action", "tap").ToLowerInvariant();
            if (action == "release_all" || action == "reset")
            {
                ReleaseAll();
                summary = "released_all";
                return true;
            }

            if (action == "text" || args.HasKey("text"))
            {
                string text = args.GetString("text", string.Empty);
                EnsureKeyboard();
                if (_keyboard != null)
                {
                    for (int i = 0; i < text.Length; i++)
                        InputSystem.QueueTextEvent(_keyboard, text[i]);
                }
                summary = "text_sent:" + text.Length;
                return true;
            }

            if (action == "gamepad" || args.HasKey("gamepad"))
            {
                JsonNode gpArgs = args.TryGet("gamepad", out var gp) && gp.IsObject ? gp : args;
                return HandleGamepad(gpArgs, out summary, out error);
            }

            // Keyboard key(s)
            EnsureKeyboard();
            if (_keyboard == null)
            {
                error = "Failed to create virtual keyboard.";
                return false;
            }

            var keys = new List<Key>(4);
            if (args.TryGet("keys", out var keysNode) && keysNode.IsArray && keysNode.ArrayValue != null)
            {
                foreach (var item in keysNode.ArrayValue)
                {
                    if (item.Kind == JsonKind.String && item.StringValue != null && TryParseKey(item.StringValue, out Key k))
                        keys.Add(k);
                }
            }
            string singleKey = args.GetString("key", string.Empty);
            if (!string.IsNullOrEmpty(singleKey) && TryParseKey(singleKey, out Key sk))
                keys.Add(sk);

            if (keys.Count == 0)
            {
                error = "No valid key specified in 'key' or 'keys'.";
                return false;
            }

            float duration = args.HasKey("duration") ? args.GetFloat("duration", 0.08f)
                           : args.HasKey("durationSec") ? args.GetFloat("durationSec", 0.08f)
                           : args.GetFloat("holdSec", 0.08f);

            if (action == "down" || action == "key_down")
            {
                foreach (Key k in keys) _keyboardState.Set(k, true);
                InputSystem.QueueStateEvent(_keyboard, _keyboardState);
                summary = "key_down";
            }
            else if (action == "up" || action == "key_up" || action == "release")
            {
                foreach (Key k in keys) _keyboardState.Set(k, false);
                InputSystem.QueueStateEvent(_keyboard, _keyboardState);
                summary = "key_up";
            }
            else
            {
                // tap / press / hold
                float holdTime = duration > 0f ? duration : 0.08f;
                foreach (Key k in keys)
                {
                    _keyboardState.Set(k, true);
                    Schedule(ScheduledKind.KeyRelease, holdTime, (int)k, Vector2.zero, Vector2.zero);
                }
                InputSystem.QueueStateEvent(_keyboard, _keyboardState);
                summary = "key_tap:" + holdTime.ToString("F2");
            }
            return true;
#endif
        }

        public bool HandlePointerOp(JsonNode args, out Vector2 pixelPos, out string? error)
        {
            error = null;
            pixelPos = Vector2.zero;
#if !LOCALPILOT_INPUT_SYSTEM
            error = "com.unity.inputsystem is not installed.";
            return false;
#else
            string action = args.GetString("action", "move").ToLowerInvariant();
            if (action == "release_all" || action == "reset")
            {
                ReleaseAll();
                return true;
            }

            EnsureMouse();
            if (_mouse == null)
            {
                error = "Failed to create virtual mouse.";
                return false;
            }

            bool hasCoords = TryResolveScreenPoint(args, "nx", "ny", "px", "py", "x", "y", out Vector2 targetPos);
            if (!hasCoords)
                targetPos = _hasPointerPos ? _lastPointerPos : new Vector2(Screen.width * 0.5f, Screen.height * 0.5f);
            pixelPos = targetPos;

            MouseButton btn = ParseMouseButton(args.GetString("button", "left"));
            float duration = args.HasKey("duration") ? args.GetFloat("duration", 0.06f)
                           : args.HasKey("durationSec") ? args.GetFloat("durationSec", 0.06f)
                           : args.GetFloat("holdSec", 0.06f);

            switch (action)
            {
                case "move":
                case "hover":
                    UpdateMousePos(targetPos);
                    InputSystem.QueueStateEvent(_mouse, _mouseState);
                    break;

                case "down":
                    UpdateMousePos(targetPos);
                    SetMouseButton(btn, true);
                    _mouseState.clickCount = 1;
                    InputSystem.QueueStateEvent(_mouse, _mouseState);
                    break;

                case "up":
                case "release":
                    UpdateMousePos(targetPos);
                    SetMouseButton(btn, false);
                    _mouseState.clickCount = 0;
                    InputSystem.QueueStateEvent(_mouse, _mouseState);
                    break;

                case "click":
                case "double_click":
                    // Frame N: move/hover pointer first so InputSystemUIInputModule updates raycast/hover state.
                    UpdateMousePos(targetPos);
                    InputSystem.QueueStateEvent(_mouse, _mouseState);
                    Schedule(
                        ScheduledKind.MouseButtonPress,
                        0.02f,
                        (int)btn,
                        targetPos,
                        targetPos,
                        Math.Max(0.04f, duration),
                        (ushort)(action == "double_click" ? 2 : 1));
                    break;

                case "drag":
                    Vector2 fromPos = TryResolveScreenPoint(args, "fromNx", "fromNy", "fromPx", "fromPy", "fromX", "fromY", out var fp)
                        ? fp
                        : targetPos;
                    Vector2 toPos = TryResolveScreenPoint(args, "toNx", "toNy", "toPx", "toPy", "toX", "toY", out var tp)
                        ? tp
                        : targetPos;
                    float dragDur = duration > 0.01f ? duration : 0.20f;
                    UpdateMousePos(fromPos);
                    SetMouseButton(btn, true);
                    InputSystem.QueueStateEvent(_mouse, _mouseState);
                    Schedule(ScheduledKind.MouseDrag, dragDur, (int)btn, fromPos, toPos);
                    pixelPos = toPos;
                    break;

                case "scroll":
                case "wheel":
                    float sx = args.GetFloat("scrollX", args.GetFloat("deltaX", args.GetFloat("dx", 0f)));
                    float sy = args.GetFloat("scrollY", args.GetFloat("deltaY", args.GetFloat("dy", args.GetFloat("delta", 0f))));
                    UpdateMousePos(targetPos);
                    _mouseState.scroll = new Vector2(sx, sy);
                    InputSystem.QueueStateEvent(_mouse, _mouseState);
                    Schedule(ScheduledKind.ScrollClear, 0.02f, 0, targetPos, targetPos);
                    break;

                case "delta":
                    float dx = args.GetFloat("dx", args.GetFloat("deltaX", 0f));
                    float dy = args.GetFloat("dy", args.GetFloat("deltaY", 0f));
                    if (!args.GetBool("pixels", false))
                    {
                        dx *= Math.Max(1, Screen.width);
                        dy *= Math.Max(1, Screen.height);
                    }
                    Vector2 curPos = _hasPointerPos ? _lastPointerPos : targetPos;
                    Vector2 nextPos = new Vector2(
                        Mathf.Clamp(curPos.x + dx, 0f, Math.Max(1, Screen.width)),
                        Mathf.Clamp(curPos.y - dy, 0f, Math.Max(1, Screen.height)));
                    _lastPointerPos = nextPos;
                    _hasPointerPos = true;
                    _mouseState.position = nextPos;
                    _mouseState.delta = new Vector2(dx, dy);
                    InputSystem.QueueStateEvent(_mouse, _mouseState);
                    Schedule(ScheduledKind.DeltaClear, 0.02f, 0, nextPos, nextPos);
                    pixelPos = nextPos;
                    break;

                default:
                    error = "Unsupported pointer action: " + action;
                    return false;
            }
            return true;
#endif
        }

        public bool ClickNormalizedPoint(float nx, float ny, string button = "left", float holdSec = 0.05f, ushort clickCount = 1)
        {
#if !LOCALPILOT_INPUT_SYSTEM
            return false;
#else
            EnsureMouse();
            if (_mouse == null) return false;
            Vector2 px = NormalizedTopLeftToScreen(nx, ny);
            MouseButton btn = ParseMouseButton(button);
            UpdateMousePos(px);
            InputSystem.QueueStateEvent(_mouse, _mouseState);
            Schedule(ScheduledKind.MouseButtonPress, 0.02f, (int)btn, px, px, Math.Max(0.04f, holdSec), clickCount);
            return true;
#endif
        }

        public void ReleaseAll()
        {
            ClearSchedules();
#if LOCALPILOT_INPUT_SYSTEM
            if (_keyboard != null && _keyboard.added)
            {
                _keyboardState = default;
                InputSystem.QueueStateEvent(_keyboard, _keyboardState);
            }
            if (_mouse != null && _mouse.added)
            {
                _mouseState.buttons = 0;
                _mouseState.delta = Vector2.zero;
                _mouseState.scroll = Vector2.zero;
                _mouseState.clickCount = 0;
                InputSystem.QueueStateEvent(_mouse, _mouseState);
            }
            if (_gamepad != null && _gamepad.added)
            {
                _gamepadState = default;
                InputSystem.QueueStateEvent(_gamepad, _gamepadState);
            }
#endif
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            ReleaseAll();
#if LOCALPILOT_INPUT_SYSTEM
            try { if (_mouse != null && _mouse.added) InputSystem.RemoveDevice(_mouse); } catch { }
            try { if (_keyboard != null && _keyboard.added) InputSystem.RemoveDevice(_keyboard); } catch { }
            try { if (_gamepad != null && _gamepad.added) InputSystem.RemoveDevice(_gamepad); } catch { }
            _mouse = null;
            _keyboard = null;
            _gamepad = null;
            if (_backgroundInputOverridden)
            {
                _backgroundInputOverridden = false;
                try
                {
                    if (InputSystem.settings != null)
                        InputSystem.settings.backgroundBehavior = _savedBackgroundBehavior;
                }
                catch { }
                try { Application.runInBackground = _savedRunInBackground; } catch { }
            }
#endif
        }

        private void ClearSchedules()
        {
            for (int i = 0; i < MaxScheduledActions; i++)
                _schedules[i].Kind = ScheduledKind.None;
            _activeScheduleCount = 0;
        }

        private void Schedule(
            ScheduledKind kind,
            float remainingSec,
            int keyOrBtn,
            Vector2 startPos,
            Vector2 endPos,
            float durationSec = -1f,
            ushort clickCount = 1)
        {
            float effDuration = durationSec >= 0f ? durationSec : remainingSec;
            // Reuse matching slot for same kind + key/button if already active
            for (int i = 0; i < MaxScheduledActions; i++)
            {
                if (_schedules[i].Kind == kind && _schedules[i].KeyOrButton == keyOrBtn)
                {
                    _schedules[i].RemainingSec = remainingSec;
                    _schedules[i].DurationSec = effDuration;
                    _schedules[i].ClickCount = clickCount;
                    _schedules[i].StartPos = startPos;
                    _schedules[i].EndPos = endPos;
                    return;
                }
            }
            for (int i = 0; i < MaxScheduledActions; i++)
            {
                if (_schedules[i].Kind == ScheduledKind.None)
                {
                    _schedules[i] = new ScheduledAction
                    {
                        Kind = kind,
                        RemainingSec = remainingSec,
                        DurationSec = effDuration,
                        KeyOrButton = keyOrBtn,
                        ClickCount = clickCount,
                        StartPos = startPos,
                        EndPos = endPos
                    };
                    _activeScheduleCount++;
                    return;
                }
            }
        }

#if LOCALPILOT_INPUT_SYSTEM
        private void EnsureBackgroundInputEnabled()
        {
            if (_backgroundInputOverridden) return;
            _backgroundInputOverridden = true;
            _savedRunInBackground = Application.runInBackground;
            Application.runInBackground = true;
            if (InputSystem.settings != null)
            {
                _savedBackgroundBehavior = InputSystem.settings.backgroundBehavior;
                if (InputSystem.settings.backgroundBehavior != InputSettings.BackgroundBehavior.IgnoreFocus)
                    InputSystem.settings.backgroundBehavior = InputSettings.BackgroundBehavior.IgnoreFocus;
            }
        }

        private void EnsureMouse()
        {
            EnsureBackgroundInputEnabled();
            if (_mouse == null || !_mouse.added)
            {
                _mouse = InputSystem.AddDevice<Mouse>("LocalPilotVirtualMouse");
                _mouseState = default;
                _mouse?.MakeCurrent();
            }
        }

        private void EnsureKeyboard()
        {
            EnsureBackgroundInputEnabled();
            if (_keyboard == null || !_keyboard.added)
            {
                _keyboard = InputSystem.AddDevice<Keyboard>("LocalPilotVirtualKeyboard");
                _keyboardState = default;
                _keyboard?.MakeCurrent();
            }
        }

        private void EnsureGamepad()
        {
            EnsureBackgroundInputEnabled();
            if (_gamepad == null || !_gamepad.added)
            {
                _gamepad = InputSystem.AddDevice<Gamepad>("LocalPilotVirtualGamepad");
                _gamepadState = default;
                _gamepad?.MakeCurrent();
            }
        }

        private void UpdateMousePos(Vector2 screenPos)
        {
            Vector2 delta = _hasPointerPos ? (screenPos - _lastPointerPos) : Vector2.zero;
            _lastPointerPos = screenPos;
            _hasPointerPos = true;
            _mouseState.position = screenPos;
            _mouseState.delta = delta;
        }

        private void SetMouseButton(MouseButton btn, bool pressed)
        {
            _mouseState = _mouseState.WithButton(btn, pressed);
        }

        private bool HandleGamepad(JsonNode gpArgs, out string summary, out string? error)
        {
            error = null;
            EnsureGamepad();
            if (_gamepad == null)
            {
                summary = string.Empty;
                error = "Failed to create virtual gamepad.";
                return false;
            }
            if (gpArgs.GetString("action", "") == "release")
            {
                _gamepadState = default;
                InputSystem.QueueStateEvent(_gamepad, _gamepadState);
                summary = "gamepad_released";
                return true;
            }

            if (gpArgs.TryGet("leftStick", out var ls) && ls.IsArray && ls.ArrayValue != null && ls.ArrayValue.Count >= 2)
                _gamepadState.leftStick = new Vector2((float)ls.ArrayValue[0].NumberValue, (float)ls.ArrayValue[1].NumberValue);
            if (gpArgs.TryGet("rightStick", out var rs) && rs.IsArray && rs.ArrayValue != null && rs.ArrayValue.Count >= 2)
                _gamepadState.rightStick = new Vector2((float)rs.ArrayValue[0].NumberValue, (float)rs.ArrayValue[1].NumberValue);
            if (gpArgs.HasKey("leftTrigger")) _gamepadState.leftTrigger = gpArgs.GetFloat("leftTrigger", 0f);
            if (gpArgs.HasKey("rightTrigger")) _gamepadState.rightTrigger = gpArgs.GetFloat("rightTrigger", 0f);

            if (gpArgs.TryGet("buttons", out var btns) && btns.IsArray && btns.ArrayValue != null)
            {
                _gamepadState.buttons = 0;
                foreach (var b in btns.ArrayValue)
                {
                    if (b.Kind == JsonKind.String && b.StringValue != null &&
                        Enum.TryParse<GamepadButton>(b.StringValue, true, out var gbtn))
                    {
                        _gamepadState = _gamepadState.WithButton(gbtn, true);
                    }
                }
            }
            InputSystem.QueueStateEvent(_gamepad, _gamepadState);
            summary = "gamepad_updated";
            return true;
        }

        public static Vector2 NormalizedTopLeftToScreen(float nx, float ny)
        {
            float sw = Math.Max(1, Screen.width);
            float sh = Math.Max(1, Screen.height);
            return new Vector2(Mathf.Clamp01(nx) * sw, (1f - Mathf.Clamp01(ny)) * sh);
        }

        private static bool TryResolveScreenPoint(
            JsonNode args,
            string nxKey, string nyKey,
            string pxKey, string pyKey,
            string xKey, string yKey,
            out Vector2 screenPos)
        {
            if (args.HasKey(nxKey) && args.HasKey(nyKey))
            {
                screenPos = NormalizedTopLeftToScreen(args.GetFloat(nxKey), args.GetFloat(nyKey));
                return true;
            }
            if (args.HasKey(pxKey) && args.HasKey(pyKey))
            {
                screenPos = new Vector2(args.GetFloat(pxKey), args.GetFloat(pyKey));
                return true;
            }
            if (args.HasKey(xKey) && args.HasKey(yKey))
            {
                float x = args.GetFloat(xKey);
                float y = args.GetFloat(yKey);
                bool normalized = args.HasKey("normalized")
                    ? args.GetBool("normalized", false)
                    : (x >= 0f && x <= 1f && y >= 0f && y <= 1f && !args.GetBool("pixels", false));
                if (normalized)
                    screenPos = NormalizedTopLeftToScreen(x, y);
                else if (string.Equals(args.GetString("origin", "bottom_left"), "top_left", StringComparison.OrdinalIgnoreCase))
                    screenPos = new Vector2(x, Math.Max(1, Screen.height) - y);
                else
                    screenPos = new Vector2(x, y);
                return true;
            }
            screenPos = Vector2.zero;
            return false;
        }

        private static MouseButton ParseMouseButton(string name)
        {
            switch (name.ToLowerInvariant())
            {
                case "right":
                case "secondary":
                case "1":
                    return MouseButton.Right;
                case "middle":
                case "2":
                    return MouseButton.Middle;
                default:
                    return MouseButton.Left;
            }
        }

        private static bool TryParseKey(string name, out Key key)
        {
            if (string.IsNullOrWhiteSpace(name)) { key = Key.None; return false; }
            string norm = name.Trim().ToLowerInvariant();
            if (KeyAliases.TryGetValue(norm, out key)) return true;
            return Enum.TryParse(norm, true, out key) && key != Key.None;
        }

        private static Dictionary<string, Key> BuildKeyMap()
        {
            return new Dictionary<string, Key>(StringComparer.OrdinalIgnoreCase)
            {
                ["0"] = Key.Digit0, ["1"] = Key.Digit1, ["2"] = Key.Digit2, ["3"] = Key.Digit3, ["4"] = Key.Digit4,
                ["5"] = Key.Digit5, ["6"] = Key.Digit6, ["7"] = Key.Digit7, ["8"] = Key.Digit8, ["9"] = Key.Digit9,
                ["esc"] = Key.Escape, ["escape"] = Key.Escape,
                ["return"] = Key.Enter, ["enter"] = Key.Enter,
                ["space"] = Key.Space, ["tab"] = Key.Tab, ["backspace"] = Key.Backspace, ["delete"] = Key.Delete,
                ["shift"] = Key.LeftShift, ["lshift"] = Key.LeftShift, ["rshift"] = Key.RightShift,
                ["ctrl"] = Key.LeftCtrl, ["control"] = Key.LeftCtrl, ["lctrl"] = Key.LeftCtrl, ["rctrl"] = Key.RightCtrl,
                ["alt"] = Key.LeftAlt, ["option"] = Key.LeftAlt, ["lalt"] = Key.LeftAlt, ["ralt"] = Key.RightAlt,
                ["cmd"] = Key.LeftCommand, ["command"] = Key.LeftCommand, ["meta"] = Key.LeftMeta,
                ["up"] = Key.UpArrow, ["down"] = Key.DownArrow, ["left"] = Key.LeftArrow, ["right"] = Key.RightArrow,
                ["plus"] = Key.Equals, ["minus"] = Key.Minus,
            };
        }
#endif
    }
}
#endif
