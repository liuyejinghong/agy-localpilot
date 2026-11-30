#pragma warning disable UAC0009
#if UNITY_EDITOR || DEVELOPMENT_BUILD
#pragma warning restore UAC0009
#nullable enable
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace LocalPilot.Bridge
{
    internal enum JsonKind : byte
    {
        Null = 0,
        Bool = 1,
        Number = 2,
        String = 3,
        Array = 4,
        Object = 5
    }

    internal readonly struct JsonNode
    {
        public readonly JsonKind Kind;
        public readonly bool BoolValue;
        public readonly double NumberValue;
        public readonly string? StringValue;
        public readonly List<JsonNode>? ArrayValue;
        public readonly Dictionary<string, JsonNode>? ObjectValue;

        public static readonly JsonNode Null = new JsonNode(JsonKind.Null, false, 0.0, null, null, null);

        private JsonNode(
            JsonKind kind,
            bool b,
            double n,
            string? s,
            List<JsonNode>? arr,
            Dictionary<string, JsonNode>? obj)
        {
            Kind = kind;
            BoolValue = b;
            NumberValue = n;
            StringValue = s;
            ArrayValue = arr;
            ObjectValue = obj;
        }

        public static JsonNode FromBool(bool v) => new JsonNode(JsonKind.Bool, v, 0.0, null, null, null);
        public static JsonNode FromNumber(double v) => new JsonNode(JsonKind.Number, false, v, null, null, null);
        public static JsonNode FromString(string v) => new JsonNode(JsonKind.String, false, 0.0, v, null, null);
        public static JsonNode FromArray(List<JsonNode> v) => new JsonNode(JsonKind.Array, false, 0.0, null, v, null);
        public static JsonNode FromObject(Dictionary<string, JsonNode> v) => new JsonNode(JsonKind.Object, false, 0.0, null, null, v);

        public bool IsObject => Kind == JsonKind.Object && ObjectValue != null;
        public bool IsArray => Kind == JsonKind.Array && ArrayValue != null;
        public bool IsNull => Kind == JsonKind.Null;

        public bool TryGet(string key, out JsonNode node)
        {
            if (ObjectValue != null && ObjectValue.TryGetValue(key, out node))
                return true;
            node = Null;
            return false;
        }

        public string GetString(string key, string fallback = "")
        {
            if (TryGet(key, out var n) && n.Kind == JsonKind.String && n.StringValue != null)
                return n.StringValue;
            return fallback;
        }

        public int GetInt(string key, int fallback = 0)
        {
            if (TryGet(key, out var n) && n.Kind == JsonKind.Number)
                return (int)Math.Round(n.NumberValue);
            return fallback;
        }

        public long GetLong(string key, long fallback = 0)
        {
            if (TryGet(key, out var n) && n.Kind == JsonKind.Number)
                return (long)Math.Round(n.NumberValue);
            return fallback;
        }

        public float GetFloat(string key, float fallback = 0f)
        {
            if (TryGet(key, out var n) && n.Kind == JsonKind.Number)
                return (float)n.NumberValue;
            return fallback;
        }

        public double GetDouble(string key, double fallback = 0.0)
        {
            if (TryGet(key, out var n) && n.Kind == JsonKind.Number)
                return n.NumberValue;
            return fallback;
        }

        public bool GetBool(string key, bool fallback = false)
        {
            if (TryGet(key, out var n) && n.Kind == JsonKind.Bool)
                return n.BoolValue;
            return fallback;
        }

        public bool HasKey(string key) => ObjectValue != null && ObjectValue.ContainsKey(key);
    }

    internal static class BridgeJsonParser
    {
        public static JsonNode Parse(string text)
        {
            if (string.IsNullOrEmpty(text)) return JsonNode.Null;
            int index = 0;
            SkipWhitespace(text, ref index);
            return ParseValue(text, ref index, 0);
        }

        private static JsonNode ParseValue(string s, ref int i, int depth)
        {
            if (depth > 32) throw new FormatException("JSON nesting depth exceeded.");
            SkipWhitespace(s, ref i);
            if (i >= s.Length) return JsonNode.Null;
            char c = s[i];
            if (c == '{') return ParseObject(s, ref i, depth + 1);
            if (c == '[') return ParseArray(s, ref i, depth + 1);
            if (c == '"') return JsonNode.FromString(ParseString(s, ref i));
            if (c == 't' && MatchLiteral(s, ref i, "true")) return JsonNode.FromBool(true);
            if (c == 'f' && MatchLiteral(s, ref i, "false")) return JsonNode.FromBool(false);
            if (c == 'n' && MatchLiteral(s, ref i, "null")) return JsonNode.Null;
            if (c == '-' || (c >= '0' && c <= '9')) return ParseNumber(s, ref i);
            throw new FormatException("Unexpected JSON token at index " + i);
        }

        private static JsonNode ParseObject(string s, ref int i, int depth)
        {
            i++; // '{'
            var dict = new Dictionary<string, JsonNode>(StringComparer.Ordinal);
            SkipWhitespace(s, ref i);
            if (i < s.Length && s[i] == '}')
            {
                i++;
                return JsonNode.FromObject(dict);
            }
            while (i < s.Length)
            {
                SkipWhitespace(s, ref i);
                if (i >= s.Length || s[i] != '"') throw new FormatException("Expected object key string.");
                string key = ParseString(s, ref i);
                SkipWhitespace(s, ref i);
                if (i >= s.Length || s[i] != ':') throw new FormatException("Expected ':' after object key.");
                i++;
                JsonNode val = ParseValue(s, ref i, depth);
                dict[key] = val;
                SkipWhitespace(s, ref i);
                if (i < s.Length && s[i] == ',') { i++; continue; }
                if (i < s.Length && s[i] == '}') { i++; return JsonNode.FromObject(dict); }
                throw new FormatException("Expected ',' or '}' in object.");
            }
            throw new FormatException("Unterminated JSON object.");
        }

        private static JsonNode ParseArray(string s, ref int i, int depth)
        {
            i++; // '['
            var list = new List<JsonNode>();
            SkipWhitespace(s, ref i);
            if (i < s.Length && s[i] == ']')
            {
                i++;
                return JsonNode.FromArray(list);
            }
            while (i < s.Length)
            {
                list.Add(ParseValue(s, ref i, depth));
                SkipWhitespace(s, ref i);
                if (i < s.Length && s[i] == ',') { i++; continue; }
                if (i < s.Length && s[i] == ']') { i++; return JsonNode.FromArray(list); }
                throw new FormatException("Expected ',' or ']' in array.");
            }
            throw new FormatException("Unterminated JSON array.");
        }

        private static string ParseString(string s, ref int i)
        {
            i++; // '"'
            int start = i;
            bool hasEscape = false;
            while (i < s.Length)
            {
                char c = s[i];
                if (c == '"')
                {
                    if (!hasEscape)
                    {
                        string plain = s.Substring(start, i - start);
                        i++;
                        return plain;
                    }
                    break;
                }
                if (c == '\\') { hasEscape = true; i += 2; continue; }
                i++;
            }
            // Slow path with escape sequences
            i = start;
            var sb = new StringBuilder(32);
            while (i < s.Length)
            {
                char c = s[i++];
                if (c == '"') return sb.ToString();
                if (c != '\\') { sb.Append(c); continue; }
                if (i >= s.Length) throw new FormatException("Unterminated escape.");
                char esc = s[i++];
                switch (esc)
                {
                    case '"': sb.Append('"'); break;
                    case '\\': sb.Append('\\'); break;
                    case '/': sb.Append('/'); break;
                    case 'b': sb.Append('\b'); break;
                    case 'f': sb.Append('\f'); break;
                    case 'n': sb.Append('\n'); break;
                    case 'r': sb.Append('\r'); break;
                    case 't': sb.Append('\t'); break;
                    case 'u':
                        if (i + 4 > s.Length) throw new FormatException("Invalid unicode escape.");
                        int code = Convert.ToInt32(s.Substring(i, 4), 16);
                        sb.Append((char)code);
                        i += 4;
                        break;
                    default:
                        sb.Append(esc);
                        break;
                }
            }
            throw new FormatException("Unterminated JSON string.");
        }

        private static JsonNode ParseNumber(string s, ref int i)
        {
            int start = i;
            while (i < s.Length)
            {
                char c = s[i];
                if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E')
                    i++;
                else
                    break;
            }
            string raw = s.Substring(start, i - start);
            if (!double.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out double val))
                throw new FormatException("Invalid JSON number: " + raw);
            return JsonNode.FromNumber(val);
        }

        private static bool MatchLiteral(string s, ref int i, string literal)
        {
            if (i + literal.Length > s.Length) return false;
            for (int k = 0; k < literal.Length; k++)
                if (s[i + k] != literal[k]) return false;
            i += literal.Length;
            return true;
        }

        private static void SkipWhitespace(string s, ref int i)
        {
            while (i < s.Length)
            {
                char c = s[i];
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n') i++;
                else break;
            }
        }
    }

    /// <summary>
    /// Reusable, zero-GC-friendly JSON writer backed by a single StringBuilder.
    /// Integer and fixed-precision float helpers avoid string allocations on hot paths.
    /// </summary>
    internal sealed class BridgeJsonWriter
    {
        private readonly StringBuilder _sb;
        private readonly char[] _digitBuf = new char[32];

        public BridgeJsonWriter(int initialCapacity = 1024)
        {
            _sb = new StringBuilder(initialCapacity);
        }

        public StringBuilder Builder => _sb;

        public void Clear() => _sb.Clear();

        public void BeginObject() => _sb.Append('{');
        public void EndObject() => _sb.Append('}');
        public void BeginArray() => _sb.Append('[');
        public void EndArray() => _sb.Append(']');
        public void Comma() => _sb.Append(',');

        public void WriteKey(string key)
        {
            WriteString(key);
            _sb.Append(':');
        }

        public void WriteBool(bool value) => _sb.Append(value ? "true" : "false");
        public void WriteNull() => _sb.Append("null");

        public void WriteInt(long value)
        {
            if (value == 0)
            {
                _sb.Append('0');
                return;
            }
            if (value == long.MinValue)
            {
                _sb.Append("-9223372036854775808");
                return;
            }
            if (value < 0)
            {
                _sb.Append('-');
                value = -value;
            }
            int len = 0;
            while (value > 0)
            {
                _digitBuf[len++] = (char)('0' + (value % 10));
                value /= 10;
            }
            for (int k = len - 1; k >= 0; k--)
                _sb.Append(_digitBuf[k]);
        }

        /// <summary>Writes a finite float/double with 3 decimal places without managed allocations.</summary>
        public void WriteNumber(double value, int decimals = 3)
        {
            if (double.IsNaN(value) || double.IsInfinity(value))
            {
                _sb.Append('0');
                return;
            }
            if (value < 0)
            {
                _sb.Append('-');
                value = -value;
            }
            long scale = decimals == 1 ? 10 : decimals == 2 ? 100 : decimals == 4 ? 10000 : 1000;
            if (value > 1e14)
            {
                _sb.Append(value.ToString("G", CultureInfo.InvariantCulture));
                return;
            }
            long scaled = (long)Math.Round(value * scale);
            long intPart = scaled / scale;
            long fracPart = scaled % scale;
            WriteInt(intPart);
            if (fracPart > 0)
            {
                _sb.Append('.');
                int digits = decimals == 1 ? 1 : decimals == 2 ? 2 : decimals == 4 ? 4 : 3;
                for (int d = digits - 1; d >= 0; d--)
                {
                    _digitBuf[d] = (char)('0' + (fracPart % 10));
                    fracPart /= 10;
                }
                int trimEnd = digits;
                while (trimEnd > 1 && _digitBuf[trimEnd - 1] == '0') trimEnd--;
                for (int d = 0; d < trimEnd; d++)
                    _sb.Append(_digitBuf[d]);
            }
        }

        public void WriteString(string? value)
        {
            if (value == null)
            {
                _sb.Append("null");
                return;
            }
            _sb.Append('"');
            for (int i = 0; i < value.Length; i++)
            {
                char c = value[i];
                switch (c)
                {
                    case '"': _sb.Append("\\\""); break;
                    case '\\': _sb.Append("\\\\"); break;
                    case '\b': _sb.Append("\\b"); break;
                    case '\f': _sb.Append("\\f"); break;
                    case '\n': _sb.Append("\\n"); break;
                    case '\r': _sb.Append("\\r"); break;
                    case '\t': _sb.Append("\\t"); break;
                    default:
                        if (c < 0x20)
                        {
                            _sb.Append("\\u00");
                            _sb.Append(HexDigit((c >> 4) & 0xF));
                            _sb.Append(HexDigit(c & 0xF));
                        }
                        else
                        {
                            _sb.Append(c);
                        }
                        break;
                }
            }
            _sb.Append('"');
        }

        public void WriteRaw(string rawJson) => _sb.Append(rawJson);

        public void WriteKeyString(string key, string? val, bool comma = false)
        {
            if (comma) _sb.Append(',');
            WriteKey(key);
            WriteString(val);
        }

        public void WriteKeyInt(string key, long val, bool comma = false)
        {
            if (comma) _sb.Append(',');
            WriteKey(key);
            WriteInt(val);
        }

        public void WriteKeyNumber(string key, double val, bool comma = false, int decimals = 3)
        {
            if (comma) _sb.Append(',');
            WriteKey(key);
            WriteNumber(val, decimals);
        }

        public void WriteKeyBool(string key, bool val, bool comma = false)
        {
            if (comma) _sb.Append(',');
            WriteKey(key);
            WriteBool(val);
        }

        public int CopyUtf8To(byte[] dest, int destOffset, char[] charScratch)
        {
            int len = _sb.Length;
            if (len == 0) return 0;
            int copied = 0;
            int outOffset = destOffset;
            int chunkCap = charScratch.Length;
            while (copied < len)
            {
                int chunk = Math.Min(chunkCap, len - copied);
                if (chunk > 1 && copied + chunk < len && char.IsHighSurrogate(_sb[copied + chunk - 1]))
                    chunk--;
                _sb.CopyTo(copied, charScratch, 0, chunk);
                outOffset += Encoding.UTF8.GetBytes(charScratch, 0, chunk, dest, outOffset);
                copied += chunk;
            }
            return outOffset - destOffset;
        }

        public byte[] ToUtf8Bytes() => Encoding.UTF8.GetBytes(_sb.ToString());

        private static char HexDigit(int nibble) => (char)(nibble < 10 ? ('0' + nibble) : ('a' + (nibble - 10)));
    }
}
#endif
