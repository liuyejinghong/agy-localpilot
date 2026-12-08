#pragma warning disable UAC0009
#if UNITY_EDITOR || DEVELOPMENT_BUILD
#pragma warning restore UAC0009
#nullable enable
using System;
using System.Collections;
using System.Collections.Generic;
using System.Reflection;
using System.Text;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.UIElements;
#if LOCALPILOT_UGUI
using TMPro;
using UnityEngine.EventSystems;
using UnityEngine.UI;
#endif

namespace LocalPilot.Bridge
{
    /// <summary>
    /// Enumerates active uGUI and UI Toolkit elements with normalized top-left screen coordinates,
    /// executes semantic (ExecuteEvents / ClickEvent) or pointer-based UI actions,
    /// and provides safe read-only reflection field evaluation (eval_field).
    /// </summary>
    internal sealed class UiSceneProbe
    {
        private readonly Vector3[] _worldCorners = new Vector3[4];
        private readonly StringBuilder _pathBuilder = new StringBuilder(128);

        internal struct UiElementInfo
        {
            public string Id;
            public string Kind;
            public string System; // "ugui" or "uitk"
            public string Name;
            public string Path;
            public string Text;
            public bool Interactable;
            public bool Visible;
            public float Nx;
            public float Ny;
            public float Nw;
            public float Nh;
            public float Px;
            public float Py;
            public float MinX;
            public float MinY;
            public float MaxX;
            public float MaxY;
            public bool IsMasked;
            public bool FontBold;
            public string ExtraValue;
            public GameObject? UguiObject;
            public VisualElement? UitkElement;
        }

        public void WriteUiSnapshot(BridgeJsonWriter w, JsonNode args)
        {
            bool includeOffscreen = args.GetBool("includeOffscreen", false);
            int maxElements = Mathf.Clamp(args.GetInt("maxElements", 256), 1, 1024);
            var elements = CollectElements(includeOffscreen, maxElements);

            Scene activeScene = SceneManager.GetActiveScene();
            w.BeginObject();
            w.WriteKeyString("sceneName", activeScene.IsValid() ? activeScene.name : string.Empty, false);
            w.WriteKeyInt("screenWidth", Screen.width, true);
            w.WriteKeyInt("screenHeight", Screen.height, true);
            w.WriteKeyInt("elementCount", elements.Count, true);
            w.Comma();
            w.WriteKey("elements");
            w.BeginArray();
            for (int i = 0; i < elements.Count; i++)
            {
                if (i > 0) w.Comma();
                UiElementInfo el = elements[i];
                w.BeginObject();
                w.WriteKeyString("id", el.Id, false);
                w.WriteKeyString("kind", el.Kind, true);
                w.WriteKeyString("role", el.Kind, true);
                w.WriteKeyString("system", el.System, true);
                w.WriteKeyString("name", el.Name, true);
                w.WriteKeyString("path", el.Path, true);
                w.WriteKeyString("text", el.Text, true);
                w.WriteKeyBool("interactable", el.Interactable, true);
                w.WriteKeyBool("visible", el.Visible, true);
                w.WriteKeyBool("fontBold", el.FontBold, true);
                w.WriteKeyNumber("nx", el.Nx, true, 4);
                w.WriteKeyNumber("ny", el.Ny, true, 4);
                w.WriteKeyNumber("cx", el.Nx, true, 4);
                w.WriteKeyNumber("cy", el.Ny, true, 4);
                w.WriteKeyNumber("nw", el.Nw, true, 4);
                w.WriteKeyNumber("nh", el.Nh, true, 4);
                w.WriteKeyNumber("px", el.Px, true, 1);
                w.WriteKeyNumber("py", el.Py, true, 1);
                if (!string.IsNullOrEmpty(el.ExtraValue))
                    w.WriteKeyString("value", el.ExtraValue, true);
                w.EndObject();
            }
            w.EndArray();
            w.EndObject();
        }

        public bool ExecuteUiAct(JsonNode args, VirtualHands hands, out string summary, out string? error)
        {
            error = null;
            summary = string.Empty;

            string action = args.GetString("action", "click").ToLowerInvariant();
            string mode = args.GetString("mode", "pointer").ToLowerInvariant();

            var elements = CollectElements(includeOffscreen: true, maxElements: 512);
            if (!TryFindTarget(elements, args, out UiElementInfo target))
            {
                error = "UI target not found for given selector (id/path/name/text).";
                return false;
            }

            if (mode != "semantic" || action == "pointer_click" || action == "hover")
            {
                if (action != "hover" && !target.Interactable)
                {
                    error = "UI target '" + target.Name + "' is not interactable.";
                    return false;
                }

                bool allowOffscreen = args.GetBool("allowOffscreen", false);
                if (!allowOffscreen && (target.Nx < 0f || target.Nx > 1f || target.Ny < 0f || target.Ny > 1f))
                {
                    error = "UI target '" + target.Name + "' is off-screen (nx=" + target.Nx.ToString("F3") + ", ny=" + target.Ny.ToString("F3") + ").";
                    return false;
                }

#if LOCALPILOT_UGUI
                if (target.System == "ugui" && target.UguiObject != null && EventSystem.current != null && !args.GetBool("skipRaycastCheck", false))
                {
                    var rayHits = new List<RaycastResult>(8);
                    var ped = new PointerEventData(EventSystem.current)
                    {
                        position = new Vector2(target.Px, target.Py)
                    };
                    EventSystem.current.RaycastAll(ped, rayHits);
                    if (rayHits.Count == 0)
                    {
                        error = "UI target '" + target.Name + "' received no GraphicRaycaster hit at (" +
                                target.Px.ToString("F1") + ", " + target.Py.ToString("F1") + ") (masked or raycastTarget disabled).";
                        return false;
                    }
                    GameObject topHit = rayHits[0].gameObject;
                    GameObject? clickHandler = ExecuteEvents.GetEventHandler<IPointerClickHandler>(topHit);
                    bool hitMatches = topHit == target.UguiObject
                        || topHit.transform.IsChildOf(target.UguiObject.transform)
                        || clickHandler == target.UguiObject;
                    if (!hitMatches)
                    {
                        error = "UI target '" + target.Name + "' at (" +
                                target.Px.ToString("F1") + ", " + target.Py.ToString("F1") +
                                ") is occluded by '" + BuildHierarchyPath(topHit.transform) + "'.";
                        return false;
                    }
                }
#endif

                if (action == "hover")
                {
                    var moveArgs = new Dictionary<string, JsonNode>
                    {
                        ["action"] = JsonNode.FromString("move"),
                        ["nx"] = JsonNode.FromNumber(target.Nx),
                        ["ny"] = JsonNode.FromNumber(target.Ny)
                    };
                    bool ok = hands.HandlePointerOp(JsonNode.FromObject(moveArgs), out _, out error);
                    summary = "pointer_hover:" + target.Name;
                    return ok;
                }
                else
                {
                    string btn = args.GetString("button", "left");
                    float holdSec = args.GetFloat("holdSec", args.GetFloat("duration", 0.05f));
                    ushort clickCount = action == "double_click" ? (ushort)2 : (ushort)1;
                    bool ok = hands.ClickNormalizedPoint(target.Nx, target.Ny, btn, holdSec, clickCount);
                    if (!ok) error = "Virtual mouse unavailable for pointer click.";
                    summary = "pointer_click:" + target.Name;
                    return ok;
                }
            }

#if LOCALPILOT_UGUI
            if (target.System == "ugui" && target.UguiObject != null)
                return ExecuteUguiSemantic(target.UguiObject, action, args, out summary, out error);
#endif

            if (target.System == "uitk" && target.UitkElement != null)
                return ExecuteUitkSemantic(target.UitkElement, action, args, out summary, out error);

            error = "Resolved UI element has no live backing object.";
            return false;
        }

        public bool EvaluateField(JsonNode args, BridgeJsonWriter w, out string? error)
        {
            error = null;

            if (args.GetBool("list_objects", false))
            {
                WriteSceneObjectsList(w, args.GetInt("limit", 128));
                return true;
            }

            string objectName = args.GetString("object", args.GetString("gameObject", string.Empty));
            string compName = args.GetString("component", args.GetString("type", string.Empty));
            string memberPath = args.GetString("member", args.GetString("path", string.Empty));

            // Allow single shorthand path like "PlayerApp.IsInitialized" when object/component omitted.
            if (string.IsNullOrEmpty(objectName) && string.IsNullOrEmpty(compName) && !string.IsNullOrEmpty(memberPath))
            {
                int dot = memberPath.IndexOf('.');
                if (dot > 0)
                {
                    string head = memberPath.Substring(0, dot);
                    string tail = memberPath.Substring(dot + 1);
                    if (FindGameObjectByNameOrPath(head) != null)
                        objectName = head;
                    else
                        compName = head;
                    memberPath = tail;
                }
                else
                {
                    compName = memberPath;
                    memberPath = string.Empty;
                }
            }

            object? rootTarget = null;
            Type? staticType = null;

            if (!string.IsNullOrEmpty(objectName))
            {
                GameObject? go = FindGameObjectByNameOrPath(objectName);
                if (go == null)
                {
                    error = "GameObject not found: " + objectName;
                    return false;
                }
                if (string.IsNullOrEmpty(compName))
                {
                    rootTarget = go;
                }
                else
                {
                    Component? comp = FindComponentOnObject(go, compName);
                    if (comp == null)
                    {
                        error = "Component '" + compName + "' not found on '" + objectName + "'.";
                        return false;
                    }
                    rootTarget = comp;
                }
            }
            else if (!string.IsNullOrEmpty(compName))
            {
                Type? foundType = ResolveTypeByName(compName);
                if (foundType == null)
                {
                    error = "Type not found: " + compName;
                    return false;
                }
                if (typeof(UnityEngine.Object).IsAssignableFrom(foundType))
                {
                    rootTarget = UnityEngine.Object.FindAnyObjectByType(foundType, FindObjectsInactive.Include);
                    if (rootTarget == null) staticType = foundType;
                }
                else
                {
                    staticType = foundType;
                }
            }
            else
            {
                error = "eval_field requires 'object'/'gameObject' or 'component'/'type'.";
                return false;
            }

            object? current = rootTarget;
            Type? currentType = rootTarget != null ? rootTarget.GetType() : staticType;

            if (!string.IsNullOrEmpty(memberPath))
            {
                string[] segments = memberPath.Split('.');
                for (int i = 0; i < segments.Length; i++)
                {
                    string seg = segments[i].Trim();
                    if (string.IsNullOrEmpty(seg)) continue;
                    if (currentType == null)
                    {
                        error = "Null encountered before member '" + seg + "'.";
                        return false;
                    }
                    if (!TryReadMember(current, currentType, seg, out object? nextVal, out string? memberErr))
                    {
                        error = memberErr;
                        return false;
                    }
                    current = nextVal;
                    currentType = current?.GetType();
                }
            }

            w.BeginObject();
            w.WriteKeyString("type", current != null ? current.GetType().FullName : "null", false);
            w.Comma();
            w.WriteKey("value");
            WriteReflectedValue(w, current, 0);
            w.EndObject();
            return true;
        }

        private List<UiElementInfo> CollectElements(bool includeOffscreen, int maxElements)
        {
            var result = new List<UiElementInfo>(64);
            float sw = Math.Max(1, Screen.width);
            float sh = Math.Max(1, Screen.height);

#if LOCALPILOT_UGUI
            CollectUguiElements(result, sw, sh, includeOffscreen, maxElements);
#endif
            if (result.Count < maxElements)
                CollectUitkElements(result, sw, sh, includeOffscreen, maxElements);

            return result;
        }

#if LOCALPILOT_UGUI
        private void CollectUguiElements(List<UiElementInfo> result, float sw, float sh, bool includeOffscreen, int maxElements)
        {
            var seen = new HashSet<GameObject>();
#if UNITY_6000_4_OR_NEWER
            var canvases = UnityEngine.Object.FindObjectsByType<Canvas>(FindObjectsInactive.Exclude);
#else
            var canvases = UnityEngine.Object.FindObjectsByType<Canvas>(FindObjectsInactive.Exclude, FindObjectsSortMode.None);
#endif

            for (int c = 0; c < canvases.Length && result.Count < maxElements; c++)
            {
                Canvas canvas = canvases[c];
                if (canvas == null || !canvas.isActiveAndEnabled || !canvas.isRootCanvas) continue;

                UnityEngine.Camera? cam = canvas.renderMode == RenderMode.ScreenSpaceOverlay
                    ? null
                    : (canvas.worldCamera != null ? canvas.worldCamera : UnityEngine.Camera.main);

                // Interactive Selectables first (Button, Toggle, Slider, InputField, TMP_InputField, Dropdown)
                var selectables = canvas.GetComponentsInChildren<Selectable>(false);
                for (int i = 0; i < selectables.Length && result.Count < maxElements; i++)
                {
                    Selectable sel = selectables[i];
                    if (sel == null || !sel.isActiveAndEnabled) continue;
                    GameObject go = sel.gameObject;
                    if (!seen.Add(go)) continue;
                    if (!IsCanvasGroupVisible(go)) continue;
                    if (!TryComputeRect(go.transform as RectTransform, cam, sw, sh, includeOffscreen, out var r)) continue;

                    string kind = "selectable";
                    string extra = string.Empty;
                    string label = ExtractChildText(go);

                    if (sel is UnityEngine.UI.Button) kind = "button";
                    else if (sel is UnityEngine.UI.Toggle tog) { kind = "toggle"; extra = tog.isOn ? "true" : "false"; }
                    else if (sel is UnityEngine.UI.Slider sld) { kind = "slider"; extra = sld.value.ToString("G4"); }
                    else if (sel is TMP_InputField tmpIn) { kind = "input"; extra = tmpIn.text ?? string.Empty; if (string.IsNullOrEmpty(label)) label = extra; }
                    else if (sel is InputField legacyIn) { kind = "input"; extra = legacyIn.text ?? string.Empty; if (string.IsNullOrEmpty(label)) label = extra; }
                    else if (sel is TMP_Dropdown tmpDd) { kind = "dropdown"; extra = tmpDd.value.ToString(); }
                    else if (sel is Dropdown legacyDd) { kind = "dropdown"; extra = legacyDd.value.ToString(); }

                    // Mark direct label children as seen so we don't duplicate button text as standalone text
                    var childTmp = go.GetComponentInChildren<TMP_Text>(false);
                    bool childBold = childTmp != null && (childTmp.fontStyle & FontStyles.Bold) != 0;
                    MarkChildTextSeen(go, seen);

                    result.Add(new UiElementInfo
                    {
                        Id = "ugui:" + GetObjectIdString(go),
                        Kind = kind,
                        System = "ugui",
                        Name = go.name,
                        Path = BuildHierarchyPath(go.transform),
                        Text = label,
                        Interactable = sel.IsInteractable(),
                        Visible = true,
                        Nx = r.Nx, Ny = r.Ny, Nw = r.Nw, Nh = r.Nh,
                        Px = r.Px, Py = r.Py,
                        MinX = r.MinX, MinY = r.MinY, MaxX = r.MaxX, MaxY = r.MaxY,
                        IsMasked = HasMaskAncestor(go),
                        FontBold = childBold,
                        ExtraValue = extra,
                        UguiObject = go
                    });
                }

                // Standalone TMP_Text
                var tmpTexts = canvas.GetComponentsInChildren<TMP_Text>(false);
                for (int i = 0; i < tmpTexts.Length && result.Count < maxElements; i++)
                {
                    TMP_Text txt = tmpTexts[i];
                    if (txt == null || !txt.isActiveAndEnabled || string.IsNullOrWhiteSpace(txt.text)) continue;
                    GameObject go = txt.gameObject;
                    if (!seen.Add(go)) continue;
                    if (!IsCanvasGroupVisible(go)) continue;
                    if (!TryComputeRect(txt.rectTransform, cam, sw, sh, includeOffscreen, out var r)) continue;

                    result.Add(new UiElementInfo
                    {
                        Id = "ugui:" + GetObjectIdString(go),
                        Kind = "text",
                        System = "ugui",
                        Name = go.name,
                        Path = BuildHierarchyPath(go.transform),
                        Text = TrimText(txt.text, 200),
                        Interactable = false,
                        Visible = true,
                        Nx = r.Nx, Ny = r.Ny, Nw = r.Nw, Nh = r.Nh,
                        Px = r.Px, Py = r.Py,
                        MinX = r.MinX, MinY = r.MinY, MaxX = r.MaxX, MaxY = r.MaxY,
                        IsMasked = HasMaskAncestor(go),
                        FontBold = (txt.fontStyle & FontStyles.Bold) != 0,
                        ExtraValue = string.Empty,
                        UguiObject = go
                    });
                }

                // Standalone legacy Text
                var legacyTexts = canvas.GetComponentsInChildren<Text>(false);
                for (int i = 0; i < legacyTexts.Length && result.Count < maxElements; i++)
                {
                    Text txt = legacyTexts[i];
                    if (txt == null || !txt.isActiveAndEnabled || string.IsNullOrWhiteSpace(txt.text)) continue;
                    GameObject go = txt.gameObject;
                    if (!seen.Add(go)) continue;
                    if (!IsCanvasGroupVisible(go)) continue;
                    if (!TryComputeRect(txt.rectTransform, cam, sw, sh, includeOffscreen, out var r)) continue;

                    result.Add(new UiElementInfo
                    {
                        Id = "ugui:" + GetObjectIdString(go),
                        Kind = "text",
                        System = "ugui",
                        Name = go.name,
                        Path = BuildHierarchyPath(go.transform),
                        Text = TrimText(txt.text, 200),
                        Interactable = false,
                        Visible = true,
                        Nx = r.Nx, Ny = r.Ny, Nw = r.Nw, Nh = r.Nh,
                        Px = r.Px, Py = r.Py,
                        MinX = r.MinX, MinY = r.MinY, MaxX = r.MaxX, MaxY = r.MaxY,
                        IsMasked = HasMaskAncestor(go),
                        FontBold = txt.fontStyle == FontStyle.Bold || txt.fontStyle == FontStyle.BoldAndItalic,
                        ExtraValue = string.Empty,
                        UguiObject = go
                    });
                }
            }
        }

        private struct ScreenBounds
        {
            public float Nx, Ny, Nw, Nh, Px, Py;
            public float MinX, MinY, MaxX, MaxY;
        }

        private bool TryComputeRect(RectTransform? rt, UnityEngine.Camera? cam, float sw, float sh, bool includeOffscreen, out ScreenBounds bounds)
        {
            bounds = default;
            if (rt == null) return false;
            rt.GetWorldCorners(_worldCorners);

            float minX = float.MaxValue, maxX = float.MinValue;
            float minY = float.MaxValue, maxY = float.MinValue;
            for (int i = 0; i < 4; i++)
            {
                Vector2 sp = RectTransformUtility.WorldToScreenPoint(cam, _worldCorners[i]);
                if (sp.x < minX) minX = sp.x;
                if (sp.x > maxX) maxX = sp.x;
                if (sp.y < minY) minY = sp.y;
                if (sp.y > maxY) maxY = sp.y;
            }

            float w = maxX - minX;
            float h = maxY - minY;
            if (w < 1f || h < 1f) return false;

            if (!includeOffscreen && (maxX < 0f || minX > sw || maxY < 0f || minY > sh))
                return false;

            float cx = (minX + maxX) * 0.5f;
            float cy = (minY + maxY) * 0.5f;
            bounds.Px = cx;
            bounds.Py = cy;
            bounds.MinX = minX;
            bounds.MinY = minY;
            bounds.MaxX = maxX;
            bounds.MaxY = maxY;
            bounds.Nx = cx / sw;
            bounds.Ny = 1f - (cy / sh); // top-left normalized [0,1]
            bounds.Nw = w / sw;
            bounds.Nh = h / sh;
            return true;
        }

        private static bool HasMaskAncestor(GameObject go)
        {
            return FindNearestMaskAncestor(go, out _) != null;
        }

        private static RectTransform? FindNearestMaskAncestor(GameObject go, out ScrollRect? scrollRect)
        {
            scrollRect = null;
            Transform? t = go.transform.parent;
            RectTransform? maskRt = null;
            while (t != null)
            {
                if (maskRt == null)
                {
                    if ((t.TryGetComponent<RectMask2D>(out var rm) && rm.enabled)
                        || (t.TryGetComponent<Mask>(out var m) && m.enabled))
                    {
                        maskRt = t as RectTransform;
                    }
                }
                if (scrollRect == null && t.TryGetComponent<ScrollRect>(out var sr) && sr.enabled)
                    scrollRect = sr;
                if (maskRt != null && scrollRect != null) break;
                t = t.parent;
            }
            return maskRt;
        }

        private static bool IsCanvasGroupVisible(GameObject go)
        {
            Transform? t = go.transform;
            while (t != null)
            {
                if (t.TryGetComponent<CanvasGroup>(out var cg) && cg.alpha <= 0.01f)
                    return false;
                t = t.parent;
            }
            return true;
        }

        private static string ExtractChildText(GameObject go)
        {
            var tmp = go.GetComponentInChildren<TMP_Text>(false);
            if (tmp != null && !string.IsNullOrWhiteSpace(tmp.text))
                return TrimText(tmp.text, 160);
            var legacy = go.GetComponentInChildren<Text>(false);
            if (legacy != null && !string.IsNullOrWhiteSpace(legacy.text))
                return TrimText(legacy.text, 160);
            return string.Empty;
        }

        private static void MarkChildTextSeen(GameObject go, HashSet<GameObject> seen)
        {
            var tmps = go.GetComponentsInChildren<TMP_Text>(false);
            for (int i = 0; i < tmps.Length; i++)
                if (tmps[i] != null) seen.Add(tmps[i].gameObject);
            var legs = go.GetComponentsInChildren<Text>(false);
            for (int i = 0; i < legs.Length; i++)
                if (legs[i] != null) seen.Add(legs[i].gameObject);
        }

        private static string GetObjectIdString(UnityEngine.Object obj)
        {
#if UNITY_6000_4_OR_NEWER
            return obj.GetEntityId().ToString();
#else
            return obj.GetInstanceID().ToString();
#endif
        }

        private static bool ExecuteUguiSemantic(GameObject go, string action, JsonNode args, out string summary, out string? error)
        {
            error = null;
            summary = string.Empty;

            if (action == "toggle")
            {
                var tog = go.GetComponent<UnityEngine.UI.Toggle>();
                if (tog == null) { error = "Target is not a Toggle."; return false; }
                bool next = args.HasKey("value") ? args.GetBool("value", !tog.isOn) : !tog.isOn;
                tog.isOn = next;
                summary = "toggle:" + next;
                return true;
            }

            if (action == "set_value")
            {
                if (go.TryGetComponent<UnityEngine.UI.Slider>(out var slider))
                {
                    slider.value = args.GetFloat("value", slider.value);
                    summary = "slider:" + slider.value.ToString("G4");
                    return true;
                }
                if (go.TryGetComponent<UnityEngine.UI.Toggle>(out var tog))
                {
                    tog.isOn = args.GetBool("value", !tog.isOn);
                    summary = "toggle:" + tog.isOn;
                    return true;
                }
                error = "Target does not support set_value.";
                return false;
            }

            if (action == "set_text" || action == "type")
            {
                string text = args.GetString("text", args.GetString("value", string.Empty));
                if (go.TryGetComponent<TMP_InputField>(out var tmpIn))
                {
                    tmpIn.text = text;
                    tmpIn.onEndEdit?.Invoke(text);
                    summary = "tmp_input_set";
                    return true;
                }
                if (go.TryGetComponent<InputField>(out var legIn))
                {
                    legIn.text = text;
                    legIn.onEndEdit?.Invoke(text);
                    summary = "input_set";
                    return true;
                }
                error = "Target is not an InputField.";
                return false;
            }

            // Semantic ExecuteEvents click
            EventSystem? es = EventSystem.current;
            var ped = new PointerEventData(es)
            {
                button = PointerEventData.InputButton.Left,
                clickCount = 1
            };

            ExecuteEvents.Execute(go, ped, ExecuteEvents.pointerEnterHandler);
            ExecuteEvents.Execute(go, ped, ExecuteEvents.pointerDownHandler);
            bool clicked = ExecuteEvents.Execute(go, ped, ExecuteEvents.pointerClickHandler);
            ExecuteEvents.Execute(go, ped, ExecuteEvents.pointerUpHandler);
            ExecuteEvents.Execute(go, ped, ExecuteEvents.pointerExitHandler);

            if (!clicked && go.TryGetComponent<UnityEngine.UI.Button>(out var btn) && btn.IsInteractable())
            {
                btn.onClick?.Invoke();
                clicked = true;
            }

            summary = clicked ? ("semantic_click:" + go.name) : ("semantic_dispatched:" + go.name);
            return true;
        }
#endif

        private void CollectUitkElements(List<UiElementInfo> result, float sw, float sh, bool includeOffscreen, int maxElements)
        {
#if UNITY_6000_4_OR_NEWER
            var docs = UnityEngine.Object.FindObjectsByType<UIDocument>(FindObjectsInactive.Exclude);
#else
            var docs = UnityEngine.Object.FindObjectsByType<UIDocument>(FindObjectsInactive.Exclude, FindObjectsSortMode.None);
#endif
            for (int d = 0; d < docs.Length && result.Count < maxElements; d++)
            {
                UIDocument doc = docs[d];
                if (doc == null || !doc.isActiveAndEnabled || doc.rootVisualElement == null) continue;
                string docPrefix = doc.gameObject.name;
                TraverseUitk(doc.rootVisualElement, docPrefix, result, sw, sh, includeOffscreen, maxElements);
            }
        }

        private void TraverseUitk(VisualElement el, string pathPrefix, List<UiElementInfo> result, float sw, float sh, bool includeOffscreen, int maxElements)
        {
            if (el == null || result.Count >= maxElements) return;
            var style = el.resolvedStyle;
            if (style.display == DisplayStyle.None || style.visibility == Visibility.Hidden || style.opacity <= 0.01f)
                return;

            string seg = !string.IsNullOrEmpty(el.name) ? el.name : el.GetType().Name;
            string path = pathPrefix + "/" + seg;

            string? kind = null;
            string text = string.Empty;
            string extra = string.Empty;
            bool interactable = el.enabledInHierarchy;

            if (el is UnityEngine.UIElements.Button btn) { kind = "uitk_button"; text = btn.text ?? string.Empty; }
            else if (el is UnityEngine.UIElements.Toggle tog) { kind = "uitk_toggle"; text = tog.label ?? string.Empty; extra = tog.value ? "true" : "false"; }
            else if (el is UnityEngine.UIElements.Slider sld) { kind = "uitk_slider"; text = sld.label ?? string.Empty; extra = sld.value.ToString("G4"); }
            else if (el is TextField tf) { kind = "uitk_textfield"; text = tf.label ?? string.Empty; extra = tf.value ?? string.Empty; }
            else if (el is Label lbl && !string.IsNullOrWhiteSpace(lbl.text)) { kind = "uitk_label"; text = lbl.text; interactable = false; }

            if (kind != null)
            {
                Rect wb = el.worldBound;
                Rect panelRect = el.panel?.visualTree?.layout ?? new Rect(0, 0, sw, sh);
                float pw = Math.Max(1f, panelRect.width);
                float ph = Math.Max(1f, panelRect.height);

                if (wb.width >= 1f && wb.height >= 1f)
                {
                    float nx = (wb.x + wb.width * 0.5f) / pw;
                    float ny = (wb.y + wb.height * 0.5f) / ph;
                    float nw = wb.width / pw;
                    float nh = wb.height / ph;
                    bool onScreen = (nx + nw * 0.5f) >= 0f && (nx - nw * 0.5f) <= 1f &&
                                    (ny + nh * 0.5f) >= 0f && (ny - nh * 0.5f) <= 1f;
                    if (includeOffscreen || onScreen)
                    {
                        result.Add(new UiElementInfo
                        {
                            Id = "uitk:" + path,
                            Kind = kind,
                            System = "uitk",
                            Name = seg,
                            Path = path,
                            Text = TrimText(text, 200),
                            Interactable = interactable,
                            Visible = true,
                            Nx = nx, Ny = ny, Nw = nw, Nh = nh,
                            Px = nx * sw, Py = (1f - ny) * sh,
                            ExtraValue = extra,
                            UitkElement = el
                        });
                    }
                }
            }

            int childCount = el.childCount;
            for (int i = 0; i < childCount && result.Count < maxElements; i++)
                TraverseUitk(el[i], path, result, sw, sh, includeOffscreen, maxElements);
        }

        private static bool ExecuteUitkSemantic(VisualElement el, string action, JsonNode args, out string summary, out string? error)
        {
            error = null;
            if (action == "toggle" && el is UnityEngine.UIElements.Toggle tog)
            {
                tog.value = args.HasKey("value") ? args.GetBool("value", !tog.value) : !tog.value;
                summary = "uitk_toggle:" + tog.value;
                return true;
            }
            if (action == "set_value" && el is UnityEngine.UIElements.Slider sld)
            {
                sld.value = args.GetFloat("value", sld.value);
                summary = "uitk_slider:" + sld.value.ToString("G4");
                return true;
            }
            if ((action == "set_text" || action == "type") && el is TextField tf)
            {
                tf.value = args.GetString("text", args.GetString("value", string.Empty));
                summary = "uitk_text_set";
                return true;
            }

            using (var evt = ClickEvent.GetPooled())
            {
                evt.target = el;
                el.SendEvent(evt);
            }
            summary = "uitk_click:" + el.name;
            return true;
        }

        private static bool MatchesRole(UiElementInfo el, string role)
        {
            if (string.IsNullOrEmpty(role)) return true;
            if (string.Equals(el.Kind, role, StringComparison.OrdinalIgnoreCase)) return true;
            if (el.Kind.StartsWith("uitk_", StringComparison.OrdinalIgnoreCase) &&
                string.Equals(el.Kind.Substring(5), role, StringComparison.OrdinalIgnoreCase))
                return true;
            return false;
        }

        private static bool TryFindTarget(List<UiElementInfo> elements, JsonNode args, out UiElementInfo target)
        {
            string id = args.GetString("id", string.Empty);
            string path = args.GetString("path", string.Empty);
            string name = args.GetString("name", string.Empty);
            string text = args.GetString("text", args.GetString("label", string.Empty));
            string role = args.GetString("role", args.GetString("kind", string.Empty));

            for (int i = 0; i < elements.Count; i++)
            {
                var el = elements[i];
                if (!MatchesRole(el, role)) continue;
                if (!string.IsNullOrEmpty(id) && string.Equals(el.Id, id, StringComparison.Ordinal)) { target = el; return true; }
                if (!string.IsNullOrEmpty(path) && string.Equals(el.Path, path, StringComparison.OrdinalIgnoreCase)) { target = el; return true; }
            }
            for (int i = 0; i < elements.Count; i++)
            {
                var el = elements[i];
                if (!MatchesRole(el, role)) continue;
                if (!string.IsNullOrEmpty(name) && string.Equals(el.Name, name, StringComparison.OrdinalIgnoreCase)) { target = el; return true; }
            }
            if (!string.IsNullOrEmpty(text))
            {
                // Exact match first, preferring interactable elements
                for (int i = 0; i < elements.Count; i++)
                {
                    var el = elements[i];
                    if (!MatchesRole(el, role)) continue;
                    if (el.Interactable && string.Equals(el.Text, text, StringComparison.OrdinalIgnoreCase)) { target = el; return true; }
                }
                // Substring match
                for (int i = 0; i < elements.Count; i++)
                {
                    var el = elements[i];
                    if (!MatchesRole(el, role)) continue;
                    if (el.Interactable && el.Text.IndexOf(text, StringComparison.OrdinalIgnoreCase) >= 0) { target = el; return true; }
                }
                for (int i = 0; i < elements.Count; i++)
                {
                    var el = elements[i];
                    if (!MatchesRole(el, role)) continue;
                    if (el.Text.IndexOf(text, StringComparison.OrdinalIgnoreCase) >= 0) { target = el; return true; }
                }
            }
            else if (string.IsNullOrEmpty(id) && string.IsNullOrEmpty(path) && string.IsNullOrEmpty(name) && !string.IsNullOrEmpty(role))
            {
                // Role-only selector: prefer interactable match first
                for (int i = 0; i < elements.Count; i++)
                {
                    var el = elements[i];
                    if (el.Interactable && MatchesRole(el, role)) { target = el; return true; }
                }
                for (int i = 0; i < elements.Count; i++)
                {
                    var el = elements[i];
                    if (MatchesRole(el, role)) { target = el; return true; }
                }
            }

            target = default;
            return false;
        }

        private string BuildHierarchyPath(Transform t)
        {
            var stack = new Stack<string>(8);
            Transform? cur = t;
            while (cur != null)
            {
                stack.Push(cur.name);
                cur = cur.parent;
            }
            _pathBuilder.Clear();
            while (stack.Count > 0)
            {
                if (_pathBuilder.Length > 0) _pathBuilder.Append('/');
                _pathBuilder.Append(stack.Pop());
            }
            return _pathBuilder.ToString();
        }

        private static string TrimText(string s, int maxLen)
        {
            string trimmed = s.Trim();
            return trimmed.Length <= maxLen ? trimmed : trimmed.Substring(0, maxLen);
        }

        private static void WriteSceneObjectsList(BridgeJsonWriter w, int limit)
        {
            w.BeginObject();
            w.WriteKey("objects");
            w.BeginArray();
            int written = 0;
            int sc = SceneManager.sceneCount;
            var roots = new List<GameObject>(64);
            for (int s = 0; s < sc && written < limit; s++)
            {
                Scene scene = SceneManager.GetSceneAt(s);
                if (!scene.isLoaded) continue;
                roots.Clear();
                scene.GetRootGameObjects(roots);
                for (int r = 0; r < roots.Count && written < limit; r++)
                {
                    GameObject go = roots[r];
                    if (go == null) continue;
                    if (written > 0) w.Comma();
                    w.BeginObject();
                    w.WriteKeyString("name", go.name, false);
                    w.WriteKeyBool("active", go.activeInHierarchy, true);
                    w.WriteKeyString("scene", scene.name, true);
                    w.EndObject();
                    written++;
                }
            }
            w.EndArray();
            w.EndObject();
        }

        private static GameObject? FindGameObjectByNameOrPath(string nameOrPath)
        {
            GameObject? direct = GameObject.Find(nameOrPath);
            if (direct != null) return direct;

            int sc = SceneManager.sceneCount;
            var roots = new List<GameObject>(64);
            for (int s = 0; s < sc; s++)
            {
                Scene scene = SceneManager.GetSceneAt(s);
                if (!scene.isLoaded) continue;
                roots.Clear();
                scene.GetRootGameObjects(roots);
                for (int r = 0; r < roots.Count; r++)
                {
                    Transform? found = FindTransformRecursive(roots[r].transform, nameOrPath);
                    if (found != null) return found.gameObject;
                }
            }
            return null;
        }

        private static Transform? FindTransformRecursive(Transform t, string name)
        {
            if (string.Equals(t.name, name, StringComparison.Ordinal)) return t;
            for (int i = 0; i < t.childCount; i++)
            {
                Transform? f = FindTransformRecursive(t.GetChild(i), name);
                if (f != null) return f;
            }
            return null;
        }

        private static Component? FindComponentOnObject(GameObject go, string compName)
        {
            var comps = go.GetComponents<Component>();
            for (int i = 0; i < comps.Length; i++)
            {
                Component c = comps[i];
                if (c == null) continue;
                Type t = c.GetType();
                if (string.Equals(t.Name, compName, StringComparison.OrdinalIgnoreCase) ||
                    string.Equals(t.FullName, compName, StringComparison.OrdinalIgnoreCase))
                    return c;
            }
            return null;
        }

        private static Type? ResolveTypeByName(string typeName)
        {
            Type? direct = Type.GetType(typeName, false, true);
            if (direct != null) return direct;
#if UNITY_EDITOR
            var compTypes = UnityEditor.TypeCache.GetTypesDerivedFrom<Component>();
            for (int i = 0; i < compTypes.Count; i++)
            {
                Type t = compTypes[i];
                if (string.Equals(t.Name, typeName, StringComparison.OrdinalIgnoreCase) ||
                    string.Equals(t.FullName, typeName, StringComparison.OrdinalIgnoreCase))
                    return t;
            }
            var objTypes = UnityEditor.TypeCache.GetTypesDerivedFrom<UnityEngine.Object>();
            for (int i = 0; i < objTypes.Count; i++)
            {
                Type t = objTypes[i];
                if (string.Equals(t.Name, typeName, StringComparison.OrdinalIgnoreCase) ||
                    string.Equals(t.FullName, typeName, StringComparison.OrdinalIgnoreCase))
                    return t;
            }
            return null;
#else
#pragma warning disable UAC0005
            var asms = AppDomain.CurrentDomain.GetAssemblies();
#pragma warning restore UAC0005
            for (int i = 0; i < asms.Length; i++)
            {
                try
                {
                    Type? t = asms[i].GetType(typeName, false, true);
                    if (t != null) return t;
                    var types = asms[i].GetTypes();
                    for (int k = 0; k < types.Length; k++)
                    {
                        if (string.Equals(types[k].Name, typeName, StringComparison.OrdinalIgnoreCase))
                            return types[k];
                    }
                }
                catch { }
            }
            return null;
#endif
        }

        private static bool TryReadMember(object? instance, Type type, string memberName, out object? value, out string? error)
        {
            value = null;
            error = null;
            BindingFlags flags = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.IgnoreCase |
                                 (instance != null ? BindingFlags.Instance : BindingFlags.Static);

            PropertyInfo? prop = type.GetProperty(memberName, flags);
            if (prop != null && prop.GetIndexParameters().Length == 0)
            {
                value = prop.GetValue(instance);
                return true;
            }
            FieldInfo? field = type.GetField(memberName, flags);
            if (field != null)
            {
                value = field.GetValue(instance);
                return true;
            }
            // Safe parameterless read-only getter methods (e.g. ReadLifecycle, ReadSnapshot)
            MethodInfo? method = type.GetMethod(memberName, flags, null, Type.EmptyTypes, null);
            if (method != null && method.ReturnType != typeof(void))
            {
                value = method.Invoke(instance, null);
                return true;
            }
            // Support "GameObject.Component.Member" traversal
            if (instance is GameObject goInst)
            {
                Component? comp = FindComponentOnObject(goInst, memberName);
                if (comp != null)
                {
                    value = comp;
                    return true;
                }
            }

            error = "Member '" + memberName + "' not found on type " + type.FullName;
            return false;
        }

        private static void WriteReflectedValue(BridgeJsonWriter w, object? val, int depth)
        {
            if (val == null || (val is UnityEngine.Object uo && uo == null))
            {
                w.WriteNull();
                return;
            }
            if (val is bool b) { w.WriteBool(b); return; }
            if (val is string s) { w.WriteString(s); return; }
            if (val is int i) { w.WriteInt(i); return; }
            if (val is long l) { w.WriteInt(l); return; }
            if (val is short sh) { w.WriteInt(sh); return; }
            if (val is byte by) { w.WriteInt(by); return; }
            if (val is float f) { w.WriteNumber(f, 4); return; }
            if (val is double d) { w.WriteNumber(d, 4); return; }
            if (val is Enum e) { w.WriteString(e.ToString()); return; }
            if (val is Vector2 v2)
            {
                w.BeginObject(); w.WriteKeyNumber("x", v2.x, false, 4); w.WriteKeyNumber("y", v2.y, true, 4); w.EndObject();
                return;
            }
            if (val is Vector3 v3)
            {
                w.BeginObject(); w.WriteKeyNumber("x", v3.x, false, 4); w.WriteKeyNumber("y", v3.y, true, 4); w.WriteKeyNumber("z", v3.z, true, 4); w.EndObject();
                return;
            }
            if (val is Quaternion q)
            {
                w.BeginObject(); w.WriteKeyNumber("x", q.x, false, 4); w.WriteKeyNumber("y", q.y, true, 4); w.WriteKeyNumber("z", q.z, true, 4); w.WriteKeyNumber("w", q.w, true, 4); w.EndObject();
                return;
            }
            if (val is Rect rect)
            {
                w.BeginObject(); w.WriteKeyNumber("x", rect.x, false, 2); w.WriteKeyNumber("y", rect.y, true, 2); w.WriteKeyNumber("w", rect.width, true, 2); w.WriteKeyNumber("h", rect.height, true, 2); w.EndObject();
                return;
            }
            if (depth >= 2)
            {
                w.WriteString(val.ToString());
                return;
            }
            if (val is IEnumerable enumerable)
            {
                w.BeginArray();
                int idx = 0;
                foreach (object? item in enumerable)
                {
                    if (idx >= 64) break;
                    if (idx > 0) w.Comma();
                    WriteReflectedValue(w, item, depth + 1);
                    idx++;
                }
                w.EndArray();
                return;
            }

            // Shallow public property/field summary for structs/DTOs
            Type t = val.GetType();
            var props = t.GetProperties(BindingFlags.Public | BindingFlags.Instance);
            var fields = t.GetFields(BindingFlags.Public | BindingFlags.Instance);
            if (props.Length == 0 && fields.Length == 0)
            {
                w.WriteString(val.ToString());
                return;
            }

            w.BeginObject();
            int count = 0;
            for (int p = 0; p < props.Length && count < 24; p++)
            {
                var prop = props[p];
                if (!prop.CanRead || prop.GetIndexParameters().Length > 0) continue;
                try
                {
                    object? pv = prop.GetValue(val);
                    if (count > 0) w.Comma();
                    w.WriteKey(prop.Name);
                    WriteReflectedValue(w, pv, depth + 1);
                    count++;
                }
                catch { }
            }
            for (int fl = 0; fl < fields.Length && count < 24; fl++)
            {
                try
                {
                    object? fv = fields[fl].GetValue(val);
                    if (count > 0) w.Comma();
                    w.WriteKey(fields[fl].Name);
                    WriteReflectedValue(w, fv, depth + 1);
                    count++;
                }
                catch { }
            }
            w.EndObject();
        }

        private static readonly string[] DefaultForbiddenTokens =
        {
            "pplx_mlx", "DustStorm", "Deficit", "[OK]", "NullReference", "Undefined", "TODO", "FIXME", "{0}", "{1}"
        };

#if LOCALPILOT_UGUI
        private struct TmpRenderedEntry
        {
            public TMP_Text Txt;
            public Canvas RootCanvas;
            public UnityEngine.Camera? Cam;
            public ScreenBounds RectBounds;
            public float GMinX;
            public float GMinY;
            public float GMaxX;
            public float GMaxY;
            public bool IsMasked;
            public string ShortText;
        }
#endif

        public void WriteUiAudit(BridgeJsonWriter w, JsonNode args)
        {
            int sw = Math.Max(1, Screen.width);
            int sh = Math.Max(1, Screen.height);
            int maxPerCat = Mathf.Clamp(args.GetInt("maxPerCategory", 32), 1, 128);
            var elements = CollectElements(includeOffscreen: true, maxElements: 512);

            var forbidden = new List<string>(DefaultForbiddenTokens);
            if (args.TryGet("forbiddenTokens", out var ftNode) && ftNode.IsArray && ftNode.ArrayValue != null)
            {
                for (int i = 0; i < ftNode.ArrayValue.Count; i++)
                {
                    string? tok = ftNode.ArrayValue[i].StringValue;
                    if (!string.IsNullOrEmpty(tok) && !forbidden.Contains(tok!))
                        forbidden.Add(tok!);
                }
            }

            var allowedProcedural = new List<string>();
            if (args.TryGet("allowedProceduralNames", out var apNode) && apNode.IsArray && apNode.ArrayValue != null)
            {
                for (int i = 0; i < apNode.ArrayValue.Count; i++)
                {
                    string? tok = apNode.ArrayValue[i].StringValue;
                    if (!string.IsNullOrEmpty(tok) && !allowedProcedural.Contains(tok!))
                        allowedProcedural.Add(tok!);
                }
            }

            var outOfBounds = new List<(string name, string path, float minX, float minY, float maxX, float maxY)>();
            var proceduralDontSaveMeshes = new List<(string name, string path, string material)>();
            var truncatedText = new List<(string name, string path, string text)>();
            var overlaps = new List<(string a, string b, float ratio)>();
            var textHygiene = new List<(string name, string path, string text, string token)>();
            var textOverflows = new List<(string name, string path, string text, float overflowX, float overflowY, float rectW, float renderedW)>();
            var textOverlaps = new List<(string a, string b, string textA, string textB, float overlapX, float overlapY, string kind)>();
            var maskedClipped = new List<(string name, string path, string text, float clipBottomPx, float clipRightPx)>();

            // 1. Out-of-bounds & Text Hygiene
            for (int i = 0; i < elements.Count; i++)
            {
                UiElementInfo el = elements[i];
                if (!el.IsMasked && outOfBounds.Count < maxPerCat)
                {
                    if (el.MinX < -2f || el.MinY < -2f || el.MaxX > sw + 2f || el.MaxY > sh + 2f)
                        outOfBounds.Add((el.Name, el.Path, el.MinX, el.MinY, el.MaxX, el.MaxY));
                }

                if (!string.IsNullOrEmpty(el.Text) && textHygiene.Count < maxPerCat)
                {
                    for (int f = 0; f < forbidden.Count; f++)
                    {
                        string tok = forbidden[f];
                        if (el.Text.IndexOf(tok, StringComparison.Ordinal) >= 0)
                        {
                            textHygiene.Add((el.Name, el.Path, TrimText(el.Text, 120), tok));
                            break;
                        }
                    }
                }
            }

#if LOCALPILOT_UGUI
            // 2. TMP_Text truncation, rendered-bounds container overflow & glyph/sibling overlap check
#if UNITY_6000_4_OR_NEWER
            var allTmps = UnityEngine.Object.FindObjectsByType<TMP_Text>(FindObjectsInactive.Exclude);
#else
            var allTmps = UnityEngine.Object.FindObjectsByType<TMP_Text>(FindObjectsInactive.Exclude, FindObjectsSortMode.None);
#endif
            var tmpEntries = new List<TmpRenderedEntry>(allTmps.Length);
            for (int i = 0; i < allTmps.Length; i++)
            {
                TMP_Text txt = allTmps[i];
                if (txt == null || !txt.isActiveAndEnabled || string.IsNullOrWhiteSpace(txt.text)) continue;
                if (!IsCanvasGroupVisible(txt.gameObject)) continue;

                bool trunc = txt.isTextTruncated;
#if UNITY_6000_0_OR_NEWER
                bool noWrap = txt.textWrappingMode == TextWrappingModes.NoWrap;
#else
                bool noWrap = !txt.enableWordWrapping;
#endif
                if (!trunc && txt.overflowMode == TextOverflowModes.Overflow && noWrap)
                {
                    float rectW = txt.rectTransform != null ? txt.rectTransform.rect.width : 0f;
                    if (rectW > 4f && txt.preferredWidth > rectW + 4f)
                        trunc = true;
                }
                if (trunc && truncatedText.Count < maxPerCat)
                    truncatedText.Add((txt.gameObject.name, BuildHierarchyPath(txt.transform), TrimText(txt.text, 120)));

                RectTransform? rt = txt.rectTransform;
                Canvas? canvas = txt.canvas;
                if (rt == null || canvas == null || !canvas.isActiveAndEnabled) continue;
                Canvas rootCanvas = canvas.rootCanvas != null ? canvas.rootCanvas : canvas;
                UnityEngine.Camera? cam = rootCanvas.renderMode == RenderMode.ScreenSpaceOverlay
                    ? null
                    : (rootCanvas.worldCamera != null ? rootCanvas.worldCamera : UnityEngine.Camera.main);

                if (!TryComputeRect(rt, cam, sw, sh, true, out var rectBounds)) continue;

                try
                {
                    txt.ForceMeshUpdate(false, false);
                }
                catch
                {
                    continue;
                }

                Bounds tb = txt.textBounds;
                bool hasGlyphBounds = tb.size.x > 0.1f && tb.size.y > 0.1f;
                float gMinX = float.MaxValue, gMaxX = float.MinValue;
                float gMinY = float.MaxValue, gMaxY = float.MinValue;
                if (hasGlyphBounds)
                {
                    Vector3 c0 = rt.TransformPoint(new Vector3(tb.min.x, tb.min.y, 0f));
                    Vector3 c1 = rt.TransformPoint(new Vector3(tb.min.x, tb.max.y, 0f));
                    Vector3 c2 = rt.TransformPoint(new Vector3(tb.max.x, tb.max.y, 0f));
                    Vector3 c3 = rt.TransformPoint(new Vector3(tb.max.x, tb.min.y, 0f));
                    Vector2 p0 = RectTransformUtility.WorldToScreenPoint(cam, c0);
                    Vector2 p1 = RectTransformUtility.WorldToScreenPoint(cam, c1);
                    Vector2 p2 = RectTransformUtility.WorldToScreenPoint(cam, c2);
                    Vector2 p3 = RectTransformUtility.WorldToScreenPoint(cam, c3);
                    gMinX = Math.Min(Math.Min(p0.x, p1.x), Math.Min(p2.x, p3.x));
                    gMaxX = Math.Max(Math.Max(p0.x, p1.x), Math.Max(p2.x, p3.x));
                    gMinY = Math.Min(Math.Min(p0.y, p1.y), Math.Min(p2.y, p3.y));
                    gMaxY = Math.Max(Math.Max(p0.y, p1.y), Math.Max(p2.y, p3.y));
                }

                Vector2 rv = txt.GetRenderedValues(false);
                Rect localRect = rt.rect;
                float overflowX = hasGlyphBounds
                    ? Math.Max(0f, Math.Max(rectBounds.MinX - gMinX, gMaxX - rectBounds.MaxX))
                    : 0f;
                float overflowY = hasGlyphBounds
                    ? Math.Max(0f, Math.Max(rectBounds.MinY - gMinY, gMaxY - rectBounds.MaxY))
                    : 0f;
                float localOverX = (localRect.width > 4f && rv.x > 0f && !float.IsInfinity(rv.x) && !float.IsNaN(rv.x))
                    ? Math.Max(0f, rv.x - localRect.width)
                    : 0f;
                float localOverY = (localRect.height > 4f && rv.y > 0f && !float.IsInfinity(rv.y) && !float.IsNaN(rv.y))
                    ? Math.Max(0f, rv.y - localRect.height)
                    : 0f;
                float maxOverX = Math.Max(overflowX, localOverX);
                float maxOverY = Math.Max(overflowY, localOverY);
                if ((maxOverX > 2.5f || maxOverY > 2.5f) && textOverflows.Count < maxPerCat)
                {
                    float renderedW = (float.IsInfinity(rv.x) || float.IsNaN(rv.x)) ? 0f : rv.x;
                    textOverflows.Add((
                        txt.gameObject.name,
                        BuildHierarchyPath(txt.transform),
                        TrimText(txt.text, 120),
                        maxOverX,
                        maxOverY,
                        localRect.width,
                        renderedW
                    ));
                }

                if (hasGlyphBounds)
                {
                    RectTransform? maskRt = FindNearestMaskAncestor(txt.gameObject, out ScrollRect? scrollRect);
                    bool isMasked = maskRt != null;
                    if (maskRt != null && maskedClipped.Count < maxPerCat && TryComputeRect(maskRt, cam, sw, sh, true, out var maskBounds))
                    {
                        bool hasVisibleScrollbar = scrollRect != null && scrollRect.verticalScrollbar != null
                            && scrollRect.verticalScrollbar.gameObject.activeInHierarchy;
                        bool atTopOrStatic = scrollRect == null || scrollRect.verticalNormalizedPosition >= 0.95f;
                        if (atTopOrStatic && !hasVisibleScrollbar)
                        {
                            float clipBottom = (gMinY < maskBounds.MinY - 3.0f && gMaxY > maskBounds.MinY + 2.0f)
                                ? (maskBounds.MinY - gMinY)
                                : 0f;
                            float clipRight = (gMaxX > maskBounds.MaxX + 3.0f && gMinX < maskBounds.MaxX - 2.0f)
                                ? (gMaxX - maskBounds.MaxX)
                                : 0f;
                            if (clipBottom > 3.0f || clipRight > 3.0f)
                            {
                                maskedClipped.Add((
                                    txt.gameObject.name,
                                    BuildHierarchyPath(txt.transform),
                                    TrimText(txt.text, 120),
                                    clipBottom,
                                    clipRight));
                            }
                        }
                    }

                    tmpEntries.Add(new TmpRenderedEntry
                    {
                        Txt = txt,
                        RootCanvas = rootCanvas,
                        Cam = cam,
                        RectBounds = rectBounds,
                        GMinX = gMinX,
                        GMinY = gMinY,
                        GMaxX = gMaxX,
                        GMaxY = gMaxY,
                        IsMasked = isMasked,
                        ShortText = TrimText(txt.text, 80)
                    });
                }
            }

            // 2b. Pairwise rendered glyph-on-glyph collision check
            var emittedTextOverlapKeys = new HashSet<string>();
            for (int i = 0; i < tmpEntries.Count && textOverlaps.Count < maxPerCat; i++)
            {
                TmpRenderedEntry a = tmpEntries[i];
                if (a.IsMasked) continue;
                for (int j = i + 1; j < tmpEntries.Count && textOverlaps.Count < maxPerCat; j++)
                {
                    TmpRenderedEntry b = tmpEntries[j];
                    if (b.IsMasked) continue;
                    if (a.RootCanvas != b.RootCanvas) continue;
                    if (a.Txt.gameObject == b.Txt.gameObject) continue;
                    if (a.Txt.transform.IsChildOf(b.Txt.transform) || b.Txt.transform.IsChildOf(a.Txt.transform))
                        continue;

                    float iw = Math.Min(a.GMaxX, b.GMaxX) - Math.Max(a.GMinX, b.GMinX);
                    float ih = Math.Min(a.GMaxY, b.GMaxY) - Math.Max(a.GMinY, b.GMinY);
                    if (iw >= 3f && ih >= 5f)
                    {
                        string key = a.Txt.gameObject.name + "|" + b.Txt.gameObject.name;
                        if (emittedTextOverlapKeys.Add(key))
                        {
                            textOverlaps.Add((
                                a.Txt.gameObject.name,
                                b.Txt.gameObject.name,
                                a.ShortText,
                                b.ShortText,
                                iw,
                                ih,
                                "glyph_collision"
                            ));
                        }
                    }
                }
            }

            // 2c. Rendered glyph spilling into a sibling layout box (e.g. TopBar progress bar spilling onto adjacent pill)
            for (int i = 0; i < tmpEntries.Count && textOverlaps.Count < maxPerCat; i++)
            {
                TmpRenderedEntry entry = tmpEntries[i];
                if (entry.IsMasked) continue;

                Transform? owner = entry.Txt.transform;
                Transform? layoutParent = null;
                for (int depth = 0; depth < 2 && owner != null; depth++)
                {
                    Transform? p = owner.parent;
                    if (p == null) break;
                    if (p.TryGetComponent<HorizontalOrVerticalLayoutGroup>(out var lg) && lg.isActiveAndEnabled)
                    {
                        layoutParent = p;
                        break;
                    }
                    owner = p;
                }
                if (layoutParent == null || owner == null) continue;

                int childCount = layoutParent.childCount;
                for (int c = 0; c < childCount && textOverlaps.Count < maxPerCat; c++)
                {
                    Transform sib = layoutParent.GetChild(c);
                    if (sib == owner || !sib.gameObject.activeInHierarchy) continue;
                    if (!IsCanvasGroupVisible(sib.gameObject)) continue;
                    if (sib.GetComponent<Graphic>() == null && sib.childCount == 0) continue;
                    if (!TryComputeRect(sib as RectTransform, entry.Cam, sw, sh, true, out var sibRect)) continue;

                    float iw = Math.Min(entry.GMaxX, sibRect.MaxX) - Math.Max(entry.GMinX, sibRect.MinX);
                    float ih = Math.Min(entry.GMaxY, sibRect.MaxY) - Math.Max(entry.GMinY, sibRect.MinY);
                    if (iw >= 3f && ih >= 5f)
                    {
                        string key = entry.Txt.gameObject.name + "|" + sib.name;
                        if (emittedTextOverlapKeys.Add(key))
                        {
                            textOverlaps.Add((
                                entry.Txt.gameObject.name,
                                sib.name,
                                entry.ShortText,
                                string.Empty,
                                iw,
                                ih,
                                "sibling_spill"
                            ));
                        }
                    }
                }
            }
#endif

            // 3. Pairwise screen-rect overlap check for unmasked on-screen elements
            for (int i = 0; i < elements.Count && overlaps.Count < maxPerCat; i++)
            {
                UiElementInfo a = elements[i];
                if (a.IsMasked || a.UguiObject == null) continue;
                float aW = a.MaxX - a.MinX;
                float aH = a.MaxY - a.MinY;
                if (aW < 6f || aH < 6f) continue;

                for (int j = i + 1; j < elements.Count && overlaps.Count < maxPerCat; j++)
                {
                    UiElementInfo b = elements[j];
                    if (b.IsMasked || b.UguiObject == null) continue;
                    if (a.UguiObject == b.UguiObject) continue;
                    if (a.UguiObject.transform.IsChildOf(b.UguiObject.transform) ||
                        b.UguiObject.transform.IsChildOf(a.UguiObject.transform))
                        continue;

                    float ix1 = Math.Max(a.MinX, b.MinX);
                    float iy1 = Math.Max(a.MinY, b.MinY);
                    float ix2 = Math.Min(a.MaxX, b.MaxX);
                    float iy2 = Math.Min(a.MaxY, b.MaxY);
                    float iw = ix2 - ix1;
                    float ih = iy2 - iy1;
                    if (iw < 6f || ih < 6f) continue;

                    float areaI = iw * ih;
                    float areaA = aW * aH;
                    float areaB = Math.Max(1f, (b.MaxX - b.MinX) * (b.MaxY - b.MinY));
                    float ratio = areaI / Math.Min(areaA, areaB);
                    if (ratio >= 0.15f)
                        overlaps.Add((a.Name, b.Name, ratio));
                }
            }

            // 3. Scene hygiene: count active world-space overlay rings and procedural DontSave meshes
            int activeOverlayLineCount = 0;
            int proceduralTrimMeshCount = 0;
            int proceduralDontSaveMeshCount = 0;
#if UNITY_6000_4_OR_NEWER
            var allLines = UnityEngine.Object.FindObjectsByType<LineRenderer>(FindObjectsInactive.Exclude);
            var allMeshRenderers = UnityEngine.Object.FindObjectsByType<MeshRenderer>(FindObjectsInactive.Exclude);
#else
            var allLines = UnityEngine.Object.FindObjectsByType<LineRenderer>(FindObjectsInactive.Exclude, FindObjectsSortMode.None);
            var allMeshRenderers = UnityEngine.Object.FindObjectsByType<MeshRenderer>(FindObjectsInactive.Exclude, FindObjectsSortMode.None);
#endif
            for (int i = 0; i < allLines.Length; i++)
            {
                LineRenderer lr = allLines[i];
                if (lr == null || !lr.enabled || !lr.gameObject.activeInHierarchy || lr.positionCount < 8) continue;
                string ln = lr.gameObject.name;
                if (ln.IndexOf("Line", StringComparison.OrdinalIgnoreCase) >= 0
                    || ln.IndexOf("Circle", StringComparison.OrdinalIgnoreCase) >= 0
                    || ln.IndexOf("Ring", StringComparison.OrdinalIgnoreCase) >= 0)
                    activeOverlayLineCount++;
            }
            for (int i = 0; i < allMeshRenderers.Length; i++)
            {
                MeshRenderer mr = allMeshRenderers[i];
                if (mr == null || !mr.enabled || !mr.gameObject.activeInHierarchy) continue;
                var mf = mr.GetComponent<MeshFilter>();
                if (mf == null || mf.sharedMesh == null || (mf.sharedMesh.hideFlags & HideFlags.DontSave) == 0) continue;
                var mat = mr.sharedMaterial;
                string matName = mat != null && !string.IsNullOrEmpty(mat.name) ? mat.name : "<none>";
                if (matName.StartsWith("Mat_Hull_", StringComparison.Ordinal)
                    || matName.StartsWith("Mat_Mech_", StringComparison.Ordinal)
                    || matName.StartsWith("Trim_", StringComparison.Ordinal))
                {
                    proceduralTrimMeshCount++;
                }

                if (mr.GetComponent<CanvasRenderer>() != null) continue;
#if LOCALPILOT_UGUI
                if (mr.GetComponent<TMP_Text>() != null || mr.GetComponent<TMP_SubMesh>() != null) continue;
#endif
                string objName = mr.gameObject.name;
                string objPath = BuildHierarchyPath(mr.transform);
                bool isBenign = objName.IndexOf("TMP", StringComparison.OrdinalIgnoreCase) >= 0
                    || objName.IndexOf("TextMeshPro", StringComparison.OrdinalIgnoreCase) >= 0
                    || objName.IndexOf("ProBuilder", StringComparison.OrdinalIgnoreCase) >= 0
                    || objPath.IndexOf("TextMeshPro", StringComparison.OrdinalIgnoreCase) >= 0
                    || objPath.IndexOf("ProBuilder", StringComparison.OrdinalIgnoreCase) >= 0;
                if (!isBenign && allowedProcedural.Count > 0)
                {
                    for (int a = 0; a < allowedProcedural.Count; a++)
                    {
                        string tok = allowedProcedural[a];
                        if (objName.IndexOf(tok, StringComparison.OrdinalIgnoreCase) >= 0
                            || objPath.IndexOf(tok, StringComparison.OrdinalIgnoreCase) >= 0
                            || matName.IndexOf(tok, StringComparison.OrdinalIgnoreCase) >= 0)
                        {
                            isBenign = true;
                            break;
                        }
                    }
                }
                if (!isBenign)
                {
                    proceduralDontSaveMeshCount++;
                    if (proceduralDontSaveMeshes.Count < 16)
                        proceduralDontSaveMeshes.Add((objName, objPath, matName));
                }
            }

            int total = outOfBounds.Count + truncatedText.Count + overlaps.Count + textHygiene.Count
                + textOverflows.Count + textOverlaps.Count + maskedClipped.Count
                + proceduralTrimMeshCount + proceduralDontSaveMeshCount;
            w.BeginObject();
            w.WriteKeyInt("screenWidth", sw, false);
            w.WriteKeyInt("screenHeight", sh, true);
            w.WriteKeyInt("elementCount", elements.Count, true);
            w.WriteKeyInt("totalViolations", total, true);

            w.Comma();
            w.WriteKey("outOfBounds");
            w.BeginArray();
            for (int i = 0; i < outOfBounds.Count; i++)
            {
                if (i > 0) w.Comma();
                var item = outOfBounds[i];
                w.BeginObject();
                w.WriteKeyString("name", item.name, false);
                w.WriteKeyString("path", item.path, true);
                w.WriteKeyNumber("minX", item.minX, true, 1);
                w.WriteKeyNumber("minY", item.minY, true, 1);
                w.WriteKeyNumber("maxX", item.maxX, true, 1);
                w.WriteKeyNumber("maxY", item.maxY, true, 1);
                w.EndObject();
            }
            w.EndArray();

            w.Comma();
            w.WriteKey("truncatedText");
            w.BeginArray();
            for (int i = 0; i < truncatedText.Count; i++)
            {
                if (i > 0) w.Comma();
                var item = truncatedText[i];
                w.BeginObject();
                w.WriteKeyString("name", item.name, false);
                w.WriteKeyString("path", item.path, true);
                w.WriteKeyString("text", item.text, true);
                w.EndObject();
            }
            w.EndArray();

            w.Comma();
            w.WriteKey("overlaps");
            w.BeginArray();
            for (int i = 0; i < overlaps.Count; i++)
            {
                if (i > 0) w.Comma();
                var item = overlaps[i];
                w.BeginObject();
                w.WriteKeyString("a", item.a, false);
                w.WriteKeyString("b", item.b, true);
                w.WriteKeyNumber("ratio", item.ratio, true, 3);
                w.EndObject();
            }
            w.EndArray();

            w.Comma();
            w.WriteKey("textHygiene");
            w.BeginArray();
            for (int i = 0; i < textHygiene.Count; i++)
            {
                if (i > 0) w.Comma();
                var item = textHygiene[i];
                w.BeginObject();
                w.WriteKeyString("name", item.name, false);
                w.WriteKeyString("path", item.path, true);
                w.WriteKeyString("text", item.text, true);
                w.WriteKeyString("token", item.token, true);
                w.EndObject();
            }
            w.EndArray();

            w.Comma();
            w.WriteKey("textOverflows");
            w.BeginArray();
            for (int i = 0; i < textOverflows.Count; i++)
            {
                if (i > 0) w.Comma();
                var item = textOverflows[i];
                w.BeginObject();
                w.WriteKeyString("name", item.name, false);
                w.WriteKeyString("path", item.path, true);
                w.WriteKeyString("text", item.text, true);
                w.WriteKeyNumber("overflowPxX", item.overflowX, true, 1);
                w.WriteKeyNumber("overflowPxY", item.overflowY, true, 1);
                w.WriteKeyNumber("containerWidth", item.rectW, true, 1);
                w.WriteKeyNumber("renderedWidth", item.renderedW, true, 1);
                w.EndObject();
            }
            w.EndArray();

            w.Comma();
            w.WriteKey("textOverlaps");
            w.BeginArray();
            for (int i = 0; i < textOverlaps.Count; i++)
            {
                if (i > 0) w.Comma();
                var item = textOverlaps[i];
                w.BeginObject();
                w.WriteKeyString("a", item.a, false);
                w.WriteKeyString("b", item.b, true);
                w.WriteKeyString("textA", item.textA, true);
                w.WriteKeyString("textB", item.textB, true);
                w.WriteKeyNumber("overlapPxX", item.overlapX, true, 1);
                w.WriteKeyNumber("overlapPxY", item.overlapY, true, 1);
                w.WriteKeyString("kind", item.kind, true);
                w.EndObject();
            }
            w.EndArray();

            w.Comma();
            w.WriteKey("maskedClipped");
            w.BeginArray();
            for (int i = 0; i < maskedClipped.Count; i++)
            {
                if (i > 0) w.Comma();
                var item = maskedClipped[i];
                w.BeginObject();
                w.WriteKeyString("name", item.name, false);
                w.WriteKeyString("path", item.path, true);
                w.WriteKeyString("text", item.text, true);
                w.WriteKeyNumber("clipBottomPx", item.clipBottomPx, true, 1);
                w.WriteKeyNumber("clipRightPx", item.clipRightPx, true, 1);
                w.EndObject();
            }
            w.EndArray();

            w.Comma();
            w.WriteKey("sceneHygiene");
            w.BeginObject();
            w.WriteKeyInt("activeOverlayLineCount", activeOverlayLineCount, false);
            w.WriteKeyInt("proceduralTrimMeshCount", proceduralTrimMeshCount, true);
            w.WriteKeyInt("proceduralDontSaveMeshCount", proceduralDontSaveMeshCount, true);
            w.Comma();
            w.WriteKey("proceduralDontSaveMeshes");
            w.BeginArray();
            for (int i = 0; i < proceduralDontSaveMeshes.Count; i++)
            {
                if (i > 0) w.Comma();
                var item = proceduralDontSaveMeshes[i];
                w.BeginObject();
                w.WriteKeyString("name", item.name, false);
                w.WriteKeyString("path", item.path, true);
                w.WriteKeyString("material", item.material, true);
                w.EndObject();
            }
            w.EndArray();
            w.EndObject();
            w.EndObject();
        }

        public void WriteBoundsAudit(BridgeJsonWriter w, JsonNode args)
        {
            float marginM = args.GetFloat("marginM", 0.05f);
            int maxObjects = Mathf.Clamp(args.GetInt("maxObjects", 128), 1, 512);
            var filters = new List<string>();
            if (args.TryGet("nameContains", out var nc) && nc.IsArray && nc.ArrayValue != null)
            {
                for (int i = 0; i < nc.ArrayValue.Count; i++)
                {
                    string? s = nc.ArrayValue[i].StringValue;
                    if (!string.IsNullOrEmpty(s)) filters.Add(s!);
                }
            }

            var byRoot = new Dictionary<GameObject, Bounds>();
#if UNITY_6000_4_OR_NEWER
            var renderers = UnityEngine.Object.FindObjectsByType<Renderer>(FindObjectsInactive.Exclude);
#else
            var renderers = UnityEngine.Object.FindObjectsByType<Renderer>(FindObjectsInactive.Exclude, FindObjectsSortMode.None);
#endif
            for (int i = 0; i < renderers.Length; i++)
            {
                Renderer r = renderers[i];
                if (r == null || !r.enabled || !r.gameObject.activeInHierarchy) continue;
                GameObject? matched = FindMatchedAncestor(r.transform, filters);
                if (matched == null) continue;
                if (byRoot.TryGetValue(matched, out Bounds existing))
                {
                    existing.Encapsulate(r.bounds);
                    byRoot[matched] = existing;
                }
                else if (byRoot.Count < maxObjects)
                {
                    byRoot[matched] = r.bounds;
                }
            }

            var objs = new List<(string name, float x, float z, float radius)>(byRoot.Count);
            foreach (var kv in byRoot)
            {
                Bounds b = kv.Value;
                float radius = 0.5f * Math.Max(b.size.x, b.size.z);
                if (radius < 0.05f) continue;
                objs.Add((kv.Key.name, b.center.x, b.center.z, radius));
            }

            float minClearance = float.MaxValue;
            var violations = new List<(string a, string b, float dist, float sumR, float clearance)>();
            for (int i = 0; i < objs.Count; i++)
            {
                for (int j = i + 1; j < objs.Count; j++)
                {
                    float dx = objs[i].x - objs[j].x;
                    float dz = objs[i].z - objs[j].z;
                    float dist = (float)Math.Sqrt(dx * dx + dz * dz);
                    float sumR = objs[i].radius + objs[j].radius;
                    float clearance = dist - sumR;
                    if (clearance < minClearance) minClearance = clearance;
                    if (dist < (sumR - marginM) && violations.Count < 64)
                        violations.Add((objs[i].name, objs[j].name, dist, sumR, clearance));
                }
            }

            w.BeginObject();
            w.WriteKeyInt("objectCount", objs.Count, false);
            w.WriteKeyNumber("minClearanceM", minClearance == float.MaxValue ? 0f : minClearance, true, 3);
            w.WriteKeyInt("violationCount", violations.Count, true);
            w.Comma();
            w.WriteKey("violations");
            w.BeginArray();
            for (int i = 0; i < violations.Count; i++)
            {
                if (i > 0) w.Comma();
                var v = violations[i];
                w.BeginObject();
                w.WriteKeyString("a", v.a, false);
                w.WriteKeyString("b", v.b, true);
                w.WriteKeyNumber("distM", v.dist, true, 3);
                w.WriteKeyNumber("sumRadiusM", v.sumR, true, 3);
                w.WriteKeyNumber("clearanceM", v.clearance, true, 3);
                w.EndObject();
            }
            w.EndArray();
            w.EndObject();
        }

        private static GameObject? FindMatchedAncestor(Transform t, List<string> filters)
        {
            if (filters.Count == 0)
                return t.root != null ? t.root.gameObject : t.gameObject;
            GameObject? highest = null;
            Transform? cur = t;
            while (cur != null)
            {
                string n = cur.name;
                for (int i = 0; i < filters.Count; i++)
                {
                    if (n.IndexOf(filters[i], StringComparison.OrdinalIgnoreCase) >= 0)
                    {
                        highest = cur.gameObject;
                        break;
                    }
                }
                cur = cur.parent;
            }
            return highest;
        }
    }
}
#endif
