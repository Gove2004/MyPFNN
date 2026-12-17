using System.Collections.Generic;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem;
using UnityEngine.InputSystem.UI;
using UnityEngine.UI;

namespace PFNNDemo
{
    /// <summary>
    /// Runtime UGUI overlay (Canvas + EventSystem, no scene prefab needed):
    /// telemetry, gait mix, render-frame-rate slider, GPU/CPU switch and a
    /// Chinese/English language toggle.  Gaits are driven only by
    /// WASD/Space/Shift/Ctrl; there are no manual gait triggers and only one
    /// world map exists.
    /// The canvas uses a 1280x720 reference so UGUI text renders at native
    /// pixel size instead of being downscaled.  F1 hides the canvas.
    /// </summary>
    public sealed class DemoHud : MonoBehaviour
    {
        // The layout below is authored in the old 1600x900 design space; at the
        // 1280x720 reference every geometry value is multiplied by this factor
        // so the panel keeps its proportions while fonts render 1:1.
        private const float LayoutScale = 0.8f;

        public const int LanguageChinese = 0;
        public const int LanguageEnglish = 1;

        private DemoBootstrap _bootstrap;
        private PfnnController _controller;
        private PfnnNetwork _network;
        private Canvas _canvas;
        private Font _font;
        private GameObject _canvasObject;

        private Text _phaseText, _speedText, _backendText, _posText, _airText;
        private Text _backendButtonText, _languageButtonText, _hzLabel, _hzValueText, _statusText;
        private Text _avatarButtonText;
        private Button _avatarButton;
        private Text _moveLabel, _moveValueText;
        private Text[] _styleLabels = new Text[PfnnController.StyleCount];
        private Text[] _styleValues = new Text[PfnnController.StyleCount];
        private RectTransform[] _styleFills = new RectTransform[PfnnController.StyleCount];
        private Text _controls1, _controls2, _controls3;
        private Text _settingsTitle, _inputHint;

        private bool _visible = true;
        private int _language;
        private float _fps = 60f;

        private static readonly string[] StyleNamesZh =
            { "站立", "行走", "慢跑", "蹲伏", "跳跃", "碰撞" };
        private static readonly string[] StyleNamesEn =
            { "Stand", "Walk", "Jog", "Crouch", "Jump", "Bump" };

        private static readonly Color PanelColor = new Color(0.045f, 0.065f, 0.10f, 0.82f);
        private static readonly Color RowColor = new Color(0.12f, 0.16f, 0.22f, 1f);
        private static readonly Color AccentColor = new Color(0.24f, 0.58f, 0.92f, 1f);
        private static readonly Color ButtonColor = new Color(0.15f, 0.21f, 0.30f, 1f);
        private static readonly Color TextColor = new Color(0.86f, 0.90f, 0.96f, 1f);
        private static readonly Color DimColor = new Color(0.62f, 0.69f, 0.79f, 1f);

        private static readonly Color[] StyleColors =
        {
            new Color(0.75f, 0.78f, 0.82f),
            new Color(0.30f, 0.65f, 1.00f),
            new Color(0.20f, 0.90f, 0.90f),
            new Color(0.35f, 0.85f, 0.45f),
            new Color(1.00f, 0.60f, 0.20f),
            new Color(0.95f, 0.30f, 0.35f),
        };

        public bool Visible
        {
            get => _visible;
            set { _visible = value; if (_canvasObject != null) _canvasObject.SetActive(value); }
        }

        public int Language => _language;

        public void Initialize(DemoBootstrap bootstrap, PfnnController controller,
                               PfnnNetwork network)
        {
            _bootstrap = bootstrap;
            _controller = controller;
            _network = network;
            _language = PlayerPrefs.GetInt("pfnn.language",
                Application.systemLanguage == SystemLanguage.ChineseSimplified ||
                Application.systemLanguage == SystemLanguage.ChineseTraditional
                    ? LanguageChinese : LanguageEnglish);

            _font = Font.CreateDynamicFontFromOSFont(new[]
            {
                "Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC",
                "Hiragino Sans GB", "Noto Sans CJK SC", "Arial",
            }, 16);
            if (_font == null) _font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");

            BuildCanvas();
            BuildLeftPanel();
            BuildSettingsPanel();
            BuildControlsPanel();
            RefreshLanguage();
            Visible = _visible;
        }

        private void BuildCanvas()
        {
            _canvasObject = new GameObject("PFNN HUD", typeof(RectTransform),
                                           typeof(Canvas), typeof(CanvasScaler),
                                           typeof(GraphicRaycaster));
            _canvasObject.transform.SetParent(transform, false);
            _canvas = _canvasObject.GetComponent<Canvas>();
            _canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            _canvas.sortingOrder = 10;
            _canvas.pixelPerfect = true;

            var scaler = _canvasObject.GetComponent<CanvasScaler>();
            scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
            scaler.referenceResolution = new Vector2(1280f, 720f);
            scaler.screenMatchMode = CanvasScaler.ScreenMatchMode.MatchWidthOrHeight;
            scaler.matchWidthOrHeight = 0.5f;

            if (EventSystem.current == null)
            {
                var eventSystem = new GameObject("EventSystem",
                    typeof(EventSystem), typeof(InputSystemUIInputModule));
                eventSystem.transform.SetParent(transform, false);
                var module = eventSystem.GetComponent<InputSystemUIInputModule>();
                module.AssignDefaultActions();
            }
        }

        private RectTransform MakePanel(string name, Vector2 anchor, Vector2 pivot,
                                        Vector2 position, Vector2 size, Color color)
        {
            var go = new GameObject(name, typeof(RectTransform), typeof(Image));
            var rect = go.GetComponent<RectTransform>();
            rect.SetParent(_canvasObject.transform, false);
            rect.anchorMin = anchor;
            rect.anchorMax = anchor;
            rect.pivot = pivot;
            rect.anchoredPosition = position * LayoutScale;
            rect.sizeDelta = size * LayoutScale;
            var image = go.GetComponent<Image>();
            image.color = color;
            image.raycastTarget = color.a > 0.01f;
            return rect;
        }

        private RectTransform MakeRect(Transform parent, string name, float x, float y,
                                       float width, float height)
        {
            var go = new GameObject(name, typeof(RectTransform));
            var rect = go.GetComponent<RectTransform>();
            rect.SetParent(parent, false);
            rect.anchorMin = new Vector2(0f, 1f);
            rect.anchorMax = new Vector2(0f, 1f);
            rect.pivot = new Vector2(0f, 1f);
            rect.anchoredPosition = new Vector2(x, y) * LayoutScale;
            rect.sizeDelta = new Vector2(width, height) * LayoutScale;
            return rect;
        }

        private Text MakeText(Transform parent, string name, float x, float y,
                              float width, float height, int size, Color color,
                              TextAnchor alignment = TextAnchor.MiddleLeft)
        {
            var go = new GameObject(name, typeof(RectTransform), typeof(Text));
            var rect = go.GetComponent<RectTransform>();
            rect.SetParent(parent, false);
            rect.anchorMin = new Vector2(0f, 1f);
            rect.anchorMax = new Vector2(0f, 1f);
            rect.pivot = new Vector2(0f, 1f);
            rect.anchoredPosition = new Vector2(x, y) * LayoutScale;
            rect.sizeDelta = new Vector2(width, height) * LayoutScale;
            var text = go.GetComponent<Text>();
            text.font = _font;
            // With the 1280x720 reference every canvas unit maps to one screen
            // pixel, so 12 units is a true native 12 px glyph instead of 9.6 px.
            text.fontSize = Mathf.RoundToInt(size * 1.08f);
            text.color = color;
            text.alignment = alignment;
            text.raycastTarget = false;
            text.horizontalOverflow = HorizontalWrapMode.Wrap;
            text.verticalOverflow = VerticalWrapMode.Overflow;
            text.supportRichText = false;
            return text;
        }

        private Button MakeButton(Transform parent, string name, float x, float y,
                                  float width, float height, string label,
                                  UnityEngine.Events.UnityAction action)
        {
            var go = new GameObject(name, typeof(RectTransform), typeof(Image), typeof(Button));
            var rect = go.GetComponent<RectTransform>();
            rect.SetParent(parent, false);
            rect.anchorMin = new Vector2(0f, 1f);
            rect.anchorMax = new Vector2(0f, 1f);
            rect.pivot = new Vector2(0f, 1f);
            rect.anchoredPosition = new Vector2(x, y) * LayoutScale;
            rect.sizeDelta = new Vector2(width, height) * LayoutScale;

            var image = go.GetComponent<Image>();
            image.color = ButtonColor;
            var button = go.GetComponent<Button>();
            button.targetGraphic = image;
            var colors = button.colors;
            colors.normalColor = Color.white;
            colors.highlightedColor = new Color(1.18f, 1.18f, 1.18f, 1f);
            colors.pressedColor = new Color(0.78f, 0.86f, 1f, 1f);
            colors.selectedColor = Color.white;
            button.colors = colors;
            button.onClick.AddListener(action);

            Text text = MakeText(go.transform, "Label", 0f, 0f, width, height, 12,
                                 TextColor, TextAnchor.MiddleCenter);
            text.text = label;
            text.horizontalOverflow = HorizontalWrapMode.Overflow;
            return button;
        }

        private void BuildLeftPanel()
        {
            RectTransform panel = MakePanel("Telemetry", new Vector2(0f, 1f),
                new Vector2(0f, 1f), new Vector2(16f, -16f), new Vector2(342f, 332f),
                PanelColor);

            Text title = MakeText(panel, "Title", 14f, -10f, 312f, 24f, 18, TextColor);
            title.text = "MyPFNN";
            title.fontStyle = FontStyle.Bold;
            Text subtitle = MakeText(panel, "Subtitle", 14f, -34f, 312f, 18f, 11, DimColor);
            subtitle.text = "phase-functioned neural network";

            _phaseText = MakeText(panel, "Phase", 14f, -58f, 314f, 18f, 12, TextColor);
            _speedText = MakeText(panel, "Speed", 14f, -78f, 314f, 18f, 12, TextColor);
            _backendText = MakeText(panel, "Backend", 14f, -98f, 314f, 18f, 11, DimColor);
            _posText = MakeText(panel, "Pos", 14f, -118f, 314f, 18f, 11, DimColor);
            _airText = MakeText(panel, "Air", 14f, -138f, 314f, 18f, 11, DimColor);

            for (int i = 0; i < PfnnController.StyleCount; i++)
            {
                float rowY = -164f - i * 22f;
                _styleLabels[i] = MakeText(panel, "Style" + i, 14f, rowY, 64f, 18f, 11, DimColor);
                RectTransform bg = MakeRect(panel, "Bar" + i, 80f, rowY - 4f, 164f, 10f);
                var bgImage = bg.gameObject.AddComponent<Image>();
                bgImage.color = RowColor;
                bgImage.raycastTarget = false;

                RectTransform fill = MakeStretch(bg, "Fill");
                var fillImage = fill.gameObject.AddComponent<Image>();
                fillImage.color = StyleColors[i];
                fillImage.raycastTarget = false;
                _styleFills[i] = fill;

                _styleValues[i] = MakeText(panel, "Value" + i, 252f, rowY, 36f, 18f, 10, DimColor);
            }
        }

        private void BuildSettingsPanel()
        {
            RectTransform panel = MakePanel("Settings", new Vector2(1f, 1f),
                new Vector2(1f, 1f), new Vector2(-16f, -16f), new Vector2(306f, 352f),
                PanelColor);

            _settingsTitle = MakeText(panel, "Title", 14f, -10f, 278f, 24f, 17, TextColor);
            _settingsTitle.fontStyle = FontStyle.Bold;

            Button backend = MakeButton(panel, "BackendButton", 14f, -42f, 278f, 30f,
                                        "GPU", () =>
                                        {
                                            _bootstrap.ToggleBackend();
                                            RefreshDynamicLabels();
                                        });
            _backendButtonText = backend.GetComponentInChildren<Text>();

            _avatarButton = MakeButton(panel, "AvatarButton", 14f, -78f, 278f, 30f,
                                       "Avatar", () =>
                                       {
                                           _bootstrap.ToggleSkinnedAvatar();
                                           RefreshDynamicLabels();
                                       });
            _avatarButtonText = _avatarButton.GetComponentInChildren<Text>();

            Button language = MakeButton(panel, "LanguageButton", 14f, -114f, 278f, 30f,
                                         "中文 / English", () =>
                                         {
                                             SetLanguage(_language == LanguageChinese
                                                 ? LanguageEnglish : LanguageChinese);
                                         });
            _languageButtonText = language.GetComponentInChildren<Text>();

            _moveLabel = MakeText(panel, "MoveLabel", 14f, -152f, 278f, 18f, 12, DimColor);
            _moveLabel.text = "Move speed";

            RectTransform speedRoot = MakeRect(panel, "SpeedSlider", 14f, -176f, 278f, 18f);
            Slider speedSlider = BuildSlider(speedRoot, 0f, 1f,
                TFromSpeed(_bootstrap.MovementSpeed), false);
            speedSlider.onValueChanged.AddListener(value =>
            {
                _bootstrap.SetMovementSpeed(SpeedFromT(value));
                RefreshDynamicLabels();
            });

            _moveValueText = MakeText(panel, "MoveValue", 14f, -198f, 278f, 18f, 11, DimColor);

            _hzLabel = MakeText(panel, "HzLabel", 14f, -222f, 278f, 18f, 12, DimColor);
            _hzLabel.text = "Render rate";

            RectTransform sliderRoot = MakeRect(panel, "HzSlider", 14f, -246f, 278f, 18f);
            Slider slider = BuildSlider(sliderRoot, 30f, 120f, _bootstrap.RenderHz);
            slider.onValueChanged.AddListener(value =>
            {
                _bootstrap.SetRenderHz(value);
                RefreshDynamicLabels();
            });

            _hzValueText = MakeText(panel, "HzValue", 14f, -268f, 278f, 18f, 11, DimColor);

            _inputHint = MakeText(panel, "InputHint", 14f, -294f, 278f, 46f, 10, DimColor);
            _inputHint.horizontalOverflow = HorizontalWrapMode.Wrap;
            _inputHint.verticalOverflow = VerticalWrapMode.Truncate;
        }

        private void BuildControlsPanel()
        {
            RectTransform panel = MakePanel("Controls", new Vector2(0f, 0f),
                new Vector2(0f, 0f), new Vector2(16f, 16f), new Vector2(640f, 94f),
                PanelColor);
            _controls1 = MakeText(panel, "Line1", 12f, -10f, 616f, 18f, 12, TextColor);
            _controls2 = MakeText(panel, "Line2", 12f, -32f, 616f, 18f, 12, TextColor);
            _controls3 = MakeText(panel, "Line3", 12f, -56f, 616f, 18f, 10, DimColor);
            _statusText = MakeText(panel, "Status", 12f, -72f, 616f, 16f, 9, DimColor);
        }

        private static Slider BuildSlider(RectTransform root, float min, float max,
                                          float value, bool wholeNumbers = true)
        {
            Slider slider = root.gameObject.AddComponent<Slider>();
            slider.minValue = min;
            slider.maxValue = max;
            slider.wholeNumbers = wholeNumbers;

            RectTransform background = MakeStretch(root, "Background");
            var bgImage = background.gameObject.AddComponent<Image>();
            bgImage.color = new Color(0.10f, 0.13f, 0.18f, 1f);
            bgImage.raycastTarget = false;

            RectTransform fillArea = MakeStretch(root, "Fill Area");
            fillArea.offsetMin = new Vector2(2f, 6f);
            fillArea.offsetMax = new Vector2(-2f, -6f);
            RectTransform fill = MakeStretch(fillArea, "Fill");
            var fillImage = fill.gameObject.AddComponent<Image>();
            fillImage.color = AccentColor;
            fillImage.raycastTarget = false;

            RectTransform handleArea = MakeStretch(root, "Handle Slide Area");
            handleArea.offsetMin = new Vector2(6f, 0f);
            handleArea.offsetMax = new Vector2(-6f, 0f);
            RectTransform handle = MakeStretch(handleArea, "Handle");
            handle.sizeDelta = new Vector2(14f, 14f);
            var handleImage = handle.gameObject.AddComponent<Image>();
            handleImage.color = new Color(0.90f, 0.94f, 1f, 1f);

            slider.fillRect = fill;
            slider.handleRect = handle;
            slider.targetGraphic = handleImage;
            slider.direction = Slider.Direction.LeftToRight;
            slider.value = value;
            return slider;
        }

        private static RectTransform MakeStretch(RectTransform parent, string name)
        {
            var go = new GameObject(name, typeof(RectTransform));
            var rect = go.GetComponent<RectTransform>();
            rect.SetParent(parent, false);
            rect.anchorMin = Vector2.zero;
            rect.anchorMax = Vector2.one;
            rect.offsetMin = Vector2.zero;
            rect.offsetMax = Vector2.zero;
            return rect;
        }

        private static float SpeedFromT(float t)
        {
            return Mathf.Pow(10f, Mathf.Lerp(-1f, 1f, Mathf.Clamp01(t)));
        }

        private static float TFromSpeed(float speed)
        {
            return (Mathf.Log10(Mathf.Clamp(speed, 0.1f, 10f)) + 1f) * 0.5f;
        }

        private string T(string zh, string en)
        {
            return _language == LanguageChinese ? zh : en;
        }

        public void SetLanguage(int language)
        {
            _language = Mathf.Clamp(language, LanguageChinese, LanguageEnglish);
            PlayerPrefs.SetInt("pfnn.language", _language);
            PlayerPrefs.Save();
            RefreshLanguage();
        }

        private void RefreshLanguage()
        {
            if (_settingsTitle == null) return;
            _settingsTitle.text = T("设置", "Settings");
            _moveLabel.text = T("移动速度（0.1–10×）", "Move speed (0.1–10×)");
            _hzLabel.text = T("渲染帧率", "Render rate");
            _languageButtonText.text = _language == LanguageChinese
                ? "语言：中文" : "Language: English";
            _inputHint.text = T("步态：WASD / Shift / Ctrl / 空格\nR 重置位置 · V 切换蒙皮角色（骨架 / XN / 黑塔）",
                                "Gaits: WASD / Shift / Ctrl / Space\n" +
                                "R reset position · V skinned avatar (skeleton / XN / Herta)");

            for (int i = 0; i < _styleLabels.Length; i++)
                _styleLabels[i].text = _language == LanguageChinese ? StyleNamesZh[i] : StyleNamesEn[i];

            _controls1.text = T("WASD 移动 · Shift 慢跑 · Ctrl 蹲伏 · 空格 跳跃 · T 轨迹",
                                "WASD move · Shift jog · Ctrl crouch · Space jump · T trajectory");
            _controls2.text = T("鼠标右键环绕 · 滚轮缩放 · R 重置位置 · V 蒙皮 · F1 界面 · F3 语言 · F4 GPU/CPU",
                                "RMB orbit · wheel zoom · R reset · V skin · F1 HUD · F3 language · F4 GPU/CPU");
            _controls3.text = T("网络固定 60 Hz 步长；渲染滑条只改画面，速度滑条增减模拟步数",
                                "Fixed 60 Hz steps; render = FPS, speed = simulated steps");
            RefreshDynamicLabels();
        }

        private void RefreshDynamicLabels()
        {
            if (_backendButtonText == null) return;
            string backend = _network != null ? _network.BackendName : "CPU";
            _backendButtonText.text = T("推理后端", "Backend") + "  " + backend;
            _backendButtonText.color = _network != null && _network.GpuAvailable
                ? TextColor : DimColor;
            _hzValueText.text = T("渲染", "render") + $" {_bootstrap.RenderHz:F0} Hz · " +
                                T("模型", "model") + $" {PfnnController.SimulationHz:F0} Hz";
            _moveValueText.text = T("当前", "now") + $" {_bootstrap.MovementSpeed:F2}×";

            bool avatarAvailable = _bootstrap.Avatars != null && _bootstrap.Avatars.Length > 0;
            if (_avatarButton != null) _avatarButton.interactable = avatarAvailable;
            string avatarMode = _bootstrap.CurrentAvatar != null
                ? _bootstrap.CurrentAvatar.LocalizedName(_language == LanguageChinese)
                : T("关", "Off");
            _avatarButtonText.text = T("蒙皮角色", "Skinned avatar") + "  " +
                (avatarAvailable ? avatarMode : T("不可用", "N/A"));
            _avatarButtonText.color = avatarAvailable ? TextColor : DimColor;
        }

        private void Update()
        {
            Keyboard keyboard = Keyboard.current;
            if (keyboard != null && keyboard.f1Key.wasPressedThisFrame)
                Visible = !Visible;
            if (keyboard != null && keyboard.f3Key.wasPressedThisFrame)
                SetLanguage(_language == LanguageChinese ? LanguageEnglish : LanguageChinese);
            if (keyboard != null && keyboard.f4Key.wasPressedThisFrame)
                _bootstrap.ToggleBackend();

            _fps = Mathf.Lerp(_fps, 1f / Mathf.Max(1e-4f, Time.unscaledDeltaTime), 0.05f);
            if (!_visible || _controller == null || !_controller.IsInitialized) return;
            UpdateTelemetry();
        }

        private void UpdateTelemetry()
        {
            int bin = _network != null ? _network.BinForPhase(_controller.Phase) : 0;
            int bins = _network != null ? _network.LoadedBins : 0;
            _phaseText.text = T("相位", "phase") + $" {_controller.Phase:F3}   " +
                              T("区间", "bin") + $" {bin:00} / {Mathf.Max(0, bins - 1):00}";
            _speedText.text = T("速度", "speed") +
                              $" {_controller.Speed * _bootstrap.MovementSpeed:F2} m/s   " +
                              T("阻尼", "damping") + $" {_controller.Damping:F2}";
            _backendText.text = (_network != null ? _network.BackendName : "CPU") +
                                $" · {_network?.LastInferenceMilliseconds ?? 0f:F2} ms" +
                                $" · fps {_fps:F0}" +
                                $" · load {_network?.LoadMilliseconds ?? 0} ms";
            Vector3 root = _controller.RootPosition;
            _posText.text = $"pos {root.x:F1}, {root.z:F1}   " +
                            T("地形", "terrain") + $" {_controller.SampleHeight(root):F2} m";
            _airText.text = T("离地", "air") + $" {_bootstrap.VerticalOffset:F2} m   " +
                            T("最高", "max") + $" {_bootstrap.MaxJumpHeight:F2} m";
            string status = _bootstrap.StatusLine;
            _statusText.text = status != null && status.StartsWith("ERROR")
                ? status
                : T("网络就绪", "network ready") + $" · {_network.BackendName} · " +
                  $"{PfnnController.JointCount} " + T("关节", "joints");

            for (int i = 0; i < PfnnController.StyleCount; i++)
            {
                float value = Mathf.Clamp01(_controller.Styles[i]);
                _styleValues[i].text = value.ToString("F2");
                _styleFills[i].anchorMax = new Vector2(value, 1f);
            }
        }
    }
}
