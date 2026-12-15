using System;
using System.IO;
using UnityEngine;
using UnityEngine.InputSystem;

namespace PFNNDemo
{
    [Serializable]
    public sealed class DemoMap
    {
        public string id;
        public Terrain terrain;
        public Transform obstacles;
        public Vector3 spawn;
        public float yawDegrees;
    }

    /// <summary>
    /// Scene entry point: loads the exported network + manifest, builds the
    /// terrain, skeleton, camera and UGUI HUD, then runs the controller at a
    /// user-selectable fixed rate with render interpolation.  Also owns the
    /// jump arc, gait triggers and the R reset-to-spawn shortcut.
    /// </summary>
    [DefaultExecutionOrder(-100)]
    public sealed class DemoBootstrap : MonoBehaviour
    {
        [SerializeField] private Camera viewCamera;
        [SerializeField] private Terrain sceneTerrain;
        [SerializeField] private DemoMap[] maps;
        [SerializeField] private float trajectoryCorrection = 0.75f;

        public bool UseScriptedInput;
        public PfnnInput ScriptedInput;
        public PfnnInput CurrentInput { get; private set; }

        public PfnnController Controller => _controller;
        public FollowCamera CameraRig => _cameraRig;
        public SkeletonView Skeleton => _skeleton;
        public SkinnedAvatarView Avatar => _avatar;
        public bool AvatarAvailable => _avatar != null && _avatar.Available;
        public bool AvatarVisible => _avatar != null && _avatar.Visible;
        public HertaAvatarView Herta => _herta;
        public bool HertaAvailable => _herta != null && _herta.Available;
        public bool HertaVisible => _herta != null && _herta.Visible;
        public int HertaBoneCount => _herta != null ? _herta.BoneCount : 0;
        /// <summary>0 = debug skeleton, 1 = XN, 2 = Herta (MMD retarget).</summary>
        public int AvatarMode => HertaVisible ? 2 : (AvatarVisible ? 1 : 0);
        public TrajectoryRenderer TrajectoryVisual => _trajectory;
        public PfnnNetwork Network => _network;
        public DemoMap[] Maps => maps;
        public int ActiveMapIndex { get; private set; }
        public DemoMap ActiveMap => maps != null && maps.Length > 0 ? maps[ActiveMapIndex] : null;
        public bool IsReady => _ready;
        public Vector3 SpawnPoint { get; private set; }
        public string StatusLine { get; private set; } = "loading…";
        public float VerticalOffset => _jump.Offset;
        public bool Airborne => _jump.Airborne;
        public float MaxJumpHeight => _jump.MaxHeight;
        public int RenderHz => _renderHz;
        /// <summary>Simulation-time multiplier (0.1–10x).  Each fixed 60 Hz
        /// step is unchanged; higher values simply run more steps per rendered
        /// frame, so movement and animation speed up without retraining.</summary>
        public float MovementSpeed { get; private set; } = 1f;

        private PfnnNetwork _network;
        private PfnnManifest _manifest;
        private PfnnController _controller;
        private SkeletonView _skeleton;
        private SkinnedAvatarView _avatar;
        private HertaAvatarView _herta;
        private TrajectoryRenderer _trajectory;
        private FollowCamera _cameraRig;
        private DemoHud _hud;
        private GameObject _actor;
        private float _accumulator;
        private bool _ready;
        private readonly JumpMotion _jump = new JumpMotion();
        private DemoKeyboardInput _keyboardInput;
        private bool _previousJump;

        private int _renderHz = 60;

        private void Awake()
        {
            _renderHz = Mathf.Clamp(DemoCommandLine.Int("-pfnnRenderHz", 60), 30, 120);
            MovementSpeed = Mathf.Clamp(DemoCommandLine.Float("-pfnnSpeed", 1f), 0.1f, 10f);
            Application.targetFrameRate = _renderHz;
            QualitySettings.vSyncCount = 0;

            try
            {
                EnsureMaps();
                LoadData();
                BuildActor();
                BuildCamera();
                BuildInput();
                BuildHud();
                _ready = true;
                StatusLine = $"network {_network.LoadedBins} bins · " +
                             $"{_network.BackendName} · {_manifest.joints.count} joints";
                Debug.Log("[PFNN] demo ready: " + StatusLine);
                if (_network.GpuAvailable)
                    Debug.Log($"[PFNN] GPU self-test max diff {_network.GpuSelfTestError:E2}");

                if (DemoCommandLine.HasFlag("-pfnnAutotest"))
                {
                    var test = gameObject.AddComponent<DemoAutoTest>();
                    test.Initialize(this);
                }
            }
            catch (Exception exception)
            {
                StatusLine = "ERROR: " + exception.Message;
                Debug.LogException(exception);
            }
        }

        /// <summary>Sets the simulation-time multiplier used by the fixed-step
        /// accumulator (0.1–10x).</summary>
        public void SetMovementSpeed(float speed)
        {
            MovementSpeed = Mathf.Clamp(speed, 0.1f, 10f);
        }

        private void EnsureMaps()
        {
            if (maps != null && maps.Length > 0 && maps[0].terrain != null)
            {
                sceneTerrain = maps[0].terrain;
                return;
            }

            if (sceneTerrain == null)
            {
                var terrainObject = GameObject.Find("Terrain");
                if (terrainObject != null) sceneTerrain = terrainObject.GetComponent<Terrain>();
            }
            if (sceneTerrain == null)
            {
                TerrainData data = Resources.Load<TerrainData>("WorldTerrain");
                if (data == null) data = Resources.Load<TerrainData>("Terrain");
                if (data != null)
                {
                    GameObject go = Terrain.CreateTerrainGameObject(data);
                    go.name = "Terrain";
                    go.transform.position = new Vector3(-12.5f, 0f, -12.5f);
                    sceneTerrain = go.GetComponent<Terrain>();
                }
            }

            maps = new[]
            {
                new DemoMap
                {
                    id = "world",
                    terrain = sceneTerrain,
                    spawn = new Vector3(0f, 0f, 0f),
                    yawDegrees = 0f,
                },
            };
        }

        private void LoadData()
        {
            string folder = Path.Combine(Application.streamingAssetsPath, "PFNN");
            string manifestPath = Path.Combine(folder, "pfnn_manifest.json");
            string networkPath = Path.Combine(folder, "pfnn_runtime.bin");
            if (!File.Exists(manifestPath))
                throw new FileNotFoundException("missing " + manifestPath);
            if (!File.Exists(networkPath))
                throw new FileNotFoundException("missing " + networkPath);

            _manifest = PfnnManifestLoader.Load(manifestPath);
            _network = PfnnNetwork.Load(networkPath);
            ComputeShader shader = Resources.Load<ComputeShader>("PfnnInference");
            if (shader != null) _network.AttachGpu(shader);
        }

        private void BuildActor()
        {
            DemoMap map = ActiveMap;
            if (map.terrain == null) throw new InvalidOperationException("map has no terrain");

            _controller = new PfnnController
            {
                TrajectoryCorrection = trajectoryCorrection,
            };
            SpawnPoint = map.spawn;
            _controller.Initialize(map.terrain, _network, _manifest.joints, map.spawn,
                                   map.yawDegrees * Mathf.Deg2Rad);

            _actor = new GameObject("PFNN Actor");
            _actor.transform.position = _controller.RootPosition;

            _skeleton = new GameObject("Skeleton").AddComponent<SkeletonView>();
            _skeleton.Build(_controller, _actor.transform);

            GameObject avatarPrefab = Resources.Load<GameObject>("Characters/XN/XN_Character");
            if (avatarPrefab != null)
            {
                var avatar = new GameObject("XN Avatar").AddComponent<SkinnedAvatarView>();
                _avatar = avatar.Build(_controller, _actor.transform, avatarPrefab)
                    ? avatar : null;
            }
            else
            {
                Debug.LogWarning("[PFNN] optional XN avatar not found in Resources");
            }

            GameObject hertaPrefab = Resources.Load<GameObject>("Characters/Herta/Herta");
            if (hertaPrefab != null)
            {
                var herta = new GameObject("Herta Avatar").AddComponent<HertaAvatarView>();
                _herta = herta.Build(_controller, _actor.transform, hertaPrefab)
                    ? herta : null;
            }
            else
            {
                Debug.LogWarning("[PFNN] optional Herta avatar not found in Resources");
            }

            _trajectory = new GameObject("Debug").AddComponent<TrajectoryRenderer>();
            _trajectory.Build(_controller, transform);
            _trajectory.UpdateVisual();

            ApplyMapVisibility(0);
        }

        private void BuildCamera()
        {
            if (viewCamera == null) viewCamera = Camera.main;
            if (viewCamera == null)
            {
                var go = new GameObject("Main Camera");
                go.tag = "MainCamera";
                viewCamera = go.AddComponent<Camera>();
                go.AddComponent<AudioListener>();
            }

            _cameraRig = viewCamera.GetComponent<FollowCamera>();
            if (_cameraRig == null) _cameraRig = viewCamera.gameObject.AddComponent<FollowCamera>();
            _cameraRig.Initialize(_actor.transform, _controller, ActiveMap.yawDegrees);
        }

        private void BuildInput()
        {
            _keyboardInput = new DemoKeyboardInput(_cameraRig, _controller);
        }

        private void BuildHud()
        {
            _hud = gameObject.AddComponent<DemoHud>();
            _hud.Initialize(this, _controller, _network);
        }

        public void SetHudVisible(bool visible)
        {
            if (_hud != null) _hud.Visible = visible;
        }

        public void SetLanguage(int language)
        {
            if (_hud != null) _hud.SetLanguage(language);
        }

        /// <summary>The network itself always runs at 60 Hz; this only changes
        /// the display frame rate.  At 30 Hz each frame runs two 60 Hz steps,
        /// at 120 Hz interpolation smooths between them.</summary>
        public void SetRenderHz(float hz)
        {
            int value = Mathf.Clamp(Mathf.RoundToInt(hz), 30, 120);
            if (value == _renderHz) return;
            _renderHz = value;
            Application.targetFrameRate = _renderHz;
        }

        public void ToggleBackend()
        {
            if (_network == null || !_network.GpuAvailable) return;
            _network.UseGpu = !_network.UseGpu;
        }

        /// <summary>Cycles the display: debug skeleton → XN → Herta →
        /// skeleton.  If one of the skinned models is missing its step is
        /// skipped.</summary>
        public void ToggleSkinnedAvatar()
        {
            if (!AvatarAvailable && !HertaAvailable) return;
            if (AvatarMode == 0)
            {
                if (AvatarAvailable) SetSkinnedAvatar(true);
                else SetHerta(true);
            }
            else if (AvatarMode == 1)
            {
                if (HertaAvailable) SetHerta(true);
                else SetSkinnedAvatar(false);
            }
            else
            {
                SetHerta(false);
            }
        }

        public void SetSkinnedAvatar(bool visible)
        {
            if (visible)
            {
                if (_avatar == null || !_avatar.Available) return;
                if (_herta != null) _herta.Visible = false;
            }
            else if (_avatar == null)
            {
                return;
            }

            _avatar.Visible = visible;
            if (_skeleton != null) _skeleton.Visible = !visible && !HertaVisible;
        }

        /// <summary>Swaps the Herta MMD avatar in or out.  The XN view and the
        /// debug skeleton are hidden while it is active.</summary>
        public void SetHerta(bool visible)
        {
            if (visible)
            {
                if (_herta == null || !_herta.Available) return;
                if (_avatar != null) _avatar.Visible = false;
            }
            else if (_herta == null)
            {
                return;
            }

            _herta.Visible = visible;
            if (_skeleton != null) _skeleton.Visible = !visible && !AvatarVisible;
        }

        /// <summary>Teleports the character back to the centre spawn and clears
        /// jump/bump/step state.  Bound to R and used by the autotest.</summary>
        public void ResetActor()
        {
            DemoMap map = ActiveMap;
            if (map == null || _controller == null) return;

            _controller.Reset(map.terrain, map.spawn, map.yawDegrees * Mathf.Deg2Rad);
            SpawnPoint = map.spawn;

            _jump.Reset();
            _keyboardInput?.Reset();
            _previousJump = false;
            _accumulator = 0f;

            _actor.transform.position = _controller.RootPosition;
            if (_cameraRig != null)
                _cameraRig.Initialize(_actor.transform, _controller, map.yawDegrees);
            _trajectory.UpdateVisual();
        }

        private void ApplyMapVisibility(int index)
        {
            for (int i = 0; i < maps.Length; i++)
            {
                if (maps[i].terrain != null)
                    maps[i].terrain.gameObject.SetActive(i == index);
                if (maps[i].obstacles != null)
                    maps[i].obstacles.gameObject.SetActive(i == index);
            }
            Physics.SyncTransforms();
        }

        private void Update()
        {
            if (!_ready) return;

            Keyboard keyboard = Keyboard.current;
            if (keyboard != null && keyboard.tKey.wasPressedThisFrame)
                _trajectory.Visible = !_trajectory.Visible;
            if (keyboard != null && keyboard.rKey.wasPressedThisFrame)
                ResetActor();
            if (keyboard != null && keyboard.vKey.wasPressedThisFrame)
                ToggleSkinnedAvatar();

            CurrentInput = UseScriptedInput
                ? ScriptedInput
                : _keyboardInput.Read(Time.time, MovementSpeed);
            if (CurrentInput.Jump && !_previousJump) _jump.Request();
            _previousJump = CurrentInput.Jump;

            float dt = Mathf.Min(Time.deltaTime, 0.25f);
            float stepDt = PfnnController.StepDt;
            _accumulator += dt * MovementSpeed;
            int maxSteps = Mathf.Clamp(
                Mathf.CeilToInt(0.25f * MovementSpeed / stepDt), 6, 64);
            int steps = 0;
            while (_accumulator >= stepDt && steps < maxSteps)
            {
                PfnnInput stepInput = CurrentInput;
                stepInput.Jump = stepInput.Jump || !_jump.Grounded;

                _jump.BeginStep();
                _controller.Step(stepInput);
                _jump.Integrate(stepDt);
                _accumulator -= stepDt;
                steps++;
            }
            if (_accumulator > stepDt) _accumulator = stepDt;

            float alpha = Mathf.Clamp01(_accumulator / stepDt);
            Vector3 root = _controller.GetInterpolatedRoot(alpha) + Vector3.up * _jump.Offset;
            _actor.transform.position = root;
            _actor.transform.rotation = Quaternion.Euler(
                0f, _controller.GetInterpolatedYaw(alpha) * Mathf.Rad2Deg, 0f);
            _skeleton.UpdatePose(alpha, _jump.Offset);
            if (_avatar != null) _avatar.UpdatePose(alpha, _jump.Offset);
            if (_herta != null) _herta.UpdatePose(alpha, _jump.Offset);
            _trajectory.UpdateVisual();
        }

        private void OnDestroy()
        {
            _network?.Dispose();
        }
    }
}
