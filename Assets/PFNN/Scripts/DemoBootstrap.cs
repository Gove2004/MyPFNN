using System;
using System.Collections.Generic;
using System.IO;
using PFNNDemo.Inference;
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
        [Tooltip("Phase bins baked in memory when the network loads, from the 4 exported expert slices. " +
                 "50 matches the reference export; more bins smooth the phase steps, fewer save memory.")]
        [Range(PfnnModelData.MinBins, PfnnModelData.MaxBins)]
        [SerializeField] private int phaseBins = PfnnModelData.DefaultBins;

        public bool UseScriptedInput;
        public PfnnInput ScriptedInput;
        public PfnnInput CurrentInput { get; private set; }

        public PfnnController Controller => _controller;
        public FollowCamera CameraRig => _cameraRig;
        public SkeletonView Skeleton => _skeleton;
        /// <summary>Available skinned avatar views, in cycle order.  Each view
        /// owns its own mapping (XN: 31 PFNN joints, Herta: 14 MMD bones).</summary>
        public AvatarView[] Avatars => _avatars;
        /// <summary>0 = debug skeleton; 1..N = Avatars[mode - 1].</summary>
        public int AvatarMode { get; private set; }
        public AvatarView CurrentAvatar =>
            _avatars != null && AvatarMode > 0 && AvatarMode <= _avatars.Length
                ? _avatars[AvatarMode - 1] : null;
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
        /// <summary>Number of phase bins actually baked for the loaded network.</summary>
        public int PhaseBins => _network != null ? _network.LoadedBins : 0;
        /// <summary>Simulation-time multiplier (0.1–10x).  Each fixed 60 Hz
        /// step is unchanged; higher values simply run more steps per rendered
        /// frame, so movement and animation speed up without retraining.</summary>
        public float MovementSpeed { get; private set; } = 1f;

        /// <summary>Skinned views tried at startup, in cycle order.  Paths and
        /// mappings live in the views themselves.</summary>
        private static readonly Type[] AvatarTypes =
        {
            typeof(XnAvatarView),
            typeof(HertaAvatarView),
        };

        private PfnnNetwork _network;
        private PfnnManifest _manifest;
        private PfnnController _controller;
        private SkeletonView _skeleton;
        private AvatarView[] _avatars = Array.Empty<AvatarView>();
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
            int bins = phaseBins > 0 ? phaseBins : _manifest.network.bins;
            bins = Mathf.Clamp(bins, PfnnModelData.MinBins, PfnnModelData.MaxBins);
            _network = PfnnNetwork.Load(networkPath, bins);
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

            var avatars = new List<AvatarView>();
            foreach (Type type in AvatarTypes)
            {
                var go = new GameObject(type.Name);
                var view = (AvatarView)go.AddComponent(type);
                GameObject prefab = Resources.Load<GameObject>(view.ResourcePath);
                if (prefab == null)
                {
                    Debug.LogWarning("[PFNN] optional avatar not found in Resources: " +
                                     view.ResourcePath);
                    Destroy(go);
                    continue;
                }
                if (view.Build(_controller, _actor.transform, prefab)) avatars.Add(view);
            }
            _avatars = avatars.ToArray();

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

        /// <summary>Switches the display: 0 = debug skeleton, 1..N =
        /// <see cref="Avatars"/>[mode - 1].  Unavailable views are rejected.
        /// The skeleton and all skinned views are mutually exclusive.</summary>
        public void SetAvatarMode(int mode)
        {
            mode = Mathf.Clamp(mode, 0, _avatars.Length);
            if (mode > 0 && !_avatars[mode - 1].Available) return;
            for (int i = 0; i < _avatars.Length; i++)
                _avatars[i].Visible = i == mode - 1;
            if (_skeleton != null) _skeleton.Visible = mode == 0;
            AvatarMode = mode;
        }

        /// <summary>Cycles the display: debug skeleton → each available avatar
        /// → skeleton.  Missing or rejected models are skipped.</summary>
        public void ToggleSkinnedAvatar()
        {
            int count = _avatars.Length;
            if (count == 0) return;
            for (int step = 1; step <= count; step++)
            {
                int next = (AvatarMode + step) % (count + 1);
                if (next == 0 || _avatars[next - 1].Available)
                {
                    SetAvatarMode(next);
                    return;
                }
            }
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
            foreach (AvatarView avatar in _avatars)
                avatar.UpdatePose(alpha, _jump.Offset);
            _trajectory.UpdateVisual();
        }

        private void OnDestroy()
        {
            _network?.Dispose();
        }
    }
}
