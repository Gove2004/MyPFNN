using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

namespace PFNNDemo
{
    /// <summary>
    /// Deterministic smoke test used for unattended verification: walks, jogs,
    /// crouches, jumps, bumps, stands, checks the R reset, captures both
    /// optional skinned characters, a bird's-eye overview and a stair-road
    /// close-up of the basin map while checking finiteness, terrain contact,
    /// boundary walls, gait coverage, jump height, phase distance, GPU/CPU
    /// agreement and screenshots.  Enabled with the -pfnnAutotest command line
    /// flag and quits with 0/1.
    /// </summary>
    public sealed class DemoAutoTest : MonoBehaviour
    {
        [Serializable]
        private sealed class Report
        {
            public string result;
            public string unityVersion;
            public float seconds;
            public float phaseCycles;
            public float distanceTravelled;
            public float maxSpeed;
            public float maxTerrainError;
            public float maxJointDistance;
            public float maxJumpHeight;
            public float simulationHz;
            public int renderHz;
            public string backend;
            public float gpuSelfTestError;
            public int mapsTested;
            public float resetDistance;
            public int boundaryWalls;
            public bool avatarAvailable;
            public int avatarBones;
            public bool hertaAvailable;
            public int hertaBones;
            public float[] gaitCoverage;
            public int screenshots;
            public string[] failures;
            public string screenshotsDirectory;
        }

        private DemoBootstrap _bootstrap;
        private float _lastPhase;
        private float _phaseTravelled;
        private float _maxSpeed;
        private float _maxTerrainError;
        private float _maxJointDistance;
        private bool _nonFinite;
        private float _elapsed;
        private Vector3 _start;
        private float _distanceAtEnd;
        private float _resetDistance;
        private readonly List<string> _failures = new List<string>();
        private readonly float[] _gaitCoverage = new float[PfnnController.StyleCount];
        private int _screenshots;
        private string _screenshotDirectory;

        public void Initialize(DemoBootstrap bootstrap)
        {
            _bootstrap = bootstrap;
            StartCoroutine(Run());
        }

        private IEnumerator Run()
        {
            yield return new WaitUntil(() => _bootstrap != null && _bootstrap.IsReady);
            _bootstrap.SetHudVisible(false);
            Screen.SetResolution(1280, 720, FullScreenMode.Windowed);

            PfnnController controller = _bootstrap.Controller;
            _start = controller.RootPosition;
            _lastPhase = controller.Phase;
            _screenshotDirectory = Path.Combine(
                Path.GetDirectoryName(Application.dataPath), "Screenshots");
            Directory.CreateDirectory(_screenshotDirectory);

            yield return Wait(0.5f);

            yield return Play(new PfnnInput { MoveDirection = Vector3.forward }, 1.5f);
            yield return Capture("01_walk");

            Vector3 diagonal = new Vector3(0.5f, 0f, 0.866f);
            yield return Play(new PfnnInput { MoveDirection = diagonal, Jog = true }, 1.5f);
            yield return Capture("02_jog");

            yield return Play(new PfnnInput { MoveDirection = Vector3.forward, Crouch = true }, 1f);
            yield return Capture("03_crouch");

            yield return Play(new PfnnInput
            {
                MoveDirection = Vector3.forward,
                Jump = true,
            }, 0.38f);
            yield return Capture("04_jump");
            yield return Play(new PfnnInput(), 0.9f);

            yield return Play(new PfnnInput
            {
                MoveDirection = Vector3.forward * 0.4f,
                Bump = true,
            }, 0.6f);
            yield return Capture("05_bump");

            yield return Play(new PfnnInput(), 0.9f);
            yield return Capture("06_stand");

            _distanceAtEnd = Vector3.Distance(
                new Vector3(_start.x, 0f, _start.z),
                new Vector3(controller.RootPosition.x, 0f, controller.RootPosition.z));
            _bootstrap.UseScriptedInput = false;

            // R reset: teleport back to the centre spawn and confirm it took.
            _bootstrap.ResetActor();
            yield return Wait(0.4f);
            _resetDistance = Vector3.Distance(
                new Vector3(controller.RootPosition.x, 0f, controller.RootPosition.z),
                new Vector3(_bootstrap.SpawnPoint.x, 0f, _bootstrap.SpawnPoint.z));
            yield return Capture("07_reset");

            // Optional skinned character, driven by the same joint stream as the
            // debug skeleton.  Toggled on only for this capture.
            if (_bootstrap.AvatarAvailable)
            {
                bool trajectory = _bootstrap.TrajectoryVisual.Visible;
                _bootstrap.TrajectoryVisual.Visible = false;
                _bootstrap.SetSkinnedAvatar(true);
                yield return Play(new PfnnInput(), 0.5f);
                yield return Capture("07b_avatar");

                Camera avatarCamera = Camera.main;
                FollowCamera avatarRig = _bootstrap.CameraRig;
                if (avatarCamera != null)
                {
                    if (avatarRig != null) avatarRig.enabled = false;
                    Vector3 root = _bootstrap.Controller.RootPosition;
                    float yaw = _bootstrap.Controller.GetInterpolatedYaw(1f) * Mathf.Rad2Deg;
                    Quaternion facing = Quaternion.Euler(0f, yaw, 0f);
                    avatarCamera.transform.position =
                        root + facing * new Vector3(0f, 0f, 2.4f) + Vector3.up * 1.05f;
                    avatarCamera.transform.LookAt(root + Vector3.up * 0.78f);
                    yield return Capture("07c_avatar_front");
                    if (avatarRig != null) avatarRig.enabled = true;
                }
                _bootstrap.SetSkinnedAvatar(false);
                _bootstrap.TrajectoryVisual.Visible = trajectory;
            }

            // Optional MMD character, retargeted onto the MMD deform bones.
            // Walked while visible so the leg chain shows up in the capture, then
            // a close front shot for the face cards and hat materials.
            if (_bootstrap.HertaAvailable)
            {
                bool trajectory = _bootstrap.TrajectoryVisual.Visible;
                _bootstrap.TrajectoryVisual.Visible = false;
                _bootstrap.SetHerta(true);
                yield return Play(new PfnnInput { MoveDirection = Vector3.forward }, 0.9f);
                yield return Capture("07d_herta");

                Camera hertaCamera = Camera.main;
                FollowCamera hertaRig = _bootstrap.CameraRig;
                if (hertaCamera != null)
                {
                    if (hertaRig != null) hertaRig.enabled = false;
                    Vector3 root = _bootstrap.Controller.RootPosition;
                    float yaw = _bootstrap.Controller.GetInterpolatedYaw(1f) * Mathf.Rad2Deg;
                    Quaternion facing = Quaternion.Euler(0f, yaw, 0f);
                    hertaCamera.transform.position =
                        root + facing * new Vector3(0f, 0f, 2.1f) + Vector3.up * 0.95f;
                    hertaCamera.transform.LookAt(root + Vector3.up * 0.72f);
                    yield return Capture("07e_herta_front");
                    if (hertaRig != null) hertaRig.enabled = true;
                }
                _bootstrap.SetHerta(false);
                _bootstrap.TrajectoryVisual.Visible = trajectory;
            }

            // Bird's-eye capture of the whole basin: high west/north/south
            // rim, low central/east village, terraced SW road, fog off.
            Camera camera = Camera.main;
            FollowCamera rig = _bootstrap.CameraRig;
            if (camera != null)
            {
                if (rig != null) rig.enabled = false;
                bool fog = RenderSettings.fog;
                RenderSettings.fog = false;
                camera.farClipPlane = 80f;
                camera.transform.SetPositionAndRotation(
                    new Vector3(0f, 24f, -17f), Quaternion.Euler(55f, 0f, 0f));
                yield return Capture("08_overview");
                RenderSettings.fog = fog;
                if (rig != null) rig.enabled = true;
            }

            // Capture the UGUI overlay in both languages (kept hidden for the
            // gameplay screenshots so the skeleton and terrain stay readable).
            _bootstrap.SetHudVisible(true);
            _bootstrap.SetLanguage(DemoHud.LanguageChinese);
            yield return Wait(0.45f);
            yield return Capture("09_hud_zh");
            _bootstrap.SetLanguage(DemoHud.LanguageEnglish);
            yield return Wait(0.45f);
            yield return Capture("10_hud_en");
            _bootstrap.SetHudVisible(false);

            // Close-up of the terraced mountain road so the step density can
            // be inspected without a manual camera pass.
            if (camera != null)
            {
                if (rig != null) rig.enabled = false;
                bool fog = RenderSettings.fog;
                RenderSettings.fog = false;
                camera.transform.SetPositionAndRotation(
                    new Vector3(10.5f, 4.5f, -13.5f), Quaternion.identity);
                camera.transform.LookAt(new Vector3(-2f, 1.6f, -9.9f));
                yield return Capture("11_stairs");
                RenderSettings.fog = fog;
                if (rig != null) rig.enabled = true;
            }

            int mapsTested = 1;
            int boundaryWalls = CountBoundaryWalls();
            if (boundaryWalls < 4)
                _failures.Add($"boundary walls {boundaryWalls}/4");

            Report report = BuildReport(controller, mapsTested, boundaryWalls);
            string json = JsonUtility.ToJson(report, true);
            File.WriteAllText(Path.Combine(_screenshotDirectory, "autotest_report.json"), json);
            Debug.Log("[AUTOTEST] " + report.result + "\n" + json);

            yield return new WaitForSecondsRealtime(0.4f);
            Application.Quit(report.result == "PASS" ? 0 : 1);
        }

        private IEnumerator Play(PfnnInput input, float duration)
        {
            _bootstrap.UseScriptedInput = true;
            _bootstrap.ScriptedInput = input;
            float time = 0f;
            while (time < duration)
            {
                Track();
                time += Time.deltaTime;
                yield return null;
            }
        }

        private IEnumerator Wait(float duration)
        {
            _bootstrap.UseScriptedInput = true;
            _bootstrap.ScriptedInput = new PfnnInput();
            float time = 0f;
            while (time < duration)
            {
                Track();
                time += Time.deltaTime;
                yield return null;
            }
        }

        private void Track()
        {
            PfnnController controller = _bootstrap.Controller;
            _elapsed += Time.deltaTime;

            float phase = controller.Phase;
            _phaseTravelled += Mathf.Repeat(phase - _lastPhase, 1f);
            _lastPhase = phase;

            _maxSpeed = Mathf.Max(_maxSpeed, controller.Speed);
            _maxTerrainError = Mathf.Max(_maxTerrainError,
                Mathf.Abs(controller.RootPosition.y - controller.SampleHeight(controller.RootPosition)));

            for (int i = 0; i < PfnnController.StyleCount; i++)
                _gaitCoverage[i] = Mathf.Max(_gaitCoverage[i], controller.Styles[i]);

            for (int i = 0; i < PfnnController.JointCount; i++)
            {
                Vector3 p = controller.Positions[i];
                if (!IsFinite(p) || !IsFinite(controller.Velocities[i]))
                {
                    _nonFinite = true;
                    continue;
                }
                _maxJointDistance = Mathf.Max(_maxJointDistance,
                    Vector3.Distance(new Vector3(p.x, 0f, p.z),
                                     new Vector3(controller.RootPosition.x, 0f,
                                                 controller.RootPosition.z)));
            }
        }

        private static bool IsFinite(Vector3 v)
        {
            return float.IsFinite(v.x) && float.IsFinite(v.y) && float.IsFinite(v.z);
        }

        private IEnumerator Capture(string name)
        {
            yield return new WaitForEndOfFrame();
            string path = Path.Combine(_screenshotDirectory, name + ".png");
            ScreenCapture.CaptureScreenshot(path);
            _screenshots++;
            yield return new WaitForEndOfFrame();
            yield return null;
        }

        private Report BuildReport(PfnnController controller, int mapsTested,
                                   int boundaryWalls)
        {
            // 11 base shots plus two per available skinned character.
            int expectedShots = 11
                + (_bootstrap.AvatarAvailable ? 2 : 0)
                + (_bootstrap.HertaAvailable ? 2 : 0);

            if (_nonFinite) _failures.Add("non-finite joint state");
            if (!float.IsFinite(controller.Phase)) _failures.Add("phase is not finite");
            if (_phaseTravelled < 2.0f) _failures.Add($"phase advanced only {_phaseTravelled:F2} cycles");
            if (_distanceAtEnd < 3.5f) _failures.Add($"travelled only {_distanceAtEnd:F2} m");
            if (_maxSpeed < 1.0f) _failures.Add($"max speed only {_maxSpeed:F2} m/s");
            if (_maxTerrainError > 0.15f) _failures.Add($"terrain error {_maxTerrainError:F3} m");
            if (_maxJointDistance > 8f) _failures.Add($"joint drifted {_maxJointDistance:F2} m");
            if (_screenshots < expectedShots)
                _failures.Add($"captured only {_screenshots} of {expectedShots} screenshots");
            if (!_bootstrap.AvatarAvailable) _failures.Add("skinned avatar unavailable");
            else if (_bootstrap.Avatar.BoneCount != PfnnController.JointCount)
                _failures.Add($"skinned avatar has {_bootstrap.Avatar.BoneCount} bones");
            if (!_bootstrap.HertaAvailable) _failures.Add("Herta avatar unavailable");
            else if (_bootstrap.HertaBoneCount < 12)
                _failures.Add($"Herta avatar has {_bootstrap.HertaBoneCount} bones");
            if (_bootstrap.MaxJumpHeight < 0.30f)
                _failures.Add($"jump height only {_bootstrap.MaxJumpHeight:F2} m");
            if (_resetDistance > 0.75f)
                _failures.Add($"R reset left the actor {_resetDistance:F2} m from spawn");
            if (mapsTested < 1) _failures.Add($"maps tested {mapsTested}/1");
            for (int i = 0; i < PfnnController.StyleCount; i++)
                if (_gaitCoverage[i] < 0.5f)
                    _failures.Add($"gait {i} peak {_gaitCoverage[i]:F2}");

            if (_bootstrap.Network == null || !_bootstrap.Network.GpuAvailable)
                _failures.Add("GPU backend unavailable");
            else if (!_bootstrap.Network.UseGpu)
                _failures.Add("GPU backend not active");
            else if (_bootstrap.Network.GpuSelfTestError > 2e-3f)
                _failures.Add($"GPU self-test diff {_bootstrap.Network.GpuSelfTestError:E2}");

            return new Report
            {
                result = _failures.Count == 0 ? "PASS" : "FAIL",
                unityVersion = Application.unityVersion,
                seconds = _elapsed,
                phaseCycles = _phaseTravelled,
                distanceTravelled = _distanceAtEnd,
                maxSpeed = _maxSpeed,
                maxTerrainError = _maxTerrainError,
                maxJointDistance = _maxJointDistance,
                maxJumpHeight = _bootstrap.MaxJumpHeight,
                simulationHz = PfnnController.SimulationHz,
                renderHz = _bootstrap.RenderHz,
                backend = _bootstrap.Network != null ? _bootstrap.Network.BackendName : "none",
                gpuSelfTestError = _bootstrap.Network != null ? _bootstrap.Network.GpuSelfTestError : -1f,
                mapsTested = mapsTested,
                resetDistance = _resetDistance,
                boundaryWalls = boundaryWalls,
                avatarAvailable = _bootstrap.AvatarAvailable,
                avatarBones = _bootstrap.Avatar != null ? _bootstrap.Avatar.BoneCount : 0,
                hertaAvailable = _bootstrap.HertaAvailable,
                hertaBones = _bootstrap.HertaBoneCount,
                gaitCoverage = _gaitCoverage,
                screenshots = _screenshots,
                failures = _failures.ToArray(),
                screenshotsDirectory = _screenshotDirectory,
            };
        }

        /// <summary>Confirms the four invisible boundary walls exist at the
        /// map edge, so the player cannot leave the basin.</summary>
        private static int CountBoundaryWalls()
        {
            Vector3[] points =
            {
                new Vector3(0f, 5f, -12.45f),
                new Vector3(0f, 5f, 12.45f),
                new Vector3(-12.45f, 5f, 0f),
                new Vector3(12.45f, 5f, 0f),
            };
            int found = 0;
            foreach (Vector3 point in points)
            {
                Collider[] hits = Physics.OverlapBox(point, Vector3.one * 0.6f,
                    Quaternion.identity, ~0, QueryTriggerInteraction.Ignore);
                foreach (Collider hit in hits)
                {
                    if (hit != null && hit.name == "Air Wall")
                    {
                        found++;
                        break;
                    }
                }
            }
            return found;
        }
    }
}
