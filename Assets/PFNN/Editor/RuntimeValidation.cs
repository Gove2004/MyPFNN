using System;
using System.Collections.Generic;
using System.IO;
using PFNNDemo.Inference;
using UnityEditor;
using UnityEngine;

namespace PFNNDemo.EditorTools
{
    /// <summary>
    /// Batch validation: C# inference must match the Python float64 reference
    /// for all exported cases, and terrain raycasts must match the height
    /// sampler used by the controller.  Exits with 0 on success.
    /// </summary>
    public static class RuntimeValidation
    {
        [Serializable]
        private sealed class Report
        {
            public string result;
            public string unityVersion;
            public int referenceCases;
            public double maxInferenceError;
            public int terrainSamples;
            public float maxTerrainError;
            public long networkLoadMilliseconds;
            public string[] failures;
        }

        [MenuItem("PFNN/Validate Runtime")]
        public static void Run()
        {
            int code = Validate(out string summary);
            Debug.Log("[VALIDATION] " + summary);
            if (Application.isBatchMode) EditorApplication.Exit(code);
        }

        private static int Validate(out string summary)
        {
            var failures = new List<string>();
            string folder = Path.Combine(Application.streamingAssetsPath, "PFNN");
            PfnnManifest manifest = PfnnManifestLoader.Load(
                Path.Combine(folder, "pfnn_manifest.json"));
            string runtimePath = Path.Combine(folder, "pfnn_runtime.bin");
            using var network = PfnnNetwork.Load(runtimePath, manifest.network.bins);
            List<PfnnReferenceCase> cases = PfnnReference.Load(
                Path.Combine(folder, "pfnn_reference.bin"));

            if (manifest.joints.count != 31) failures.Add("joint count != 31");
            if (manifest.joints.rest_pose_flat == null ||
                manifest.joints.rest_pose_flat.Length != 31 * 3)
            {
                failures.Add("rest pose length");
            }
            else
            {
                for (int i = 0; i < manifest.joints.rest_pose_flat.Length; i++)
                {
                    if (!float.IsFinite(manifest.joints.rest_pose_flat[i]))
                    {
                        failures.Add("non-finite rest pose");
                        break;
                    }
                }
            }

            var y = new float[PfnnNetwork.YDim];
            double maxError = 0.0;
            foreach (PfnnReferenceCase item in cases)
            {
                network.Infer(item.Input, item.Phase, y);
                for (int i = 0; i < y.Length; i++)
                {
                    double error = Math.Abs(y[i] - item.Expected[i]);
                    if (error > maxError) maxError = error;
                }
            }
            if (cases.Count < 50) failures.Add("too few reference cases");
            if (maxError > 5e-3) failures.Add($"inference error {maxError:E2}");

            int bins = network.LoadedBins;
            int binLow = network.BinForPhase(0f);
            int binHigh = network.BinForPhase(0.999f);
            int binWrap = network.BinForPhase(1f);
            if (binLow != 0 || binHigh != bins - 1 || binWrap != 0)
                failures.Add("phase bin mapping");
            if (bins != manifest.network.bins) failures.Add("bin count");

            // Confirm the load-time bin count is actually adjustable: baking
            // half as many bins must change the mapping and still run a pass.
            int half = Math.Max(PfnnModelData.MinBins, bins / 2);
            using (var shorter = PfnnNetwork.Load(runtimePath, half))
            {
                if (shorter.LoadedBins != half)
                    failures.Add($"custom bin count {shorter.LoadedBins} != {half}");
                if (shorter.BinForPhase(0.999f) != half - 1)
                    failures.Add("custom phase bin mapping");
                var yShort = new float[PfnnNetwork.YDim];
                shorter.Infer(cases[0].Input, cases[0].Phase, yShort);
                foreach (float value in yShort)
                    if (!float.IsFinite(value)) { failures.Add("custom-bin output not finite"); break; }
            }

            float terrainMaxError;
            int terrainSamples;
            ValidateTerrain(out terrainMaxError, out terrainSamples, failures);

            var report = new Report
            {
                result = failures.Count == 0 ? "PASS" : "FAIL",
                unityVersion = Application.unityVersion,
                referenceCases = cases.Count,
                maxInferenceError = maxError,
                terrainSamples = terrainSamples,
                maxTerrainError = terrainMaxError,
                networkLoadMilliseconds = network.LoadMilliseconds,
                failures = failures.ToArray(),
            };

            string projectRoot = Path.GetFullPath(Path.Combine(Application.dataPath, ".."));
            Directory.CreateDirectory(Path.Combine(projectRoot, "Build"));
            string path = Path.Combine(projectRoot, "Build", "runtime_validation.json");
            File.WriteAllText(path, JsonUtility.ToJson(report, true));

            summary = $"{report.result}  cases={cases.Count}  " +
                      $"inferenceMax={maxError:E2}  terrainMax={terrainMaxError:F4} m  " +
                      $"-> {path}";
            if (failures.Count > 0) summary += "\n  " + string.Join("\n  ", failures);
            return failures.Count == 0 ? 0 : 1;
        }

        private static void ValidateTerrain(out float maxError, out int samples,
                                            List<string> failures)
        {
            maxError = 0f;
            samples = 0;
            TerrainData data = AssetDatabase.LoadAssetAtPath<TerrainData>(
                "Assets/PFNN/Resources/WorldTerrain.asset");
            if (data == null)
            {
                failures.Add("terrain data missing");
                return;
            }

            GameObject terrainObject = Terrain.CreateTerrainGameObject(data);
            terrainObject.transform.position = new Vector3(-12.5f, 0f, -12.5f);
            Physics.SyncTransforms();

            Vector3 origin = terrainObject.transform.position;
            Vector3 size = data.size;
            for (int i = 0; i < 24; i++)
            {
                float u = 0.08f + 0.84f * ((i * 37) % 23) / 22f;
                float v = 0.08f + 0.84f * ((i * 53) % 19) / 18f;
                float x = origin.x + u * size.x;
                float z = origin.z + v * size.z;
                float expected = origin.y + data.GetInterpolatedHeight(u, v);
                if (Physics.Raycast(new Vector3(x, 1000f, z), Vector3.down,
                                    out RaycastHit hit, 2000f,
                                    ~0, QueryTriggerInteraction.Ignore))
                {
                    float error = Mathf.Abs(hit.point.y - expected);
                    if (error > maxError) maxError = error;
                    samples++;
                }
                else
                {
                    failures.Add($"terrain raycast missed at {u:F2},{v:F2}");
                }
            }

            UnityEngine.Object.DestroyImmediate(terrainObject);
            if (samples > 0 && maxError > 0.08f)
                failures.Add($"terrain height mismatch {maxError:F3} m");
        }
    }
}
