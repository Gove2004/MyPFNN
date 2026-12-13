using System;
using System.IO;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using UnityEngine.SceneManagement;

namespace PFNNDemo.EditorTools
{
    /// <summary>
    /// Generates the demo scene and its supporting assets (terrain copy with
    /// a generated grass layer, URP materials, sky, lighting, obstacles) and
    /// can build the standalone player used by the autotest.
    /// </summary>
    public static class DemoBuilder
    {
        public const string ScenePath = "Assets/PFNN/Scenes/PFNN.unity";
        private const string TerrainFolder = "Assets/PFNN/Terrain";
        private const string MaterialFolder = "Assets/PFNN/Materials";
        private const string WorldTerrain = "Assets/PFNN/Resources/WorldTerrain.asset";
        private const string GrassTexturePath = TerrainFolder + "/Grass.png";
        private const string GrassLayerPath = TerrainFolder + "/Grass.terrainlayer";
        private const string RockTexturePath = TerrainFolder + "/Rock.png";
        private const string RockLayerPath = TerrainFolder + "/Rock.terrainlayer";
        private const string TerrainMaterialPath = MaterialFolder + "/Terrain.mat";
        private const string SkyMaterialPath = MaterialFolder + "/Sky.mat";
        private const string BuildingMaterialPath = MaterialFolder + "/Building.mat";
        private const string RoofMaterialPath = MaterialFolder + "/Roof.mat";

        private static readonly Vector3 WorldOrigin = new Vector3(-12.5f, 0f, -12.5f);

        [MenuItem("PFNN/Rebuild Demo Scene")]
        public static void BuildDemo()
        {
            try
            {
                EnsureFolders();
                EnsureObstacleLayer();

                TerrainData worldData = BuildWorldTerrainData();
                Material terrainMaterial = BuildTerrainMaterial();
                Material skyMaterial = BuildSkyMaterial();
                Material buildingMaterial = BuildBuildingMaterial();
                Material roofMaterial = BuildRoofMaterial();

                Scene scene = EditorSceneManager.NewScene(
                    NewSceneSetup.EmptyScene, NewSceneMode.Single);

                Terrain world = BuildTerrain(worldData, terrainMaterial,
                    "Terrain - World", WorldOrigin);
                BuildBoundary();
                Light sun = BuildLighting(skyMaterial);
                Camera camera = BuildCamera();
                BuildVolume();

                // Central low ground stays open; the house on the east pad is
                // the only obstacle besides terrain and the boundary walls.
                Transform worldObstacles = new GameObject("Obstacles").transform;
                BuildBuildings(world, worldObstacles, buildingMaterial, roofMaterial);

                BuildBootstrap(camera, new[]
                {
                    new MapSpec("world", world, worldObstacles, new Vector3(0f, 0f, 0f)),
                });

                RenderSettings.sun = sun;
                RenderSettings.skybox = skyMaterial;
                RenderSettings.ambientMode = AmbientMode.Skybox;
                RenderSettings.ambientIntensity = 1.0f;
                RenderSettings.fog = true;
                RenderSettings.fogMode = FogMode.ExponentialSquared;
                RenderSettings.fogDensity = 0.035f;
                RenderSettings.fogColor = new Color(0.56f, 0.63f, 0.72f);

                EditorSceneManager.MarkSceneDirty(scene);
                EditorSceneManager.SaveScene(scene, ScenePath);
                EditorBuildSettings.scenes = new[]
                {
                    new EditorBuildSettingsScene(ScenePath, true),
                };

                PlayerSettings.companyName = "MyPFNN";
                PlayerSettings.productName = "MyPFNN";
                PlayerSettings.defaultScreenWidth = 1280;
                PlayerSettings.defaultScreenHeight = 720;
                PlayerSettings.fullScreenMode = FullScreenMode.Windowed;
                PlayerSettings.resizableWindow = true;

                AssetDatabase.SaveAssets();
                AssetDatabase.Refresh();
                Debug.Log("[PFNN] demo scene built at " + ScenePath);
            }
            catch (Exception exception)
            {
                Debug.LogException(exception);
                if (Application.isBatchMode) EditorApplication.Exit(1);
                throw;
            }
        }

        [MenuItem("PFNN/Build Windows Player")]
        public static void BuildPlayer()
        {
            string projectRoot = Path.GetFullPath(Path.Combine(Application.dataPath, ".."));
            string outputDirectory = Path.Combine(projectRoot, "Build");
            Directory.CreateDirectory(outputDirectory);
            string executable = Path.Combine(outputDirectory, "MyPFNN.exe");

            var options = new BuildPlayerOptions
            {
                scenes = new[] { ScenePath },
                locationPathName = executable,
                target = BuildTarget.StandaloneWindows64,
                options = BuildOptions.Development,
            };
            BuildReport report = BuildPipeline.BuildPlayer(options);
            if (report.summary.result != BuildResult.Succeeded)
                throw new Exception("[PFNN] player build failed: " + report.summary.result);
            Debug.Log($"[PFNN] player built: {executable} " +
                      $"({report.summary.totalSize / (1024f * 1024f):F1} MB)");
        }

        /// <summary>Batch entry point: scene, then optional player build.</summary>
        public static void BuildAll()
        {
            BuildDemo();
            if (HasFlag("-pfnnBuildPlayer")) BuildPlayer();
            if (Application.isBatchMode) EditorApplication.Exit(0);
        }

        private static bool HasFlag(string flag)
        {
            string[] args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length; i++)
                if (string.Equals(args[i], flag, StringComparison.OrdinalIgnoreCase))
                    return true;
            return false;
        }

        private static void EnsureFolders()
        {
            EnsureFolder("Assets/PFNN");
            EnsureFolder("Assets/PFNN/Scripts");
            EnsureFolder("Assets/PFNN/Editor");
            EnsureFolder("Assets/PFNN/Scenes");
            EnsureFolder(TerrainFolder);
            EnsureFolder(MaterialFolder);
            EnsureFolder("Assets/PFNN/Resources");
        }

        private static void EnsureFolder(string path)
        {
            if (AssetDatabase.IsValidFolder(path)) return;
            string parent = Path.GetDirectoryName(path).Replace('\\', '/');
            string name = Path.GetFileName(path);
            AssetDatabase.CreateFolder(parent, name);
        }

        private static void EnsureObstacleLayer()
        {
            if (LayerMask.NameToLayer("Obstacles") >= 0) return;
            var assets = AssetDatabase.LoadAllAssetsAtPath("ProjectSettings/TagManager.asset");
            if (assets == null || assets.Length == 0) return;
            var tagManager = new SerializedObject(assets[0]);
            SerializedProperty layers = tagManager.FindProperty("layers");
            for (int i = 8; i < layers.arraySize; i++)
            {
                SerializedProperty layer = layers.GetArrayElementAtIndex(i);
                if (string.IsNullOrEmpty(layer.stringValue))
                {
                    layer.stringValue = "Obstacles";
                    tagManager.ApplyModifiedPropertiesWithoutUndo();
                    return;
                }
            }
            Debug.LogWarning("[PFNN] no free layer slot for Obstacles");
        }

        private static TerrainData BuildWorldTerrainData()
        {
            TerrainData data = AssetDatabase.LoadAssetAtPath<TerrainData>(WorldTerrain);
            if (data == null)
            {
                data = new TerrainData { name = "WorldTerrain" };
                AssetDatabase.CreateAsset(data, WorldTerrain);
            }
            const int res = 513;
            const float span = 25f;
            const float vertical = 10f;
            data.heightmapResolution = res;
            data.size = new Vector3(span, vertical, span);
            var heights = new float[res, res];
            for (int y = 0; y < res; y++)
            {
                for (int x = 0; x < res; x++)
                {
                    float wx = (x / (res - 1f) - 0.5f) * span;
                    float wz = (y / (res - 1f) - 0.5f) * span;
                    heights[y, x] = Mathf.Clamp01(WorldHeight(wx, wz) / vertical);
                }
            }
            data.SetHeights(0, 0, heights);
            ConfigureWorldTerrainData(data);
            return data;
        }

        // North rim: one high north-west peak, three saddle points, then a
        // lower north-east peak.  The heights are sampled along x at z ~ +10.
        private static readonly float[] NorthRidgeX =
        {
            -12.5f, -9f, -6f, -3f, 0f, 3f, 6f, 9f, 12.5f
        };
        private static readonly float[] NorthRidgeH =
        {
            7.8f, 9.2f, 6.4f, 5.1f, 4.7f, 4.1f, 3.3f, 2.7f, 2.2f
        };

        // West rim: the "big slope" side, high at both ends with the
        // terraced road cut into its east-facing flank.
        private static readonly float[] WestRidgeZ =
        {
            -12.5f, -9f, -5f, 0f, 5f, 9f, 12.5f
        };
        private static readonly float[] WestRidgeH =
        {
            6.4f, 7.2f, 6.2f, 5.4f, 6.6f, 8.4f, 8.9f
        };

        // South rim: high in the south-west, dropping towards the start gate
        // and the low village side in the south-east.
        private static readonly float[] SouthRidgeX =
        {
            -12.5f, -9f, -6f, -3f, 0f, 3f, 6f, 9f, 12.5f
        };
        private static readonly float[] SouthRidgeH =
        {
            6.2f, 6.6f, 5.6f, 4.3f, 3.2f, 2.4f, 1.7f, 1.0f, 0.8f
        };

        // Terraced mountain road: starts at the south-east "起点", runs west
        // along the foot of the south rim, then switchbacks north along the
        // west flank to the north-west overlook.  Heights are the unquantised
        // path profile; WorldHeight quantises them into dense 0.12 m steps.
        private static readonly Vector2[] MountainPathPoints =
        {
            new Vector2(9.2f, -10.2f),
            new Vector2(3.0f, -10.2f),
            new Vector2(-2.5f, -9.7f),
            new Vector2(-6.8f, -8.8f),
            new Vector2(-9.0f, -6.2f),
            new Vector2(-9.0f, -1.8f),
            new Vector2(-7.8f, 2.8f),
            new Vector2(-6.2f, 6.0f),
            new Vector2(-7.4f, 8.8f),
        };
        private static readonly float[] MountainPathHeights =
        {
            0.50f, 1.30f, 2.05f, 2.85f, 3.75f, 4.65f, 5.65f, 6.65f, 7.70f
        };

        /// <summary>
        /// A low central/east basin enclosed by a high west, north and south
        /// rim.  The east side stays low for the village; the terraced road
        /// is carved into the south and west slopes and the whole map is
        /// ringed by air walls (see BuildBoundary).
        /// </summary>
        private static float WorldHeight(float x, float z)
        {
            // Low basin plus three medium interior slopes and one small
            // south-east slope.  The village pad and spawn plaza are
            // flattened later so the character and houses sit level.
            float baseHeight = 0.42f + 0.07f * Mathf.PerlinNoise(
                x * 0.25f + 3.1f, z * 0.25f + 8.7f);
            baseHeight += 1.55f * PeakM(x, z, 0.5f, 5.4f, 3.2f);
            baseHeight += 0.90f * PeakM(x, z, 2.2f, 4.6f, 2.4f);
            baseHeight += 0.85f * PeakM(x, z, 1.0f, -5.8f, 2.7f);
            baseHeight += 0.55f * PeakM(x, z, 6.8f, -7.4f, 2.2f);

            float northMask = Smooth(5.8f, 10.8f, z);
            float westMask = Smooth(5.8f, 10.8f, -x);
            float southMask = Smooth(6.0f, 10.8f, -z);
            float eastLip = Smooth(10.8f, 12.5f, x);

            float north = Interp(x, NorthRidgeX, NorthRidgeH);
            float west = Interp(z, WestRidgeZ, WestRidgeH);
            float south = Interp(x, SouthRidgeX, SouthRidgeH);
            float rimNoise = 0.35f + 0.9f * Ridged(x, z, 0.42f, 3);

            float rim = Mathf.Max(
                northMask * (north + 0.35f * rimNoise),
                Mathf.Max(
                    westMask * (west + 0.55f * rimNoise),
                    southMask * (south + 0.45f * rimNoise)));
            rim = Mathf.Max(rim, eastLip * 1.7f);

            float h = Mathf.Max(baseHeight, rim);

            // East low village pad.  This keeps the houses level and makes
            // the right-hand side noticeably lower than the mountain rim.
            float padX = Smooth(3.2f, 5.0f, x) * (1f - Smooth(10.2f, 11.4f, x));
            float padZ = Smooth(-6.8f, -4.8f, z) * (1f - Smooth(6.8f, 8.0f, z));
            float village = padX * padZ;
            float villageHeight = 0.42f + 0.035f * Mathf.PerlinNoise(
                x * 0.4f + 1.7f, z * 0.4f + 5.2f);
            h = Mathf.Lerp(h, villageHeight, village);

            // Flat spawn plaza in the centre.
            float r = Mathf.Sqrt(x * x + z * z);
            float plaza = Smooth(1.8f, 4.6f, r);
            h = Mathf.Lerp(0.45f, h, plaza);

            // Small flat trailhead where the road starts in the south-east.
            float trailhead = 1f - Smooth(1.4f, 3.0f,
                Vector2.Distance(new Vector2(x, z), MountainPathPoints[0]));
            h = Mathf.Lerp(h, 0.50f, trailhead);

            // Carve the terraced road into the terrain.  Each 0.12 m level is
            // a flat tread; the height crossing between levels forms a riser.
            MountainPathSample(x, z, out float pathDistance, out float pathHeight);
            float pathMask = 1f - Smooth(0.95f, 1.85f, pathDistance);
            float terrace = 0.50f +
                Mathf.Round((pathHeight - 0.50f) / 0.12f) * 0.12f;
            h = Mathf.Lerp(h, terrace, pathMask);

            // Flat overlook at the north-west end of the road.
            int last = MountainPathPoints.Length - 1;
            float overlook = 1f - Smooth(1.2f, 2.4f, Vector2.Distance(
                new Vector2(x, z), MountainPathPoints[last]));
            h = Mathf.Lerp(h, MountainPathHeights[last], overlook);

            return Mathf.Clamp(h, 0f, 9.9f);
        }

        private static float Interp(float value, float[] xs, float[] ys)
        {
            if (value <= xs[0]) return ys[0];
            for (int i = 1; i < xs.Length; i++)
            {
                if (value <= xs[i])
                {
                    float t = Mathf.InverseLerp(xs[i - 1], xs[i], value);
                    return Mathf.Lerp(ys[i - 1], ys[i], t);
                }
            }
            return ys[ys.Length - 1];
        }

        private static void MountainPathSample(float x, float z,
                                               out float distance,
                                               out float height)
        {
            Vector2 p = new Vector2(x, z);
            float bestDistanceSq = float.PositiveInfinity;
            float bestHeight = MountainPathHeights[0];
            for (int i = 0; i < MountainPathPoints.Length - 1; i++)
            {
                Vector2 a = MountainPathPoints[i];
                Vector2 b = MountainPathPoints[i + 1];
                Vector2 ab = b - a;
                float lengthSq = ab.sqrMagnitude;
                float t = lengthSq > 1e-6f
                    ? Mathf.Clamp01(Vector2.Dot(p - a, ab) / lengthSq)
                    : 0f;
                Vector2 closest = a + ab * t;
                float distanceSq = (p - closest).sqrMagnitude;
                if (distanceSq < bestDistanceSq)
                {
                    bestDistanceSq = distanceSq;
                    bestHeight = Mathf.Lerp(MountainPathHeights[i],
                                            MountainPathHeights[i + 1], t);
                }
            }
            distance = Mathf.Sqrt(bestDistanceSq);
            height = bestHeight;
        }

        private static float MountainPathWeight(float x, float z)
        {
            MountainPathSample(x, z, out float distance, out _);
            return 1f - Smooth(0.95f, 1.85f, distance);
        }

        private static float PeakM(float x, float z, float cx, float cz, float sigma)
        {
            float dx = (x - cx) / sigma;
            float dz = (z - cz) / sigma;
            return Mathf.Exp(-0.5f * (dx * dx + dz * dz));
        }

        /// <summary>Multi-octave ridged noise, normalised to 0..1.  At
        /// 1/1.2 m frequency it gives tightly packed steep bumps.</summary>
        private static float Ridged(float x, float z, float frequency, int octaves)
        {
            float sum = 0f;
            float amp = 1f;
            float norm = 0f;
            for (int i = 0; i < octaves; i++)
            {
                float n = 1f - Mathf.Abs(2f * Mathf.PerlinNoise(
                    x * frequency + i * 37.1f, z * frequency + i * 19.7f) - 1f);
                sum += amp * n * n;
                norm += amp;
                amp *= 0.55f;
                frequency *= 2.1f;
            }
            return norm > 0f ? sum / norm : 0f;
        }

        private static float Smooth(float min, float max, float value)
        {
            return Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(min, max, value));
        }

        private static void ConfigureWorldTerrainData(TerrainData data)
        {
            TerrainLayer grass = EnsureGrassLayer();
            TerrainLayer rock = EnsureRockLayer();
            data.terrainLayers = new[] { grass, rock };
            data.treePrototypes = Array.Empty<TreePrototype>();
            data.treeInstances = Array.Empty<TreeInstance>();
            data.detailPrototypes = Array.Empty<DetailPrototype>();

            data.alphamapResolution = 1024;
            int aw = data.alphamapWidth;
            int ah = data.alphamapHeight;
            var map = new float[ah, aw, 2];
            for (int y = 0; y < ah; y++)
            {
                for (int x = 0; x < aw; x++)
                {
                    float u = (x + 0.5f) / aw;
                    float v = (y + 0.5f) / ah;
                    Vector3 normal = data.GetInterpolatedNormal(u, v);
                    float slope = 1f - Mathf.Clamp01(normal.y);
                    float height01 = data.GetInterpolatedHeight(u, v) / data.size.y;
                    float worldX = (u - 0.5f) * data.size.x;
                    float worldZ = (v - 0.5f) * data.size.z;
                    float rockWeight = Smooth(0.10f, 0.28f, slope);
                    rockWeight = Mathf.Max(rockWeight,
                        Smooth(0.35f, 0.55f, height01) * 0.9f);
                    // Keep the stepped mountain road visibly rocky.
                    rockWeight = Mathf.Max(rockWeight,
                        MountainPathWeight(worldX, worldZ) * 0.95f);
                    map[y, x, 0] = 1f - rockWeight;
                    map[y, x, 1] = rockWeight;
                }
            }
            // Blur the rock weight so the high-frequency ridged geometry does
            // not turn into per-cell grass/rock camouflage; large rocky areas
            // survive while the scatter patches soften.
            const int radius = 4;
            var blurA = new float[ah, aw];
            var blurB = new float[ah, aw];
            for (int y = 0; y < ah; y++)
                for (int x = 0; x < aw; x++)
                    blurA[y, x] = map[y, x, 1];
            for (int pass = 0; pass < 2; pass++)
            {
                for (int y = 0; y < ah; y++)
                {
                    for (int x = 0; x < aw; x++)
                    {
                        float sum = 0f;
                        for (int k = -radius; k <= radius; k++)
                            sum += blurA[y, Mathf.Clamp(x + k, 0, aw - 1)];
                        blurB[y, x] = sum / (radius * 2 + 1);
                    }
                }
                for (int y = 0; y < ah; y++)
                {
                    for (int x = 0; x < aw; x++)
                    {
                        float sum = 0f;
                        for (int k = -radius; k <= radius; k++)
                            sum += blurB[Mathf.Clamp(y + k, 0, ah - 1), x];
                        blurA[y, x] = sum / (radius * 2 + 1);
                    }
                }
            }
            for (int y = 0; y < ah; y++)
            {
                for (int x = 0; x < aw; x++)
                {
                    float rockValue = Mathf.Clamp01(blurA[y, x]);
                    map[y, x, 0] = 1f - rockValue;
                    map[y, x, 1] = rockValue;
                }
            }
            data.SetAlphamaps(0, 0, map);

            EditorUtility.SetDirty(data);
        }

        private static TerrainLayer EnsureGrassLayer()
        {
            EnsureGrassTexture();
            TerrainLayer layer = AssetDatabase.LoadAssetAtPath<TerrainLayer>(GrassLayerPath);
            if (layer == null)
            {
                layer = new TerrainLayer();
                AssetDatabase.CreateAsset(layer, GrassLayerPath);
            }
            layer.diffuseTexture = AssetDatabase.LoadAssetAtPath<Texture2D>(GrassTexturePath);
            layer.tileSize = new Vector2(1.5f, 1.5f);
            layer.tileOffset = Vector2.zero;
            layer.smoothness = 0.08f;
            layer.metallic = 0f;
            layer.normalScale = 1f;
            EditorUtility.SetDirty(layer);
            return layer;
        }

        private static void EnsureGrassTexture()
        {
            if (AssetDatabase.LoadAssetAtPath<Texture2D>(GrassTexturePath) != null) return;

            const int size = 256;
            var texture = new Texture2D(size, size, TextureFormat.RGBA32, true);
            var pixels = new Color[size * size];
            Color dark = new Color(0.13f, 0.20f, 0.11f);
            Color light = new Color(0.33f, 0.43f, 0.22f);
            var random = new System.Random(1977);
            for (int y = 0; y < size; y++)
            {
                for (int x = 0; x < size; x++)
                {
                    float n = Mathf.PerlinNoise(x * 0.035f + 11.3f, y * 0.035f + 7.9f) * 0.62f
                            + Mathf.PerlinNoise(x * 0.13f + 3.1f, y * 0.13f + 5.2f) * 0.28f
                            + (float)random.NextDouble() * 0.10f;
                    Color c = Color.Lerp(dark, light, Mathf.Clamp01(n));
                    c.a = 1f;
                    pixels[y * size + x] = c;
                }
            }
            texture.SetPixels(pixels);
            texture.Apply();
            File.WriteAllBytes(GrassTexturePath, texture.EncodeToPNG());
            UnityEngine.Object.DestroyImmediate(texture);
            AssetDatabase.ImportAsset(GrassTexturePath, ImportAssetOptions.ForceUpdate);

            var importer = AssetImporter.GetAtPath(GrassTexturePath) as TextureImporter;
            if (importer != null)
            {
                importer.wrapMode = TextureWrapMode.Repeat;
                importer.filterMode = FilterMode.Bilinear;
                importer.textureCompression = TextureImporterCompression.Uncompressed;
                importer.maxTextureSize = 256;
                importer.sRGBTexture = true;
                importer.mipmapEnabled = true;
                importer.SaveAndReimport();
            }
        }

        private static TerrainLayer EnsureRockLayer()
        {
            EnsureRockTexture();
            TerrainLayer layer = AssetDatabase.LoadAssetAtPath<TerrainLayer>(RockLayerPath);
            if (layer == null)
            {
                layer = new TerrainLayer();
                AssetDatabase.CreateAsset(layer, RockLayerPath);
            }
            layer.diffuseTexture = AssetDatabase.LoadAssetAtPath<Texture2D>(RockTexturePath);
            layer.tileSize = new Vector2(1f, 1f);
            layer.tileOffset = Vector2.zero;
            layer.smoothness = 0.12f;
            layer.metallic = 0f;
            layer.normalScale = 1f;
            EditorUtility.SetDirty(layer);
            return layer;
        }

        private static void EnsureRockTexture()
        {
            if (AssetDatabase.LoadAssetAtPath<Texture2D>(RockTexturePath) != null) return;

            const int size = 256;
            var texture = new Texture2D(size, size, TextureFormat.RGBA32, true);
            var pixels = new Color[size * size];
            Color dark = new Color(0.24f, 0.22f, 0.20f);
            Color light = new Color(0.50f, 0.46f, 0.40f);
            var random = new System.Random(8231);
            for (int y = 0; y < size; y++)
            {
                for (int x = 0; x < size; x++)
                {
                    float n = Mathf.PerlinNoise(x * 0.05f + 21.7f, y * 0.05f + 8.3f) * 0.55f
                            + Mathf.PerlinNoise(x * 0.21f + 5.9f, y * 0.21f + 12.4f) * 0.30f
                            + (float)random.NextDouble() * 0.15f;
                    Color c = Color.Lerp(dark, light, Mathf.Clamp01(n));
                    c.a = 1f;
                    pixels[y * size + x] = c;
                }
            }
            texture.SetPixels(pixels);
            texture.Apply();
            File.WriteAllBytes(RockTexturePath, texture.EncodeToPNG());
            UnityEngine.Object.DestroyImmediate(texture);
            AssetDatabase.ImportAsset(RockTexturePath, ImportAssetOptions.ForceUpdate);

            var importer = AssetImporter.GetAtPath(RockTexturePath) as TextureImporter;
            if (importer != null)
            {
                importer.wrapMode = TextureWrapMode.Repeat;
                importer.filterMode = FilterMode.Bilinear;
                importer.textureCompression = TextureImporterCompression.Uncompressed;
                importer.maxTextureSize = 256;
                importer.sRGBTexture = true;
                importer.mipmapEnabled = true;
                importer.SaveAndReimport();
            }
        }

        private static Material BuildTerrainMaterial()
        {
            // White base so the grass and rock TerrainLayers keep their own
            // colours; a green tint would turn the rock splat green too.
            return EnsureMaterial(TerrainMaterialPath, "Universal Render Pipeline/Terrain/Lit",
                m => m.SetColor("_BaseColor", Color.white));
        }

        private static Material BuildSkyMaterial()
        {
            Material material = EnsureMaterial(SkyMaterialPath, "Skybox/Procedural", null);
            if (material.HasProperty("_SkyTint")) material.SetColor("_SkyTint", new Color(0.38f, 0.52f, 0.72f));
            if (material.HasProperty("_GroundColor")) material.SetColor("_GroundColor", new Color(0.30f, 0.28f, 0.24f));
            if (material.HasProperty("_Exposure")) material.SetFloat("_Exposure", 1.15f);
            if (material.HasProperty("_SunSize")) material.SetFloat("_SunSize", 0.045f);
            if (material.HasProperty("_SunSizeConvergence")) material.SetFloat("_SunSizeConvergence", 3f);
            if (material.HasProperty("_AtmosphereThickness")) material.SetFloat("_AtmosphereThickness", 1.0f);
            EditorUtility.SetDirty(material);
            return material;
        }

        private static Material BuildBuildingMaterial()
        {
            return EnsureMaterial(BuildingMaterialPath, "Universal Render Pipeline/Lit",
                m =>
                {
                    m.SetColor("_BaseColor", new Color(0.78f, 0.75f, 0.68f));
                    m.SetFloat("_Smoothness", 0.22f);
                    m.SetFloat("_Metallic", 0f);
                });
        }

        private static Material BuildRoofMaterial()
        {
            return EnsureMaterial(RoofMaterialPath, "Universal Render Pipeline/Lit",
                m =>
                {
                    m.SetColor("_BaseColor", new Color(0.28f, 0.26f, 0.30f));
                    m.SetFloat("_Smoothness", 0.30f);
                    m.SetFloat("_Metallic", 0f);
                });
        }

        /// <summary>
        /// Invisible walls just inside the terrain edge.  The rim terrain is
        /// the visible high boundary; these colliders stop the character from
        /// climbing over the outer edge in any direction.
        /// </summary>
        private static void BuildBoundary()
        {
            int layer = LayerMask.NameToLayer("Obstacles");
            var root = new GameObject("Boundary").transform;
            AddAirWall(root, new Vector3(0f, 10f, -12.45f),
                       new Vector3(25.6f, 20f, 0.3f), layer);
            AddAirWall(root, new Vector3(0f, 10f, 12.45f),
                       new Vector3(25.6f, 20f, 0.3f), layer);
            AddAirWall(root, new Vector3(-12.45f, 10f, 0f),
                       new Vector3(0.3f, 20f, 25.6f), layer);
            AddAirWall(root, new Vector3(12.45f, 10f, 0f),
                       new Vector3(0.3f, 20f, 25.6f), layer);
        }

        private static void AddAirWall(Transform parent, Vector3 position,
                                       Vector3 size, int layer)
        {
            var go = new GameObject("Air Wall");
            if (layer >= 0) go.layer = layer;
            go.transform.SetParent(parent, false);
            go.transform.position = position;
            var collider = go.AddComponent<BoxCollider>();
            collider.size = size;
        }

        private static Material EnsureMaterial(string path, string shaderName,
                                               Action<Material> configure)
        {
            Material material = AssetDatabase.LoadAssetAtPath<Material>(path);
            Shader shader = Shader.Find(shaderName);
            if (shader == null)
            {
                Debug.LogWarning("[PFNN] shader not found: " + shaderName);
                shader = Shader.Find("Universal Render Pipeline/Lit");
            }
            if (material == null)
            {
                material = new Material(shader);
                AssetDatabase.CreateAsset(material, path);
            }
            else if (material.shader != shader)
            {
                material.shader = shader;
            }
            configure?.Invoke(material);
            EditorUtility.SetDirty(material);
            return material;
        }

        private static Terrain BuildTerrain(TerrainData data, Material material,
                                            string name, Vector3 position)
        {
            GameObject go = Terrain.CreateTerrainGameObject(data);
            go.name = name;
            go.transform.position = position;
            var terrain = go.GetComponent<Terrain>();
            terrain.materialTemplate = material;
            terrain.drawInstanced = true;
            terrain.heightmapPixelError = 0.25f;
            return terrain;
        }

        private static Light BuildLighting(Material skyMaterial)
        {
            var go = new GameObject("Sun");
            go.transform.rotation = Quaternion.Euler(46f, -38f, 0f);
            var light = go.AddComponent<Light>();
            light.type = LightType.Directional;
            light.color = new Color(1f, 0.94f, 0.84f);
            light.intensity = 1.5f;
            light.shadows = LightShadows.Soft;
            light.shadowStrength = 0.9f;
            RenderSettings.sun = light;
            RenderSettings.skybox = skyMaterial;
            return light;
        }

        private static Camera BuildCamera()
        {
            var go = new GameObject("Main Camera") { tag = "MainCamera" };
            go.transform.position = new Vector3(0f, 3f, -6f);
            var camera = go.AddComponent<Camera>();
            camera.fieldOfView = 55f;
            camera.nearClipPlane = 0.05f;
            camera.farClipPlane = 80f;
            camera.allowHDR = true;
            camera.allowMSAA = true;
            go.AddComponent<AudioListener>();

            var data = camera.GetUniversalAdditionalCameraData();
            data.renderPostProcessing = true;
            data.antialiasing = AntialiasingMode.SubpixelMorphologicalAntiAliasing;
            return camera;
        }

        private static void BuildVolume()
        {
            var profile = AssetDatabase.LoadAssetAtPath<VolumeProfile>(
                "Assets/Settings/SampleSceneProfile.asset");
            if (profile == null) return;
            var go = new GameObject("Global Volume");
            var volume = go.AddComponent<Volume>();
            volume.isGlobal = true;
            volume.priority = 0f;
            volume.profile = profile;
        }

        private static void BuildBuildings(Terrain terrain, Transform parent,
                                           Material wallMaterial, Material roofMaterial)
        {
            int layer = LayerMask.NameToLayer("Obstacles");
            // A single house on the low east pad: x, z, width, height, depth.
            var blocks = new (float x, float z, float sx, float sy, float sz)[]
            {
                (8.2f, 0.8f, 2.8f, 3.0f, 2.6f),
            };

            const float sink = 0.15f;
            for (int i = 0; i < blocks.Length; i++)
            {
                var block = blocks[i];
                var center = new Vector3(block.x, 0f, block.z);
                float ground = terrain.SampleHeight(center) + terrain.transform.position.y;

                var body = GameObject.CreatePrimitive(PrimitiveType.Cube);
                body.name = "Building " + i;
                body.layer = layer;
                body.transform.SetParent(parent, true);
                body.transform.position = new Vector3(
                    block.x, ground + block.sy * 0.5f - sink, block.z);
                body.transform.localScale = new Vector3(block.sx, block.sy, block.sz);
                body.GetComponent<MeshRenderer>().sharedMaterial = wallMaterial;

                var roof = GameObject.CreatePrimitive(PrimitiveType.Cube);
                roof.name = "Roof " + i;
                roof.layer = layer;
                roof.transform.SetParent(parent, true);
                roof.transform.position = new Vector3(
                    block.x, ground + block.sy - sink + 0.075f, block.z);
                roof.transform.localScale = new Vector3(
                    block.sx + 0.2f, 0.15f, block.sz + 0.2f);
                roof.GetComponent<MeshRenderer>().sharedMaterial = roofMaterial;
            }
        }

        private readonly struct MapSpec
        {
            public readonly string Id;
            public readonly Terrain Terrain;
            public readonly Transform Obstacles;
            public readonly Vector3 Spawn;

            public MapSpec(string id, Terrain terrain, Transform obstacles, Vector3 spawn)
            {
                Id = id;
                Terrain = terrain;
                Obstacles = obstacles;
                Spawn = spawn;
            }
        }

        private static void BuildBootstrap(Camera camera, MapSpec[] specs)
        {
            var go = new GameObject("Demo");
            var bootstrap = go.AddComponent<DemoBootstrap>();
            var serialized = new SerializedObject(bootstrap);
            serialized.FindProperty("viewCamera").objectReferenceValue = camera;
            serialized.FindProperty("sceneTerrain").objectReferenceValue = specs[0].Terrain;
            serialized.FindProperty("trajectoryCorrection").floatValue = 0.75f;

            SerializedProperty maps = serialized.FindProperty("maps");
            maps.arraySize = specs.Length;
            for (int i = 0; i < specs.Length; i++)
            {
                SerializedProperty map = maps.GetArrayElementAtIndex(i);
                map.FindPropertyRelative("id").stringValue = specs[i].Id;
                map.FindPropertyRelative("terrain").objectReferenceValue = specs[i].Terrain;
                map.FindPropertyRelative("obstacles").objectReferenceValue = specs[i].Obstacles;
                map.FindPropertyRelative("spawn").vector3Value = specs[i].Spawn;
                map.FindPropertyRelative("yawDegrees").floatValue = 0f;
            }
            serialized.ApplyModifiedPropertiesWithoutUndo();
        }
    }
}
