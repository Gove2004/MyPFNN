using System;
using System.Collections.Generic;
using UnityEngine;

namespace PFNNDemo
{
    /// <summary>
    /// Optional skinned replacement for the debug skeleton.  The XN character
    /// in Resources is authored with the same 31-joint hierarchy and bone
    /// lengths as the PFNN rig, so it can be driven directly from the
    /// controller's joint positions.  Rotations are rebuilt from the bind pose
    /// by aiming each bone at its semantic child, which keeps the mesh's limb
    /// volumes intact while the root follows the network.
    /// </summary>
    public sealed class SkinnedAvatarView : MonoBehaviour
    {
        private readonly struct Spec
        {
            public readonly string Name;
            public readonly Color Color;
            public readonly float Metallic;
            public readonly float Smoothness;
            public readonly string Texture;
            public readonly bool Emissive;

            public Spec(string name, float r, float g, float b, float metallic,
                        float smoothness, string texture, bool emissive)
            {
                Name = name;
                Color = new Color(r, g, b, 1f);
                Metallic = metallic;
                Smoothness = smoothness;
                Texture = texture;
                Emissive = emissive;
            }
        }

        // Colours, metallic and roughness mirror the glTF/FBX source.  The two
        // base-colour textures live in Resources/Characters/XN/Textures.
        private static readonly Spec[] Specs =
        {
            new Spec("XN_Skin", 0.9131f, 0.7157f, 0.5520f, 0.000f, 0.380f, "", false),
            new Spec("XN_BellBody", 1.0000f, 1.0000f, 1.0000f, 0.350f, 0.580f, "", false),
            new Spec("XN_OrnDark", 0.0704f, 0.0578f, 0.0232f, 0.000f, 0.450f, "", false),
            new Spec("XN_Belt", 0.3515f, 0.1022f, 0.0395f, 0.000f, 0.380f, "", false),
            new Spec("XN_Bow", 0.4342f, 0.1946f, 0.0612f, 0.000f, 0.420f, "", false),
            new Spec("XN_Brow", 0.2623f, 0.1274f, 0.0612f, 0.000f, 0.450f, "", false),
            new Spec("XN_Hair", 0.5029f, 0.2789f, 0.1413f, 0.000f, 0.580f, "", false),
            new Spec("XN_Collar", 0.0931f, 0.2307f, 0.3140f, 0.000f, 0.340f, "", false),
            new Spec("XN_Lapel", 0.8796f, 0.8796f, 0.8388f, 0.000f, 0.280f, "", false),
            new Spec("XN_CollarDark", 0.0578f, 0.1413f, 0.2016f, 0.000f, 0.300f, "", false),
            new Spec("XN_EyeWhite", 0.9647f, 0.9301f, 0.8879f, 0.000f, 0.840f, "", false),
            new Spec("XN_Iris", 0.2542f, 0.1441f, 0.0762f, 0.000f, 0.780f, "", false),
            new Spec("XN_Lash", 0.0685f, 0.0331f, 0.0212f, 0.000f, 0.660f, "", false),
            new Spec("XN_EyeHi", 1.0000f, 1.0000f, 1.0000f, 0.000f, 0.950f, "", true),
            new Spec("XN_Fur", 0.9216f, 0.8879f, 0.8308f, 0.000f, 0.080f, "", false),
            new Spec("XN_Cord", 0.6724f, 0.6105f, 0.4793f, 0.000f, 0.280f, "", false),
            new Spec("XN_JadeDisc", 0.0685f, 0.7454f, 0.6584f, 0.000f, 0.800f, "", false),
            new Spec("XN_JadeEye", 0.0030f, 0.1470f, 0.0762f, 0.000f, 0.740f, "", false),
            new Spec("XN_JadeGourd", 0.0497f, 0.3864f, 0.1559f, 0.000f, 0.620f, "", false),
            new Spec("XN_Mouth", 0.4621f, 0.1620f, 0.1144f, 0.000f, 0.550f, "", false),
            new Spec("XN_Shoe", 0.9647f, 0.9647f, 0.9473f, 0.000f, 0.620f, "", false),
            new Spec("XN_Sole", 0.7758f, 0.7454f, 0.6867f, 0.000f, 0.380f, "", false),
            new Spec("XN_Skirt", 1.0000f, 1.0000f, 1.0000f, 0.000f, 0.200f, "Characters/XN/Textures/XN_Skirt_BaseColor", false),
            new Spec("XN_Sage", 0.5149f, 0.5841f, 0.5711f, 0.000f, 0.220f, "", false),
            new Spec("XN_Top", 1.0000f, 1.0000f, 1.0000f, 0.000f, 0.220f, "Characters/XN/Textures/XN_Top_BaseColor", false),
        };

        private static readonly int[] PreferredChild =
        {
            11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 12, 13, 14, 15, 16,
            17, 18, 19, 20, 21, 22, -1, 24, 25, 26, 27, 28, 29, -1, -1,
        };

        private PfnnController _controller;
        private GameObject _model;
        private Transform[] _bones;
        private int[] _children;
        private Vector3[] _bindDirections;
        private Quaternion[] _bindRotations;
        private Vector3[] _targets;
        private readonly List<Material> _materials = new List<Material>();
        private readonly Dictionary<string, Material> _materialByName =
            new Dictionary<string, Material>();
        private bool _available;
        private bool _visible;

        public bool Available => _available;

        public bool Visible
        {
            get => _visible;
            set
            {
                _visible = value;
                if (_model != null) _model.SetActive(value);
            }
        }

        public int BoneCount => _bones != null ? _bones.Length : 0;

        public bool Build(PfnnController controller, Transform parent,
                          GameObject modelPrefab)
        {
            _controller = controller;
            transform.SetParent(parent, false);
            transform.name = "XN Avatar";
            if (modelPrefab == null) return false;

            _model = Instantiate(modelPrefab, transform, false);
            _model.name = "XN_Character";
            foreach (Animator animator in _model.GetComponentsInChildren<Animator>(true))
            {
                animator.enabled = false;
                Destroy(animator);
            }
            foreach (Animation animation in _model.GetComponentsInChildren<Animation>(true))
            {
                animation.enabled = false;
                Destroy(animation);
            }

            var byName = new Dictionary<string, Transform>();
            foreach (Transform candidate in _model.GetComponentsInChildren<Transform>(true))
                if (!byName.ContainsKey(candidate.name))
                    byName.Add(candidate.name, candidate);

            int count = controller.JointNames.Length;
            _bones = new Transform[count];
            for (int i = 0; i < count; i++)
            {
                if (!byName.TryGetValue(controller.JointNames[i], out Transform bone))
                {
                    Debug.LogError("[PFNN] skinned avatar is missing bone " +
                                   controller.JointNames[i]);
                    Destroy(gameObject);
                    return false;
                }
                _bones[i] = bone;
            }

            Quaternion inverseRoot = Quaternion.Inverse(transform.rotation);
            _bindRotations = new Quaternion[count];
            _bindDirections = new Vector3[count];
            _children = new int[count];
            _targets = new Vector3[count];
            for (int i = 0; i < count; i++)
            {
                _bindRotations[i] = inverseRoot * _bones[i].rotation;
                _children[i] = FindPrimaryChild(i, controller.JointParents, count);
            }

            for (int i = 0; i < count; i++)
            {
                int child = _children[i];
                if (child < 0) continue;
                Vector3 world = _bones[child].position - _bones[i].position;
                Vector3 local = inverseRoot * world;
                _bindDirections[i] = local.sqrMagnitude > 1e-10f
                    ? local.normalized : Vector3.zero;
            }

            ReplaceMaterials();
            Visible = false;
            _available = true;
            Debug.Log($"[PFNN] skinned avatar ready: {count} bones, " +
                      $"{_materials.Count} materials");
            return true;
        }

        private static int FindPrimaryChild(int index, int[] parents, int count)
        {
            int preferred = index < PreferredChild.Length ? PreferredChild[index] : -1;
            int first = -1;
            for (int i = 0; i < count; i++)
            {
                if (parents[i] != index) continue;
                if (i == preferred) return i;
                if (first < 0) first = i;
            }
            return first;
        }

        private void ReplaceMaterials()
        {
            var specs = new Dictionary<string, Spec>();
            foreach (Spec spec in Specs) specs[spec.Name] = spec;

            foreach (SkinnedMeshRenderer renderer in
                     _model.GetComponentsInChildren<SkinnedMeshRenderer>(true))
            {
                renderer.updateWhenOffscreen = true;
                renderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.On;
                renderer.receiveShadows = true;

                Material[] source = renderer.sharedMaterials;
                var replacements = new Material[source.Length];
                for (int i = 0; i < source.Length; i++)
                {
                    string name = source[i] != null ? source[i].name : "XN_Material";
                    if (!_materialByName.TryGetValue(name, out Material material))
                    {
                        material = specs.TryGetValue(name, out Spec spec)
                            ? CreateMaterial(spec)
                            : ConvertFallback(source[i]);
                        material.name = name;
                        _materialByName.Add(name, material);
                        _materials.Add(material);
                    }
                    replacements[i] = material;
                }
                renderer.sharedMaterials = replacements;
            }
        }

        private static Material CreateMaterial(Spec spec)
        {
            Material material = CreateLit(spec.Name);
            material.SetColor("_BaseColor", spec.Color);
            material.SetFloat("_Metallic", spec.Metallic);
            material.SetFloat("_Smoothness", spec.Smoothness);
            if (!string.IsNullOrEmpty(spec.Texture))
            {
                Texture2D texture = Resources.Load<Texture2D>(spec.Texture);
                if (texture != null) material.SetTexture("_BaseMap", texture);
                else Debug.LogWarning("[PFNN] missing avatar texture " + spec.Texture);
            }
            if (spec.Emissive)
            {
                material.EnableKeyword("_EMISSION");
                material.SetColor("_EmissionColor", Color.white * 1.4f);
                material.globalIlluminationFlags =
                    MaterialGlobalIlluminationFlags.RealtimeEmissive;
            }
            return material;
        }

        private static Material ConvertFallback(Material source)
        {
            Material material = CreateLit(source != null ? source.name : "XN Material");
            if (source == null) return material;

            Color color = source.HasProperty("_BaseColor")
                ? source.GetColor("_BaseColor") : source.color;
            Texture texture = source.HasProperty("_BaseMap")
                ? source.GetTexture("_BaseMap")
                : source.HasProperty("_MainTex") ? source.GetTexture("_MainTex") : null;
            float smoothness = source.HasProperty("_Smoothness")
                ? source.GetFloat("_Smoothness")
                : source.HasProperty("_Glossiness") ? source.GetFloat("_Glossiness") : 0.4f;
            float metallic = source.HasProperty("_Metallic")
                ? source.GetFloat("_Metallic") : 0f;

            material.SetColor("_BaseColor", color);
            material.SetFloat("_Smoothness", smoothness);
            material.SetFloat("_Metallic", metallic);
            if (texture != null) material.SetTexture("_BaseMap", texture);
            return material;
        }

        private static Material CreateLit(string name)
        {
            Shader shader = Shader.Find("Universal Render Pipeline/Lit");
            if (shader == null) shader = Shader.Find("Standard");
            var material = new Material(shader) { name = name };
            // The character's cloth, hair cards and skirt are authored
            // double-sided in Blender.
            material.SetFloat("_Cull", 0f);
            material.SetFloat("_Smoothness", 0.4f);
            return material;
        }

        /// <summary>Drives the imported bones from the same interpolated joint
        /// positions as <see cref="SkeletonView"/>.  The vertical jump offset
        /// is added here because the network root stays on the terrain.</summary>
        public void UpdatePose(float alpha, float lift = 0f)
        {
            if (!_available || !_visible || _controller == null) return;

            Vector3 rise = Vector3.up * lift;
            int count = _bones.Length;
            for (int i = 0; i < count; i++)
                _targets[i] = _controller.GetInterpolatedJoint(i, alpha) + rise;

            float yaw = _controller.GetInterpolatedYaw(alpha) * Mathf.Rad2Deg;
            Quaternion root = Quaternion.Euler(0f, yaw, 0f);
            transform.position = _controller.GetInterpolatedRoot(alpha) + rise;
            transform.rotation = root;

            _bones[0].position = _targets[0];
            _bones[0].rotation = root * _bindRotations[0];

            Quaternion inverseRoot = Quaternion.Inverse(root);
            for (int i = 1; i < count; i++)
            {
                _bones[i].position = _targets[i];
                int child = _children[i];
                if (child < 0) continue;

                Vector3 direction = _targets[child] - _targets[i];
                if (direction.sqrMagnitude < 1e-10f) continue;
                Vector3 local = inverseRoot * direction.normalized;
                if (_bindDirections[i].sqrMagnitude < 1e-10f) continue;

                Quaternion delta = Quaternion.FromToRotation(
                    _bindDirections[i], local);
                _bones[i].rotation = root * delta * _bindRotations[i];
            }
        }

        private void OnDestroy()
        {
            foreach (Material material in _materials)
                if (material != null) Destroy(material);
            _materials.Clear();
            _materialByName.Clear();
        }
    }
}
