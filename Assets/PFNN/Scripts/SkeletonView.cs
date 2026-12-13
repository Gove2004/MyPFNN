using UnityEngine;

namespace PFNNDemo
{
    /// <summary>
    /// Bone-only renderer for the 31 PFNN joints: one line per parent-child
    /// bone plus small joint markers.  No skinned mesh or invented body
    /// volumes are used, so the visual is the actual skeleton produced by the
    /// controller.  It is deliberately hierarchy-driven and can later be
    /// replaced by a retargeted skinned model.
    /// </summary>
    public sealed class SkeletonView : MonoBehaviour
    {
        private PfnnController _controller;
        private LineRenderer[] _bones;
        private Transform[] _joints;
        private Material _jointMaterial;
        private float _jointScale = 1f;

        private static readonly Color SpineColor = new Color(1.00f, 0.78f, 0.30f);
        private static readonly Color LeftLegColor = new Color(0.32f, 0.62f, 1.00f);
        private static readonly Color RightLegColor = new Color(0.30f, 0.86f, 0.95f);
        private static readonly Color LeftArmColor = new Color(0.45f, 0.92f, 0.55f);
        private static readonly Color RightArmColor = new Color(0.95f, 0.55f, 0.38f);
        private static readonly Color HeadColor = new Color(0.95f, 0.95f, 1.00f);

        public void Build(PfnnController controller, Transform parent)
        {
            _controller = controller;
            transform.SetParent(parent, false);
            transform.name = "Skeleton";
            _jointScale = 1f;

            int count = controller.JointNames.Length;
            _bones = new LineRenderer[count];
            _joints = new Transform[count];
            _jointMaterial = MakeMaterial(new Color(0.92f, 0.95f, 1f), 0.10f);

            for (int i = 0; i < count; i++)
            {
                Color color = ColorForJoint(i);
                if (i > 0)
                {
                    var lineObject = new GameObject("Bone" + i);
                    lineObject.transform.SetParent(transform, false);
                    var line = lineObject.AddComponent<LineRenderer>();
                    line.useWorldSpace = true;
                    line.positionCount = 2;
                    line.widthMultiplier = 0.020f;
                    line.numCapVertices = 4;
                    line.numCornerVertices = 2;
                    line.startColor = color;
                    line.endColor = color;
                    line.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
                    line.receiveShadows = false;
                    line.material = MakeUnlit(color, 0.10f);
                    _bones[i] = line;
                }

                GameObject joint = GameObject.CreatePrimitive(PrimitiveType.Sphere);
                joint.name = "Joint" + i;
                Destroy(joint.GetComponent<Collider>());
                joint.transform.SetParent(transform, false);
                joint.transform.localScale = Vector3.one * RadiusForJoint(i) * 2f;
                var renderer = joint.GetComponent<MeshRenderer>();
                renderer.sharedMaterial = _jointMaterial;
                renderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
                renderer.receiveShadows = false;
                _joints[i] = joint.transform;
            }
        }

        private static float RadiusForJoint(int index)
        {
            switch (index)
            {
                case 0: return 0.050f;
                case 1: case 6: return 0.038f;
                case 16: return 0.045f;
                case 4: case 9: case 20: case 27: return 0.034f;
                case 5: case 10: return 0.028f;
                default: return 0.026f;
            }
        }

        private static Color ColorForJoint(int index)
        {
            if (index >= 1 && index <= 5) return LeftLegColor;
            if (index >= 6 && index <= 10) return RightLegColor;
            if (index >= 17 && index <= 23) return LeftArmColor;
            if (index >= 24 && index <= 30) return RightArmColor;
            if (index >= 14) return HeadColor;
            return SpineColor;
        }

        private static Material MakeMaterial(Color color, float smoothness)
        {
            Shader shader = Shader.Find("Universal Render Pipeline/Lit");
            if (shader == null) shader = Shader.Find("Standard");
            var material = new Material(shader) { name = "SkeletonJoint" };
            if (material.HasProperty("_BaseColor")) material.SetColor("_BaseColor", color);
            if (material.HasProperty("_Color")) material.SetColor("_Color", color);
            if (material.HasProperty("_Smoothness")) material.SetFloat("_Smoothness", smoothness);
            if (material.HasProperty("_Metallic")) material.SetFloat("_Metallic", 0f);
            return material;
        }

        private static Material MakeUnlit(Color color, float smoothness)
        {
            Shader shader = Shader.Find("Universal Render Pipeline/Unlit");
            if (shader == null) shader = Shader.Find("Sprites/Default");
            var material = new Material(shader) { name = "SkeletonBone" };
            if (material.HasProperty("_BaseColor")) material.SetColor("_BaseColor", color);
            material.color = color;
            if (material.HasProperty("_Smoothness")) material.SetFloat("_Smoothness", smoothness);
            return material;
        }

        /// <summary>Update all bones.  <paramref name="lift"/> raises the whole
        /// skeleton for the procedural jump arc without touching the network
        /// root (which stays on the terrain for phase/trajectory sampling).</summary>
        public void UpdatePose(float alpha, float lift = 0f)
        {
            if (_controller == null) return;
            Vector3 rise = Vector3.up * lift;
            int count = _controller.JointNames.Length;

            for (int i = 0; i < count; i++)
            {
                Vector3 world = _controller.GetInterpolatedJoint(i, alpha) + rise;
                _joints[i].position = world;

                if (i == 0 || _bones[i] == null) continue;
                int parent = _controller.JointParents[i];
                Vector3 parentWorld = _controller.GetInterpolatedJoint(parent, alpha) + rise;
                var line = _bones[i];
                if ((world - parentWorld).sqrMagnitude < 1e-8f)
                {
                    line.enabled = false;
                    continue;
                }
                line.enabled = true;
                line.SetPosition(0, parentWorld);
                line.SetPosition(1, world);
            }
        }

        public void SetJointScale(float scale)
        {
            _jointScale = Mathf.Clamp(scale, 0.4f, 2.5f);
            for (int i = 0; i < _joints.Length; i++)
                _joints[i].localScale = Vector3.one * RadiusForJoint(i) * 2f * _jointScale;
        }

        private void OnDestroy()
        {
            if (_bones != null)
                foreach (LineRenderer line in _bones)
                    if (line != null) Destroy(line.material);
            if (_jointMaterial != null) Destroy(_jointMaterial);
        }
    }
}
