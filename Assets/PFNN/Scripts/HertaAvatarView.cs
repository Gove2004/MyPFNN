using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

namespace PFNNDemo
{
    /// <summary>
    /// Optional Herta (MMD) avatar.  The exported FBX keeps the original
    /// 563-bone MMD skeleton, so this view retargets the 31 PFNN joints onto
    /// the matching MMD bones by aligning each bone's rest direction with the
    /// corresponding PFNN limb direction.  Rotations are copied for the limbs;
    /// the pelvis and lumbar roots additionally take their world positions from
    /// the PFNN Hips / LowerBack joints so crouches and landings lower the body.
    /// The MMD bone lengths are preserved, the object origin follows the
    /// controller root and yaw, and the vertical jump offset is applied to the
    /// whole model.  Legs drive the deform ("D") chain because the mesh weights
    /// use 足D/ひざD/足首D rather than the IK bones.
    /// </summary>
    public sealed class HertaAvatarView : MonoBehaviour
    {
        private struct Drive
        {
            public Transform Bone;
            public int Joint;
            public int Child;
            public Quaternion BindRotation;
            public Vector3 BindDirection;
        }

        // bone, aim target inside the model, PFNN joint, PFNN child segment.
        // PFNN stores the rig with its anatomical right on -X (the XN mesh was
        // authored for that layout), while the MMD rig uses the usual -X for
        // its left side.  Limbs are therefore crossed (PFNN Right -> 左) so the
        // motion lands on the same world side as the XN avatar.
        private static readonly string[,] Mapping =
        {
            { "左足D", "左ひざD", "RightUpLeg", "RightLeg" },
            { "右足D", "右ひざD", "LeftUpLeg", "LeftLeg" },
            { "左ひざD", "左足首D", "RightLeg", "RightFoot" },
            { "右ひざD", "右足首D", "LeftLeg", "LeftFoot" },
            { "左足首D", "左足先EX", "RightFoot", "RightToeBase" },
            { "右足首D", "右足先EX", "LeftFoot", "LeftToeBase" },
            { "上半身", "上半身1", "LowerBack", "Spine" },
            { "上半身1", "上半身2", "Spine", "Spine1" },
            { "上半身2", "首", "Spine1", "Neck1" },
            { "首", "頭", "Neck1", "Head" },
            { "左腕", "左ひじ", "RightArm", "RightForeArm" },
            { "右腕", "右ひじ", "LeftArm", "LeftForeArm" },
            { "左ひじ", "左手首", "RightForeArm", "RightHand" },
            { "右ひじ", "右手首", "LeftForeArm", "LeftHand" },
        };

        private PfnnController _controller;
        private GameObject _model;
        private Drive[] _drives;
        private Transform _pelvisBone;
        private Transform _spineBone;
        private int _hipsJoint = -1;
        private int _lowerBackJoint = -1;
        private readonly List<Material> _materials = new List<Material>();
        private bool _available;
        private bool _visible;

        public bool Available => _available;
        public int BoneCount => _drives != null ? _drives.Length : 0;

        public bool Visible
        {
            get => _visible;
            set
            {
                _visible = value;
                if (_model != null) _model.SetActive(value);
            }
        }

        public bool Build(PfnnController controller, Transform parent,
                          GameObject modelPrefab)
        {
            _controller = controller;
            transform.SetParent(parent, false);
            transform.name = "Herta Avatar";
            if (modelPrefab == null) return false;

            _model = Instantiate(modelPrefab, transform, false);
            _model.name = "Herta_Character";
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

            var joints = new Dictionary<string, int>();
            for (int i = 0; i < controller.JointNames.Length; i++)
                joints[controller.JointNames[i]] = i;

            var drives = new List<Drive>(Mapping.GetLength(0));
            for (int i = 0; i < Mapping.GetLength(0); i++)
            {
                string boneName = Mapping[i, 0];
                string aimName = Mapping[i, 1];
                string jointName = Mapping[i, 2];
                string childName = Mapping[i, 3];
                if (!byName.TryGetValue(boneName, out Transform bone) ||
                    !byName.TryGetValue(aimName, out Transform aim) ||
                    !joints.TryGetValue(jointName, out int joint) ||
                    !joints.TryGetValue(childName, out int child))
                {
                    Debug.LogError($"[PFNN] Herta avatar mapping failed for {boneName}");
                    Destroy(gameObject);
                    return false;
                }

                Vector3 world = aim.position - bone.position;
                if (world.sqrMagnitude < 1e-10f) continue;
                drives.Add(new Drive
                {
                    Bone = bone,
                    Joint = joint,
                    Child = child,
                    // Stored in model space: the target direction is brought into
                    // the same space before aligning, so the root yaw stays a
                    // separate factor instead of being cancelled out.
                    BindRotation = Quaternion.Inverse(transform.rotation) * bone.rotation,
                    BindDirection = transform.InverseTransformDirection(world).normalized,
                });
            }

            _drives = drives.ToArray();

            // The pelvis and lumbar origins carry no direction of their own, so
            // nothing in the mapping table moves them.  Copy their world
            // positions straight from the PFNN Hips / LowerBack joints instead:
            // without this the hips stay at the bind height and a crouch only
            // bends the legs in mid-air instead of lowering the body.
            _pelvisBone = byName.TryGetValue("下半身", out Transform pelvis) ? pelvis : null;
            _spineBone = byName.TryGetValue("上半身", out Transform spine) ? spine : null;
            _hipsJoint = Array.IndexOf(controller.JointNames, "Hips");
            _lowerBackJoint = Array.IndexOf(controller.JointNames, "LowerBack");
            if (_pelvisBone == null)
                Debug.LogWarning("[PFNN] Herta avatar has no 下半身 bone; pelvis will not follow");
            else if (byName.TryGetValue("左足D", out Transform legRoot) &&
                     !legRoot.IsChildOf(_pelvisBone))
                Debug.LogWarning("[PFNN] Herta 左足D is not under 下半身; " +
                                 "moving the pelvis will not move the legs");

            PrepareMaterials();
            Visible = false;
            _available = true;

            Transform toeBone = byName.TryGetValue("左足先EX", out Transform toe) ? toe : null;
            Debug.Log($"[PFNN] Herta avatar ready: {_drives.Length} mapped bones, " +
                      $"{_materials.Count} materials, " +
                      $"pelvis {HeightOf(_pelvisBone):F2} m, toe {HeightOf(toeBone):F2} m");
            return true;
        }

        /// <summary>Height above the model origin, logged next to the 0.98 m
        /// PFNN hip so a height mismatch shows up in the player log without
        /// opening the scene.</summary>
        private float HeightOf(Transform bone)
        {
            return bone != null ? bone.position.y - transform.position.y : 0f;
        }

        private void PrepareMaterials()
        {
            foreach (SkinnedMeshRenderer renderer in
                     _model.GetComponentsInChildren<SkinnedMeshRenderer>(true))
            {
                renderer.updateWhenOffscreen = true;
                renderer.shadowCastingMode = ShadowCastingMode.On;
                // The wide MMD hat otherwise puts the whole face in shadow.
                renderer.receiveShadows = false;

                foreach (Material material in renderer.sharedMaterials)
                {
                    if (material == null || _materials.Contains(material)) continue;
                    _materials.Add(material);

                    // MMD eye/brow cards and hair strands are alpha-tested
                    // textures.  The FBX material description imports them as
                    // opaque, so restore the cutout here.
                    if (material.name == "髪" || material.name == "眉睫" ||
                        material.name == "目光")
                    {
                        material.SetFloat("_AlphaClip", 1f);
                        material.SetFloat("_Cutoff", 0.35f);
                        material.EnableKeyword("_ALPHATEST_ON");
                        material.renderQueue = (int)RenderQueue.AlphaTest;
                    }
                }
            }
        }

        /// <summary>Retargets the interpolated PFNN joint directions onto the
        /// MMD deform bones.  The model keeps its own bone lengths, so feet
        /// stay planted without extra IK; the root translation, the yaw, the
        /// jump lift and the hip/spine heights are copied directly.</summary>
        public void UpdatePose(float alpha, float lift = 0f)
        {
            if (!_available || !_visible || _controller == null) return;

            Vector3 rise = Vector3.up * lift;
            Quaternion root = Quaternion.Euler(
                0f, _controller.GetInterpolatedYaw(alpha) * Mathf.Rad2Deg, 0f);
            transform.position = _controller.GetInterpolatedRoot(alpha) + rise;
            transform.rotation = root;

            // Pelvis and lumbar follow the PFNN hip/spine heights so a crouch
            // or a landing actually lowers the body instead of only bending the
            // legs.  Their rotations stay at the bind pose; the limb rotations
            // below are absolute, so the two do not fight.
            if (_pelvisBone != null && _hipsJoint >= 0)
                _pelvisBone.position =
                    _controller.GetInterpolatedJoint(_hipsJoint, alpha) + rise;
            if (_spineBone != null && _lowerBackJoint >= 0)
                _spineBone.position =
                    _controller.GetInterpolatedJoint(_lowerBackJoint, alpha) + rise;

            // The aim direction is brought into model space before aligning and
            // the root yaw is applied afterwards.  Aligning in world space
            // instead would drop the yaw, because FromToRotation returns the
            // shortest arc and the spine bones are nearly vertical - their yaw
            // is exactly the twist that the shortest arc cannot express.  The
            // upper body would then keep facing the bind direction while the
            // undriven pelvis still turned with the root.
            Quaternion inverseRoot = Quaternion.Inverse(root);
            foreach (Drive drive in _drives)
            {
                Vector3 target = _controller.GetInterpolatedJoint(drive.Child, alpha) -
                                 _controller.GetInterpolatedJoint(drive.Joint, alpha);
                if (target.sqrMagnitude < 1e-10f) continue;

                Quaternion delta = Quaternion.FromToRotation(
                    drive.BindDirection, inverseRoot * target.normalized);
                drive.Bone.rotation = root * delta * drive.BindRotation;
            }
        }
    }
}
