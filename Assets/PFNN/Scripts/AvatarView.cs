using System.Collections.Generic;
using UnityEngine;

namespace PFNNDemo
{
    /// <summary>
    /// Shared base for the optional skinned displays.  XN and Herta are peers:
    /// the bootstrap only works with this type, instantiates the prefab listed
    /// by each view and cycles through the available views, while each subclass
    /// maps the controller's joint stream onto its own skeleton.  Model
    /// creation, animator stripping, bone lookup, visibility and material
    /// cleanup live here.
    /// </summary>
    public abstract class AvatarView : MonoBehaviour
    {
        /// <summary>Materials created by the view itself (not shared model
        /// assets); destroyed with the view.</summary>
        protected readonly List<Material> Materials = new List<Material>();

        private PfnnController _controller;
        private GameObject _model;
        private bool _available;
        private bool _visible;

        /// <summary>Short identifier used in logs, HUD and capture filenames.</summary>
        public abstract string Id { get; }
        public abstract string DisplayNameZh { get; }
        public abstract string DisplayNameEn { get; }
        /// <summary>Resources path of the model prefab, without extension.</summary>
        public abstract string ResourcePath { get; }
        /// <summary>Lower bound on mapped bones asserted by the autotest.</summary>
        public abstract int MinBoneCount { get; }

        /// <summary>Autotest back-shot setup: hold CaptureInput for
        /// CaptureSeconds, then place the front camera CaptureDistance metres
        /// ahead at CaptureEyeHeight looking at CaptureLookHeight.</summary>
        public virtual float CaptureSeconds => 0.5f;
        public virtual PfnnInput CaptureInput => new PfnnInput();
        public virtual float CaptureDistance => 2.4f;
        public virtual float CaptureEyeHeight => 1.05f;
        public virtual float CaptureLookHeight => 0.78f;

        public int BoneCount { get; protected set; }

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

        protected PfnnController Controller => _controller;
        protected GameObject Model => _model;

        public string LocalizedName(bool chinese)
        {
            return chinese ? DisplayNameZh : DisplayNameEn;
        }

        public bool Build(PfnnController controller, Transform parent, GameObject modelPrefab)
        {
            _controller = controller;
            transform.SetParent(parent, false);
            transform.name = Id + " Avatar";
            if (modelPrefab == null) return false;

            _model = Instantiate(modelPrefab, transform, false);
            _model.name = Id + "_Character";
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

            if (!OnModelReady(controller, byName))
            {
                Destroy(gameObject);
                return false;
            }

            PrepareMaterials();
            Visible = false;
            _available = true;
            return true;
        }

        /// <summary>Maps the model's bones onto the PFNN joints.  Return false
        /// to reject the model; the view is then destroyed.</summary>
        protected abstract bool OnModelReady(
            PfnnController controller, Dictionary<string, Transform> byName);

        protected abstract void PrepareMaterials();

        public void UpdatePose(float alpha, float lift = 0f)
        {
            if (!_available || !_visible || _controller == null) return;
            ApplyPose(alpha, lift);
        }

        protected abstract void ApplyPose(float alpha, float lift);

        protected virtual void OnDestroy()
        {
            foreach (Material material in Materials)
                if (material != null) Destroy(material);
            Materials.Clear();
        }
    }
}
