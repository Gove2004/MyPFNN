using UnityEngine;

namespace PFNNDemo
{
    /// <summary>Draws the 111-point target trajectory, future samples and the
    /// steering arrows as lightweight line renderers and markers.</summary>
    public sealed class TrajectoryRenderer : MonoBehaviour
    {
        private PfnnController _controller;
        private LineRenderer _line;
        private LineRenderer _arrow;
        private Transform _arrowHead;
        private Transform[] _markers;
        private Material _markerPast;
        private Material _markerFuture;
        private bool _visible = true;

        public bool Visible
        {
            get => _visible;
            set { _visible = value; Apply(); }
        }

        public void Build(PfnnController controller, Transform parent)
        {
            _controller = controller;
            transform.SetParent(parent, false);
            transform.name = "Trajectory";

            Material lineMaterial = MakeUnlit(new Color(1f, 1f, 1f, 1f));
            _line = new GameObject("Path").AddComponent<LineRenderer>();
            _line.transform.SetParent(transform, false);
            _line.material = lineMaterial;
            _line.useWorldSpace = true;
            _line.widthMultiplier = 0.018f;
            _line.numCapVertices = 2;
            _line.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            _line.receiveShadows = false;
            _line.positionCount = Trajectory.PointCount;

            Gradient gradient = new Gradient();
            gradient.SetKeys(
                new[]
                {
                    new GradientColorKey(new Color(0.75f, 0.80f, 0.90f), 0f),
                    new GradientColorKey(new Color(1f, 1f, 1f), 0.54f),
                    new GradientColorKey(new Color(0.30f, 0.85f, 1f), 0.62f),
                    new GradientColorKey(new Color(0.30f, 0.85f, 1f), 1f),
                },
                new[]
                {
                    new GradientAlphaKey(0.05f, 0f),
                    new GradientAlphaKey(0.35f, 0.54f),
                    new GradientAlphaKey(0.95f, 0.60f),
                    new GradientAlphaKey(0.25f, 1f),
                });
            _line.colorGradient = gradient;

            _markerPast = MakeUnlit(new Color(0.65f, 0.72f, 0.85f, 0.85f));
            _markerFuture = MakeUnlit(new Color(0.30f, 0.85f, 1f, 0.95f));
            _markers = new Transform[Trajectory.SampleCount];
            for (int i = 0; i < _markers.Length; i++)
            {
                _markers[i] = MakeMarker("Sample" + i,
                    i * Trajectory.Density <= Trajectory.RootIndex ? _markerPast : _markerFuture);
            }

            _arrow = new GameObject("TargetArrow").AddComponent<LineRenderer>();
            _arrow.transform.SetParent(transform, false);
            _arrow.material = MakeUnlit(new Color(1f, 0.55f, 0.15f, 0.9f));
            _arrow.useWorldSpace = true;
            _arrow.widthMultiplier = 0.025f;
            _arrow.positionCount = 2;
            _arrow.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            _arrow.receiveShadows = false;

            _arrowHead = GameObject.CreatePrimitive(PrimitiveType.Cube).transform;
            _arrowHead.name = "ArrowHead";
            Destroy(_arrowHead.GetComponent<Collider>());
            _arrowHead.SetParent(transform, false);
            _arrowHead.GetComponent<MeshRenderer>().sharedMaterial = _arrow.material;
            _arrowHead.localScale = new Vector3(0.09f, 0.02f, 0.18f);
        }

        private Transform MakeMarker(string name, Material material)
        {
            Transform t = GameObject.CreatePrimitive(PrimitiveType.Sphere).transform;
            t.name = name;
            Destroy(t.GetComponent<Collider>());
            t.SetParent(transform, false);
            var renderer = t.GetComponent<MeshRenderer>();
            renderer.sharedMaterial = material;
            renderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            renderer.receiveShadows = false;
            t.localScale = Vector3.one * 0.06f;
            return t;
        }

        private static Material MakeUnlit(Color color)
        {
            Shader shader = Shader.Find("Universal Render Pipeline/Particles/Unlit");
            if (shader == null) shader = Shader.Find("Universal Render Pipeline/Unlit");
            if (shader == null) shader = Shader.Find("Sprites/Default");
            var material = new Material(shader);
            if (material.HasProperty("_BaseColor")) material.SetColor("_BaseColor", color);
            material.color = color;
            return material;
        }

        public void UpdateVisual()
        {
            if (_controller == null || _line == null) return;

            Vector3 lift = Vector3.up * 0.03f;
            for (int i = 0; i < Trajectory.PointCount; i++)
                _line.SetPosition(i, _controller.Trajectory.Positions[i] + lift);

            for (int i = 0; i < _markers.Length; i++)
            {
                int index = i * Trajectory.Density;
                _markers[i].position = _controller.Trajectory.Positions[index] + Vector3.up * 0.07f;
            }

            Vector3 root = _controller.RootPosition + Vector3.up * 0.10f;
            Vector3 target = _controller.TargetDirection;
            target.y = 0f;
            if (target.sqrMagnitude < 1e-6f) target = Vector3.forward;
            target.Normalize();
            Vector3 end = root + target * 1.35f;
            _arrow.SetPosition(0, root);
            _arrow.SetPosition(1, end);
            _arrowHead.position = end;
            _arrowHead.rotation = Quaternion.LookRotation(target, Vector3.up);
        }

        private void Apply()
        {
            if (_line != null) _line.enabled = _visible;
            if (_arrow != null) _arrow.enabled = _visible;
            if (_arrowHead != null) _arrowHead.gameObject.SetActive(_visible);
            if (_markers != null)
                foreach (Transform marker in _markers)
                    marker.gameObject.SetActive(_visible);
        }
    }
}
