using UnityEngine;
using UnityEngine.InputSystem;

namespace PFNNDemo
{
    /// <summary>Third-person orbit camera.  Right mouse orbits, wheel zooms;
    /// movement input is taken relative to the camera's horizontal basis.</summary>
    public sealed class FollowCamera : MonoBehaviour
    {
        public Camera Camera { get; private set; }
        public Vector3 PlanarForward => Quaternion.Euler(0f, _yaw, 0f) * Vector3.forward;
        public Vector3 PlanarRight => Quaternion.Euler(0f, _yaw + 90f, 0f) * Vector3.forward;

        private Transform _target;
        private PfnnController _controller;
        private float _yaw;
        private float _pitch = 10f;
        private float _distance = 5.5f;
        private Vector3 _smoothedTarget;
        private bool _initialized;

        public void Initialize(Transform target, PfnnController controller, float yawDegrees)
        {
            Camera = GetComponent<Camera>();
            _target = target;
            _controller = controller;
            _yaw = yawDegrees;
            _pitch = 10f;
            _distance = 5.5f;
            _smoothedTarget = target.position + Vector3.up * 1.05f;
            _initialized = true;
            ApplyTransform(1f);
        }

        private void LateUpdate()
        {
            if (!_initialized) return;

            Mouse mouse = Mouse.current;
            if (mouse != null)
            {
                if (mouse.rightButton.isPressed)
                {
                    Vector2 delta = mouse.delta.ReadValue();
                    _yaw += delta.x * 0.22f;
                    _pitch -= delta.y * 0.16f;
                    _pitch = Mathf.Clamp(_pitch, -5f, 72f);
                }
                float wheel = mouse.scroll.ReadValue().y;
                if (Mathf.Abs(wheel) > 0.01f)
                {
                    // Windows reports 120 units per wheel notch while other
                    // backends report 1; normalise so one notch always moves the
                    // camera the same amount.
                    float notches = Mathf.Abs(wheel) > 8f ? wheel / 120f : wheel;
                    _distance = Mathf.Clamp(_distance - notches * 0.6f, 1.0f, 10f);
                }
            }

            Vector3 focus = _target.position + Vector3.up * 1.05f;
            _smoothedTarget = Vector3.Lerp(_smoothedTarget, focus,
                1f - Mathf.Exp(-14f * Time.deltaTime));
            ApplyTransform(1f - Mathf.Exp(-18f * Time.deltaTime));
        }

        private void ApplyTransform(float blend)
        {
            Quaternion orbit = Quaternion.Euler(_pitch, _yaw, 0f);
            Vector3 desired = _smoothedTarget - orbit * Vector3.forward * _distance;
            if (_controller != null)
            {
                float ground = _controller.SampleHeight(desired) + 0.35f;
                if (desired.y < ground) desired.y = ground;
            }

            transform.position = blend >= 0.999f ? desired
                : Vector3.Lerp(transform.position, desired, blend);
            transform.LookAt(_smoothedTarget + Vector3.up * 0.05f);
        }
    }
}
