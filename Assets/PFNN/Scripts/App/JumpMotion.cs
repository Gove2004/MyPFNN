using UnityEngine;

namespace PFNNDemo
{
    /// <summary>
    /// Vertical jump arc layered on top of the locomotion-driven skeleton.
    /// The PFNN itself never sees jump physics; it only receives a held jump
    /// flag so the network selects an airborne gait.
    /// </summary>
    public sealed class JumpMotion
    {
        public const float JumpSpeed = 4.6f;
        public const float Gravity = 9.81f;

        private float _offset;
        private float _velocity;
        private bool _grounded = true;
        private bool _requested;

        public float Offset => _offset;
        public bool Grounded => _grounded;
        public bool Airborne => _offset > 0.0005f;
        public float MaxHeight { get; private set; }

        /// <summary>Queues a jump for the next fixed step (ignored in air).</summary>
        public void Request()
        {
            if (_grounded) _requested = true;
        }

        /// <summary>Consumes the request before the controller step.</summary>
        public void BeginStep()
        {
            if (_requested && _grounded)
            {
                _velocity = JumpSpeed;
                _grounded = false;
            }
            _requested = false;
        }

        /// <summary>Integrates the arc after the controller step.</summary>
        public void Integrate(float dt)
        {
            if (_grounded) return;
            _velocity -= Gravity * dt;
            _offset += _velocity * dt;
            if (_offset > MaxHeight) MaxHeight = _offset;
            if (_offset <= 0f)
            {
                _offset = 0f;
                _velocity = 0f;
                _grounded = true;
            }
        }

        /// <summary>Clears the current arc but keeps the session maximum used by the autotest.</summary>
        public void Reset()
        {
            _offset = 0f;
            _velocity = 0f;
            _grounded = true;
            _requested = false;
        }
    }
}
