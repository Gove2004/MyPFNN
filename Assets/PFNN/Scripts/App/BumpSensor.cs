using UnityEngine;

namespace PFNNDemo
{
    /// <summary>
    /// Short slowdown when walking into a tagged obstacle.  This is a gameplay
    /// cue, not a physics collision: the capsule is simulated analytically by
    /// the controller and the network sees the reduced move vector + bump flag.
    /// </summary>
    public sealed class BumpSensor
    {
        public const float Range = 0.75f;
        public const float ProbeHeight = 0.55f;
        public const float Duration = 0.65f;
        public const float Cooldown = 1.4f;

        private readonly int _mask;
        private float _until;
        private float _cooldownUntil;

        public BumpSensor()
        {
            int layer = LayerMask.NameToLayer("Obstacles");
            _mask = layer >= 0 ? 1 << layer : 0;
        }

        /// <summary>Returns true while the current move should be damped.</summary>
        public bool Evaluate(PfnnController controller, Vector3 move,
                             float now, float movementSpeed)
        {
            if (_mask == 0 || move.sqrMagnitude <= 1e-4f) return false;

            if (Physics.Raycast(
                    controller.RootPosition + Vector3.up * ProbeHeight,
                    PfnnController.Forward(controller.RootYaw), out _,
                    Range, _mask, QueryTriggerInteraction.Ignore) &&
                now > _cooldownUntil)
            {
                float speed = Mathf.Max(movementSpeed, 0.1f);
                _until = now + Duration / speed;
                _cooldownUntil = now + Cooldown / speed;
            }
            return now < _until;
        }

        public void Reset()
        {
            _until = 0f;
            _cooldownUntil = 0f;
        }
    }
}
