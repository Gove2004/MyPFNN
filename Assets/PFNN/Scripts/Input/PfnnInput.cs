using UnityEngine;

namespace PFNNDemo
{
    /// <summary>Per-step user intent consumed by <see cref="PfnnController"/>.</summary>
    public struct PfnnInput
    {
        /// <summary>Desired world-space move direction (XZ); length 0..1.</summary>
        public Vector3 MoveDirection;
        /// <summary>-1..1; rotates the target direction by Turn * 60 degrees per step.</summary>
        public float Turn;
        public bool Jog;
        public bool Crouch;
        public bool Jump;
        public bool Bump;
    }
}
