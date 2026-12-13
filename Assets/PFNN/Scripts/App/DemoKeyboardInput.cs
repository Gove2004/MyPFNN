using UnityEngine;
using UnityEngine.InputSystem;

namespace PFNNDemo
{
    /// <summary>Maps the local keyboard to a camera-relative <see cref="PfnnInput"/>.</summary>
    public sealed class DemoKeyboardInput
    {
        private readonly FollowCamera _camera;
        private readonly PfnnController _controller;
        private readonly BumpSensor _bump = new BumpSensor();

        public DemoKeyboardInput(FollowCamera camera, PfnnController controller)
        {
            _camera = camera;
            _controller = controller;
        }

        public PfnnInput Read(float now, float movementSpeed)
        {
            var input = new PfnnInput();
            Keyboard keyboard = Keyboard.current;
            if (keyboard == null) return input;

            float x = 0f;
            float z = 0f;
            if (keyboard.wKey.isPressed) z += 1f;
            if (keyboard.sKey.isPressed) z -= 1f;
            if (keyboard.dKey.isPressed) x += 1f;
            if (keyboard.aKey.isPressed) x -= 1f;

            Vector3 move = _camera.PlanarForward * z + _camera.PlanarRight * x;
            if (move.sqrMagnitude > 1f) move.Normalize();

            input.MoveDirection = move;
            input.Jog = keyboard.leftShiftKey.isPressed || keyboard.rightShiftKey.isPressed;
            input.Crouch = keyboard.leftCtrlKey.isPressed || keyboard.rightCtrlKey.isPressed;
            input.Jump = keyboard.spaceKey.isPressed;
            input.Bump = _bump.Evaluate(_controller, move, now, movementSpeed);
            if (input.Bump) input.MoveDirection *= 0.35f;
            return input;
        }

        public void Reset()
        {
            _bump.Reset();
        }
    }
}
