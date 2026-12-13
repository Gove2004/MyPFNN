using System;
using UnityEngine;

namespace PFNNDemo
{
    /// <summary>
    /// Faithful runtime port of the original ``BioAnimation_Original``
    /// controller: 111-point trajectory, 342-feature input construction,
    /// phase-bin network, root/trajectory correction and posture blending.
    /// The renderer is decoupled (see Mannequin) and interpolation between
    /// fixed 60 Hz steps is exposed for smooth visuals.
    /// </summary>
    public sealed class PfnnController
    {
        public const int JointCount = 31;
        public const int StyleCount = 6;
        public const float UnitScale = 100f;

        /// <summary>PFNN was trained on 60 Hz mocap, so inference is locked to
        /// 60 Hz.  Render frame rate can vary independently; the bootstrap
        /// runs zero or more 1/60 s steps per display frame.</summary>
        public const float SimulationHz = 60f;
        public const float StepDt = 1f / 60f;

        private const int RootIndex = Trajectory.RootIndex;
        private const int Density = Trajectory.Density;
        private const int PointCount = Trajectory.PointCount;

        private static readonly float[] StyleBias = { 1f, 1f, 2.5f, 1f, 1f, 1f };

        public PfnnNetwork Network { get; private set; }
        public Trajectory Trajectory { get; private set; }
        public bool IsInitialized { get; private set; }

        public float TargetBlending = 0.25f;
        public float GaitTransition = 0.25f;
        public float TrajectoryCorrection = 1f;

        public Vector3 RootPosition { get; private set; }
        public float RootYaw { get; private set; }
        public Vector3 PreviousRootPosition { get; private set; }
        public float PreviousRootYaw { get; private set; }

        public float Phase { get; private set; }
        public float Speed { get; private set; }
        public float Damping { get; private set; }
        public Vector3 TargetDirection { get; private set; }
        public Vector3 TargetVelocity { get; private set; }
        public readonly float[] Styles = new float[StyleCount];
        public readonly Vector3[] Positions = new Vector3[JointCount];
        public readonly Vector3[] PreviousPositions = new Vector3[JointCount];
        public readonly Vector3[] Velocities = new Vector3[JointCount];
        public string[] JointNames { get; private set; }
        public int[] JointParents { get; private set; }

        private Terrain _terrain;
        private Func<Vector3, float> _height;
        private int _obstacleMask;
        private PfnnJointInfo _jointInfo;

        private readonly float[] _x = new float[PfnnNetwork.XDim];
        private readonly float[] _y = new float[PfnnNetwork.YDim];
        private readonly float[] _targetStyles = new float[StyleCount];
        private readonly Vector3[] _blend = new Vector3[PointCount];

        public void Initialize(Terrain terrain, PfnnNetwork network, PfnnJointInfo joints,
                               Vector3 spawnPosition, float spawnYaw)
        {
            _terrain = terrain;
            Network = network;
            JointNames = joints.names;
            JointParents = joints.parents;
            _height = SampleHeight;
            _obstacleMask = LayerMask.NameToLayer("Obstacles") is int l and >= 0 ? 1 << l : 0;
            _jointInfo = joints;

            spawnPosition.y = SampleHeight(spawnPosition);
            RootPosition = spawnPosition;
            RootYaw = spawnYaw;
            PreviousRootPosition = spawnPosition;
            PreviousRootYaw = spawnYaw;
            Phase = 0f;
            Speed = 0f;
            Damping = 0f;

            Quaternion yawRot = Quaternion.Euler(0f, spawnYaw, 0f);
            for (int i = 0; i < JointCount; i++)
            {
                Vector3 offset = new Vector3(joints.rest_pose_flat[i * 3 + 0],
                                             joints.rest_pose_flat[i * 3 + 1],
                                             joints.rest_pose_flat[i * 3 + 2]);
                Positions[i] = spawnPosition + yawRot * offset;
                PreviousPositions[i] = Positions[i];
                Velocities[i] = Vector3.zero;
            }

            TargetDirection = Forward(spawnYaw);
            TargetVelocity = Vector3.zero;
            for (int i = 0; i < StyleCount; i++) Styles[i] = i == 0 ? 1f : 0f;

            Trajectory = new Trajectory(StyleCount);
            Trajectory.Initialize(spawnPosition, TargetDirection, _height);
            for (int i = 0; i < PointCount; i++)
                Trajectory.Styles[i, 0] = 1f;

            IsInitialized = true;
        }

        public float SampleHeight(Vector3 world)
        {
            if (_terrain == null) return 0f;
            TerrainData data = _terrain.terrainData;
            Vector3 origin = _terrain.transform.position;
            Vector3 size = data.size;
            float u = (world.x - origin.x) / size.x;
            float v = (world.z - origin.z) / size.z;
            if (u < 0f || u > 1f || v < 0f || v > 1f) return origin.y;
            return origin.y + data.GetInterpolatedHeight(u, v);
        }

        public Vector3 GetInterpolatedJoint(int index, float alpha)
        {
            return Vector3.Lerp(PreviousPositions[index], Positions[index], alpha);
        }

        public Vector3 GetInterpolatedRoot(float alpha)
        {
            return Vector3.Lerp(PreviousRootPosition, RootPosition, alpha);
        }

        public float GetInterpolatedYaw(float alpha)
        {
            return Mathf.LerpAngle(PreviousRootYaw * Mathf.Rad2Deg,
                                   RootYaw * Mathf.Rad2Deg, alpha) * Mathf.Deg2Rad;
        }

        public static Vector3 Forward(float yaw)
        {
            return new Vector3(Mathf.Sin(yaw), 0f, Mathf.Cos(yaw));
        }

        public void Step(in PfnnInput input)
        {
            if (!IsInitialized) return;

            PreviousRootPosition = RootPosition;
            PreviousRootYaw = RootYaw;
            Array.Copy(Positions, PreviousPositions, JointCount);

            Vector3 move = Trajectory.Flat(input.MoveDirection);
            bool moving = move.sqrMagnitude > 1e-4f;
            if (moving) move.Normalize();
            else move = Vector3.zero;

            if (Mathf.Abs(input.Turn) > 1e-5f)
                TargetDirection = Quaternion.AngleAxis(input.Turn * 60f, Vector3.up) * TargetDirection;
            if (moving)
            {
                TargetDirection = Vector3.Lerp(TargetDirection, move, TargetBlending);
                TargetDirection = Trajectory.Flat(TargetDirection).normalized;
            }
            TargetVelocity = Vector3.Lerp(TargetVelocity, move, TargetBlending);

            _targetStyles[0] = (!moving && !input.Crouch && !input.Jump && !input.Bump) ? 1f : 0f;
            _targetStyles[1] = (moving && !input.Jog && !input.Crouch && !input.Bump) ? 1f : 0f;
            _targetStyles[2] = (moving && input.Jog) ? 1f : 0f;
            _targetStyles[3] = input.Crouch ? 1f : 0f;
            _targetStyles[4] = input.Jump ? 1f : 0f;
            _targetStyles[5] = input.Bump ? 1f : 0f;
            for (int i = 0; i < StyleCount; i++)
                Styles[i] = Mathf.Lerp(Styles[i], _targetStyles[i], GaitTransition);

            for (int i = 0; i < StyleCount; i++)
                Trajectory.Styles[RootIndex, i] = Styles[i];

            PredictFutureTrajectory();

            Matrix4x4 currentRoot = Trajectory.Matrix(RootIndex);
            Matrix4x4 previousRoot = Trajectory.Matrix(RootIndex - 1);
            Matrix4x4 inverseCurrent = currentRoot.inverse;
            Matrix4x4 inversePrevious = previousRoot.inverse;
            Vector3 currentRootPosition = Trajectory.Positions[RootIndex];

            BuildInput(inverseCurrent, inversePrevious, currentRootPosition);
            Network.Infer(_x, Phase, _y);

            float rest = Mathf.Pow(1f - Styles[0], 0.25f);
            Damping = 1f - (rest * 0.9f + 0.1f);
            Phase = Mathf.Repeat(Phase + (1f - Damping) * _y[PfnnNetwork.PhaseIndex], 1f);

            // Past trajectory shifts before the root is advanced (original order).
            ShiftPastPoints();

            // Advance the root.
            Vector3 rootDelta = rest * new Vector3(_y[0], 0f, _y[1]) / UnitScale;
            Quaternion currentRotation = Quaternion.LookRotation(Trajectory.Directions[RootIndex], Vector3.up);
            Vector3 nextRootPosition = currentRootPosition + currentRotation * rootDelta;
            float nextRootYaw = Trajectory.YawOf(Trajectory.Directions[RootIndex]) - rest * _y[2];

            nextRootPosition = ClampRootAgainstObstacles(currentRootPosition, nextRootPosition);

            Trajectory.Positions[RootIndex] = nextRootPosition;
            Trajectory.Directions[RootIndex] = Forward(nextRootYaw);
            Trajectory.Postprocess(RootIndex, _height);

            Quaternion nextRotation = Quaternion.LookRotation(Trajectory.Directions[RootIndex], Vector3.up);
            Vector3 rootDeltaWorld = nextRotation * rootDelta;
            for (int i = RootIndex + 1; i < PointCount; i++)
                Trajectory.Positions[i] += rootDeltaWorld;

            ApplyPredictedFutureTrajectory(nextRootPosition, nextRotation, rootDeltaWorld);
            PostprocessFutureTrajectory();

            // Posture: blend previous local position + velocity with prediction.
            const int opos = 32;              // 8 + 4 trajectory channels * 6 samples
            const int ovel = opos + JointCount * 3;
            for (int i = 0; i < JointCount; i++)
            {
                Vector3 localPosition = new Vector3(_y[opos + i * 3 + 0],
                                                    _y[opos + i * 3 + 1],
                                                    _y[opos + i * 3 + 2]) / UnitScale;
                Vector3 localVelocity = new Vector3(_y[ovel + i * 3 + 0],
                                                    _y[ovel + i * 3 + 1],
                                                    _y[ovel + i * 3 + 2]) / UnitScale;
                Vector3 previousLocal = inverseCurrent.MultiplyPoint3x4(Positions[i]) + localVelocity;
                Vector3 blendedLocal = Vector3.Lerp(previousLocal, localPosition, 0.5f);
                Positions[i] = currentRoot.MultiplyPoint3x4(blendedLocal);
                Velocities[i] = currentRoot.MultiplyVector(localVelocity);
            }

            Speed = (nextRootPosition - currentRootPosition).magnitude / StepDt;
            RootPosition = nextRootPosition;
            RootYaw = nextRootYaw;
        }

        private Vector3 ClampRootAgainstObstacles(Vector3 from, Vector3 to)
        {
            if (_obstacleMask == 0) return to;
            Vector3 a = from + Vector3.up * 0.55f;
            Vector3 b = to + Vector3.up * 0.55f;
            if (Physics.Linecast(a, b, out RaycastHit hit, _obstacleMask,
                                 QueryTriggerInteraction.Ignore))
            {
                Vector3 direction = b - a;
                if (direction.sqrMagnitude > 1e-8f)
                {
                    direction.Normalize();
                    Vector3 clamped = hit.point - direction * 0.04f;
                    clamped.y = to.y;
                    return clamped;
                }
            }
            return to;
        }

        /// <summary>Re-seat the controller on another terrain (map switch).</summary>
        public void Reset(Terrain terrain, Vector3 spawnPosition, float spawnYaw)
        {
            Initialize(terrain, Network, _jointInfo, spawnPosition, spawnYaw);
        }

        private void ShiftPastPoints()
        {
            for (int i = 0; i < RootIndex; i++)
            {
                Trajectory.Positions[i] = Trajectory.Positions[i + 1];
                Trajectory.Directions[i] = Trajectory.Directions[i + 1];
                Trajectory.LeftSamples[i] = Trajectory.LeftSamples[i + 1];
                Trajectory.RightSamples[i] = Trajectory.RightSamples[i + 1];
                for (int j = 0; j < StyleCount; j++)
                    Trajectory.Styles[i, j] = Trajectory.Styles[i + 1, j];
            }
        }

        private float PoolBias()
        {
            float bias = 0f;
            for (int i = 0; i < StyleCount; i++) bias += Styles[i] * StyleBias[i];
            return bias;
        }

        private void PredictFutureTrajectory()
        {
            Vector3[] pos = Trajectory.Positions;
            Vector3[] dir = Trajectory.Directions;
            _blend[RootIndex] = pos[RootIndex];
            float velBoost = PoolBias();
            float rescale = 1f / (PointCount - (RootIndex + 1f));

            for (int i = RootIndex + 1; i < PointCount; i++)
            {
                float p = (i - RootIndex) / (float)RootIndex;
                float scalePos = 1f - Mathf.Pow(1f - p, 0.75f);
                float scaleDir = 1f - Mathf.Pow(1f - p, 1.25f);
                Vector3 segment = pos[i] - pos[i - 1];
                _blend[i] = _blend[i - 1] + Vector3.Lerp(segment,
                    velBoost * rescale * TargetVelocity, scalePos);
                Vector3 d = Vector3.Lerp(dir[i], TargetDirection, scaleDir);
                if (d.sqrMagnitude < 1e-8f) d = dir[i];
                dir[i] = d.normalized;
                Trajectory.CopyStyles(RootIndex, i);
            }
            for (int i = RootIndex + 1; i < PointCount; i++) pos[i] = _blend[i];

            for (int i = RootIndex; i < PointCount; i += Density)
                Trajectory.Postprocess(i, _height);

            for (int i = RootIndex + 1; i < PointCount; i++)
            {
                int prev = i - (i % Density);
                int next = Mathf.Min(prev + Density, PointCount - 1);
                float f = (i % Density) / (float)Density;
                pos[i] = Vector3.Lerp(pos[prev], pos[next], f);
                Vector3 d = Vector3.Lerp(dir[prev], dir[next], f);
                dir[i] = d.sqrMagnitude < 1e-8f ? dir[prev] : d.normalized;
                Trajectory.LeftSamples[i] = Vector3.Lerp(
                    Trajectory.LeftSamples[prev], Trajectory.LeftSamples[next], f);
                Trajectory.RightSamples[i] = Vector3.Lerp(
                    Trajectory.RightSamples[prev], Trajectory.RightSamples[next], f);
            }

            CollisionChecks(RootIndex + 1);
        }

        private void ApplyPredictedFutureTrajectory(Vector3 nextRootPosition,
                                                    Quaternion nextRotation,
                                                    Vector3 rootDeltaWorld)
        {
            for (int i = RootIndex + 1; i < PointCount; i++)
            {
                int k = i / Density - RootIndex / Density;
                float m = Mathf.Repeat((i - RootIndex) / (float)Density, 1f);

                float posX = InterpolateOutput(8 + 0 * 6, k, m);
                float posZ = InterpolateOutput(8 + 1 * 6, k, m);
                float dirX = InterpolateOutput(8 + 2 * 6, k, m);
                float dirZ = InterpolateOutput(8 + 3 * 6, k, m);

                Vector3 predictedPos = nextRootPosition +
                                       nextRotation * new Vector3(posX, 0f, posZ) / UnitScale;
                Vector3 predictedDir = nextRotation * new Vector3(dirX, 0f, dirZ);
                if (predictedDir.sqrMagnitude < 1e-8f) predictedDir = nextRotation * Vector3.forward;
                predictedDir.Normalize();

                Trajectory.Positions[i] = Vector3.Lerp(Trajectory.Positions[i],
                                                       predictedPos, TrajectoryCorrection);
                Vector3 d = Vector3.Lerp(Trajectory.Directions[i], predictedDir,
                                         TrajectoryCorrection);
                if (d.sqrMagnitude < 1e-8f) d = Trajectory.Directions[i];
                Trajectory.Directions[i] = d.normalized;
            }
        }

        private float InterpolateOutput(int baseOffset, int k, float m)
        {
            float a = _y[Mathf.Clamp(baseOffset + k, 0, PfnnNetwork.YDim - 1)];
            if (k >= 5 || m <= 0f) return a;
            float b = _y[Mathf.Clamp(baseOffset + k + 1, 0, PfnnNetwork.YDim - 1)];
            return Mathf.Lerp(a, b, m);
        }

        private void PostprocessFutureTrajectory()
        {
            for (int i = RootIndex + Density; i < PointCount; i += Density)
                Trajectory.Postprocess(i, _height);

            for (int i = RootIndex + 1; i < PointCount; i++)
            {
                int prev = i - (i % Density);
                int next = Mathf.Min(prev + Density, PointCount - 1);
                float f = (i % Density) / (float)Density;
                Trajectory.Positions[i] = Vector3.Lerp(
                    Trajectory.Positions[prev], Trajectory.Positions[next], f);
                Vector3 d = Vector3.Lerp(Trajectory.Directions[prev],
                                         Trajectory.Directions[next], f);
                Trajectory.Directions[i] = d.sqrMagnitude < 1e-8f
                    ? Trajectory.Directions[prev] : d.normalized;
                Trajectory.LeftSamples[i] = Vector3.Lerp(
                    Trajectory.LeftSamples[prev], Trajectory.LeftSamples[next], f);
                Trajectory.RightSamples[i] = Vector3.Lerp(
                    Trajectory.RightSamples[prev], Trajectory.RightSamples[next], f);
            }

            CollisionChecks(RootIndex);
        }

        private void CollisionChecks(int start)
        {
            if (_obstacleMask == 0) return;
            const float safety = 0.5f;
            for (int i = start; i < PointCount; i++)
            {
                Vector3 previous = Trajectory.Positions[i - 1];
                Vector3 current = Trajectory.Positions[i];
                Vector3 delta = current - previous;
                if (delta.sqrMagnitude < 1e-8f) continue;
                Vector3 test = previous + safety * delta.normalized;
                if (Physics.Raycast(previous, test - previous, out RaycastHit hit,
                                    Vector3.Distance(previous, test), _obstacleMask,
                                    QueryTriggerInteraction.Ignore))
                {
                    Vector3 corrected = test + safety * (previous - test).normalized;
                    Trajectory.Positions[i] = corrected;
                }
            }
        }

        private void BuildInput(Matrix4x4 inverseCurrent, Matrix4x4 inversePrevious,
                                Vector3 currentRootPosition)
        {
            // 0..47: 12 positions + 12 directions (x,z)
            for (int s = 0; s < Trajectory.SampleCount; s++)
            {
                int idx = s * Density;
                Vector3 p = inverseCurrent.MultiplyPoint3x4(Trajectory.Positions[idx]);
                Vector3 d = inverseCurrent.MultiplyVector(Trajectory.Directions[idx]);
                _x[12 * 0 + s] = p.x * UnitScale;
                _x[12 * 1 + s] = p.z * UnitScale;
                _x[12 * 2 + s] = d.x;
                _x[12 * 3 + s] = d.z;
            }
            // 48..119: six gait channels, sample-major per channel
            for (int j = 0; j < StyleCount; j++)
                for (int s = 0; s < Trajectory.SampleCount; s++)
                    _x[48 + j * 12 + s] = Trajectory.Styles[s * Density, j];

            // 120..305: 31 joint positions and velocities in previous-root space
            for (int i = 0; i < JointCount; i++)
            {
                Vector3 p = inversePrevious.MultiplyPoint3x4(Positions[i]);
                Vector3 v = inversePrevious.MultiplyVector(Velocities[i]);
                _x[120 + i * 3 + 0] = p.x * UnitScale;
                _x[120 + i * 3 + 1] = p.y * UnitScale;
                _x[120 + i * 3 + 2] = p.z * UnitScale;
                _x[213 + i * 3 + 0] = v.x * UnitScale;
                _x[213 + i * 3 + 1] = v.y * UnitScale;
                _x[213 + i * 3 + 2] = v.z * UnitScale;
            }

            // 306..341: right / centre / left terrain heights
            for (int s = 0; s < Trajectory.SampleCount; s++)
            {
                int idx = s * Density;
                _x[306 + s] = (Trajectory.RightSamples[idx].y - currentRootPosition.y) * UnitScale;
                _x[318 + s] = (Trajectory.Positions[idx].y - currentRootPosition.y) * UnitScale;
                _x[330 + s] = (Trajectory.LeftSamples[idx].y - currentRootPosition.y) * UnitScale;
            }
        }
    }
}
