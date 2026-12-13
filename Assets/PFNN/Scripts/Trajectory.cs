using System;
using UnityEngine;

namespace PFNNDemo
{
    /// <summary>
    /// 111-point target trajectory (60 Hz spacing): 60 past points, the root
    /// at index 60 and 50 future points.  Two-metre-equivalent sampling is
    /// stored in parallel arrays to keep the per-step cost allocation-free.
    /// </summary>
    public sealed class Trajectory
    {
        public const int PointCount = 111;
        public const int RootIndex = 60;
        public const int Density = 10;
        public const int SampleCount = 12;   // indices 0,10,...,110
        public const float Width = 0.5f;     // half-width of terrain sampling

        public readonly Vector3[] Positions = new Vector3[PointCount];
        public readonly Vector3[] Directions = new Vector3[PointCount];
        public readonly Vector3[] LeftSamples = new Vector3[PointCount];
        public readonly Vector3[] RightSamples = new Vector3[PointCount];
        public readonly float[,] Styles;
        public readonly int StyleCount;

        public Trajectory(int styleCount)
        {
            StyleCount = Mathf.Max(0, styleCount);
            Styles = new float[PointCount, Mathf.Max(1, styleCount)];
        }

        public Vector3 RootPosition => Positions[RootIndex];
        public Vector3 RootDirection => Directions[RootIndex];
        public float RootYaw => YawOf(Directions[RootIndex]);

        public static float YawOf(Vector3 dir)
        {
            dir.y = 0f;
            if (dir.sqrMagnitude < 1e-8f) return 0f;
            return Mathf.Atan2(dir.x, dir.z);
        }

        public static Vector3 Flat(Vector3 v)
        {
            v.y = 0f;
            return v;
        }

        public void Initialize(Vector3 position, Vector3 direction, Func<Vector3, float> height)
        {
            direction = Flat(direction);
            if (direction.sqrMagnitude < 1e-8f) direction = Vector3.forward;
            direction.Normalize();

            for (int i = 0; i < PointCount; i++)
            {
                Positions[i] = position;
                Directions[i] = direction;
                LeftSamples[i] = position;
                RightSamples[i] = position;
                for (int j = 0; j < StyleCount; j++) Styles[i, j] = 0f;
            }
            PostprocessAll(height);
        }

        public void PostprocessAll(Func<Vector3, float> height)
        {
            for (int i = 0; i < PointCount; i++) Postprocess(i, height);
        }

        public void Postprocess(int index, Func<Vector3, float> height)
        {
            Vector3 pos = Positions[index];
            pos.y = height(pos);
            Positions[index] = pos;

            Vector3 dir = Flat(Directions[index]);
            if (dir.sqrMagnitude < 1e-8f) dir = Vector3.forward;
            dir.Normalize();
            Directions[index] = dir;

            Vector3 ortho = Quaternion.Euler(0f, 90f, 0f) * dir;
            Vector3 right = pos + Width * ortho;
            right.y = height(right);
            RightSamples[index] = right;

            Vector3 left = pos - Width * ortho;
            left.y = height(left);
            LeftSamples[index] = left;
        }

        public void CopyStyles(int from, int to)
        {
            for (int j = 0; j < StyleCount; j++) Styles[to, j] = Styles[from, j];
        }

        public Matrix4x4 Matrix(int index)
        {
            return Matrix4x4.TRS(Positions[index],
                Quaternion.LookRotation(Directions[index], Vector3.up),
                Vector3.one);
        }

        public Vector3 SamplePosition(int sample)
        {
            return Positions[Mathf.Clamp(sample * Density, 0, PointCount - 1)];
        }

        public Vector3 SampleDirection(int sample)
        {
            return Directions[Mathf.Clamp(sample * Density, 0, PointCount - 1)];
        }
    }
}
