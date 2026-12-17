using System;
using System.Diagnostics;
using System.IO;
using System.IO.MemoryMappedFiles;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using UnityEngine;

namespace PFNNDemo.Inference
{
    /// <summary>
    /// Immutable network payload loaded from the Python export.  Weights stay
    /// in persistent <see cref="NativeArray{T}"/> storage: Burst jobs read them
    /// without managed copies and the GPU backend uploads straight from them.
    /// Layout is documented in <c>PFNN/export_unity.py</c>.
    /// </summary>
    public sealed class PfnnModelData : IDisposable
    {
        /// <summary>Bin count written by the exporter; used when the caller
        /// does not request a different count at load time.</summary>
        public const int DefaultBins = 50;
        public const int MinBins = 1;
        public const int MaxBins = 128;
        /// <summary>Expert weight sets shipped in the file; the phase bins
        /// are baked from these on load.</summary>
        public const int Slices = 4;
        public const int XDim = 342;
        public const int HDim = 512;
        public const int YDim = 311;
        public const uint Magic = 0x50464E4E;
        public const int Version = 3;

        /// <summary>Number of phase bins baked from the expert slices for
        /// this instance.  Chosen at load time, not fixed by the file.</summary>
        public int Bins { get; }

        public readonly NativeArray<float> XMean;
        public readonly NativeArray<float> XStd;
        public readonly NativeArray<float> YMean;
        public readonly NativeArray<float> YStd;

        public readonly NativeArray<float> W0;
        public readonly NativeArray<float> B0;
        public readonly NativeArray<float> W1;
        public readonly NativeArray<float> B1;
        public readonly NativeArray<float> W2;
        public readonly NativeArray<float> B2;

        /// <summary>Wall time spent baking the phase bins in <see cref="Load"/>.</summary>
        public long BakeMilliseconds { get; private set; }

        private bool _disposed;

        private PfnnModelData(
            NativeArray<float> xMean, NativeArray<float> xStd,
            NativeArray<float> yMean, NativeArray<float> yStd,
            NativeArray<float> w0, NativeArray<float> b0,
            NativeArray<float> w1, NativeArray<float> b1,
            NativeArray<float> w2, NativeArray<float> b2,
            int bins)
        {
            XMean = xMean; XStd = xStd; YMean = yMean; YStd = yStd;
            W0 = w0; B0 = b0; W1 = w1; B1 = b1; W2 = w2; B2 = b2;
            Bins = bins;
        }

        /// <summary>Loads the four expert slices and bakes <paramref name="bins"/>
        /// phase bins.  Pass 0 to use the bin count stored in the file header.</summary>
        public static PfnnModelData Load(string path, int bins = 0)
        {
            using var mmf = MemoryMappedFile.CreateFromFile(
                path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
            using var view = mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);

            long length = view.Capacity;
            var header = new int[7];
            view.ReadArray(0, header, 0, header.Length);
            long offset = sizeof(int) * header.Length;

            if (header[0] != unchecked((int)Magic))
                throw new InvalidDataException("pfnn_runtime.bin: bad magic");
            if (header[1] != Version ||
                header[3] != XDim || header[4] != HDim ||
                header[5] != YDim || header[6] != Slices)
            {
                throw new InvalidDataException(
                    $"pfnn_runtime.bin: unsupported layout v{header[1]} " +
                    $"{header[2]}x{header[3]}x{header[4]}x{header[5]}x{header[6]}");
            }
            if (header[2] < MinBins || header[2] > MaxBins)
                throw new InvalidDataException(
                    $"pfnn_runtime.bin: bad default bin count {header[2]}");
            if (bins == 0) bins = header[2];
            if (bins < MinBins || bins > MaxBins)
                throw new ArgumentOutOfRangeException(nameof(bins),
                    $"phase bins must be {MinBins}..{MaxBins}");

            NativeArray<float> xMean = default, xStd = default;
            NativeArray<float> yMean = default, yStd = default;
            NativeArray<float> w0 = default, b0 = default, w1 = default;
            NativeArray<float> b1 = default, w2 = default, b2 = default;
            NativeArray<float> s0 = default, sb0 = default, s1 = default;
            NativeArray<float> sb1 = default, s2 = default, sb2 = default;
            try
            {
                xMean = ReadArray(view, ref offset, XDim);
                xStd = ReadArray(view, ref offset, XDim);
                yMean = ReadArray(view, ref offset, YDim);
                yStd = ReadArray(view, ref offset, YDim);

                // The file is slice-major: for each expert slice, W0/b0/W1/b1/
                // W2/b2 in that order.  Only these four sets are shipped; the
                // phase bins the back ends consume are baked below.
                s0 = Allocate(Slices * HDim * XDim);
                sb0 = Allocate(Slices * HDim);
                s1 = Allocate(Slices * HDim * HDim);
                sb1 = Allocate(Slices * HDim);
                s2 = Allocate(Slices * YDim * HDim);
                sb2 = Allocate(Slices * YDim);
                for (int slice = 0; slice < Slices; slice++)
                {
                    ReadInto(view, ref offset, s0, slice * HDim * XDim, HDim * XDim);
                    ReadInto(view, ref offset, sb0, slice * HDim, HDim);
                    ReadInto(view, ref offset, s1, slice * HDim * HDim, HDim * HDim);
                    ReadInto(view, ref offset, sb1, slice * HDim, HDim);
                    ReadInto(view, ref offset, s2, slice * YDim * HDim, YDim * HDim);
                    ReadInto(view, ref offset, sb2, slice * YDim, YDim);
                }

                w0 = Allocate(bins * HDim * XDim);
                b0 = Allocate(bins * HDim);
                w1 = Allocate(bins * HDim * HDim);
                b1 = Allocate(bins * HDim);
                w2 = Allocate(bins * YDim * HDim);
                b2 = Allocate(bins * YDim);
            }
            catch
            {
                DisposeIfCreated(xMean, xStd, yMean, yStd, w0, b0, w1, b1, w2, b2,
                                 s0, sb0, s1, sb1, s2, sb2);
                throw;
            }

            if (offset > length)
            {
                DisposeIfCreated(xMean, xStd, yMean, yStd, w0, b0, w1, b1, w2, b2,
                                 s0, sb0, s1, sb1, s2, sb2);
                throw new InvalidDataException("pfnn_runtime.bin: truncated");
            }

            var watch = Stopwatch.StartNew();
            try
            {
                BakeBins(s0, sb0, s1, sb1, s2, sb2, w0, b0, w1, b1, w2, b2, bins);
            }
            catch
            {
                DisposeIfCreated(xMean, xStd, yMean, yStd, w0, b0, w1, b1, w2, b2,
                                 s0, sb0, s1, sb1, s2, sb2);
                throw;
            }
            watch.Stop();
            // The slices only exist to be baked; releasing them keeps the
            // steady-state footprint at the bins alone.
            DisposeIfCreated(s0, sb0, s1, sb1, s2, sb2);

            var data = new PfnnModelData(
                xMean, xStd, yMean, yStd, w0, b0, w1, b1, w2, b2, bins)
            {
                BakeMilliseconds = watch.ElapsedMilliseconds,
            };
            try
            {
                data.Validate();
            }
            catch
            {
                data.Dispose();
                throw;
            }
            return data;
        }

        private static NativeArray<float> ReadArray(
            MemoryMappedViewAccessor view, ref long offset, int count)
        {
            var result = Allocate(count);
            ReadInto(view, ref offset, result, 0, count);
            return result;
        }

        private static NativeArray<float> Allocate(int count)
        {
            return new NativeArray<float>(
                count, Allocator.Persistent, NativeArrayOptions.UninitializedMemory);
        }

        private static void ReadInto(
            MemoryMappedViewAccessor view, ref long offset,
            NativeArray<float> destination, int destinationOffset, int count)
        {
            // One temporary block at a time: the largest is a 512x512 matrix,
            // so no managed copy of the whole file is ever allocated.
            var temp = new float[count];
            view.ReadArray(offset, temp, 0, count);
            offset += (long)count * sizeof(float);
            destination.GetSubArray(destinationOffset, count).CopyFrom(temp);
        }

        private void Validate()
        {
            for (int i = 0; i < XDim; i++)
            {
                if (!(XStd[i] > 1e-12f) || float.IsNaN(XMean[i]))
                    throw new InvalidDataException($"X normalisation invalid at {i}");
            }
            for (int i = 0; i < YDim; i++)
            {
                if (!(YStd[i] > 1e-12f) || float.IsNaN(YMean[i]))
                    throw new InvalidDataException($"Y normalisation invalid at {i}");
            }
        }

        /// <summary>Bakes <paramref name="bins"/> phase bins from the
        /// <see cref="Slices"/> expert weight sets.  A bin is the cubic
        /// parameter blend of four consecutive slices, evaluated in float64
        /// and rounded once to float32 - the same order of operations as
        /// <c>export_unity._cubic</c>, so the default 50 bins match the
        /// precomputed export bit for bit.</summary>
        private static void BakeBins(
            NativeArray<float> s0, NativeArray<float> sb0,
            NativeArray<float> s1, NativeArray<float> sb1,
            NativeArray<float> s2, NativeArray<float> sb2,
            NativeArray<float> w0, NativeArray<float> b0,
            NativeArray<float> w1, NativeArray<float> b1,
            NativeArray<float> w2, NativeArray<float> b2,
            int bins)
        {
            JobHandle handle = default;
            for (int bin = 0; bin < bins; bin++)
            {
                double pscale = Slices * ((double)bin / bins);
                double mu = pscale - Math.Floor(pscale);
                int k1 = (int)pscale % Slices;
                int k0 = (k1 + Slices - 1) % Slices;
                int k2 = (k1 + 1) % Slices;
                int k3 = (k1 + 2) % Slices;

                handle = ScheduleBlend(s0, w0, HDim * XDim, bin, k0, k1, k2, k3, mu, handle);
                handle = ScheduleBlend(sb0, b0, HDim, bin, k0, k1, k2, k3, mu, handle);
                handle = ScheduleBlend(s1, w1, HDim * HDim, bin, k0, k1, k2, k3, mu, handle);
                handle = ScheduleBlend(sb1, b1, HDim, bin, k0, k1, k2, k3, mu, handle);
                handle = ScheduleBlend(s2, w2, YDim * HDim, bin, k0, k1, k2, k3, mu, handle);
                handle = ScheduleBlend(sb2, b2, YDim, bin, k0, k1, k2, k3, mu, handle);
            }
            handle.Complete();
        }

        private static JobHandle ScheduleBlend(
            NativeArray<float> source, NativeArray<float> bins, int count, int bin,
            int k0, int k1, int k2, int k3, double mu, JobHandle dependency)
        {
            var job = new BlendBinsJob
            {
                Source = source,
                Destination = bins.GetSubArray(bin * count, count),
                Count = count,
                K0 = k0,
                K1 = k1,
                K2 = k2,
                K3 = k3,
                Mu = mu,
            };
            return job.Schedule(count, 32, dependency);
        }

        /// <summary>Elementwise cubic blend of four expert slices into one
        /// phase bin.  Deterministic float mode forbids FMA contraction and
        /// reassociation, so the float64 result matches the Python reference
        /// exactly before the single float32 rounding.</summary>
        [BurstCompile(FloatMode = FloatMode.Deterministic)]
        private struct BlendBinsJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<float> Source;
            [WriteOnly] public NativeArray<float> Destination;
            public int Count;
            public int K0, K1, K2, K3;
            public double Mu;

            public void Execute(int i)
            {
                double y0 = Source[K0 * Count + i];
                double y1 = Source[K1 * Count + i];
                double y2 = Source[K2 * Count + i];
                double y3 = Source[K3 * Count + i];

                double blend =
                    ((((-0.5 * y0 + 1.5 * y1) - 1.5 * y2) + 0.5 * y3) * Mu * Mu * Mu) +
                    ((((y0 - 2.5 * y1) + 2.0 * y2) - 0.5 * y3) * Mu * Mu) +
                    ((-0.5 * y0 + 0.5 * y2) * Mu);
                Destination[i] = (float)(blend + y1);
            }
        }

        public int BinForPhase(float phase)
        {
            if (float.IsNaN(phase)) return 0;
            phase -= Mathf.Floor(phase);
            int bin = (int)(phase * Bins);
            return bin < 0 ? 0 : (bin >= Bins ? Bins - 1 : bin);
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            DisposeIfCreated(XMean, XStd, YMean, YStd, W0, B0, W1, B1, W2, B2);
        }

        private static void DisposeIfCreated(params NativeArray<float>[] arrays)
        {
            foreach (var array in arrays)
                if (array.IsCreated) array.Dispose();
        }
    }
}
