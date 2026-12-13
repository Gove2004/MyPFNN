using System;
using System.IO;
using System.IO.MemoryMappedFiles;
using Unity.Collections;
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
        public const int Bins = 50;
        public const int XDim = 342;
        public const int HDim = 512;
        public const int YDim = 311;
        public const uint Magic = 0x50464E4E;
        public const int Version = 2;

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

        public long ByteLength { get; }

        private bool _disposed;

        private PfnnModelData(
            NativeArray<float> xMean, NativeArray<float> xStd,
            NativeArray<float> yMean, NativeArray<float> yStd,
            NativeArray<float> w0, NativeArray<float> b0,
            NativeArray<float> w1, NativeArray<float> b1,
            NativeArray<float> w2, NativeArray<float> b2,
            long byteLength)
        {
            XMean = xMean; XStd = xStd; YMean = yMean; YStd = yStd;
            W0 = w0; B0 = b0; W1 = w1; B1 = b1; W2 = w2; B2 = b2;
            ByteLength = byteLength;
        }

        public static PfnnModelData Load(string path)
        {
            using var mmf = MemoryMappedFile.CreateFromFile(
                path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
            using var view = mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);

            long length = view.Capacity;
            var header = new int[6];
            view.ReadArray(0, header, 0, header.Length);
            long offset = sizeof(int) * header.Length;

            if (header[0] != unchecked((int)Magic))
                throw new InvalidDataException("pfnn_runtime.bin: bad magic");
            if (header[1] != Version ||
                header[2] != Bins || header[3] != XDim ||
                header[4] != HDim || header[5] != YDim)
            {
                throw new InvalidDataException(
                    $"pfnn_runtime.bin: unsupported layout v{header[1]} " +
                    $"{header[2]}x{header[3]}x{header[4]}x{header[5]}");
            }

            NativeArray<float> xMean = default, xStd = default;
            NativeArray<float> yMean = default, yStd = default;
            NativeArray<float> w0 = default, b0 = default, w1 = default;
            NativeArray<float> b1 = default, w2 = default, b2 = default;
            try
            {
                xMean = ReadArray(view, ref offset, XDim);
                xStd = ReadArray(view, ref offset, XDim);
                yMean = ReadArray(view, ref offset, YDim);
                yStd = ReadArray(view, ref offset, YDim);

                // The file is bin-major: for each bin, W0/b0/W1/b1/W2/b2 in
                // that order.  Append each block into its persistent array.
                w0 = Allocate(Bins * HDim * XDim);
                b0 = Allocate(Bins * HDim);
                w1 = Allocate(Bins * HDim * HDim);
                b1 = Allocate(Bins * HDim);
                w2 = Allocate(Bins * YDim * HDim);
                b2 = Allocate(Bins * YDim);
                for (int bin = 0; bin < Bins; bin++)
                {
                    ReadInto(view, ref offset, w0, bin * HDim * XDim, HDim * XDim);
                    ReadInto(view, ref offset, b0, bin * HDim, HDim);
                    ReadInto(view, ref offset, w1, bin * HDim * HDim, HDim * HDim);
                    ReadInto(view, ref offset, b1, bin * HDim, HDim);
                    ReadInto(view, ref offset, w2, bin * YDim * HDim, YDim * HDim);
                    ReadInto(view, ref offset, b2, bin * YDim, YDim);
                }
            }
            catch
            {
                DisposeIfCreated(xMean, xStd, yMean, yStd, w0, b0, w1, b1, w2, b2);
                throw;
            }

            if (offset > length)
            {
                DisposeIfCreated(xMean, xStd, yMean, yStd, w0, b0, w1, b1, w2, b2);
                throw new InvalidDataException("pfnn_runtime.bin: truncated");
            }

            var data = new PfnnModelData(
                xMean, xStd, yMean, yStd, w0, b0, w1, b1, w2, b2, length);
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
            // so managed peak memory stays ~1 MB rather than the full 120 MB.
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

        public static int BinForPhase(float phase)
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
