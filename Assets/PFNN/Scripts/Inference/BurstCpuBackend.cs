using System;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;

namespace PFNNDemo.Inference
{
    /// <summary>
    /// CPU back end: three Burst-compiled, multi-threaded matrix-vector jobs.
    /// This is the deterministic fallback and the reference used when the GPU
    /// back end self-tests.
    /// </summary>
    public sealed class BurstCpuBackend : IPfnnInferenceBackend
    {
        private readonly PfnnModelData _data;
        private NativeArray<float> _input;
        private NativeArray<float> _nx;
        private NativeArray<float> _h0;
        private NativeArray<float> _h1;
        private NativeArray<float> _h2;
        private NativeArray<float> _y;
        private bool _disposed;

        public string Name => "CPU";

        public BurstCpuBackend(PfnnModelData data)
        {
            _data = data ?? throw new ArgumentNullException(nameof(data));
            try
            {
                _input = new NativeArray<float>(
                    PfnnModelData.XDim, Allocator.Persistent,
                    NativeArrayOptions.UninitializedMemory);
                _nx = new NativeArray<float>(
                    PfnnModelData.XDim, Allocator.Persistent,
                    NativeArrayOptions.UninitializedMemory);
                _h0 = new NativeArray<float>(
                    PfnnModelData.HDim, Allocator.Persistent,
                    NativeArrayOptions.UninitializedMemory);
                _h1 = new NativeArray<float>(
                    PfnnModelData.HDim, Allocator.Persistent,
                    NativeArrayOptions.UninitializedMemory);
                _h2 = new NativeArray<float>(
                    PfnnModelData.YDim, Allocator.Persistent,
                    NativeArrayOptions.UninitializedMemory);
                _y = new NativeArray<float>(
                    PfnnModelData.YDim, Allocator.Persistent,
                    NativeArrayOptions.UninitializedMemory);
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        public void Infer(float[] x, float phase, float[] y)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(BurstCpuBackend));
            if (x == null || x.Length != PfnnModelData.XDim)
                throw new ArgumentException($"x must be {PfnnModelData.XDim}");
            if (y == null || y.Length != PfnnModelData.YDim)
                throw new ArgumentException($"y must be {PfnnModelData.YDim}");

            int bin = PfnnModelData.BinForPhase(phase);
            _input.CopyFrom(x);

            JobHandle handle = new NormalizeJob
            {
                Input = _input,
                Mean = _data.XMean,
                Std = _data.XStd,
                Output = _nx,
            }.Schedule(PfnnModelData.XDim, 32);

            handle = new DenseJob
            {
                Weights = _data.W0,
                Bias = _data.B0,
                Input = _nx,
                Output = _h0,
                WeightBase = bin * PfnnModelData.HDim * PfnnModelData.XDim,
                BiasBase = bin * PfnnModelData.HDim,
                InputDim = PfnnModelData.XDim,
                Elu = true,
            }.Schedule(PfnnModelData.HDim, 64, handle);

            handle = new DenseJob
            {
                Weights = _data.W1,
                Bias = _data.B1,
                Input = _h0,
                Output = _h1,
                WeightBase = bin * PfnnModelData.HDim * PfnnModelData.HDim,
                BiasBase = bin * PfnnModelData.HDim,
                InputDim = PfnnModelData.HDim,
                Elu = true,
            }.Schedule(PfnnModelData.HDim, 64, handle);

            handle = new DenseJob
            {
                Weights = _data.W2,
                Bias = _data.B2,
                Input = _h1,
                Output = _h2,
                WeightBase = bin * PfnnModelData.YDim * PfnnModelData.HDim,
                BiasBase = bin * PfnnModelData.YDim,
                InputDim = PfnnModelData.HDim,
                Elu = false,
            }.Schedule(PfnnModelData.YDim, 64, handle);

            handle = new DenormalizeJob
            {
                Input = _h2,
                Mean = _data.YMean,
                Std = _data.YStd,
                Output = _y,
            }.Schedule(PfnnModelData.YDim, 64, handle);

            handle.Complete();
            _y.CopyTo(y);
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            DisposeIfCreated(_input, _nx, _h0, _h1, _h2, _y);
        }

        private static void DisposeIfCreated(params NativeArray<float>[] arrays)
        {
            foreach (var array in arrays)
                if (array.IsCreated) array.Dispose();
        }

        [BurstCompile]
        private struct NormalizeJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<float> Input;
            [ReadOnly] public NativeArray<float> Mean;
            [ReadOnly] public NativeArray<float> Std;
            [WriteOnly] public NativeArray<float> Output;

            public void Execute(int i)
            {
                Output[i] = (Input[i] - Mean[i]) / Std[i];
            }
        }

        [BurstCompile]
        private struct DenseJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<float> Weights;
            [ReadOnly] public NativeArray<float> Bias;
            [ReadOnly] public NativeArray<float> Input;
            [WriteOnly] public NativeArray<float> Output;
            public int WeightBase;
            public int BiasBase;
            public int InputDim;
            public bool Elu;

            public void Execute(int j)
            {
                int row = WeightBase + j * InputDim;
                float sum = Bias[BiasBase + j];
                for (int i = 0; i < InputDim; i++)
                    sum += Weights[row + i] * Input[i];

                Output[j] = Elu ? (sum > 0f ? sum : math.exp(sum) - 1f) : sum;
            }
        }

        [BurstCompile]
        private struct DenormalizeJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<float> Input;
            [ReadOnly] public NativeArray<float> Mean;
            [ReadOnly] public NativeArray<float> Std;
            [WriteOnly] public NativeArray<float> Output;

            public void Execute(int i)
            {
                Output[i] = Input[i] * Std[i] + Mean[i];
            }
        }
    }
}
