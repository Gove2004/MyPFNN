using System;
using Unity.Collections;
using UnityEngine;

namespace PFNNDemo.Inference
{
    /// <summary>
    /// GPU back end: weights are uploaded once into structured buffers and the
    /// three compute kernels in <c>PfnnInference.compute</c> replace the CPU
    /// loops.  A failed dispatch is reported to the façade, which falls back to
    /// the Burst back end.
    /// </summary>
    public sealed class ComputeGpuBackend : IPfnnInferenceBackend
    {
        private readonly ComputeShader _shader;
        private readonly PfnnModelData _data;
        private readonly int _kernel0;
        private readonly int _kernel1;
        private readonly int _kernel2;

        private ComputeBuffer _x;
        private ComputeBuffer _w0, _b0, _xMean, _xStd;
        private ComputeBuffer _w1, _b1;
        private ComputeBuffer _w2, _b2, _yMean, _yStd;
        private ComputeBuffer _h0, _h1, _y;
        private bool _disposed;

        public string Name => "GPU";

        public ComputeGpuBackend(ComputeShader shader, PfnnModelData data)
        {
            _shader = shader != null ? shader : throw new ArgumentNullException(nameof(shader));
            if (data == null) throw new ArgumentNullException(nameof(data));
            if (!SystemInfo.supportsComputeShaders)
                throw new NotSupportedException("compute shaders are not supported");
            _data = data;

            _kernel0 = shader.FindKernel("Layer0");
            _kernel1 = shader.FindKernel("Layer1");
            _kernel2 = shader.FindKernel("Layer2");

            try
            {
                _x = MakeBuffer(PfnnModelData.XDim);
                _w0 = MakeBuffer(data.W0);
                _b0 = MakeBuffer(data.B0);
                _xMean = MakeBuffer(data.XMean);
                _xStd = MakeBuffer(data.XStd);

                _w1 = MakeBuffer(data.W1);
                _b1 = MakeBuffer(data.B1);
                _w2 = MakeBuffer(data.W2);
                _b2 = MakeBuffer(data.B2);
                _yMean = MakeBuffer(data.YMean);
                _yStd = MakeBuffer(data.YStd);

                _h0 = MakeBuffer(PfnnModelData.HDim);
                _h1 = MakeBuffer(PfnnModelData.HDim);
                _y = MakeBuffer(PfnnModelData.YDim);

                BindBuffers(_kernel0);
                BindBuffers(_kernel1);
                BindBuffers(_kernel2);
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        private static ComputeBuffer MakeBuffer(NativeArray<float> data)
        {
            var buffer = new ComputeBuffer(
                data.Length, sizeof(float), ComputeBufferType.Structured);
            buffer.SetData(data);
            return buffer;
        }

        private static ComputeBuffer MakeBuffer(int count)
        {
            return new ComputeBuffer(count, sizeof(float), ComputeBufferType.Structured);
        }

        private void BindBuffers(int kernel)
        {
            _shader.SetBuffer(kernel, "InputX", _x);
            _shader.SetBuffer(kernel, "W0", _w0);
            _shader.SetBuffer(kernel, "B0", _b0);
            _shader.SetBuffer(kernel, "XMean", _xMean);
            _shader.SetBuffer(kernel, "XStd", _xStd);
            _shader.SetBuffer(kernel, "W1", _w1);
            _shader.SetBuffer(kernel, "B1", _b1);
            _shader.SetBuffer(kernel, "W2", _w2);
            _shader.SetBuffer(kernel, "B2", _b2);
            _shader.SetBuffer(kernel, "YMean", _yMean);
            _shader.SetBuffer(kernel, "YStd", _yStd);
            _shader.SetBuffer(kernel, "H0", _h0);
            _shader.SetBuffer(kernel, "H1", _h1);
            _shader.SetBuffer(kernel, "OutputY", _y);
        }

        public void Infer(float[] x, float phase, float[] y)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(ComputeGpuBackend));
            if (x == null || x.Length != PfnnModelData.XDim)
                throw new ArgumentException($"x must be {PfnnModelData.XDim}");
            if (y == null || y.Length != PfnnModelData.YDim)
                throw new ArgumentException($"y must be {PfnnModelData.YDim}");

            _x.SetData(x);
            _shader.SetInt("_Bin", _data.BinForPhase(phase));
            _shader.Dispatch(_kernel0, (PfnnModelData.HDim + 63) / 64, 1, 1);
            _shader.Dispatch(_kernel1, (PfnnModelData.HDim + 63) / 64, 1, 1);
            _shader.Dispatch(_kernel2, (PfnnModelData.YDim + 63) / 64, 1, 1);
            _y.GetData(y, 0, 0, PfnnModelData.YDim);
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            Release(ref _x);
            Release(ref _w0); Release(ref _b0);
            Release(ref _xMean); Release(ref _xStd);
            Release(ref _w1); Release(ref _b1);
            Release(ref _w2); Release(ref _b2);
            Release(ref _yMean); Release(ref _yStd);
            Release(ref _h0); Release(ref _h1); Release(ref _y);
        }

        private static void Release(ref ComputeBuffer buffer)
        {
            buffer?.Release();
            buffer = null;
        }
    }
}
