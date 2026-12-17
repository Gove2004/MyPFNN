using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using PFNNDemo.Inference;
using UnityEngine;
using Debug = UnityEngine.Debug;

namespace PFNNDemo
{
    /// <summary>
    /// Runtime façade for PFNN inference.  It owns the immutable model payload
    /// and selects between the Burst CPU back end and the optional compute
    /// shader back end.  The public surface intentionally stays small:
    /// <c>Load</c>, <c>Infer</c>, backend selection and diagnostics.
    /// </summary>
    public sealed class PfnnNetwork : IDisposable
    {
        public const int XDim = PfnnModelData.XDim;
        public const int HDim = PfnnModelData.HDim;
        public const int YDim = PfnnModelData.YDim;
        public const int PhaseIndex = 3;

        private PfnnModelData _data;
        private BurstCpuBackend _cpu;
        private ComputeGpuBackend _gpu;
        private bool _useGpu;
        private bool _disposed;

        public int LoadedBins { get; private set; }
        public long LoadMilliseconds { get; private set; }
        public bool GpuAvailable => _gpu != null;
        public bool UseGpu
        {
            get => _useGpu && _gpu != null;
            set => _useGpu = value;
        }

        public float LastInferenceMilliseconds { get; private set; }
        public float GpuSelfTestError { get; private set; } = -1f;
        public string BackendName => UseGpu ? "GPU" : "CPU";

        private PfnnNetwork() { }

        /// <summary>Loads the exported slices and bakes <paramref name="bins"/>
        /// phase bins (0 = the bin count stored in the file header).</summary>
        public static PfnnNetwork Load(string path, int bins = 0)
        {
            var watch = Stopwatch.StartNew();
            var network = new PfnnNetwork();
            try
            {
                network._data = PfnnModelData.Load(path, bins);
                network._cpu = new BurstCpuBackend(network._data);
                network.LoadedBins = network._data.Bins;
            }
            catch
            {
                network.Dispose();
                throw;
            }

            watch.Stop();
            network.LoadMilliseconds = watch.ElapsedMilliseconds;
            Debug.Log($"[PFNN] baked {network.LoadedBins} phase bins from " +
                      $"{PfnnModelData.Slices} slices " +
                      $"({new FileInfo(path).Length / 1e6:F1} MB) in " +
                      $"{network.LoadMilliseconds} ms " +
                      $"(bake {network._data.BakeMilliseconds} ms)");
            return network;
        }

        public int BinForPhase(float phase)
        {
            return _data != null ? _data.BinForPhase(phase) : 0;
        }

        /// <summary>
        /// Uploads the model once and self-tests GPU against the Burst CPU
        /// back end.  Returns false and keeps the CPU path on any failure.
        /// </summary>
        public bool AttachGpu(ComputeShader shader)
        {
            if (shader == null || !SystemInfo.supportsComputeShaders) return false;
            ReleaseGpu();
            try
            {
                _gpu = new ComputeGpuBackend(shader, _data);
                _useGpu = true;
                SelfTestGpu();
                return true;
            }
            catch (Exception exception)
            {
                Debug.LogWarning("[PFNN] GPU backend unavailable: " + exception.Message);
                ReleaseGpu();
                return false;
            }
        }

        private void SelfTestGpu()
        {
            var x = new float[XDim];
            var cpu = new float[YDim];
            var gpu = new float[YDim];
            for (int i = 0; i < XDim; i++)
                x[i] = _data.XMean[i] + 0.25f * _data.XStd[i] * Mathf.Sin(i * 0.37f);

            _cpu.Infer(x, 0.37f, cpu);
            _gpu.Infer(x, 0.37f, gpu);

            float max = 0f;
            for (int i = 0; i < YDim; i++)
                max = Mathf.Max(max, Mathf.Abs(cpu[i] - gpu[i]));
            GpuSelfTestError = max;
            Debug.Log($"[PFNN] GPU backend ready, CPU/GPU max diff {max:E2}");
        }

        /// <summary>One forward pass with automatic CPU fallback.</summary>
        public void Infer(float[] x, float phase, float[] y)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(PfnnNetwork));
            if (x == null || x.Length != XDim) throw new ArgumentException("x must be 342");
            if (y == null || y.Length != YDim) throw new ArgumentException("y must be 311");

            var watch = Stopwatch.StartNew();
            if (UseGpu)
            {
                try
                {
                    _gpu.Infer(x, phase, y);
                    watch.Stop();
                    LastInferenceMilliseconds = (float)watch.Elapsed.TotalMilliseconds;
                    return;
                }
                catch (Exception exception)
                {
                    Debug.LogWarning("[PFNN] GPU inference failed, falling back to CPU: " +
                                     exception.Message);
                    ReleaseGpu();
                }
            }

            _cpu.Infer(x, phase, y);
            watch.Stop();
            LastInferenceMilliseconds = (float)watch.Elapsed.TotalMilliseconds;
        }

        public void ReleaseGpu()
        {
            _useGpu = false;
            _gpu?.Dispose();
            _gpu = null;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            ReleaseGpu();
            _cpu?.Dispose();
            _cpu = null;
            _data?.Dispose();
            _data = null;
        }
    }

    [Serializable]
    public sealed class PfnnNetworkInfo
    {
        public string source;
        public int bins;
        public int slices;
        public int xdim;
        public int hdim;
        public int ydim;
        public int phase_index;
        public float unit_scale;
        public string note;
    }

    [Serializable]
    public sealed class PfnnJointInfo
    {
        public int count;
        public string[] names;
        public int[] parents;
        public float[] rest_pose_flat;
    }

    [Serializable]
    public sealed class PfnnManifest
    {
        public int format;
        public PfnnNetworkInfo network;
        public PfnnJointInfo joints;
    }

    public static class PfnnManifestLoader
    {
        public static PfnnManifest Load(string path)
        {
            var manifest = JsonUtility.FromJson<PfnnManifest>(File.ReadAllText(path));
            if (manifest == null || manifest.network == null || manifest.joints == null)
                throw new InvalidDataException("pfnn_manifest.json: missing sections");
            if (manifest.format != 3)
                throw new InvalidDataException("pfnn_manifest.json: unsupported format");
            if (manifest.joints.count != 31 ||
                manifest.joints.names == null || manifest.joints.names.Length != 31 ||
                manifest.joints.parents == null || manifest.joints.parents.Length != 31 ||
                manifest.joints.rest_pose_flat == null ||
                manifest.joints.rest_pose_flat.Length != 31 * 3)
                throw new InvalidDataException("pfnn_manifest.json: bad joint block");
            if (manifest.network.bins < PfnnModelData.MinBins ||
                manifest.network.bins > PfnnModelData.MaxBins ||
                manifest.network.slices != PfnnModelData.Slices ||
                manifest.network.xdim != PfnnNetwork.XDim ||
                manifest.network.hdim != PfnnNetwork.HDim ||
                manifest.network.ydim != PfnnNetwork.YDim)
                throw new InvalidDataException("pfnn_manifest.json: dimension mismatch");
            return manifest;
        }
    }

    public sealed class PfnnReferenceCase
    {
        public float Phase;
        public float[] Input;
        public float[] Expected;
    }

    /// <summary>Reference I/O generated by pfnn.export_unity for validation.</summary>
    public static class PfnnReference
    {
        public static List<PfnnReferenceCase> Load(string path)
        {
            var cases = new List<PfnnReferenceCase>();
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read);
            using var reader = new BinaryReader(stream);
            if (reader.ReadInt32() != 0x50524D31) throw new InvalidDataException("bad reference magic");
            int version = reader.ReadInt32();
            int count = reader.ReadInt32();
            int xdim = reader.ReadInt32();
            int ydim = reader.ReadInt32();
            if (version != 1 || xdim != PfnnNetwork.XDim || ydim != PfnnNetwork.YDim)
                throw new InvalidDataException("unsupported reference layout");

            for (int c = 0; c < count; c++)
            {
                var item = new PfnnReferenceCase
                {
                    Phase = reader.ReadSingle(),
                    Input = new float[xdim],
                    Expected = new float[ydim],
                };
                for (int i = 0; i < xdim; i++) item.Input[i] = reader.ReadSingle();
                for (int i = 0; i < ydim; i++) item.Expected[i] = reader.ReadSingle();
                cases.Add(item);
            }
            return cases;
        }
    }
}
