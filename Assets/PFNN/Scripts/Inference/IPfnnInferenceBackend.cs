using System;

namespace PFNNDemo.Inference
{
    /// <summary>
    /// Strategy interface for one PFNN forward pass.  Model weights and
    /// normalisation live in <see cref="PfnnModelData"/> and are shared by all
    /// back ends, so CPU and GPU produce the same result from the same bytes.
    /// </summary>
    public interface IPfnnInferenceBackend : IDisposable
    {
        string Name { get; }
        void Infer(float[] x, float phase, float[] y);
    }
}
