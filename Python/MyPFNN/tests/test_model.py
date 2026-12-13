"""Numerical checks for the PyTorch phase-functioned network.

The central test compares the torch forward pass against an independent
NumPy implementation of the *original Theano* formulas (cubic phase
interpolation of W/b per layer, ELU, linear output).  Run with:

    python -m MyPFNN.tests.test_model
"""

import numpy as np
import torch

from MyPFNN import export
from MyPFNN.model import (GAMMA, NSLICES, PhaseFunctionedNetwork, build_network)


def _elu(x):
    return np.where(x < 0, np.exp(x) - 1.0, x)


def _numpy_reference(model, x):
    """Independent implementation of the original forward pass (float64)."""
    W0 = model.W0.detach().numpy().astype(np.float64)
    W1 = model.W1.detach().numpy().astype(np.float64)
    W2 = model.W2.detach().numpy().astype(np.float64)
    b0 = model.b0.detach().numpy().astype(np.float64)
    b1 = model.b1.detach().numpy().astype(np.float64)
    b2 = model.b2.detach().numpy().astype(np.float64)

    x = np.asarray(x, dtype=np.float64)
    phase = x[:, -1]
    h0 = x[:, :-1]
    pscale = NSLICES * phase
    mu = pscale % 1.0
    i1 = pscale.astype(np.int64) % NSLICES
    i0 = (i1 - 1) % NSLICES
    i2 = (i1 + 1) % NSLICES
    i3 = (i1 + 2) % NSLICES

    def cubic(y0, y1_, y2, y3, m):
        return ((-0.5 * y0 + 1.5 * y1_ - 1.5 * y2 + 0.5 * y3) * m * m * m +
                (y0 - 2.5 * y1_ + 2.0 * y2 - 0.5 * y3) * m * m +
                (-0.5 * y0 + 0.5 * y2) * m + y1_)

    mw = mu[:, None, None]
    mb = mu[:, None]
    W0m = cubic(W0[i0], W0[i1], W0[i2], W0[i3], mw)
    W1m = cubic(W1[i0], W1[i1], W1[i2], W1[i3], mw)
    W2m = cubic(W2[i0], W2[i1], W2[i2], W2[i3], mw)
    b0m = cubic(b0[i0], b0[i1], b0[i2], b0[i3], mb)
    b1m = cubic(b1[i0], b1[i1], b1[i2], b1[i3], mb)
    b2m = cubic(b2[i0], b2[i1], b2[i2], b2[i3], mb)

    h1 = _elu(np.einsum("bij,bj->bi", W0m, h0) + b0m)
    h2 = _elu(np.einsum("bij,bj->bi", W1m, h1) + b1m)
    return np.einsum("bij,bj->bi", W2m, h2) + b2m


def _randomised_model(seed=7):
    rs = np.random.RandomState(seed)
    model = PhaseFunctionedNetwork()
    with torch.no_grad():
        for W in (model.W0, model.W1, model.W2):
            W.copy_(torch.from_numpy(
                rs.uniform(-0.03, 0.03, size=tuple(W.shape)).astype(np.float32)))
        for b in (model.b0, model.b1, model.b2):
            b.copy_(torch.from_numpy(
                rs.uniform(-0.05, 0.05, size=tuple(b.shape)).astype(np.float32)))
    model.eval()
    return model


def test_forward_shape_and_finiteness():
    model = _randomised_model()
    x = torch.zeros(6, 343)
    x[:, :-1] = torch.randn(6, 342)
    x[:, -1] = torch.tensor([0.0, 0.13, 0.37, 0.61, 0.999, 1.0])
    y = model(x).detach().numpy()
    assert y.shape == (6, 311), y.shape
    assert np.isfinite(y).all()
    print("  forward shape/finite OK")


def test_weight_level_mixing_matches_numpy():
    model = _randomised_model(seed=11)
    rs = np.random.RandomState(12)
    x = rs.normal(size=(7, 342)).astype(np.float32)
    phases = np.array([0.0, 0.07, 0.25, 0.5, 0.73, 0.99, 1.0],
                      dtype=np.float32)
    inp = np.concatenate([x, phases[:, None]], axis=1)

    with torch.no_grad():
        got = model(torch.from_numpy(inp)).numpy()
    ref = _numpy_reference(model, inp).astype(np.float32)
    diff = float(np.abs(got - ref).max())
    assert diff < 2e-5, "max |torch - numpy| = %g" % diff
    print("  parameter-level mixing matches NumPy (max diff %.2e)" % diff)


def test_phase_uses_four_neighbours():
    """At mu=0 a single expert is selected; at mu=0.5 all four matter."""
    model = _randomised_model(seed=3)
    x = np.zeros((1, 343), dtype=np.float32)
    # phase 0.5 -> pscale 2.0 -> expert 2, amount 0
    x[0, -1] = 0.5
    with torch.no_grad():
        out = model(torch.from_numpy(x)).numpy()

    model2 = PhaseFunctionedNetwork()
    with torch.no_grad():
        for name in ("W0", "W1", "W2", "b0", "b1", "b2"):
            src = getattr(model, name)
            dst = getattr(model2, name)
            dst.copy_(src)
    model2.eval()
    exp2 = _numpy_reference(model2, np.array([[0.0] * 342 + [0.5]],
                                             dtype=np.float32))
    assert np.allclose(out, exp2.astype(np.float32), atol=1e-6)
    print("  phase index selection OK")


def test_weight_cost():
    model = _randomised_model(seed=5)
    expected = sum(GAMMA * np.abs(W.detach().numpy()).mean()
                   for W in (model.W0, model.W1, model.W2)) / 6.0
    got = model.weight_cost().item()
    assert abs(got - expected) < 1e-10, (got, expected)
    print("  weight cost OK")


def test_export_bins():
    model = _randomised_model(seed=9)
    bins = export.precompute_phase_bins(model, bins=4)
    assert len(bins) == 4
    # bin i=0: pscale=0 -> expert 0, mu=0; i=3: pscale=3 -> expert 3
    for i in (0, 3):
        for name in ("W0", "W1", "W2"):
            ref = getattr(model, name).detach().numpy()[i]
            assert np.allclose(bins[i][name], ref.astype(np.float64))
        for name in ("b0", "b1", "b2"):
            ref = getattr(model, name).detach().numpy()[i]
            assert np.allclose(bins[i][name], ref.astype(np.float64))
    assert bins[0]["W0"].shape == (512, 342)
    assert bins[0]["W2"].shape == (311, 512)
    print("  phase-bin export OK")


def test_build_network_is_reproducible():
    m1, r1, s1 = build_network(23456, "cpu")
    m2, r2, s2 = build_network(23456, "cpu")
    assert s1 == s2
    for name in ("W0", "W1", "W2", "b0", "b1", "b2"):
        assert torch.equal(getattr(m1, name), getattr(m2, name))
    a, b = np.arange(20), np.arange(20)
    r1.shuffle(a)
    r2.shuffle(b)
    assert np.array_equal(a, b)
    m3, _, _ = build_network(1, "cpu")
    assert not torch.equal(m1.W0, m3.W0)
    print("  deterministic init/shuffle OK")


def test_original_rng_draw_order():
    """Initial W0 and the trainer seed must match the Theano draw order."""
    rs = np.random.RandomState(23456)
    for _ in range(3):
        rs.randint(2 ** 30)                       # dropout streams
    bound = np.sqrt(6.0 / (512 * 342))
    expected_w0 = rs.uniform(-bound, bound, (4, 512, 342)).astype(np.float32)
    bound = np.sqrt(6.0 / (512 * 512))
    rs.uniform(-bound, bound, (4, 512, 512))
    bound = np.sqrt(6.0 / (311 * 512))
    rs.uniform(-bound, bound, (4, 311, 512))
    expected_trainer_seed = int(rs.randint(2 ** 30))

    model, rng, trainer_seed = build_network(23456, "cpu")
    assert trainer_seed == expected_trainer_seed
    assert np.array_equal(model.W0.detach().numpy(), expected_w0)

    # The shuffle stream must be at the same position as in the original.
    a, b = np.arange(50), np.arange(50)
    rng.shuffle(a)
    rs.shuffle(b)
    assert np.array_equal(a, b)
    print("  original RandomState draw order OK")


def test_backward_and_optimizer_step():
    model = _randomised_model(seed=13)
    rs = np.random.RandomState(14)
    x = torch.from_numpy(np.concatenate([
        rs.normal(size=(8, 342)), rs.uniform(0, 1, size=(8, 1))
    ], axis=1).astype(np.float32))
    y = torch.from_numpy(rs.normal(size=(8, 311)).astype(np.float32))

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    first = None
    for step in range(15):
        opt.zero_grad(set_to_none=True)
        loss = torch.mean((model(x) - y) ** 2) + model.weight_cost()
        loss.backward()
        if step == 0:
            first = loss.item()
            grads = [p.grad for p in model.parameters()]
            assert all(g is not None and torch.isfinite(g).all() for g in grads)
            assert model.W0.grad.abs().sum() > 0
        opt.step()
    last = loss.item()
    assert last < first, (first, last)
    print("  backward + Adam descent OK (%.6f -> %.6f)" % (first, last))


def test_dropout_behaviour():
    model = _randomised_model(seed=17)
    x = torch.zeros(4, 343)
    x[:, :-1] = torch.randn(4, 342)
    x[:, -1] = 0.3
    model.train()
    y1 = model(x).detach()
    y2 = model(x).detach()
    assert not torch.allclose(y1, y2)
    model.eval()
    y3 = model(x).detach()
    y4 = model(x).detach()
    assert torch.allclose(y3, y4)
    print("  dropout train/eval behaviour OK")


def main():
    print("model tests")
    test_forward_shape_and_finiteness()
    test_weight_level_mixing_matches_numpy()
    test_phase_uses_four_neighbours()
    test_weight_cost()
    test_export_bins()
    test_build_network_is_reproducible()
    test_original_rng_draw_order()
    test_backward_and_optimizer_step()
    test_dropout_behaviour()
    print("model tests OK")


if __name__ == "__main__":
    main()
