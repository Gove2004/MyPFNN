"""PyTorch port of the original Theano ``PhaseFunctionedNetwork``.

Faithful points (see Orignal/train_pfnn.py):

* four expert parameter sets (``nslices = 4``) for W0, W1, W2, b0, b1, b2
* the phase ``phi`` (last input column) selects four neighbouring experts
  with cubic interpolation weights
* mixing happens **at parameter level**, per layer:
  ``W = sum_k w_k * W_k`` and ``b = sum_k w_k * b_k`` -- never at the output
* ELU hidden activations, linear output layer
* inverted dropout with keep probability 0.7 on H0/H1/H2 (Theano divides the
  binomial mask by 0.7)
* L1 weight regulariser ``gamma * mean(|W|)`` per weight layer, summed over
  the six "layers" and divided by six (bias layers contribute zero)

The initial parameters are drawn from ``np.random.RandomState(23456)`` with
exactly the original draw order (three dropout seeds, then W0, W1, W2, then
the trainer seed), so the starting network is identical to the Theano one.
Dropout masks cannot be bit-identical: Theano used its own GPU RNG.  We seed
three ``torch.Generator`` instances with the same integers the original drew
for its three ``RandomStreams``.
"""

import numpy as np
import torch
import torch.nn as nn

NSLICES = 4
HIDDEN = 512
INPUT_DIM = 342      # X feature dimension (without phase)
OUTPUT_DIM = 311     # Y dimension
DROPOUT_KEEP = 0.7
GAMMA = 0.01         # weight cost coefficient used by HiddenLayer
WEIGHT_LAYERS = 3    # W0, W1, W2  (cost is divided by all six layers)


def _cubic(y0, y1, y2, y3, mu):
    """Cubic phase interpolation, identical to the original ``cubic``.

    ``mu`` is broadcastable to the parameter shape (B, 1, 1) or (B, 1).
    """
    c3 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3
    c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3
    c1 = -0.5 * y0 + 0.5 * y2
    return ((c3 * mu + c2) * mu + c1) * mu + y1


def _phase_indices(phase, nslices):
    """Return (pindex_0..3, mu) exactly like the Theano cast/modulo code."""
    pscale = nslices * phase
    mu = pscale % 1.0
    pindex_1 = pscale.to(torch.int64) % nslices
    pindex_0 = (pindex_1 - 1) % nslices
    pindex_2 = (pindex_1 + 1) % nslices
    pindex_3 = (pindex_1 + 2) % nslices
    return pindex_0, pindex_1, pindex_2, pindex_3, mu


def _mix_parameter(p, idx0, idx1, idx2, idx3, mu):
    """Parameter-level phase mixing: p is (nslices, ...), mu is (B,)."""
    view = mu.view(-1, *([1] * (p.dim() - 1)))
    return _cubic(p[idx0], p[idx1], p[idx2], p[idx3], view)


class PhaseFunctionedNetwork(nn.Module):
    """4-expert phase-functioned network with weight-level mixing."""

    def __init__(self, input_dim=INPUT_DIM, output_dim=OUTPUT_DIM,
                 hidden=HIDDEN, nslices=NSLICES, dropout_keep=DROPOUT_KEEP):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.hidden = int(hidden)
        self.nslices = int(nslices)
        self.dropout_keep = float(dropout_keep)

        # Shapes as in the original HiddenLayer((nslices, ...)) definitions.
        self.W0 = nn.Parameter(torch.empty(nslices, hidden, self.input_dim))
        self.W1 = nn.Parameter(torch.empty(nslices, hidden, hidden))
        self.W2 = nn.Parameter(torch.empty(nslices, self.output_dim, hidden))
        self.b0 = nn.Parameter(torch.zeros(nslices, hidden))
        self.b1 = nn.Parameter(torch.zeros(nslices, hidden))
        self.b2 = nn.Parameter(torch.zeros(nslices, self.output_dim))

        # Standard init; build_network() overwrites with the exact original
        # RandomState draws.
        for W in (self.W0, self.W1, self.W2):
            bound = np.sqrt(6.0 / np.prod(W.shape[-2:]))
            with torch.no_grad():
                W.uniform_(-bound, bound)

        self._dropout_generators = [None, None, None]

    # -- dropout -----------------------------------------------------------
    def reset_dropout_generators(self, seeds, device):
        """Use the three integers drawn by the original rng as mask seeds."""
        self._dropout_generators = [
            torch.Generator(device=device).manual_seed(int(s)) for s in seeds
        ]

    def _dropout(self, x, generator):
        if not self.training or self.dropout_keep >= 1.0:
            return x
        keep = self.dropout_keep
        mask = torch.empty_like(x)
        if generator is None:
            mask.bernoulli_(keep)
        else:
            mask.bernoulli_(keep, generator=generator)
        return x * mask / keep

    # -- forward -----------------------------------------------------------
    def forward(self, x):
        """x: (B, input_dim + 1); the last column is the phase in [0, 1]."""
        phase = x[:, -1]
        h0 = x[:, :-1]

        idx0, idx1, idx2, idx3, mu = _phase_indices(phase, self.nslices)

        W0 = _mix_parameter(self.W0, idx0, idx1, idx2, idx3, mu)
        W1 = _mix_parameter(self.W1, idx0, idx1, idx2, idx3, mu)
        W2 = _mix_parameter(self.W2, idx0, idx1, idx2, idx3, mu)
        b0 = _mix_parameter(self.b0, idx0, idx1, idx2, idx3, mu)
        b1 = _mix_parameter(self.b1, idx0, idx1, idx2, idx3, mu)
        b2 = _mix_parameter(self.b2, idx0, idx1, idx2, idx3, mu)

        h0 = self._dropout(h0, self._dropout_generators[0])
        h1 = torch.bmm(W0, h0.unsqueeze(2)).squeeze(2) + b0
        h1 = torch.nn.functional.elu(h1)
        h1 = self._dropout(h1, self._dropout_generators[1])
        h2 = torch.bmm(W1, h1.unsqueeze(2)).squeeze(2) + b1
        h2 = torch.nn.functional.elu(h2)
        h2 = self._dropout(h2, self._dropout_generators[2])
        h3 = torch.bmm(W2, h2.unsqueeze(2)).squeeze(2) + b2
        return h3

    # -- regulariser -------------------------------------------------------
    def weight_cost(self):
        """gamma * mean(|W|) for W0..W2, divided by the six original layers."""
        cost = sum(GAMMA * W.abs().mean()
                   for W in (self.W0, self.W1, self.W2))
        return cost / 6.0

    # -- compatibility with the original npz layout ------------------------
    def original_state_dict(self):
        """Keys exactly as written by the Theano ``network.save``."""
        return {
            "L000_W": self.W0.detach().cpu().numpy().astype(np.float32),
            "L001_W": self.W1.detach().cpu().numpy().astype(np.float32),
            "L002_W": self.W2.detach().cpu().numpy().astype(np.float32),
            "L003_b": self.b0.detach().cpu().numpy().astype(np.float32),
            "L004_b": self.b1.detach().cpu().numpy().astype(np.float32),
            "L005_b": self.b2.detach().cpu().numpy().astype(np.float32),
        }

    def load_original_state_dict(self, data):
        with torch.no_grad():
            self.W0.copy_(torch.as_tensor(data["L000_W"], dtype=self.W0.dtype))
            self.W1.copy_(torch.as_tensor(data["L001_W"], dtype=self.W1.dtype))
            self.W2.copy_(torch.as_tensor(data["L002_W"], dtype=self.W2.dtype))
            self.b0.copy_(torch.as_tensor(data["L003_b"], dtype=self.b0.dtype))
            self.b1.copy_(torch.as_tensor(data["L004_b"], dtype=self.b1.dtype))
            self.b2.copy_(torch.as_tensor(data["L005_b"], dtype=self.b2.dtype))
        return self


def build_network(seed=23456, device="cpu"):
    """Create the network with the exact original RandomState(seed) draws.

    Draw order in the Theano code:
        DropoutLayer x3 -> rng.randint(2**30)     (dropout streams)
        W0, W1, W2      -> rng.uniform(-b, b)
        AdamTrainer     -> rng.randint(2**30)
    Returns ``(model, rng, trainer_seed)`` where ``rng`` is left at the state
    used by the original training loop for ``rng.shuffle(I)``.
    """
    rng = np.random.RandomState(seed)
    dropout_seeds = [int(rng.randint(2 ** 30)) for _ in range(3)]

    def draw(shape):
        bound = np.sqrt(6.0 / np.prod(shape[-2:]))
        return rng.uniform(low=-bound, high=bound, size=shape).astype(np.float32)

    w0 = draw((NSLICES, HIDDEN, INPUT_DIM))
    w1 = draw((NSLICES, HIDDEN, HIDDEN))
    w2 = draw((NSLICES, OUTPUT_DIM, HIDDEN))
    trainer_seed = int(rng.randint(2 ** 30))

    model = PhaseFunctionedNetwork()
    with torch.no_grad():
        model.W0.copy_(torch.from_numpy(w0))
        model.W1.copy_(torch.from_numpy(w1))
        model.W2.copy_(torch.from_numpy(w2))
        # b0/b1/b2 already zero, as BiasLayer does.

    device = torch.device(device)
    model.to(device)
    model.reset_dropout_generators(dropout_seeds, device)
    return model, rng, trainer_seed
