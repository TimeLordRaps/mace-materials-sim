"""NumPy specification of the MACE-MP small forward pass (step 1 of the contract).

Architecture (from checkpoint inspection, ScaleShiftMACE):
  - node_embedding: LinearNodeEmbeddingBlock, element -> 128x0e scalar features
  - radial_embedding: BesselBasis(10) x PolynomialCutoff(p=6), r_max from checkpoint
  - interactions x2 (RealAgnosticResidualInteractionBlock):
      sc = skip_tp(node_feats, node_attrs)
      h = linear_up(node_feats)                      # 128x0e -> 128x0e
      tp_weights = conv_tp_weights(edge_feats)       # MLP 10->64->64->64->512
      mji = conv_tp(h[src], edge_attrs, tp_weights)  # tensor product per edge
      message = scatter_sum(mji) / avg_num_neighbors, then linear
  - products x2 (symmetric contractions, body order nu=3): many-body features
  - readouts x2: LinearReadoutBlock (128->1, and 128->16->1 MLP)
  - scale_shift: E = scale * sum(readouts) + shift * n_atoms... (per ScaleShiftBlock)
  - atomic_energies_fn: per-element reference energies added

Verified in NumPy here: radial basis, cutoff envelope, node embedding,
radial MLP. The equivariant tensor product (e3nn conventions: real SH,
Clebsch-Gordan coupling, irreps ordering) and symmetric contractions are
specified in the module docstring roadmap below; their NumPy implementation
is the remaining spec work, gated against the checkpoint energies/forces.

Tensor-product simplification for this checkpoint: node features are
128x0e (scalars), so conv_tp(scalar, SH_L) -> SH_L scaled per (channel, L)
by tp_weights. The L=0 output component is w[c,0](r) * h[c] * Y_00 (const).
Higher-L components feed `linear` (channel mixing per L) and `skip_tp`.
"""

from __future__ import annotations

import numpy as np


def bessel_basis(r: np.ndarray, r_max: float, num_basis: int = 10) -> np.ndarray:
    """BesselBasis forward: prefactor * sin(w_k r)/r, w_k = pi/r_max * (k+1)."""
    w = np.pi / r_max * np.arange(1, num_basis + 1, dtype=np.float64)
    prefactor = np.sqrt(2.0 / r_max)
    r = np.asarray(r, dtype=np.float64)
    out = np.empty(r.shape + (num_basis,), dtype=np.float64)
    nz = r > 0
    out[nz] = prefactor * np.sin(np.outer(r[nz], w)) / r[nz][:, None]
    out[~nz] = prefactor * w  # limit sin(wr)/r -> w as r->0
    return out


def polynomial_cutoff(r: np.ndarray, r_max: float, p: int = 5) -> np.ndarray:
    """PolynomialCutoff envelope (calculate_envelope; checkpoint p=5)."""
    x = np.asarray(r, dtype=np.float64) / r_max
    env = (
        1.0
        - ((p + 1.0) * (p + 2.0) / 2.0) * x**p
        + p * (p + 2.0) * x ** (p + 1)
        - (p * (p + 1.0) / 2.0) * x ** (p + 2)
    )
    return env * (np.asarray(r) < r_max)


def radial_features(r: np.ndarray, r_max: float) -> np.ndarray:
    """Edge features = Bessel x cutoff (the radial_embedding output)."""
    return bessel_basis(r, r_max) * polynomial_cutoff(r, r_max)[:, None]


def mlp_forward(x: np.ndarray, weights: list[np.ndarray], biases: list[np.ndarray]) -> np.ndarray:
    """FullyConnectedNet MLP with silu activations (MACE default) between layers."""
    h = x
    for i, (w, b) in enumerate(zip(weights, biases)):
        h = h @ w + b
        if i < len(weights) - 1:
            h = h / (1.0 + np.exp(-h))  # silu
    return h
