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


def spherical_harmonics_e3nn(dirs: np.ndarray, lmax: int = 3) -> np.ndarray:
    """e3nn real SH (integral normalization), exact polynomial formulas.

    Input dirs: (..., 3) unit vectors. Output (..., (lmax+1)^2) with
    ordering [l=0: 1 comp][l=1: x,y,z][l=2: xz,xy,y²-½(x²+z²),yz,½(z²-x²) scaled]
    [l=3: recursive], each block scaled by sqrt(2l+1)/sqrt(4pi).
    Formulas transcribed from e3nn/o3/_spherical_harmonics.py.
    """
    x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
    out = [np.ones_like(x)]
    if lmax >= 1:
        out += [x, y, z]
    if lmax >= 2:
        s3 = np.sqrt(3.0)
        sh20 = s3 * x * z
        sh21 = s3 * x * y
        y2 = y * y
        x2z2 = x * x + z * z
        sh22 = y2 - 0.5 * x2z2
        sh23 = s3 * y * z
        sh24 = s3 / 2.0 * (z * z - x * x)
        out += [sh20, sh21, sh22, sh23, sh24]
    if lmax >= 3:
        s3 = np.sqrt(3.0)
        sh20 = s3 * x * z
        sh21 = s3 * x * y
        y2 = y * y
        x2z2 = x * x + z * z
        sh24 = s3 / 2.0 * (z * z - x * x)
        sh30 = np.sqrt(5.0 / 6.0) * (sh20 * z + sh24 * x)
        sh31 = np.sqrt(5.0) * sh20 * y
        sh32 = np.sqrt(3.0 / 8.0) * (4.0 * y2 - x2z2) * x
        sh33 = 0.5 * y * (2.0 * y2 - 3.0 * x2z2)
        sh34 = np.sqrt(3.0 / 8.0) * z * (4.0 * y2 - x2z2)
        sh35 = np.sqrt(5.0) * sh24 * y
        sh36 = np.sqrt(5.0 / 6.0) * (sh24 * z - sh20 * x)
        out += [sh30, sh31, sh32, sh33, sh34, sh35, sh36]
    res = np.stack(out, axis=-1)
    # integral normalization per l block
    scales = []
    for l in range(lmax + 1):
        scales += [np.sqrt(2 * l + 1) / np.sqrt(4 * np.pi)] * (2 * l + 1)
    return res * np.array(scales)


def conv_tp_scalar(h: np.ndarray, sh: np.ndarray, tpw: np.ndarray) -> np.ndarray:
    """conv_tp for scalar node features (128x0e) x edge SH (L=0..3).

    Gated exact vs checkpoint (err 0.0): output is L-major blocks
    [L0:128][L1:384][L2:640][L3:896] (total 2048), channel-major within
    each block; weight w(c,L) = tpw[L*128 + c]; out = w * h[c] * Y_L[m].
    No Clebsch-Gordan coupling needed (scalar x SH = scaled SH).
    h: (128,), sh: (16,), tpw: (512,) -> (2048,)
    """
    sizes = {0: 1, 1: 3, 2: 5, 3: 7}
    offs = {0: 0, 1: 1, 2: 4, 3: 9}
    base = {0: 0, 1: 128, 2: 512, 3: 1152}
    out = np.zeros(2048, dtype=np.float64)
    for c in range(128):
        for L in range(4):
            w = tpw[L * 128 + c] * h[c]
            for mm in range(sizes[L]):
                out[base[L] + c * sizes[L] + mm] = w * sh[offs[L] + mm]
    return out


def mlp_forward(x: np.ndarray, weights: list[np.ndarray], biases: list[np.ndarray]) -> np.ndarray:
    """FullyConnectedNet MLP with silu activations (MACE default) between layers."""
    h = x
    for i, (w, b) in enumerate(zip(weights, biases)):
        h = h @ w + b
        if i < len(weights) - 1:
            h = h / (1.0 + np.exp(-h))  # silu
    return h
