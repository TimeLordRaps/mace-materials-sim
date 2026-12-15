"""NumPy specification of the MACE-MP small forward pass (step 1 of the contract).

Architecture (from checkpoint inspection, ScaleShiftMACE):
  - node_embedding: LinearNodeEmbeddingBlock, element -> 128x0e scalar features
  - radial_embedding: BesselBasis(10) x PolynomialCutoff(p=5), r_max from checkpoint
  - interactions x2 (RealAgnosticResidualInteractionBlock):
      sc = skip_tp(node_feats, node_attrs)
      h = linear_up(node_feats)                      # 128x0e -> 128x0e
      tp_weights = conv_tp_weights(edge_feats)       # MLP 10->64->64->64->512
      mji = conv_tp(h[src], edge_attrs, tp_weights)  # tensor product per edge
      message = scatter_sum(mji) / avg_num_neighbors, then linear
  - products x2 (symmetric contractions, body order nu=3): many-body features
  - readouts x2: LinearReadoutBlock (128->1, and 128->16->1 MLP)
  - scale_shift: E = scale * sum(readouts) + shift per node
  - atomic_energies_fn: per-element reference energies added

Verified end-to-end in pure NumPy (isolated clusters and periodic crystals
via minimum-image cell shifts) against the MACE-MP small checkpoint to the
float32-weight floor (~1e-7 relative energy error); individual components
gated to 1e-13--1e-16.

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
    """e3nn real SH (component normalization), exact polynomial formulas.

    Input dirs: (..., 3) unit vectors. Output (..., (lmax+1)^2) with
    ordering [l=0: 1 comp][l=1: x,y,z][l=2: xz,xy,y²-½(x²+z²),yz,½(z²-x²) scaled]
    [l=3: recursive], each block scaled by sqrt(2l+1) (component norm;
    gated vs checkpoint edge_attrs, ratio sqrt(4pi) vs integral norm).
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
    # component normalization per l block (MACE checkpoint convention,
    # gated vs captured edge_attrs: torch = integral * sqrt(4pi))
    scales = []
    for l in range(lmax + 1):
        scales += [np.sqrt(2 * l + 1)] * (2 * l + 1)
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


def conv_tp_scalar_batch(h_src: np.ndarray, sh: np.ndarray, tpw: np.ndarray) -> np.ndarray:
    """Vectorized conv_tp_scalar over E edges: (E, 128), (E, 16), (E, 512) -> (E, 2048)."""
    sizes = (1, 3, 5, 7)
    offs = (0, 1, 4, 9)
    base = (0, 128, 512, 1152)
    e_count = len(h_src)
    out = np.empty((e_count, 2048), dtype=np.float64)
    for L in range(4):
        w = tpw[:, L * 128:(L + 1) * 128] * h_src  # (E, 128)
        sh_l = sh[:, offs[L]:offs[L] + sizes[L]]  # (E, sizes[L])
        block = w[:, :, None] * sh_l[:, None, :]
        out[:, base[L]:base[L] + 128 * sizes[L]] = block.reshape(e_count, 128 * sizes[L])
    return out


def e3nn_linear(x: np.ndarray, weight: np.ndarray, path_weight: float) -> np.ndarray:
    """e3nn Linear for 128x0e+128x1o+128x2e+128x3o -> same (2048,).

    Gated exact vs checkpoint (err 1.3e-15): one instruction per L block;
    weight is 4 contiguous (128,128) blocks; per block
    out_L = path_weight * (W_L^T @ x_L) with channel-major layout
    (block offsets [0,128,512,1152], sizes [1,3,5,7] per channel).
    path_weight = 1/sqrt(128) for this checkpoint.
    """
    sizes = {0: 1, 1: 3, 2: 5, 3: 7}
    base = {0: 0, 1: 128, 2: 512, 3: 1152}
    w = np.asarray(weight, dtype=np.float64)
    y = np.zeros(2048, dtype=np.float64)
    for L in range(4):
        WL = w[L * 16384:(L + 1) * 16384].reshape(128, 128)
        xL = x[base[L]:base[L] + 128 * sizes[L]].reshape(128, sizes[L])
        y[base[L]:base[L] + 128 * sizes[L]] = (path_weight * (WL.T @ xL)).ravel()
    return y


def skip_tp_forward(h: np.ndarray, z: int, weight: np.ndarray, path_weight: float) -> np.ndarray:
    """skip_tp: FullyConnectedTensorProduct(128x0e node feats, 89x0e one-hot).

    Gated exact vs checkpoint (err 1.4e-16): single instruction, weight
    view (128, 89, 128) contiguous; out = path_weight * W[:, z, :].T @ h
    where z is the atomic number index into the one-hot.
    """
    w = np.asarray(weight, dtype=np.float64).reshape(128, 89, 128)
    return path_weight * (w[:, z, :].T @ np.asarray(h, dtype=np.float64))


def symmetric_contraction(
    A: np.ndarray,
    z: int,
    U1: np.ndarray,
    U2: np.ndarray,
    U3: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    wmax: np.ndarray,
) -> np.ndarray:
    """MACE symmetric contraction (correlation order 3), per node.

    Gated exact vs checkpoint (err 7e-15). A: (128, 16) aggregated edge
    features per channel. U1 (16,1), U2 (16,16,4), U3 (16,16,16,23) are
    the CG coupling tensors. w1 (89,1,128), w2 (89,4,128), wmax (89,23,128)
    are per-element weights indexed by atomic number z.
    out[c] = w1[z,0,c]*(U1^T A[c]) + sum_k w2[z,k,c]*B2[c,k]
           + sum_k wmax[z,k,c]*B3[c,k]
    with B2[c,k] = sum_ab A[c,a]A[c,b]U2[a,b,k],
         B3[c,k] = sum_abd A[c,a]A[c,b]A[c,d]U3[a,b,d,k].
    """
    A = np.asarray(A, dtype=np.float64)
    b1 = A @ U1  # (128, 1)
    t2 = (A @ U2.reshape(16, -1)).reshape(128, 16, -1)
    b2 = np.einsum("cb,cbk->ck", A, t2)
    t3 = (A @ U3.reshape(16, -1)).reshape(128, 16, 16, -1)
    t3b = np.einsum("cb,cbdk->cdk", A, t3)
    b3 = np.einsum("cd,cdk->ck", A, t3b)
    return (
        w1[z, 0, :] * b1[:, 0]
        + np.einsum("kc,ck->c", w2[z], b2)
        + np.einsum("kc,ck->c", wmax[z], b3)
    )


# e3nn normalize2mom(silu) constant: <silu(z)^2>^(-1/2), z~N(0,1),
# Monte-Carlo seed 0 over 1M samples (e3nn/math/_normalize_activation.py).
SILU_NORM_CST = 1.6791767923989418


def mlp_forward(x: np.ndarray, weights: list[np.ndarray], biases: list[np.ndarray]) -> np.ndarray:
    """e3nn FullyConnectedNet semantics (gated exact, err 1.4e-13).

    Weights stored (in, out). Hidden layers: silu(x @ W/sqrt(h_in)) * CST.
    Last layer (no activation): x @ W/sqrt(h_in). Biases are empty in
    this checkpoint (kept for signature compatibility).
    """
    h = x
    for i, (w, b) in enumerate(zip(weights, biases)):
        h = h @ (w / np.sqrt(w.shape[0])) + b
        if i < len(weights) - 1:
            h = (h / (1.0 + np.exp(-h))) * SILU_NORM_CST
    return h


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


PW_LINEAR = 0.08838834764831845
PW_SKIP = 0.009369146112448268


def extract_params(model) -> dict:
    """Extract float64 NumPy parameter dict from a MACE ScaleShiftMACE module."""
    params = {
        k: v.detach().cpu().numpy().astype(np.float64)
        for k, v in model.state_dict().items()
    }
    for layer in range(2):
        params[f"interactions.{layer}.linear_up.path_weight"] = np.array(PW_LINEAR)
        params[f"interactions.{layer}.linear.path_weight"] = np.array(PW_LINEAR)
        params[f"interactions.{layer}.skip_tp.path_weight"] = np.array(PW_SKIP)
        params[f"products.{layer}.linear.path_weight"] = np.array(PW_LINEAR)
        sc = model.products[layer].symmetric_contractions.contractions[0]
        params[f"products.{layer}.symmetric_contractions.contractions.0"] = {
            "U_matrix_1": sc.U_matrix_1.detach().cpu().numpy().astype(np.float64),
            "U_matrix_2": sc.U_matrix_2.detach().cpu().numpy().astype(np.float64),
            "U_matrix_3": sc.U_matrix_3.detach().cpu().numpy().astype(np.float64),
            "weights.0": sc.weights[0].detach().cpu().numpy().astype(np.float64),
            "weights.1": sc.weights[1].detach().cpu().numpy().astype(np.float64),
            "weights_max": sc.weights_max.detach().cpu().numpy().astype(np.float64),
        }
    return params


def build_neighbor_edges(
    positions: np.ndarray,
    r_max: float = 6.0,
    cell: np.ndarray | None = None,
    pbc: tuple[bool, bool, bool] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build directed edge lists (src, dst, dist, unit_dir) with optional PBC shifts."""
    pos = np.asarray(positions, dtype=np.float64)
    n = len(pos)
    if n == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int), np.zeros(0), np.zeros((0, 3))

    pbc_flags = (False, False, False) if pbc is None else tuple(bool(x) for x in pbc)
    if cell is not None and any(pbc_flags):
        cell_arr = np.asarray(cell, dtype=np.float64)
        if cell_arr.shape != (3, 3):
            raise ValueError(f"cell must have shape (3, 3), got {cell_arr.shape}")
        inv_cell_t = np.linalg.inv(cell_arr.T)
        # Wrap positions into the primary cell so shift bounds are tight and invariant
        frac = (pos @ inv_cell_t)
        for ax, is_pbc in enumerate(pbc_flags):
            if is_pbc:
                frac[:, ax] = frac[:, ax] % 1.0
        pos_wrapped = frac @ cell_arr
        # Maximum integer shift along each lattice vector for cutoff r_max
        norms_inv = np.linalg.norm(np.linalg.inv(cell_arr), axis=0)
        bounds = [
            int(np.ceil(r_max * norms_inv[ax])) + 1 if pbc_flags[ax] else 0
            for ax in range(3)
        ]
        ranges = [range(-b, b + 1) for b in bounds]
        src_list, dst_list, r_list, dir_list = [], [], [], []
        for s0 in ranges[0]:
            for s1 in ranges[1]:
                for s2 in ranges[2]:
                    shift = s0 * cell_arr[0] + s1 * cell_arr[1] + s2 * cell_arr[2]
                    diff = pos_wrapped[None, :, :] + shift[None, None, :] - pos_wrapped[:, None, :]
                    dist = np.linalg.norm(diff, axis=-1)
                    if s0 == 0 and s1 == 0 and s2 == 0:
                        np.fill_diagonal(dist, np.inf)
                    ii, jj = np.where((dist > 0.0) & (dist < r_max))
                    if len(ii):
                        src_list.append(ii)
                        dst_list.append(jj)
                        d_ij = dist[ii, jj]
                        r_list.append(d_ij)
                        dir_list.append(diff[ii, jj] / d_ij[:, None])
        if not src_list:
            return np.zeros(0, dtype=int), np.zeros(0, dtype=int), np.zeros(0), np.zeros((0, 3))
        return (
            np.concatenate(src_list),
            np.concatenate(dst_list),
            np.concatenate(r_list),
            np.concatenate(dir_list, axis=0),
        )

    diff = pos[None, :, :] - pos[:, None, :]  # diff[i,j] = pos_j - pos_i
    dist = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dist, np.inf)
    ii, jj = np.where((dist > 0.0) & (dist < r_max))
    if len(ii) == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int), np.zeros(0), np.zeros((0, 3))
    r = dist[ii, jj]
    dirs = diff[ii, jj] / r[:, None]
    return ii.astype(int), jj.astype(int), r.astype(np.float64), dirs.astype(np.float64)


def forward_energy(
    positions: np.ndarray,
    atomic_numbers: np.ndarray,
    params: dict,
    r_max: float = 6.0,
    avg_num_neighbors: float = 61.9647,
    cell: np.ndarray | None = None,
    pbc: tuple[bool, bool, bool] | np.ndarray | None = None,
) -> float:
    """Full MACE-MP small forward pass in NumPy (energy only).

    Assembly of the gated pieces, following the checkpoint's wiring:
    node embedding -> [interaction -> product] x2 -> readouts ->
    scale/shift -> sum + atomic reference energies. Supports both isolated
    clusters and periodic boundary conditions when ``cell`` and ``pbc``
    are supplied.
    """
    pos = np.asarray(positions, dtype=np.float64)
    zs = np.asarray(atomic_numbers, dtype=int)
    n = len(zs)
    src, dst, r, dirs = build_neighbor_edges(pos, r_max=r_max, cell=cell, pbc=pbc)

    edge_feats = radial_features(r, r_max) if len(r) else np.zeros((0, 10))
    edge_attrs = spherical_harmonics_e3nn(dirs, lmax=3) if len(r) else np.zeros((0, 16))

    # node embedding: e3nn Linear(one-hot): out = pw * W[z-1] (gated exact;
    # one-hot index is z-1 since atomic_numbers = [1..89], pw = 0.105999788000636)
    emb_w = params["node_embedding.linear.weight"].reshape(89, 128)
    emb_pw = float(np.asarray(params.get("node_embedding.path_weight", 0.105999788000636)).ravel()[0])
    h = emb_pw * emb_w[zs - 1].copy()  # (n, 128) scalar features

    node_energies = np.zeros(n, dtype=np.float64)  # readout sum; ae added at end

    for layer in range(2):
        p = f"interactions.{layer}."
        # sc = skip_tp(h, attrs)
        sc = np.stack(
            [
                skip_tp_forward(
                    h[i], int(zs[i]) - 1,
                    params[p + "skip_tp.weight"],
                    params[p + "skip_tp.path_weight"],
                )
                for i in range(n)
            ]
        ) if n else np.zeros((0, 128))
        # h_up = linear_up(h): scalar-only input, single instruction
        w_up = params[p + "linear_up.weight"].reshape(128, 128)
        h_up = params[p + "linear_up.path_weight"] * (h @ w_up)  # (n,128); W^T@x per node = x@W
        # tp_weights = conv_tp_weights(edge_feats): MLP 10->64->64->64->512
        tpw = mlp_forward(
            edge_feats,
            [params[p + f"conv_tp_weights.layer{k}.weight"] for k in range(4)],
            [np.zeros(params[p + f"conv_tp_weights.layer{k}.weight"].shape[1]) for k in range(4)],
        ) if len(r) else np.zeros((0, 512))
        # mji per edge = conv_tp_scalar(h_up[src], edge_attrs, tpw)
        msg = np.zeros((n, 2048), dtype=np.float64)
        if len(r):
            mji = conv_tp_scalar_batch(h_up[src], edge_attrs, tpw)
            np.add.at(msg, dst, mji)
        # message = linear(msg) / avg_num_neighbors (division after linear)
        msg = e3nn_linear_vec(msg, params[p + "linear.weight"], params[p + "linear.path_weight"])
        msg = msg / avg_num_neighbors
        # reshape_irreps: flat L-major blocks -> (128, 16); gated exact:
        # A[c,m] = flat[base[L] + c*size[L] + (m-off[L])], m in block L.
        A = unreshape_irreps(msg)
        # product: symmetric contraction per node, then linear + sc
        pp = f"products.{layer}."
        sc_contraction = params[pp + "symmetric_contractions.contractions.0"]
        out = np.zeros((n, 128))
        for i in range(n):
            out[i] = symmetric_contraction(
                A[i], int(zs[i]) - 1,
                sc_contraction["U_matrix_1"], sc_contraction["U_matrix_2"],
                sc_contraction["U_matrix_3"],
                sc_contraction["weights.1"], sc_contraction["weights.0"],
                sc_contraction["weights_max"],
            )
        # product linear: scalar-only (128x0e -> 128x0e), single instruction
        w_prod = params[pp + "linear.weight"].reshape(128, 128)
        h = params[pp + "linear.path_weight"] * (out @ w_prod) + sc
        # readout for this layer (gated exact):
        # readout0: pw * (h . w), pw=0.08838834764831845
        # readout1: 0.25 * (silu(pw * h@W1) * SILU_NORM_CST) . w2
        if layer == 0:
            rw = params["readouts.0.linear.weight"]  # (128,)
            node_energies = node_energies + 0.08838834764831845 * (h @ rw)
        else:
            w1 = params["readouts.1.linear_1.weight"].reshape(128, 16)
            w2 = params["readouts.1.linear_2.weight"]  # (16,)
            hidden = _silu(0.08838834764831845 * (h @ w1)) * SILU_NORM_CST
            node_energies = node_energies + 0.25 * (hidden @ w2)

    scale = float(np.asarray(params["scale_shift.scale"]).ravel()[0])
    shift = float(np.asarray(params["scale_shift.shift"]).ravel()[0])
    # Assembly (gated): E = sum_nodes [scale*(readout_sum) + shift] + sum_nodes ae[z]
    ae = params["atomic_energies_fn.atomic_energies"][zs - 1]
    return float(np.sum(scale * node_energies + shift) + np.sum(ae))


def unreshape_irreps(flat: np.ndarray) -> np.ndarray:
    """(n, 2048) L-major flat -> (n, 128, 16). Gated exact vs reshape_irreps."""
    sizes = {0: 1, 1: 3, 2: 5, 3: 7}
    offs = {0: 0, 1: 1, 2: 4, 3: 9}
    base = {0: 0, 1: 128, 2: 512, 3: 1152}
    n = flat.shape[0]
    A = np.zeros((n, 128, 16), dtype=np.float64)
    for L in range(4):
        blk = flat[:, base[L]:base[L] + 128 * sizes[L]].reshape(n, 128, sizes[L])
        A[:, :, offs[L]:offs[L] + sizes[L]] = blk
    return A


def e3nn_linear_vec(X: np.ndarray, weight: np.ndarray, path_weight: float) -> np.ndarray:
    """e3nn_linear applied row-wise to (n, 2048)."""
    return np.stack([e3nn_linear(x, weight, path_weight) for x in X]) if len(X) else X.copy()


def spec_forces_fd(
    positions: np.ndarray,
    atomic_numbers: np.ndarray,
    params: dict,
    r_max: float = 6.0,
    avg_num_neighbors: float = 61.9647,
    cell: np.ndarray | None = None,
    pbc: tuple[bool, bool, bool] | np.ndarray | None = None,
    eps: float = 1e-4,
) -> np.ndarray:
    """Central finite-difference forces from the float64 NumPy spec."""
    pos0 = np.asarray(positions, dtype=np.float64)
    forces = np.zeros_like(pos0)
    for i in range(len(pos0)):
        for c in range(3):
            p = pos0.copy()
            p[i, c] += eps
            e_plus = forward_energy(
                p, atomic_numbers, params, r_max=r_max, avg_num_neighbors=avg_num_neighbors, cell=cell, pbc=pbc
            )
            p = pos0.copy()
            p[i, c] -= eps
            e_minus = forward_energy(
                p, atomic_numbers, params, r_max=r_max, avg_num_neighbors=avg_num_neighbors, cell=cell, pbc=pbc
            )
            forces[i, c] = -(e_plus - e_minus) / (2.0 * eps)
    return forces
