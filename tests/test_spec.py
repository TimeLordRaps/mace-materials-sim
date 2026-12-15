"""Unit tests for the gated NumPy specification pieces.

Each function here was gated against the frozen MACE-MP small checkpoint
during development (errors 0 to 1e-13); these tests pin the contracts
(shapes, invariances, known values) without needing the checkpoint.
The end-to-end energy gate lives in scripts/full_forward_gate.py.
"""

import numpy as np
import pytest

from mace_materials_sim.spec import (
    SILU_NORM_CST,
    bessel_basis,
    conv_tp_scalar,
    conv_tp_scalar_batch,
    e3nn_linear,
    mlp_forward,
    polynomial_cutoff,
    radial_features,
    skip_tp_forward,
    spherical_harmonics_e3nn,
    symmetric_contraction,
    unreshape_irreps,
)


def test_bessel_at_zero_is_prefactor_times_w():
    r_max = 6.0
    out = bessel_basis(np.array([0.0]), r_max)
    w = np.pi / r_max * np.arange(1, 11)
    expected = np.sqrt(2.0 / r_max) * w
    assert np.allclose(out[0], expected)


def test_cutoff_zero_beyond_rmax_and_one_at_origin():
    r = np.array([0.0, 3.0, 6.0, 7.0])
    env = polynomial_cutoff(r, 6.0, p=5)
    assert env[0] == pytest.approx(1.0)
    assert env[2] == pytest.approx(0.0, abs=1e-12)
    assert env[3] == 0.0


def test_radial_features_shape():
    out = radial_features(np.array([1.0, 2.0, 3.0]), 6.0)
    assert out.shape == (3, 10)


def test_sh_l0_component_is_one():
    dirs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    sh = spherical_harmonics_e3nn(dirs, lmax=3)
    assert sh.shape == (2, 16)
    # component normalization: l=0 block = 1 (gated vs checkpoint edge_attrs)
    assert np.allclose(sh[:, 0], 1.0)


def test_sh_l1_components_are_direction_times_one():
    # sqrt(2*1+1) = sqrt(3) scaling on raw direction components
    d = np.array([[0.6, 0.8, 0.0]])
    sh = spherical_harmonics_e3nn(d, lmax=1)
    assert np.allclose(sh[0, 1:4], np.sqrt(3.0) * d[0])


def test_conv_tp_scalar_shape_and_scaling():
    rng = np.random.default_rng(0)
    h = rng.normal(size=128)
    sh = rng.normal(size=16)
    tpw = rng.normal(size=512)
    out = conv_tp_scalar(h, sh, tpw)
    assert out.shape == (2048,)
    # L=0 block: out[c] = tpw[c] * h[c] * sh[0]
    assert np.allclose(out[:128], tpw[:128] * h * sh[0])


def test_conv_tp_scalar_batch_matches_scalar():
    rng = np.random.default_rng(1)
    h = rng.normal(size=(5, 128))
    sh = rng.normal(size=(5, 16))
    tpw = rng.normal(size=(5, 512))
    batch_out = conv_tp_scalar_batch(h, sh, tpw)
    ref_out = np.stack([conv_tp_scalar(h[i], sh[i], tpw[i]) for i in range(5)])
    assert np.allclose(batch_out, ref_out, atol=1e-15, rtol=1e-15)


def test_e3nn_linear_zero_input_zero_output():
    w = np.random.default_rng(0).normal(size=65536)
    out = e3nn_linear(np.zeros(2048), w, 0.08838834764831845)
    assert np.allclose(out, 0.0)


def test_unreshape_roundtrip_blocks():
    flat = np.arange(2048, dtype=np.float64)[None, :]
    A = unreshape_irreps(flat)
    assert A.shape == (1, 128, 16)
    # L=0 block: A[c,0] = flat[c]
    assert np.allclose(A[0, :, 0], np.arange(128))
    # L=1 block starts at 128: A[c,1] = flat[128 + 3c]
    assert A[0, 1, 1] == 131.0


def test_skip_tp_picks_element_row():
    rng = np.random.default_rng(0)
    w = rng.normal(size=128 * 89 * 128)
    h = rng.normal(size=128)
    out = skip_tp_forward(h, 13, w, 0.009369146112448268)
    W = w.reshape(128, 89, 128)
    expected = 0.009369146112448268 * (W[:, 13, :].T @ h)
    assert np.allclose(out, expected)


def test_symmetric_contraction_zero_input():
    z = 13
    U1 = np.zeros((16, 1)); U2 = np.zeros((16, 16, 4)); U3 = np.zeros((16, 16, 16, 23))
    w1 = np.ones((89, 1, 128)); w2 = np.ones((89, 4, 128)); wmax = np.ones((89, 23, 128))
    out = symmetric_contraction(np.zeros((128, 16)), z, U1, U2, U3, w1, w2, wmax)
    assert np.allclose(out, 0.0)


def test_mlp_forward_shapes():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 10))
    Ws = [rng.normal(size=(10, 64)), rng.normal(size=(64, 64)), rng.normal(size=(64, 512))]
    bs = [np.zeros(64), np.zeros(64), np.zeros(512)]
    out = mlp_forward(x, Ws, bs)
    assert out.shape == (5, 512)


def test_silu_norm_cst_value():
    # e3nn normalize2mom(silu) constant, Monte-Carlo seed 0 (gated value)
    assert SILU_NORM_CST == pytest.approx(1.6791767923989418, rel=1e-12)
