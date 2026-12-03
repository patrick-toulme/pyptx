"""Tests for examples/blackwell/nvfp4_gemm.py — the single-warp NVFP4 tile GEMM.

Local tests cover the e2m1 codec, the fp64 reference, and the emitted
PTX. The GPU test compares the kernel against ``gemm_ref`` on device and
skips without jax[cuda] + the launch shim + a real NVIDIA GPU.
"""
from __future__ import annotations

import numpy as np
import pytest

nvfp4_gemm = pytest.importorskip(
    "examples.blackwell.nvfp4_gemm",
    reason="examples package not importable",
)

enc_e2m1 = nvfp4_gemm.enc_e2m1
enc_ue4m3 = nvfp4_gemm.enc_ue4m3


# ---------------------------------------------------------------------------
# Codec + reference (no GPU)
# ---------------------------------------------------------------------------

def test_e2m1_codec_roundtrip():
    E2M1 = nvfp4_gemm.E2M1
    rng = np.random.default_rng(3)
    vals = E2M1[rng.integers(0, 16, size=(5, 64))]
    packed = nvfp4_gemm.pack_e2m1_rows(vals)
    assert packed.shape == (5, 32) and packed.dtype == np.uint8
    # byte j: k=2j low nibble, k=2j+1 high nibble
    assert packed[0, 0] == (enc_e2m1(vals[0, 0]) | enc_e2m1(vals[0, 1]) << 4)
    np.testing.assert_array_equal(nvfp4_gemm.decode_e2m1_rows(packed), vals)


def test_ue4m3_encoder_pins_known_codes():
    assert enc_ue4m3(0.0) == 0
    assert enc_ue4m3(1.0) == 0x38
    assert enc_ue4m3(2.0) == 0x40
    assert enc_ue4m3(3.0) == 0x44
    assert enc_ue4m3(4.0) == 0x48
    with pytest.raises(ValueError):
        enc_ue4m3(0.3)  # not representable


def test_gemm_ref_matches_plain_numpy_decode():
    """gemm_ref must agree with a direct einsum over decoded operands."""
    A_p, B_p, SFA, SFB_T, C = nvfp4_gemm.make_case(seed=5)
    A = nvfp4_gemm.decode_e2m1_rows(A_p)
    B = nvfp4_gemm.decode_e2m1_rows(B_p)
    sfa = nvfp4_gemm.UE4M3[SFA.astype(np.uint8)]
    sfb = nvfp4_gemm.UE4M3[SFB_T.astype(np.uint8)]
    ref = np.asarray(C, np.float64)
    for c in range(4):
        ref += (A[:, 16 * c:16 * c + 16] * sfa[:, c:c + 1]) @ (
            B[:, 16 * c:16 * c + 16] * sfb[:, c:c + 1]).T
    np.testing.assert_allclose(nvfp4_gemm.gemm_ref(A_p, B_p, SFA, SFB_T, C), ref)


def test_gemm_ref_hand_checked_case():
    """A=B=1, SFA[i][c]=i+1, SFB[j][c]=j+1: D[i][j] = 4*(i+1)*(j+1)."""
    one = enc_e2m1(1.0) | enc_e2m1(1.0) << 4
    A_p = np.full((16, 32), one, np.uint8)
    B_p = np.full((8, 32), one, np.uint8)
    SFA = np.vectorize(enc_ue4m3)(
        np.tile(np.arange(1, 17, dtype=np.float64)[:, None], (1, 4)),
    ).astype(np.uint8)
    SFB_T = np.vectorize(enc_ue4m3)(
        np.tile(np.arange(1, 9, dtype=np.float64)[:, None], (1, 4)),
    ).astype(np.uint8)
    C = np.zeros((16, 8), np.float32)
    got = nvfp4_gemm.gemm_ref(A_p, B_p, SFA, SFB_T, C)
    expect = 64.0 * np.arange(1, 17)[:, None] * np.arange(1, 9)[None, :]
    np.testing.assert_allclose(got, expect)


# ---------------------------------------------------------------------------
# Emission (no GPU)
# ---------------------------------------------------------------------------

def test_emits_block_scaled_mma_and_predicated_scale_loads():
    k = nvfp4_gemm.build_nvfp4_tile_gemm()
    from pyptx.emitter import emit

    text = emit(k._trace())
    assert (
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale"
        ".scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3" in text
    )
    # Scale loads are predicated; A/B/C/D loads and stores are not.
    assert "@%p" in text and "setp.lt.u32" in text and "setp.eq.u32" in text
    assert text.count("ld.global.u32") == 8  # 4 A + 2 B + 2 scale
    assert text.count("ld.global.f32") == 4 and text.count("st.global.f32") == 4
    # Target is the family-specific arch.
    assert ".target sm_120a" in text


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------

def _require_gpu():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from pyptx.jax_support import shim_is_available

    if jax.default_backend() != "gpu" or not shim_is_available():
        pytest.skip(
            "GPU runtime tests require jax[cuda], the C++ launch shim, "
            "and a real NVIDIA device"
        )
    # The kernels tested here are hard-coded to sm_120a: ptxas emits an
    # arch-specific cubin and the driver rejects it on any other family
    # (CUDA_ERROR_NO_BINARY_FOR_GPU) — the same failure _SM90A_REQUIRED
    # gates for sm_90a kernels. Skip unless the device is a cc 12.0 GPU.
    from pyptx._arch import _query_compute_capability

    cc = _query_compute_capability()
    if cc is not None and cc != (12, 0):
        pytest.skip(
            f"sm_120a kernels need a cc 12.0 GPU; device cc is {cc}"
        )
    return jnp


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_gpu_nvfp4_tile_gemm_matches_reference(seed):
    jnp = _require_gpu()
    import jax  # importorskip in _require_gpu guarantees this works
    k = nvfp4_gemm.build_nvfp4_tile_gemm()
    A_p, B_p, SFA, SFB_T, C = nvfp4_gemm.make_case(seed)

    @jax.jit
    def fn(a, bt, sfa, sfb, c):
        return k(a, bt, sfa, sfb, c)

    out = np.asarray(fn(
        jnp.asarray(A_p), jnp.asarray(B_p),
        jnp.asarray(SFA), jnp.asarray(SFB_T), jnp.asarray(C),
    ).block_until_ready())
    ref = nvfp4_gemm.gemm_ref(A_p, B_p, SFA, SFB_T, C)
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)
