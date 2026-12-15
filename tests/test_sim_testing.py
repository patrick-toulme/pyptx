"""Tests for pyptx.testing — the differential-conformance helpers.

Covers the three assertions against a real (trivially small) kernel:

- ``assert_matches_reference``: f32 vector-add vs a numpy oracle, bf16
  in/out plumbing (float arrays in → bf16 bits; uint16 out → widened),
  and mismatch detection.
- ``assert_matches_gpu``: real conformance when a GPU + shim are present
  (same dispatch chain as tests/test_gpu_execution.py), unittest.SkipTest
  otherwise.
- ``assert_schedule_invariant``: passes on a deterministic kernel and
  detects a seeded racy fake (duck-typed, no real race needed).
"""

import unittest

import numpy as np
import pytest

from pyptx import Tile, kernel, ptx, reg
from pyptx.reg import scalar as reg_scalar
from pyptx.testing import (
    _gpu_available,
    assert_matches_gpu,
    assert_matches_reference,
    assert_schedule_invariant,
)
from pyptx.types import bf16, b64, f32, u32


# ---------------------------------------------------------------------------
# kernels
# ---------------------------------------------------------------------------

def _build_vector_add():
    @kernel(
        in_specs=(Tile("N", f32), Tile("N", f32)),
        out_specs=(Tile("N", f32),),
        grid=lambda N: (N // 256, 1, 1),
        block=(256, 1, 1),
        arch="sm_90a",
    )
    def vector_add(a, b, out):
        pa, pb, po = reg_scalar(b64), reg_scalar(b64), reg_scalar(b64)
        gtid = reg_scalar(u32)
        off64 = reg_scalar(b64)
        va, vb, vs = reg_scalar(f32), reg_scalar(f32), reg_scalar(f32)
        ctaid = reg_scalar(u32)
        tid = reg_scalar(u32)

        ptx.inst.ld.param.u64(pa, ptx.addr(a))
        ptx.inst.ld.param.u64(pb, ptx.addr(b))
        ptx.inst.ld.param.u64(po, ptx.addr(out))
        ptx.inst.cvta.to.global_.u64(pa, pa)
        ptx.inst.cvta.to.global_.u64(pb, pb)
        ptx.inst.cvta.to.global_.u64(po, po)
        ptx.inst.mov.u32(tid, ptx.special.tid.x())
        ptx.inst.mov.u32(ctaid, ptx.special.ctaid.x())
        ptx.inst.mad.lo.u32(gtid, ctaid, 256, tid)
        ptx.inst.mul.wide.u32(off64, gtid, 4)
        ptx.inst.add.s64(pa, pa, off64)
        ptx.inst.add.s64(pb, pb, off64)
        ptx.inst.add.s64(po, po, off64)
        ptx.inst.ld.global_.f32(va, ptx.addr(pa))
        ptx.inst.ld.global_.f32(vb, ptx.addr(pb))
        ptx.inst.add.f32(vs, va, vb)
        ptx.inst.st.global_.f32(ptx.addr(po), vs)
        ptx.ret()

    return vector_add


def _build_bf16_scale():
    """bf16 → bf16 elementwise: widen, add 1.0f, narrow (RNE).  Exercises
    the helper's bf16 plumbing: float inputs become uint16 bit patterns
    for simulate(), the uint16 out tile is widened for comparison."""

    @kernel(
        in_specs=(Tile("N", bf16),),
        out_specs=(Tile("N", bf16),),
        grid=lambda N: (N // 256, 1, 1),
        block=(256, 1, 1),
        arch="sm_90a",
    )
    def scale(a, out):
        pa, po = reg_scalar(b64), reg_scalar(b64)
        gtid = reg_scalar(u32)
        off64 = reg_scalar(b64)
        v16 = reg_scalar(u32)
        vf = reg_scalar(f32)
        vr = reg_scalar(f32)
        ctaid = reg_scalar(u32)
        tid = reg_scalar(u32)

        ptx.inst.ld.param.u64(pa, ptx.addr(a))
        ptx.inst.ld.param.u64(po, ptx.addr(out))
        ptx.inst.cvta.to.global_.u64(pa, pa)
        ptx.inst.cvta.to.global_.u64(po, po)
        ptx.inst.mov.u32(tid, ptx.special.tid.x())
        ptx.inst.mov.u32(ctaid, ptx.special.ctaid.x())
        ptx.inst.mad.lo.u32(gtid, ctaid, 256, tid)
        ptx.inst.mul.wide.u32(off64, gtid, 2)
        ptx.inst.add.s64(pa, pa, off64)
        ptx.inst.add.s64(po, po, off64)
        ptx.inst.ld.global_.u16(v16, ptx.addr(pa))
        ptx.inst.cvt.f32.bf16(vf, v16)
        ptx.inst.add.f32(vr, vf, 1.0)
        ptx.inst.cvt.rn.bf16.f32(v16, vr)
        ptx.inst.st.global_.u16(ptx.addr(po), v16)
        ptx.ret()

    return scale


def _to_bf16_bits(a: np.ndarray) -> np.ndarray:
    b = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def _from_bf16(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


# ---------------------------------------------------------------------------
# assert_matches_reference
# ---------------------------------------------------------------------------

def test_matches_reference_f32():
    vadd = _build_vector_add()
    N = 1024
    a = np.arange(N, dtype=np.float32)
    b = np.ones(N, dtype=np.float32) * 10.0
    out = assert_matches_reference(
        vadd, lambda x, y: x + y, a, b, rtol=0, atol=0)
    np.testing.assert_array_equal(out, a + b)


def test_matches_reference_returns_sim_output():
    vadd = _build_vector_add()
    a = np.zeros(256, np.float32)
    b = np.full(256, 2.5, np.float32)
    out = assert_matches_reference(vadd, lambda x, y: x + y, a, b)
    assert out.dtype == np.float32 and out.shape == (256,)


def test_matches_reference_detects_wrong_oracle():
    vadd = _build_vector_add()
    a = np.zeros(256, np.float32)
    b = np.ones(256, np.float32)
    with pytest.raises(AssertionError):
        assert_matches_reference(vadd, lambda x, y: x - y, a, b)


def test_matches_reference_bf16_plumbing():
    """Float arrays in are rounded to bf16 bits for the sim; the uint16
    out tile is widened before comparing — the oracle sees the same
    logical float values the caller passed."""
    scale = _build_bf16_scale()
    N = 1024
    a = (np.random.default_rng(3).standard_normal(N) * 0.5).astype(np.float32)

    def ref(x):
        widen = _from_bf16(_to_bf16_bits(x)) + 1.0
        return _from_bf16(_to_bf16_bits(widen))

    out = assert_matches_reference(scale, ref, a, rtol=0, atol=0)
    assert out.dtype == np.uint16
    np.testing.assert_array_equal(_from_bf16(out), ref(a))


# ---------------------------------------------------------------------------
# assert_matches_gpu
# ---------------------------------------------------------------------------

def test_matches_gpu_skips_or_conforms():
    """Without a GPU stack this must be a skip (unittest.SkipTest); with
    one, the same PTX must agree between hardware and the simulator."""
    vadd = _build_vector_add()
    a = np.arange(512, dtype=np.float32)
    b = np.full(512, -1.0, np.float32)
    ok, reason = _gpu_available()
    if not ok:
        with pytest.raises(unittest.SkipTest):
            assert_matches_gpu(vadd, a, b)
        return
    out = assert_matches_gpu(vadd, a, b, rtol=0, atol=0)
    np.testing.assert_array_equal(np.asarray(out), a + b)


# ---------------------------------------------------------------------------
# assert_schedule_invariant
# ---------------------------------------------------------------------------

class _RacyFake:
    """Duck-typed kernel whose result depends on the chaos seed."""

    _in_specs = ()

    def __init__(self):
        self.runs = 0

    def simulate(self, *args, chaos=None, **kwargs):
        self.runs += 1
        return np.array([chaos], dtype=np.float32)


def test_schedule_invariant_detects_racy_kernel():
    fake = _RacyFake()
    with pytest.raises(AssertionError, match="race"):
        assert_schedule_invariant(fake, runs=4)


def test_schedule_invariant_deterministic_kernel():
    vadd = _build_vector_add()
    a = np.arange(512, dtype=np.float32)
    b = np.ones(512, np.float32)
    out = assert_schedule_invariant(vadd, a, b, runs=3)
    np.testing.assert_array_equal(out, a + b)
