"""Tests for the packed cvt forms (NVFP4 quantization path).

- ``cvt.rn.satfinite[.relu].e2m1x2.f32 d, a, b`` — two fp32 into one
  .b8 of two e2m1 (activation quantization);
- ``cvt.rn.satfinite[.relu].e4m3x2.f32 d, a, b`` — two fp32 into a
  .b16 of two e4m3 (FP8 activations / per-16 scales);
- ``cvt.rn[.relu].f16x2.e2m1x2 d, a`` / ``.e4m3x2`` — expansion to
  f16 in a .b32, for W4A16 and debugging.

PTX stores the value converted from the first source in the *upper*
half of the destination, hence the named hi=/lo= arguments. The GPU
test pins which value lands where (test_gpu_nvfp4.py).
"""
from __future__ import annotations

import shutil
import subprocess

import pytest

from pyptx import kernel, ptx, reg
from pyptx.emitter import emit
from pyptx.types import b8, b16, b32, e2m1, e2m1x2, e4m3, e4m3x2, e5m2x2, f16, f16x2, f32


def _emit_ptx(kfn) -> str:
    return emit(kfn._trace())


# ---------------------------------------------------------------------------
# Emission goldens
# ---------------------------------------------------------------------------

def test_f32x2_to_e2m1x2_emits_b8_destination():
    @kernel(arch="sm_120a", grid=(1, 1, 1), block=(32, 1, 1))
    def k():
        d = reg.scalar(b8)
        a = reg.scalar(f32)
        b = reg.scalar(f32)
        ptx.cvt(e2m1x2, f32, d, hi=a, lo=b, rounding="rn", satfinite=True)
        ptx.ret()

    text = _emit_ptx(k)
    assert "cvt.rn.satfinite.e2m1x2.f32" in text


def test_f32x2_to_e4m3x2_emits_b16_destination():
    @kernel(arch="sm_120a", grid=(1, 1, 1), block=(32, 1, 1))
    def k():
        d = reg.scalar(b16)
        a = reg.scalar(f32)
        b = reg.scalar(f32)
        ptx.cvt(e4m3x2, f32, d, hi=a, lo=b, rounding="rn", satfinite=True)
        ptx.ret()

    assert "cvt.rn.satfinite.e4m3x2.f32" in _emit_ptx(k)


def test_relu_lands_after_satfinite_on_packed_forms():
    @kernel(arch="sm_120a", grid=(1, 1, 1), block=(32, 1, 1))
    def k():
        d = reg.scalar(b16)
        a = reg.scalar(f32)
        b = reg.scalar(f32)
        ptx.cvt(e4m3x2, f32, d, hi=a, lo=b, rounding="rn",
                satfinite=True, relu=True)
        ptx.ret()

    assert "cvt.rn.satfinite.relu.e4m3x2.f32" in _emit_ptx(k)


def test_expansion_to_f16x2_from_b8_and_b16():
    @kernel(arch="sm_120a", grid=(1, 1, 1), block=(32, 1, 1))
    def k():
        d = reg.scalar(b32)
        s8 = reg.scalar(b8)
        s16 = reg.scalar(b16)
        ptx.cvt(f16x2, e2m1x2, d, s8, rounding="rn")
        ptx.cvt(f16x2, e4m3x2, d, s16, rounding="rn", relu=True)
        ptx.ret()

    text = _emit_ptx(k)
    assert "cvt.rn.f16x2.e2m1x2" in text
    assert "cvt.rn.relu.f16x2.e4m3x2" in text


def test_relu_before_satfinite_on_f16_destination():
    # The .f16/.bf16 destination family writes [.relu][.satfinite]
    # (PTX ISA 9.5 cvt grammar, frnd2 f16 line) — the packed families
    # write [.satfinite][.relu].
    @kernel(arch="sm_90a", grid=(1, 1, 1), block=(32, 1, 1))
    def k():
        d = reg.scalar(f16)
        a = reg.scalar(f32)
        ptx.cvt(f16, f32, d, a, rounding="rn", relu=True, satfinite=True)
        ptx.ret()

    assert "cvt.rn.relu.satfinite.f16.f32" in _emit_ptx(k)


def test_classic_single_source_form_unchanged():
    @kernel(arch="sm_80", grid=(1, 1, 1), block=(32, 1, 1))
    def k():
        d = reg.scalar(f32)
        a = reg.scalar(b32)
        ptx.cvt(f32, b32, d, a, rounding="rn")
        ptx.ret()

    assert "cvt.rn.f32.b32" in _emit_ptx(k)


# ---------------------------------------------------------------------------
# Argument checking
# ---------------------------------------------------------------------------

def test_hi_without_lo_raises():
    @kernel(arch="sm_120a", grid=(1, 1, 1), block=(32, 1, 1))
    def k():
        d = reg.scalar(b8)
        a = reg.scalar(f32)
        ptx.cvt(e2m1x2, f32, d, hi=a, rounding="rn", satfinite=True)
        ptx.ret()

    with pytest.raises(ValueError, match="hi without lo"):
        k._trace()


def test_src_and_hi_raise():
    @kernel(arch="sm_120a", grid=(1, 1, 1), block=(32, 1, 1))
    def k():
        d = reg.scalar(b8)
        a = reg.scalar(f32)
        b = reg.scalar(f32)
        ptx.cvt(e2m1x2, f32, d, a, hi=a, lo=b, rounding="rn")
        ptx.ret()

    with pytest.raises(ValueError, match="not both"):
        k._trace()


def test_missing_source_raises():
    @kernel(arch="sm_120a", grid=(1, 1, 1), block=(32, 1, 1))
    def k():
        d = reg.scalar(b8)
        ptx.cvt(e2m1x2, f32, d, rounding="rn")
        ptx.ret()

    with pytest.raises(ValueError, match="needs a source"):
        k._trace()


# ---------------------------------------------------------------------------
# Validation: the packed types validate against the cvt spec
# ---------------------------------------------------------------------------

def test_packed_cvt_validates_cleanly():
    # strict mode (default) raises on spec errors — the trace below
    # succeeding means the packed forms validate.
    @kernel(arch="sm_120a", grid=(1, 1, 1), block=(32, 1, 1))
    def k():
        d8 = reg.scalar(b8)
        d16 = reg.scalar(b16)
        d32 = reg.scalar(b32)
        a = reg.scalar(f32)
        b = reg.scalar(f32)
        s8 = reg.scalar(b8)
        s16 = reg.scalar(b16)
        ptx.cvt(e2m1x2, f32, d8, hi=a, lo=b, rounding="rn", satfinite=True)
        ptx.cvt(e5m2x2, f32, d16, hi=a, lo=b, rounding="rn", satfinite=True)
        ptx.cvt(f16x2, e2m1x2, d32, s8, rounding="rn")
        ptx.cvt(f16x2, e4m3x2, d32, s16, rounding="rn")
        ptx.ret()

    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("error")
        k._trace()


# ---------------------------------------------------------------------------
# ptxas: assemble on sm_120a (needs ptxas; skipped without it)
# ---------------------------------------------------------------------------

def _run_ptxas(text: str, arch: str):
    return subprocess.run(
        ["ptxas", f"-arch={arch}", "-o", "/dev/null", "-"],
        input=text.encode(), capture_output=True,
    )


@pytest.mark.skipif(
    shutil.which("ptxas") is None,
    reason="ptxas not available",
)
class TestPtxas:
    def test_packed_forms_assemble_on_sm_120a(self):
        @kernel(arch="sm_120a", grid=(1, 1, 1), block=(32, 1, 1))
        def k():
            d8 = reg.scalar(b8)
            d16 = reg.scalar(b16)
            d32 = reg.scalar(b32)
            a = reg.scalar(f32)
            b = reg.scalar(f32)
            s8 = reg.scalar(b8)
            s16 = reg.scalar(b16)
            ptx.cvt(e2m1x2, f32, d8, hi=a, lo=b, rounding="rn", satfinite=True)
            ptx.cvt(e2m1x2, f32, d8, hi=a, lo=b, rounding="rn",
                    satfinite=True, relu=True)
            ptx.cvt(e4m3x2, f32, d16, hi=a, lo=b, rounding="rn", satfinite=True)
            ptx.cvt(e5m2x2, f32, d16, hi=a, lo=b, rounding="rn", satfinite=True)
            ptx.cvt(f16x2, e2m1x2, d32, s8, rounding="rn")
            ptx.cvt(f16x2, e4m3x2, d32, s16, rounding="rn")
            ptx.ret()

        p = _run_ptxas(_emit_ptx(k), "sm_120a")
        assert p.returncode == 0, p.stderr.decode()

    def test_expansion_assembles_on_sm_89_too(self):
        # cvt.rn.f16x2.e4m3x2 dates to the sm_89 FP8 forms (PTX 8.1
        # for e4m3x2 destination... the *expansion* needs sm_89+).
        @kernel(arch="sm_89", grid=(1, 1, 1), block=(32, 1, 1))
        def k():
            d32 = reg.scalar(b32)
            s16 = reg.scalar(b16)
            ptx.cvt(f16x2, e4m3x2, d32, s16, rounding="rn")
            ptx.ret()

        p = _run_ptxas(_emit_ptx(k), "sm_89")
        assert p.returncode == 0, p.stderr.decode()
