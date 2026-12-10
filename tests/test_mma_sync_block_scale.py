"""Tests for ``ptx.mma.sync_block_scale(...)`` — block-scaled warp MMA.

NVFP4/MX formats on sm_120a: kind::mxf4nvf4 / kind::mxf4 /
kind::mxf8f6f4 with .block_scale.

Emission goldens follow the ISA examples (PTX ISA 9.7.16.4); illegal
combinations raise at trace time. The ptxas tests skip when ptxas is
not on PATH.
"""
from __future__ import annotations

import functools
import shutil
import subprocess

import pytest

from pyptx import kernel, ptx, reg
from pyptx.emitter import emit
from pyptx.spec.validate import FamilyTargetWarning
from pyptx.types import b32, e2m1, e4m3, e5m2, f32, f64, s32, ue4m3, ue8m0, u32


def _emit_ptx(kfn) -> str:
    return emit(kfn._trace())


def _kernel(kind: str, *, scale_vec: int, dtype_a=e2m1, dtype_b=e2m1,
            dtype_scale=ue4m3, arch="sm_120a", version=None,
            byte_id_a=0, thread_id_a=0, byte_id_b=0, thread_id_b=3,
            n_a=4, n_b=2):
    @kernel(arch=arch, grid=(1, 1, 1), block=(32, 1, 1), version=version)
    def k():
        a = reg.array(b32, n_a)
        b = reg.array(b32, n_b)
        c = reg.array(f32, 4)
        d = reg.array(f32, 4)
        sfa = reg.scalar(b32)
        sfb = reg.scalar(b32)
        ptx.mma.sync_block_scale(
            kind=kind, scale_vec=scale_vec,
            dtype_a=dtype_a, dtype_b=dtype_b, dtype_scale=dtype_scale,
            d=d, a=a, b=b, c=c,
            scale_a=sfa, byte_id_a=byte_id_a, thread_id_a=thread_id_a,
            scale_b=sfb, byte_id_b=byte_id_b, thread_id_b=thread_id_b,
        )
        ptx.ret()

    return k


# ---------------------------------------------------------------------------
# Emission goldens — one per legal Table 45 combination
# ---------------------------------------------------------------------------

def test_mxf4nvf4_ue4m3_4x_emits_nvfp4_form():
    text = _emit_ptx(_kernel("mxf4nvf4", scale_vec=4, dtype_scale=ue4m3))
    assert (
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale"
        ".scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3"
    ) in text
    # 8 operands: 4 d f32, 4 a b32, 2 b b32, 4 c f32, scale regs, selectors
    assert "{0, 0}" in text and "{0, 3}" in text


def test_mxf4nvf4_ue8m0_2x_emits():
    text = _emit_ptx(_kernel(
        "mxf4nvf4", scale_vec=2, dtype_scale=ue8m0,
        byte_id_b=2, thread_id_b=1,
    ))
    assert (
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale"
        ".scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0"
    ) in text
    assert "{0, 0}" in text and "{2, 1}" in text


def test_mxf4_ue8m0_2x_emits():
    text = _emit_ptx(_kernel("mxf4", scale_vec=2, dtype_scale=ue8m0))
    assert (
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale"
        ".scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0"
    ) in text


def test_mxf8f6f4_ue8m0_1x_emits_with_f8_f6_fragment_types():
    text = _emit_ptx(_kernel(
        "mxf8f6f4", scale_vec=1, dtype_a=e4m3, dtype_b=e5m2,
        dtype_scale=ue8m0,
    ))
    assert (
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale"
        ".scale_vec::1X.f32.e4m3.e5m2.f32.ue8m0"
    ) in text


def test_selectors_accept_registers():
    from pyptx.types import u16

    @kernel(arch="sm_120a", grid=(1, 1, 1), block=(32, 1, 1))
    def k():
        a = reg.array(b32, 4)
        b = reg.array(b32, 2)
        c = reg.array(f32, 4)
        d = reg.array(f32, 4)
        sfa = reg.scalar(b32)
        sfb = reg.scalar(b32)
        bid_a = reg.scalar(u16)
        tid_b = reg.scalar(u16)
        ptx.mma.sync_block_scale(
            kind="mxf4nvf4", scale_vec=4, dtype_scale=ue4m3,
            d=d, a=a, b=b, c=c,
            scale_a=sfa, byte_id_a=bid_a, thread_id_a=1,
            scale_b=sfb, byte_id_b=0, thread_id_b=tid_b,
        )
        ptx.ret()

    text = _emit_ptx(k)
    assert "{%rs0, 1}" in text and "{0, %rs1}" in text


# ---------------------------------------------------------------------------
# Illegal combinations raise
# ---------------------------------------------------------------------------

def test_unknown_kind_raises():
    with pytest.raises(ValueError, match="kind must be"):
        _kernel("nvf4", scale_vec=4)._trace()


def test_unknown_scale_vec_raises():
    with pytest.raises(ValueError, match="scale_vec must be"):
        _kernel("mxf4nvf4", scale_vec=3)._trace()


def test_mxf4_rejects_ue4m3():
    with pytest.raises(ValueError, match="does not support scale format"):
        _kernel("mxf4", scale_vec=2, dtype_scale=ue4m3)._trace()


def test_mxf4nvf4_rejects_ue4m3_at_2x():
    with pytest.raises(ValueError, match="supports .scale_vec::4X"):
        _kernel("mxf4nvf4", scale_vec=2, dtype_scale=ue4m3)._trace()


def test_mxf8f6f4_rejects_ue4m3():
    with pytest.raises(ValueError, match="does not support scale format"):
        _kernel("mxf8f6f4", scale_vec=1, dtype_scale=ue4m3)._trace()


def test_mxf8f6f4_rejects_2x():
    with pytest.raises(ValueError, match="supports .scale_vec::1X"):
        _kernel("mxf8f6f4", scale_vec=2, dtype_scale=ue8m0)._trace()


def test_fp4_kinds_reject_non_e2m1_fragments():
    with pytest.raises(ValueError, match="fragments are .e2m1"):
        _kernel("mxf4", scale_vec=2, dtype_scale=ue8m0, dtype_a=e4m3)._trace()


def test_mxf8f6f4_rejects_wider_types():
    with pytest.raises(ValueError, match="fragments must be one of"):
        _kernel("mxf8f6f4", scale_vec=1, dtype_scale=ue8m0,
                dtype_a=f32)._trace()


def test_wrong_fragment_register_counts_raise():
    with pytest.raises(ValueError, match="'a' needs 4"):
        _kernel("mxf4nvf4", scale_vec=4, n_a=2)._trace()
    with pytest.raises(ValueError, match="'b' needs 2"):
        _kernel("mxf4nvf4", scale_vec=4, n_b=4)._trace()


def test_wrong_fragment_dtype_raises():
    @kernel(arch="sm_120a", grid=(1, 1, 1), block=(32, 1, 1))
    def k():
        a = reg.array(f32, 4)
        b = reg.array(b32, 2)
        c = reg.array(f32, 4)
        d = reg.array(f32, 4)
        ptx.mma.sync_block_scale(
            kind="mxf4nvf4", scale_vec=4, dtype_scale=ue4m3,
            d=d, a=a, b=b, c=c, scale_a=reg.scalar(b32),
            scale_b=reg.scalar(b32),
        )
        ptx.ret()

    with pytest.raises(ValueError, match="must be .b32"):
        k._trace()


def test_scale_operands_must_be_32_bit_regs():
    """The scale registers only need to be 32-bit wide — ptxas takes any
    32-bit register class (.b32/.u32/.s32/.f32) there, but not wider."""

    @kernel(arch="sm_120a", grid=(1, 1, 1), block=(32, 1, 1))
    def k():
        a = reg.array(b32, 4)
        b = reg.array(b32, 2)
        c = reg.array(f32, 4)
        d = reg.array(f32, 4)
        ptx.mma.sync_block_scale(
            kind="mxf4nvf4", scale_vec=4, dtype_scale=ue4m3,
            d=d, a=a, b=b, c=c,
            scale_a=reg.scalar(f64), scale_b=reg.scalar(b32),
        )
        ptx.ret()

    with pytest.raises(ValueError, match="scale_a must be a 32-bit register"):
        k._trace()


def test_u32_fragments_and_scales_emit_like_the_b32_golden():
    """Any 32-bit register class is accepted for the A/B fragments and
    scale registers; the emitted mma instruction is identical because
    register types do not appear in the instruction text."""

    @kernel(arch="sm_120a", grid=(1, 1, 1), block=(32, 1, 1))
    def k():
        a = reg.array(u32, 4)
        b = reg.array(u32, 2)
        c = reg.array(f32, 4)
        d = reg.array(f32, 4)
        sfa = reg.scalar(u32)
        sfb = reg.scalar(s32)
        ptx.mma.sync_block_scale(
            kind="mxf4nvf4", scale_vec=4, dtype_scale=ue4m3,
            d=d, a=a, b=b, c=c,
            scale_a=sfa, byte_id_a=0, thread_id_a=0,
            scale_b=sfb, byte_id_b=0, thread_id_b=3,
        )
        ptx.ret()

    def mma_lines(text: str) -> list[str]:
        return [line.strip() for line in text.splitlines() if "mma.sync" in line]

    golden = _emit_ptx(_kernel("mxf4nvf4", scale_vec=4, dtype_scale=ue4m3))
    assert mma_lines(_emit_ptx(k)) == mma_lines(golden)


def test_f64_fragments_stay_rejected():
    """The 32-bit relaxation must not leak to 64-bit register classes."""

    @kernel(arch="sm_120a", grid=(1, 1, 1), block=(32, 1, 1))
    def k():
        a = reg.array(f64, 4)
        b = reg.array(b32, 2)
        c = reg.array(f32, 4)
        d = reg.array(f32, 4)
        ptx.mma.sync_block_scale(
            kind="mxf4nvf4", scale_vec=4, dtype_scale=ue4m3,
            d=d, a=a, b=b, c=c, scale_a=reg.scalar(b32),
            scale_b=reg.scalar(b32),
        )
        ptx.ret()

    with pytest.raises(ValueError, match="must be .b32"):
        k._trace()


# ---------------------------------------------------------------------------
# Selector range checks (Table 46)
# ---------------------------------------------------------------------------

def test_byte_id_range_per_scale_vec():
    # 1X: 0-3; 2X: 0 or 2; 4X: 0.
    with pytest.raises(ValueError, match="byte_id_b"):
        _kernel("mxf8f6f4", scale_vec=1, dtype_scale=ue8m0, byte_id_a=0,
                byte_id_b=5)._trace()
    with pytest.raises(ValueError, match="byte_id_a"):
        _kernel("mxf4", scale_vec=2, dtype_scale=ue8m0, byte_id_a=1)._trace()
    with pytest.raises(ValueError, match="byte_id_a"):
        _kernel("mxf4nvf4", scale_vec=4, dtype_scale=ue4m3, byte_id_a=2)._trace()


def test_thread_id_a_is_lane_pair():
    with pytest.raises(ValueError, match="thread_id_a"):
        _kernel("mxf4nvf4", scale_vec=4, dtype_scale=ue4m3,
                thread_id_a=2)._trace()


# ---------------------------------------------------------------------------
# PTX version gate: .scale_vec::4X + .ue8m0 on mxf4nvf4 is PTX ISA 9.1
# ---------------------------------------------------------------------------

def test_mxf4nvf4_ue8m0_4x_needs_ptx_91():
    with pytest.raises(ValueError, match="PTX ISA 9.1"):
        _kernel("mxf4nvf4", scale_vec=4, dtype_scale=ue8m0,
                version=(8, 7))._trace()


def test_mxf4nvf4_ue8m0_4x_ok_on_ptx_91():
    text = _emit_ptx(_kernel("mxf4nvf4", scale_vec=4, dtype_scale=ue8m0,
                             version=(9, 1)))
    assert ".version 9.1" in text
    assert ".scale_vec::4X.f32.e2m1.e2m1.f32.ue8m0" in text


def test_nvfp4_form_fine_on_default_87():
    # The default for sm_120a is PTX 8.7 — the NVFP4 form (ue4m3, 4X)
    # must not require 9.1.
    text = _emit_ptx(_kernel("mxf4nvf4", scale_vec=4, dtype_scale=ue4m3))
    assert ".version 8.7" in text


# ---------------------------------------------------------------------------
# Target check integration: plain sm_120 raises (strict default) / warns
# when the lenient phase is restored
# ---------------------------------------------------------------------------

def test_block_scale_on_plain_sm_120_raises():
    # The family-target check is a strict-mode error by default.
    from pyptx.spec.validate import PtxValidationError

    with pytest.raises(PtxValidationError, match="sm_120a"):
        _emit_ptx(_kernel("mxf4nvf4", scale_vec=4, dtype_scale=ue4m3,
                          arch="sm_120"))


def test_block_scale_on_plain_sm_120_warns_when_lenient():
    from pyptx.spec.validate import set_family_target_check_error

    set_family_target_check_error(False)
    try:
        with pytest.warns(FamilyTargetWarning, match="sm_120a"):
            _emit_ptx(_kernel("mxf4nvf4", scale_vec=4, dtype_scale=ue4m3,
                              arch="sm_120"))
    finally:
        set_family_target_check_error(True)


# ---------------------------------------------------------------------------
# ptxas: assembles on sm_120a, rejected on sm_120
# ---------------------------------------------------------------------------

def _ptx_bytes(text: str) -> bytes:
    return text.encode()


def _run_ptxas(text: str, arch: str):
    return subprocess.run(
        ["ptxas", f"-arch={arch}", "-o", "/dev/null", "-"],
        input=_ptx_bytes(text), capture_output=True,
    )


@functools.lru_cache(maxsize=None)
def _ptxas_supports_91() -> bool:
    """True when ptxas accepts .version 9.1 (the 4X/ue8m0 combo needs
    PTX ISA 9.1). Probed A/B-style against the same PTX at 8.7: a
    toolchain that cannot even assemble the 8.7 baseline is broken, and
    the test keeps failing instead of hiding behind a skip."""
    ok = lambda v: _run_ptxas(
        f".version {v}\n.target sm_120a\n.address_size 64\n"
        ".visible .entry probe() { ret; }\n", "sm_120a",
    ).returncode == 0
    assert ok("8.7"), (
        "ptxas cannot assemble .version 8.7 / sm_120a — the toolchain "
        "itself is broken (too old for the arch?), so the 9.1 probe is "
        "meaningless"
    )
    return ok("9.1")


@pytest.mark.skipif(
    shutil.which("ptxas") is None,
    reason="ptxas not available",
)
class TestPtxas:
    def test_nvfp4_form_assembles_on_sm_120a(self):
        text = _emit_ptx(_kernel("mxf4nvf4", scale_vec=4, dtype_scale=ue4m3))
        # Selectors must be registers or match Table 46; the golden uses
        # {0, 0} / {0, 3} — valid for 4X (byte-id 0, tid A 0/1, tid B 0-3).
        p = _run_ptxas(text, "sm_120a")
        assert p.returncode == 0, p.stderr.decode()

    def test_nvfp4_form_rejected_on_plain_sm_120(self):
        text = _emit_ptx(_kernel("mxf4nvf4", scale_vec=4, dtype_scale=ue4m3))
        p = _run_ptxas(text, "sm_120")
        assert p.returncode != 0
        # ptxas may reject at the .target level (family mismatch) before
        # it ever parses the instruction — either message is a rejection.
        err = p.stderr.decode()
        assert "mma.sync" in err or "cannot be compiled" in err, err

    def test_mx_forms_assemble_on_sm_120a(self):
        for kind, sv, da, db, ds in (
            ("mxf4nvf4", 2, e2m1, e2m1, ue8m0),
            ("mxf4", 2, e2m1, e2m1, ue8m0),
            ("mxf8f6f4", 1, e4m3, e5m2, ue8m0),
        ):
            text = _emit_ptx(_kernel(
                kind, scale_vec=sv, dtype_a=da, dtype_b=db, dtype_scale=ds,
            ))
            p = _run_ptxas(text, "sm_120a")
            assert p.returncode == 0, f"{kind}: {p.stderr.decode()}"

    def test_mxf4nvf4_ue8m0_4x_needs_ptx_91_toolchain(self):
        # The wrapper refuses the 4X+ue8m0 combo at PTX 8.7...
        with pytest.raises(ValueError, match="PTX ISA 9.1"):
            _kernel("mxf4nvf4", scale_vec=4, dtype_scale=ue8m0,
                    version=(8, 7))._trace()
        if not _ptxas_supports_91():
            pytest.skip(
                "ptxas lacks PTX ISA 9.1 (needed by .scale_vec::4X + .ue8m0)"
            )
        # ...but the emitted PTX 9.1 text assembles.
        text91 = _emit_ptx(_kernel("mxf4nvf4", scale_vec=4,
                                   dtype_scale=ue8m0, version=(9, 1)))
        assert ".version 9.1" in text91
        p = _run_ptxas(text91, "sm_120a")
        assert p.returncode == 0, p.stderr.decode()
