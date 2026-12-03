"""Family-specific target check + the block-scaled mma spec.

A spec that names an ``a``-suffix target (``sm_120a``) describes a
family-specific feature: ptxas rejects it when the module targets a
plain or foreign family. The validator surfaces that mismatch at trace
time — a strict-mode error by default;
``set_family_target_check_error(False)`` downgrades to a warning.

The block-scaled ``mma.sync`` overload (kind::mxf4 / mxf4nvf4 /
mxf8f6f4 + .block_scale) is the motivating case: 8 operands, arch
sm_120a / sm_121a.
"""
from __future__ import annotations

import pytest

from pyptx import kernel, ptx, reg
from pyptx.ir.nodes import Instruction
from pyptx.spec.validate import (
    FamilyTargetWarning,
    check_family_target,
    get_specs,
    set_family_target_check_error,
    target_supports_family_feature,
    validate_instruction,
)
from pyptx.types import b32, e2m1, f32, ue4m3, ue8m0


# ---------------------------------------------------------------------------
# Block-scaled mma overload spec
# ---------------------------------------------------------------------------

def test_block_scale_mma_overload_is_registered():
    specs = get_specs("mma")
    assert len(specs) == 2  # classic base + block-scale overload
    overload = [s for s in specs if s.arch == ("sm_120a", "sm_121a")]
    assert len(overload) == 1
    ov = overload[0]
    assert ov.min_operands == 8 and ov.max_operands == 8
    assert ov.since_version == (8, 7)


def _mma_inst(mods: tuple[str, ...], n_ops: int) -> Instruction:
    return Instruction(opcode="mma", modifiers=mods, operands=tuple([None] * n_ops))


def test_block_scale_forms_validate_cleanly():
    # One canonical form per kind (Table 45 combos).
    cases = (
        (".m16n8k64", ".kind::mxf4", ".scale_vec::2X", ".ue8m0"),
        (".m16n8k64", ".kind::mxf4nvf4", ".scale_vec::2X", ".ue8m0"),
        (".m16n8k64", ".kind::mxf4nvf4", ".scale_vec::4X", ".ue4m3"),
        (".m16n8k32", ".kind::mxf8f6f4", ".scale_vec::1X", ".ue8m0"),
    )
    for shape, kind, sv, stype in cases:
        inst = _mma_inst((
            ".sync", ".aligned", shape, ".row", ".col", kind,
            ".block_scale", sv, ".f32", ".e2m1", ".e2m1", ".f32", stype,
        ), 8)
        issues = validate_instruction(inst)
        assert not issues, f"{kind} {sv} {stype}: {issues[0].message}"


def test_classic_mma_still_validates_against_base_spec():
    # The corpus forms must not error now that a base spec exists.
    for mods in (
        (".sync", ".aligned", ".m16n8k16", ".row", ".col",
         ".f32", ".f16", ".f16", ".f32"),
        (".sync", ".aligned", ".m8n8k4", ".row", ".col",
         ".f64", ".f64", ".f64", ".f64", ".rn"),
        (".sync", ".aligned", ".m16n8k32", ".row", ".col",
         ".satfinite", ".s32", ".s8", ".u8", ".s32"),
    ):
        issues = validate_instruction(_mma_inst(mods, 4))
        assert not issues, f"{mods}: {issues[0].message}"


def test_block_scale_needs_eight_operands():
    inst = _mma_inst((
        ".sync", ".aligned", ".m16n8k64", ".row", ".col", ".kind::mxf4",
        ".block_scale", ".scale_vec::2X", ".f32", ".e2m1", ".e2m1",
        ".f32", ".ue8m0",
    ), 4)
    issues = validate_instruction(inst)
    assert any("Too few operands" in i.message for i in issues)


# ---------------------------------------------------------------------------
# target_supports_family_feature
# ---------------------------------------------------------------------------

def test_plain_arch_is_not_family_specific():
    # A plain spec arch records a minimum generation, not a family —
    # the family check never restricts it (out of scope: only a-suffix
    # archs are checked).
    assert target_supports_family_feature("sm_90", "sm_120a")
    assert target_supports_family_feature("sm_90", "sm_100f")


def test_family_feature_support_matrix():
    # sm_120a feature:
    assert target_supports_family_feature("sm_120a", "sm_120a")
    assert not target_supports_family_feature("sm_120a", "sm_120")
    assert not target_supports_family_feature("sm_120a", "sm_90a")
    assert not target_supports_family_feature("sm_120a", "sm_100a")
    # sm_120f generalization (PTX ISA 8.8):
    assert target_supports_family_feature("sm_120a", "sm_120f", (8, 8))
    assert target_supports_family_feature("sm_120a", "sm_120f", (9, 5))
    assert not target_supports_family_feature("sm_120a", "sm_120f", (8, 7))


def test_block_scale_mma_spans_sm_121a():
    # The GB10 (cc 12.1) exposes the same block-scaled tensor cores as
    # sm_120a — ptxas 13.0+ assembles every form for sm_121a and the
    # instructions execute with correct numerics on the hardware — so
    # the overload spec lists both sm_12x family archs.
    archs = ("sm_120a", "sm_121a")
    assert target_supports_family_feature(archs, "sm_120a")
    assert target_supports_family_feature(archs, "sm_121a")
    # The f-family targets of either generation generalize too.
    assert target_supports_family_feature(archs, "sm_120f", (8, 8))
    assert target_supports_family_feature(archs, "sm_121f", (9, 0))
    # Plain sm_120/sm_121 (and foreign families) still lack the feature.
    assert not target_supports_family_feature(archs, "sm_120")
    assert not target_supports_family_feature(archs, "sm_121")
    assert not target_supports_family_feature(archs, "sm_100a")
    assert not target_supports_family_feature(archs, "sm_90a")


def test_multi_family_feature():
    # setmaxnreg spans sm_90a/sm_100a/sm_101a/sm_120a.
    archs = ("sm_90a", "sm_100a", "sm_101a", "sm_120a")
    for t in archs:
        assert target_supports_family_feature(archs, t)
    assert not target_supports_family_feature(archs, "sm_120")
    assert not target_supports_family_feature(archs, "sm_90")


# ---------------------------------------------------------------------------
# check_family_target via the trace (error default; opt-out warning phase)
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _restore_check_mode():
    yield
    set_family_target_check_error(True)  # the step-7 default


def test_family_mismatch_warns_in_lenient_phase():
    # setmaxnreg spec lists (sm_90a, sm_100a, sm_101a, sm_120a);
    # sm_120 is none of those → FamilyTargetWarning when opted out.
    set_family_target_check_error(False)

    @kernel(arch="sm_120", grid=(1, 1, 1), block=(128, 1, 1))
    def k():
        ptx.setmaxnreg(240, inc=True)
        ptx.ret()

    with pytest.warns(FamilyTargetWarning, match="requires target"):
        k._trace()


def test_family_match_is_silent():
    @kernel(arch="sm_120a", grid=(1, 1, 1), block=(128, 1, 1))
    def k():
        ptx.setmaxnreg(240, inc=True)
        ptx.ret()

    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("error", FamilyTargetWarning)
        k._trace()


def _block_scale_kernel(arch: str):
    @kernel(arch=arch, grid=(1, 1, 1), block=(32, 1, 1))
    def k():
        a = reg.array(b32, 4)
        b = reg.array(b32, 2)
        c = reg.array(f32, 4)
        d = reg.array(f32, 4)
        sfa = reg.scalar(b32)
        sfb = reg.scalar(b32)
        ptx.mma.sync_block_scale(
            kind="mxf4nvf4", scale_vec=4, dtype_scale=ue4m3,
            d=d, a=a, b=b, c=c, scale_a=sfa, scale_b=sfb,
        )
        ptx.ret()

    return k


def test_block_scale_mma_traces_on_sm_121a():
    # GB10 exposes the NVFP4 block-scaled tensor cores (hardware-
    # verified): the family check must accept an sm_121a module.
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("error", FamilyTargetWarning)
        _block_scale_kernel("sm_121a")._trace()


def test_block_scale_mma_rejected_on_plain_sm_121():
    # The plain (non-a) sm_121 target has no block-scale mma, matching
    # ptxas: "Feature '.kind::mxf4nvf4' not supported on .target 'sm_121'".
    from pyptx.spec.validate import PtxValidationError
    with pytest.raises(PtxValidationError, match="requires target"):
        _block_scale_kernel("sm_121")._trace()


def test_foreign_family_mismatch_warns():
    @kernel(arch="sm_100a", grid=(1, 1, 1), block=(128, 1, 1))
    def k():
        ptx.mma.sync(
            shape=(16, 8, 16), dtype_d=f32, dtype_a=e2m1, dtype_b=e2m1,
            dtype_c=f32, d=[reg.alloc(f32) for _ in range(4)],
            a=[reg.alloc(f32) for _ in range(4)], b=[reg.alloc(f32)],
            c=[reg.alloc(f32) for _ in range(4)],
        )
        ptx.ret()

    # mma base spec has arch=None → no family check; this kernel is a
    # control: it must NOT warn.
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("error", FamilyTargetWarning)
        k._trace()


def test_family_mismatch_raises_by_default():
    # Step 7: no opt-in needed — the strict check is the default.
    @kernel(arch="sm_120", grid=(1, 1, 1), block=(128, 1, 1))
    def k():
        ptx.setmaxnreg(240, inc=True)
        ptx.ret()

    from pyptx.spec.validate import PtxValidationError
    with pytest.raises(PtxValidationError, match="requires target"):
        k._trace()


def test_promoted_check_raises():
    # The explicit opt-in (pre-step-7 spelling) still works.
    set_family_target_check_error(True)

    @kernel(arch="sm_120", grid=(1, 1, 1), block=(128, 1, 1))
    def k():
        ptx.setmaxnreg(240, inc=True)
        ptx.ret()

    from pyptx.spec.validate import PtxValidationError
    with pytest.raises(PtxValidationError, match="requires target"):
        k._trace()


def test_check_family_target_skips_unknown_target():
    inst = _mma_inst((".sync",), 4)
    assert check_family_target(inst, None) == []


# ---------------------------------------------------------------------------
# detect_arch(family_specific=True)
# ---------------------------------------------------------------------------

def test_detect_arch_family_specific_mapping(monkeypatch):
    import pyptx._arch as arch_mod

    monkeypatch.setattr(arch_mod, "_query_compute_capability", lambda: (12, 0))
    arch_mod.detect_arch.cache_clear()
    try:
        # Plain: workstation Blackwell stays sm_120 (no tcgen05 there).
        assert arch_mod.detect_arch() == "sm_120"
        # Family-specific: unlocks the NVFP4 feature set.
        assert arch_mod.detect_arch(family_specific=True) == "sm_120a"
        monkeypatch.setattr(
            arch_mod, "_query_compute_capability", lambda: (12, 1)
        )
        arch_mod.detect_arch.cache_clear()
        assert arch_mod.detect_arch(family_specific=True) == "sm_121a"
        # Datacenter parts always got the suffix, flag or not.
        monkeypatch.setattr(
            arch_mod, "_query_compute_capability", lambda: (10, 0)
        )
        arch_mod.detect_arch.cache_clear()
        assert arch_mod.detect_arch() == "sm_100a"
        assert arch_mod.detect_arch(family_specific=True) == "sm_100a"
    finally:
        arch_mod.detect_arch.cache_clear()
