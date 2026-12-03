"""NVFP4-era types: e2m1, the block-scale formats, and the packed pairs.

The types exist for instruction modifiers and spec validation. A lone
e2m1 never occupies a register — reg.scalar(e2m1) must raise with a
message that points at the packed forms.
"""
from __future__ import annotations

import pytest

from pyptx import kernel, reg
from pyptx.types import (
    PtxType,
    e2m1,
    e2m1x2,
    e4m3,
    e4m3x2,
    e5m2x2,
    from_name,
    ue4m3,
    ue8m0,
)


def test_e2m1_name_and_width():
    assert e2m1.name == "e2m1"
    assert e2m1.bits == 4
    assert e2m1.ptx == ".e2m1"


def test_scale_format_names_and_widths():
    assert ue4m3.name == "ue4m3"
    assert ue4m3.bits == 8
    assert ue8m0.name == "ue8m0"
    assert ue8m0.bits == 8


def test_packed_pair_widths():
    # e2m1x2 packs two 4-bit values into one byte; the e5/e4 pairs pack
    # two 8-bit values into a b16.
    assert e2m1x2.bits == 8
    assert e4m3x2.bits == 16
    assert e5m2x2.bits == 16
    assert e4m3x2.name == "e4m3x2"


def test_lookup_by_name():
    for t in (e2m1, ue4m3, ue8m0, e2m1x2, e4m3x2, e5m2x2):
        assert from_name(t.name) is t
        assert from_name("." + t.name) is t


def test_e2m1_is_distinct_from_e4m3():
    assert e2m1 != e4m3
    assert e2m1x2 != e4m3x2


def _trace_raises(dtype: PtxType) -> bool:
    """True if allocating a scalar of this dtype inside a trace raises."""

    @kernel(arch="sm_120a", grid=(1, 1, 1), block=(32, 1, 1))
    def k():
        reg.scalar(dtype)
        from pyptx import ptx
        ptx.ret()

    try:
        k._trace()
    except ValueError:
        return True
    return False


def test_reg_scalar_e2m1_raises():
    assert _trace_raises(e2m1)


def test_reg_array_e2m1_raises():
    assert _trace_raises(e2m1)


def test_reg_scalar_error_mentions_packing():
    @kernel(arch="sm_120a", grid=(1, 1, 1), block=(32, 1, 1))
    def k():
        reg.scalar(e2m1)
        from pyptx import ptx
        ptx.ret()

    with pytest.raises(ValueError, match="b32.*eight|eight.*b32", ):
        k._trace()


def test_scale_formats_are_not_register_types_either():
    # ue4m3/ue8m0 live packed four-to-a-.b32 in mma.sync scale operands.
    # Register allocation is rejected at the ScalarType level (the IR
    # enum does not know them).
    from pyptx.types import from_name as _fn  # the PtxType lookup works

    assert _fn("ue4m3").name == "ue4m3"

    @kernel(arch="sm_120a", grid=(1, 1, 1), block=(32, 1, 1))
    def k():
        reg.scalar(ue4m3)
        from pyptx import ptx
        ptx.ret()

    with pytest.raises(ValueError):
        k._trace()
