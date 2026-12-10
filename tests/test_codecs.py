"""Tests for ``pyptx.codecs`` — host-side FP4/FP8 encode/decode.

Pure-CPU: the tables and encoders are checked against the format
definition and against the satfinite/tie/zero semantics the GPU cvt
tests pin on hardware.
"""
from __future__ import annotations

import math

import pytest

from pyptx.codecs import (
    E2M1_VALUES,
    E4M3_VALUES,
    UE4M3_VALUES,
    decode_e2m1,
    encode_e2m1,
    encode_e2m1_rn,
    encode_e4m3_rn,
    encode_ue4m3,
    pack_e2m1_row,
    unpack_e2m1_row,
)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def test_e2m1_table_matches_format_definition():
    assert E2M1_VALUES[0] == 0.0 and E2M1_VALUES[8] == -0.0
    assert math.copysign(1, E2M1_VALUES[8]) < 0  # code 8 is -0.0
    assert E2M1_VALUES[1] == 0.5  # subnormal: m/2
    assert E2M1_VALUES[7] == 6.0  # max: 1.5 * 2^2
    assert E2M1_VALUES[15] == -6.0


def test_e4m3_and_ue4m3_nan_codes():
    assert math.isnan(E4M3_VALUES[0x7F]) and math.isnan(E4M3_VALUES[0xFF])
    assert math.isnan(UE4M3_VALUES[0x7F])
    assert E4M3_VALUES[0x7E] == 448.0  # max, no inf encoding
    assert UE4M3_VALUES[0] == 0.0


# ---------------------------------------------------------------------------
# Exact encoders
# ---------------------------------------------------------------------------

def test_exact_encode_round_trips_every_code():
    for code, v in enumerate(E2M1_VALUES):
        if not math.isnan(v):
            assert encode_e2m1(v) == code or (
                v == 0.0 and encode_e2m1(v) in (0, 8))


def test_exact_encode_distinguishes_signed_zero():
    assert encode_e2m1(0.0) == 0
    assert encode_e2m1(-0.0) == 8


def test_exact_encode_raises_on_unrepresentable():
    with pytest.raises(ValueError, match="e2m1"):
        encode_e2m1(0.25)  # halfway between 0 and 0.5
    with pytest.raises(ValueError, match="ue4m3"):
        encode_ue4m3(480.0)  # beyond max 448


# ---------------------------------------------------------------------------
# rn encoders: satfinite clamps, ties, signed zero, NaN
# ---------------------------------------------------------------------------

def test_rn_clamps_positive_overflow_to_positive_max():
    # satfinite saturates at +max with the sign bit CLEAR (this pins the
    # clamp direction; the hardware sweep covers it on device).
    assert encode_e2m1_rn(6.5) == 7   # +6
    assert encode_e2m1_rn(1e9) == 7
    assert encode_e4m3_rn(449.0) == 0x7E   # +448
    assert encode_e4m3_rn(1e9) == 0x7E


def test_rn_clamps_negative_overflow_to_negative_max():
    assert encode_e2m1_rn(-6.5) == 15   # -6
    assert encode_e2m1_rn(-1e9) == 15
    assert encode_e4m3_rn(-449.0) == 0xFE   # -448
    assert encode_e4m3_rn(-1e9) == 0xFE


def test_rn_ties_go_to_even_mantissa_code():
    # 2.5 sits between 2 (code 4, m=0) and 3 (code 5, m=1): even wins.
    assert encode_e2m1_rn(2.5) == 4
    # 1.5 is exactly representable (code 3).
    assert encode_e2m1_rn(1.5) == 3


def test_rn_preserves_sign_of_zero():
    assert encode_e2m1_rn(-1e-9) == 8   # -0.0, not +0
    assert encode_e2m1_rn(1e-9) == 0
    assert encode_e4m3_rn(-1e-9) == 0x80
    assert encode_e4m3_rn(1e-9) == 0


def test_rn_nan_handling():
    with pytest.raises(ValueError, match="NaN"):
        encode_e2m1_rn(math.nan)  # PTX defines no NaN -> e2m1
    assert encode_e4m3_rn(math.nan) == 0x7F


# ---------------------------------------------------------------------------
# Row pack/unpack
# ---------------------------------------------------------------------------

def test_pack_unpack_round_trip():
    vals = [0.0, 0.5, -1.0, 6.0, -6.0, 2.0, -0.0, 1.5]
    packed = pack_e2m1_row(vals)
    # 0.0|0.5, -1.0|6.0, -6.0|2.0, -0.0|1.5 (low nibble first per byte)
    assert packed == bytes([0x10, 0x7A, 0x4F, 0x38])
    out = unpack_e2m1_row(packed)
    for a, b in zip(vals, out):
        assert a == b and math.copysign(1, a) == math.copysign(1, b)


def test_pack_rejects_odd_length():
    with pytest.raises(ValueError, match="even"):
        pack_e2m1_row([0.0, 1.0, 2.0])


def test_decode_e2m1_matches_table():
    for code in range(16):
        assert decode_e2m1(code) == E2M1_VALUES[code]
