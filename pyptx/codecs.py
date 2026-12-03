"""Host-side codecs for the packed FP4/FP8 formats.

The value tables are tuples indexed by code point, with ``math.nan``
at the codes that do not encode a number (e4m3 ``0x7F``/``0xFF``,
ue4m3 ``0x7F``).

Encoding semantics match the PTX instructions:

* Exact encoders (``encode_e2m1``, ``encode_ue4m3``) raise
  :class:`ValueError` unless the value is representable. ±0.0 map to
  their own code points (e2m1 0 and 8).
* ``*_rn`` encoders round to nearest, ties to the even mantissa code,
  clamp with satfinite semantics (beyond ±max they return ±max), and
  preserve the sign of zero: a tiny negative rounds to -0, never +0 —
  the hardware behavior the GPU tests pin. Inputs are snapped to f32
  first, matching the f32 operands the instructions take.
* ``encode_e2m1_rn`` raises on NaN input (PTX does not define
  NaN -> e2m1, so the caller decides); ``encode_e4m3_rn`` returns the
  canonical NaN code ``0x7F``.
"""
from __future__ import annotations

import math
import struct

__all__ = [
    "E2M1_VALUES",
    "E4M3_VALUES",
    "UE4M3_VALUES",
    "decode_e2m1",
    "decode_e4m3",
    "decode_ue4m3",
    "encode_e2m1",
    "encode_e2m1_rn",
    "encode_e4m3_rn",
    "encode_ue4m3",
    "pack_e2m1_row",
    "unpack_e2m1_row",
]


def _build_e2m1() -> tuple[float, ...]:
    """16 e2m1 values: 1 sign bit, 2 exponent (bias 1), 1 mantissa.

    Subnormals are m/2 (0.5): m * 2^(1 - bias - mantissa_bits).
    """
    t = []
    for code in range(16):
        s = -1.0 if code & 0x8 else 1.0
        e = (code >> 1) & 0x3
        m = code & 0x1
        t.append(s * ((m / 2.0) if e == 0
                      else (1.0 + m / 2.0) * 2.0 ** (e - 1)))
    return tuple(t)


def _build_e4m3() -> tuple[float, ...]:
    """256 e4m3 values: 1 sign, 4 exponent (bias 7), 3 mantissa."""
    t = []
    for code in range(256):
        if code in (0x7F, 0xFF):
            t.append(math.nan)
            continue
        s = -1.0 if code & 0x80 else 1.0
        e = (code >> 3) & 0xF
        m = code & 0x7
        t.append(s * ((m / 8.0) * 2.0 ** -6 if e == 0
                      else (1.0 + m / 8.0) * 2.0 ** (e - 7)))
    return tuple(t)


def _build_ue4m3() -> tuple[float, ...]:
    """128 ue4m3 values: 4 exponent (bias 7), 3 mantissa, unsigned."""
    t = []
    for code in range(128):
        if code == 0x7F:
            t.append(math.nan)
            continue
        e = code >> 3
        m = code & 0x7
        t.append((m / 8.0) * 2.0 ** -6 if e == 0
                 else (1.0 + m / 8.0) * 2.0 ** (e - 7))
    return tuple(t)


E2M1_VALUES: tuple[float, ...] = _build_e2m1()
E4M3_VALUES: tuple[float, ...] = _build_e4m3()
UE4M3_VALUES: tuple[float, ...] = _build_ue4m3()


def decode_e2m1(code: int) -> float:
    """The e2m1 value of ``code`` (0-15); NaN codes stay NaN."""
    return E2M1_VALUES[code]


def decode_e4m3(code: int) -> float:
    """The e4m3 value of ``code`` (0-255); 0x7F/0xFF are NaN."""
    return E4M3_VALUES[code]


def decode_ue4m3(code: int) -> float:
    """The ue4m3 value of ``code`` (0-127); 0x7F is NaN."""
    return UE4M3_VALUES[code]


def _exact_encode(table: tuple[float, ...], v: float, fmt: str) -> int:
    """Inverse table lookup; ±0.0 are distinct codes, misses raise."""
    v = float(v)
    if v == 0.0:
        return len(table) // 2 if math.copysign(1.0, v) < 0 else 0
    for code, tv in enumerate(table):
        if not math.isnan(tv) and tv == v:
            return code
    raise ValueError(f"{fmt} cannot represent {v!r} exactly")


def encode_e2m1(v: float) -> int:
    """Exact e2m1 code for ``v``; raises on unrepresentable values."""
    return _exact_encode(E2M1_VALUES, v, "e2m1")


def encode_ue4m3(v: float) -> int:
    """Exact ue4m3 code for ``v``; raises on unrepresentable values."""
    return _exact_encode(UE4M3_VALUES, v, "ue4m3")


def _to_f32(v: float) -> float:
    """The exact value the hardware sees after the f32 param load."""
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def _rn_encode(table: tuple[float, ...], v: float, *, max_code: int,
               nan_code: int | None) -> int:
    v = _to_f32(v)
    if math.isnan(v):
        if nan_code is None:
            raise ValueError(
                "cvt does not define NaN -> e2m1; handle NaN before encoding")
        return nan_code
    neg_half = len(table) // 2  # sign-bit code offset (8 for e2m1, 0x80 e4m3)
    if v > table[max_code]:
        return max_code  # satfinite: clamp to +max, sign bit clear
    if v < -table[max_code]:
        return max_code | neg_half  # satfinite: clamp to -max
    if v == 0.0:
        return neg_half if math.copysign(1.0, v) < 0 else 0
    # Nearest representable value; NaN table entries are not candidates.
    # (A naive min() over the array would propagate NaN and drop every
    # candidate — the bug this loop avoids.)
    dmin = min(abs(tv - v) for tv in table if not math.isnan(tv))
    tied = [c for c, tv in enumerate(table)
            if not math.isnan(tv) and abs(tv - v) <= dmin + 1e-12]
    best = next((c for c in tied if c & 1 == 0), tied[0])
    if table[best] == 0.0:
        # RN underflow (and zero-vs-zero ties) preserves the sign:
        # -tiny rounds to -0, never +0.
        return neg_half if math.copysign(1.0, v) < 0 else 0
    return best


def encode_e2m1_rn(v: float) -> int:
    """rn/satfinite encode to e2m1 (clamps at ±6); raises on NaN input."""
    return _rn_encode(E2M1_VALUES, v, max_code=7, nan_code=None)


def encode_e4m3_rn(v: float) -> int:
    """rn/satfinite encode to e4m3 (clamps at ±448); NaN input -> 0x7F."""
    return _rn_encode(E4M3_VALUES, v, max_code=0x7E, nan_code=0x7F)


def pack_e2m1_row(values) -> bytes:
    """Pack an even-length sequence of e2m1 values into bytes.

    Byte ``j`` holds element ``2j`` in the low nibble and ``2j + 1``
    in the high nibble — the little-endian FP4 order of the mma
    fragments and of ``cvt.rn.satfinite.e2m1x2``.
    """
    vals = list(values)
    if len(vals) % 2:
        raise ValueError("e2m1 packs two values per byte; length must be even")
    out = bytearray(len(vals) // 2)
    for j in range(len(out)):
        out[j] = encode_e2m1(vals[2 * j]) | (encode_e2m1(vals[2 * j + 1]) << 4)
    return bytes(out)


def unpack_e2m1_row(data) -> tuple[float, ...]:
    """Inverse of :func:`pack_e2m1_row`: bytes -> interleaved e2m1 values."""
    out: list[float] = []
    for byte in data:
        byte = int(byte) & 0xFF
        out.append(decode_e2m1(byte & 0xF))
        out.append(decode_e2m1(byte >> 4))
    return tuple(out)
