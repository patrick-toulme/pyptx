"""Exact software floating point for the pyptx simulator.

Every operation is *single rounded*: the exact real-number result is formed
with integer arithmetic and rounded once to the destination format. This is
the fidelity contract from pyptx-sim.md §3 (Tier A) — add/sub/mul/fma/div/sqrt
are bit-exact IEEE-754 for every supported format, on every platform, with
zero dependencies (Python big-int mantissa math; ``math.isqrt`` for sqrt).

Values are raw bit patterns (Python ints) in registers; this module decodes,
computes exactly, and re-encodes. One core handles all formats:

======  ========  ========  ======
format  mantissa  exponent  bias
======  ========  ========  ======
f32     23        8         127
bf16    7         8         127
tf32    10        8         127
f16     10        5         15
f64     52        11        1023
e4m3    3         4         7
e5m2    2         5         15
======  ========  ========  ======

Rounding modes: RNE (ties to even), RTZ, RDN (toward -inf), RUP (toward +inf),
matching PTX ``.rn/.rz/.rm/.rp``.

Known fidelity boundary (documented, Tier C): this module is *not* a
reproduction of hardware tables for approx opcodes (ex2/lg2/rcp.approx) and
does not reproduce hardware's mma accumulation order — see pyptx-sim.md §3.
"""

from __future__ import annotations

import math

# Rounding modes (PTX .rn/.rz/.rm/.rp).
RNE = 0
RTZ = 1
RDN = 2
RUP = 3


class Fmt:
    """A floating point format: mantissa bits (explicit), exponent bits, bias.

    `total` is the container width in bits and `pad` the number of zero
    bits below the mantissa; both default to the minimal encoding.  tf32
    occupies a .b32 register: sign 31, exponent 23-30, mantissa 13-22,
    bits 0-12 zero -- Fmt("tf32", 10, 8, 127, total=32, pad=13).
    """

    __slots__ = ("name", "mant", "exp_bits", "bias", "total", "pad",
                 "emin", "emax")

    def __init__(self, name: str, mant: int, exp_bits: int, bias: int,
                 total: int | None = None, pad: int = 0):
        self.name = name
        self.mant = mant
        self.exp_bits = exp_bits
        self.bias = bias
        self.total = total if total is not None else mant + exp_bits + 1
        self.pad = pad
        self.emin = 1 - bias
        self.emax = bias


F32 = Fmt("f32", 23, 8, 127)
BF16 = Fmt("bf16", 7, 8, 127)
TF32 = Fmt("tf32", 10, 8, 127, total=32, pad=13)
F16 = Fmt("f16", 10, 5, 15)
F64 = Fmt("f64", 52, 11, 1023)
E4M3 = Fmt("e4m3", 3, 4, 7)
E5M2 = Fmt("e5m2", 2, 5, 15)

# Zero bit patterns per format (positive).
ZERO = {f: 0 for f in (F32, BF16, TF32, F16, F64, E4M3, E5M2)}


def canonical_nan(fmt: Fmt) -> int:
    """Canonical quiet NaN bit pattern for a format."""
    return ((1 << (fmt.total - 1)) - (1 << (fmt.pad + fmt.mant))
            ) | (1 << (fmt.pad + fmt.mant - 1))


def is_nan(bits: int, fmt: Fmt) -> bool:
    exp_field = (bits >> (fmt.pad + fmt.mant)) & ((1 << fmt.exp_bits) - 1)
    man = (bits >> fmt.pad) & ((1 << fmt.mant) - 1)
    return exp_field == (1 << fmt.exp_bits) - 1 and man != 0


def is_inf(bits: int, fmt: Fmt) -> bool:
    exp_field = (bits >> (fmt.pad + fmt.mant)) & ((1 << fmt.exp_bits) - 1)
    man = (bits >> fmt.pad) & ((1 << fmt.mant) - 1)
    return exp_field == (1 << fmt.exp_bits) - 1 and man == 0


def sign_bit(bits: int, fmt: Fmt) -> int:
    return (bits >> (fmt.total - 1)) & 1


def neg(bits: int, fmt: Fmt) -> int:
    return bits ^ (1 << (fmt.total - 1))


def abs_(bits: int, fmt: Fmt) -> int:
    return bits & ~(1 << (fmt.total - 1))


# ---------------------------------------------------------------------------
# decode / encode
# ---------------------------------------------------------------------------
# An exact value is (sign, sig, exp) meaning sign * sig * 2**exp, sig >= 1.
# Decoded normals: sig = man | implicit bit, exp = eu - mant.
# Decoded subnormals: sig = man, exp = emin - mant.

_ZERO, _SUBNORMAL, _NORMAL, _INF, _NAN = 0, 1, 2, 3, 4


def _decode(bits: int, fmt: Fmt):
    """-> (kind, sign, sig, exp) with sig/exp meaningful for nonzero finite."""
    sign = (bits >> (fmt.total - 1)) & 1
    man = (bits >> fmt.pad) & ((1 << fmt.mant) - 1)
    eu = (bits >> (fmt.pad + fmt.mant)) & ((1 << fmt.exp_bits) - 1)
    if eu == 0:
        if man == 0:
            return _ZERO, sign, 0, 0
        return _SUBNORMAL, sign, man, fmt.emin - fmt.mant
    if eu == (1 << fmt.exp_bits) - 1:
        return (_INF, sign, 0, 0) if man == 0 else (_NAN, sign, 0, 0)
    return _NORMAL, sign, man | (1 << fmt.mant), eu - fmt.bias - fmt.mant


def _bits(sign: int, exp_field: int, man_field: int, fmt: Fmt) -> int:
    return ((sign << (fmt.total - 1)) | (exp_field << (fmt.pad + fmt.mant))
            | (man_field << fmt.pad))


def _inf_bits(sign: int, fmt: Fmt) -> int:
    return _bits(sign, (1 << fmt.exp_bits) - 1, 0, fmt)


def _encode(sign: int, exp: int, sig: int, fmt: Fmt, rnd: int, sticky: bool = False) -> int:
    """Round the exact value sign*sig*2**exp (sig >= 1, sticky = bits were
    lost below the LSB of sig) to `fmt` with rounding mode `rnd`.

    Single rounding: when the result is subnormal, all dropped bits
    (precision reduction *and* subnormal alignment) are considered in one
    rounding decision, so there is no double-rounding error near the
    underflow boundary.
    """
    if sig == 0:
        return _bits(sign, 0, 0, fmt)
    mant = fmt.mant
    bl = sig.bit_length()
    e = exp + bl - 1  # exponent of the value's MSB

    if e < fmt.emin:
        # subnormal: field = round(sig * 2**(exp - (emin - mant))) in mant bits
        k = exp - fmt.emin + mant
        if k >= 0:
            return _bits(sign, 0, sig << k, fmt)  # exact, e < emin keeps it < 2**mant
        sh = -k
        if sh > bl + 1:
            # strictly below half of the smallest subnormal
            if (rnd == RDN and sign) or (rnd == RUP and not sign):
                return _bits(sign, 0, 1, fmt)
            return _bits(sign, 0, 0, fmt)
        q, rem = divmod(sig, 1 << sh)
        lost = rem != 0 or sticky
        half = 1 << (sh - 1)
        if rnd == RNE:
            if rem > half or (rem == half and (sticky or (q & 1))):
                q += 1
        elif rnd == RDN:
            if sign and lost:
                q += 1
        elif rnd == RUP:
            if not sign and lost:
                q += 1
        if q >= 1 << mant:
            return _bits(sign, 1, 0, fmt)  # rounded up into the smallest normal
        if q == 0 and lost and ((rnd == RDN and sign) or (rnd == RUP and not sign)):
            return _bits(sign, 0, 1, fmt)
        return _bits(sign, 0, q, fmt)

    # normal range (or overflow): normalize sig to exactly mant+1 bits
    if bl > mant + 1:
        drop = bl - (mant + 1)
        rem = sig & ((1 << drop) - 1)
        lost = rem != 0 or sticky
        sig >>= drop
        exp += drop
        half = 1 << (drop - 1)
        if rnd == RNE:
            if rem > half or (rem == half and (sticky or (sig & 1))):
                sig += 1
        elif rnd == RDN:
            if sign and lost:
                sig += 1
        elif rnd == RUP:
            if not sign and lost:
                sig += 1
        if sig == 1 << (mant + 1):
            sig >>= 1
            exp += 1
    elif bl < mant + 1:
        sig <<= mant + 1 - bl
        exp -= mant + 1 - bl

    e = exp + mant
    if e > fmt.emax:
        if rnd == RNE:
            return _inf_bits(sign, fmt)
        if rnd == RTZ:
            return _bits(sign, fmt.emax + fmt.bias, (1 << mant) - 1, fmt)
        # directed: round toward the overflow wall
        if (rnd == RDN) == bool(sign):  # RDN & negative, or RUP & positive
            return _inf_bits(sign, fmt)
        return _bits(sign, fmt.emax + fmt.bias, (1 << mant) - 1, fmt)
    return _bits(sign, e + fmt.bias, sig & ((1 << mant) - 1), fmt)


# ---------------------------------------------------------------------------
# exact arithmetic core
# ---------------------------------------------------------------------------

def fma(fmt: Fmt, a: int, b: int, c: int, rnd: int = RNE) -> int:
    """a*b + c, single rounded. All inputs/outputs are bit patterns."""
    ka, sa, sig_a, ea = _decode(a, fmt)
    kb, sb, sig_b, eb = _decode(b, fmt)
    kc, sc, sig_c, ec = _decode(c, fmt)
    if _NAN in (ka, kb, kc):
        return canonical_nan(fmt)
    # infinities
    if ka == _INF or kb == _INF:
        if (ka == _INF and kb == _ZERO) or (kb == _INF and ka == _ZERO):
            return canonical_nan(fmt)
        p_sign = sa ^ sb
        if kc == _INF:
            if sc ^ p_sign:
                return canonical_nan(fmt)
        return _inf_bits(p_sign, fmt)
    if kc == _INF:
        return _inf_bits(sc, fmt)
    # zero product: ±0 * x = ±0 (sign = xor of the operand signs)
    if ka == _ZERO or kb == _ZERO:
        p_sign = sa ^ sb
        if kc == _ZERO:
            # sum of two zeros: RNE/RTZ/RUP -> AND of signs; RDN mixed -> -0
            if rnd == RDN:
                return _bits(p_sign | sc, 0, 0, fmt)
            return _bits(p_sign & sc, 0, 0, fmt)
        return c
    # exact integer path: value = ±sig * 2**exp
    p_sig = sig_a * sig_b
    p_exp = ea + eb
    p_sign = sa ^ sb
    lo = min(p_exp, ec)
    total = ((1 - 2 * p_sign) * p_sig << (p_exp - lo)) + ((1 - 2 * sc) * sig_c << (ec - lo))
    if total == 0:
        if p_sig != 0 and sig_c != 0:
            # exact cancellation: +0, except -0 in round-toward-negative
            return _bits(1 if rnd == RDN else 0, 0, 0, fmt)
        zs = p_sign & sc
        if rnd == RDN:
            zs = p_sign | sc
        return _bits(zs, 0, 0, fmt)
    sign = 1 if total < 0 else 0
    return _encode(sign, lo, abs(total), fmt, rnd)


def add(fmt: Fmt, a: int, b: int, rnd: int = RNE) -> int:
    return fma(fmt, a, _bits(0, fmt.bias, 0, fmt), b, rnd)


def sub(fmt: Fmt, a: int, b: int, rnd: int = RNE) -> int:
    # a - b = a * 1.0 + (-b), single rounded
    return fma(fmt, a, _bits(0, fmt.bias, 0, fmt), neg(b, fmt), rnd)


def mul(fmt: Fmt, a: int, b: int, rnd: int = RNE) -> int:
    ka, sa, sig_a, ea = _decode(a, fmt)
    kb, sb, sig_b, eb = _decode(b, fmt)
    if _NAN in (ka, kb):
        return canonical_nan(fmt)
    if ka == _INF or kb == _INF:
        if ka == _ZERO or kb == _ZERO:
            return canonical_nan(fmt)
        return _inf_bits(sa ^ sb, fmt)
    if ka == _ZERO or kb == _ZERO:
        return _bits(sa ^ sb, 0, 0, fmt)  # signed zero: xor of signs
    return _encode(sa ^ sb, ea + eb, sig_a * sig_b, fmt, rnd)


def div(fmt: Fmt, a: int, b: int, rnd: int = RNE) -> int:
    ka, sa, sig_a, ea = _decode(a, fmt)
    kb, sb, sig_b, eb = _decode(b, fmt)
    if _NAN in (ka, kb):
        return canonical_nan(fmt)
    if ka == _INF and kb == _INF:
        return canonical_nan(fmt)
    if kb == _ZERO:
        if ka == _ZERO:
            return canonical_nan(fmt)
        return _inf_bits(sa ^ sb, fmt)
    if ka == _INF:
        return _inf_bits(sa ^ sb, fmt)
    if kb == _INF:
        return _bits(sa ^ sb, 0, 0, fmt)
    if ka == _ZERO:
        return _bits(sa ^ sb, 0, 0, fmt)
    # exact integer long division: Q = (sig_a / sig_b) * 2**(ea - eb)
    d = ea - eb
    s = max(0, (fmt.mant + 3) - sig_a.bit_length() + sig_b.bit_length())
    q, r = divmod(sig_a << s, sig_b)
    return _encode(sa ^ sb, d - s, q, fmt, rnd, sticky=r != 0)


def sqrt(fmt: Fmt, a: int, rnd: int = RNE) -> int:
    ka, sa, sig_a, ea = _decode(a, fmt)
    if ka == _NAN:
        return canonical_nan(fmt)
    if ka == _ZERO:
        return a  # ±0
    if ka == _INF:
        return a if sa == 0 else canonical_nan(fmt)
    if sa:
        return canonical_nan(fmt)
    if ea & 1:
        # make the exponent even: value = (sig << 1) * 2**(ea - 1)
        sig_a <<= 1
        ea -= 1
    # scale so isqrt yields mant+3 bits: isqrt(N << 2L) has ceil(bl/2)+L bits
    bl = sig_a.bit_length()
    L = max(0, fmt.mant + 3 - ((bl + 1) // 2))
    scaled = sig_a << (2 * L)
    q = math.isqrt(scaled)
    sticky = q * q != scaled
    return _encode(0, ea // 2 - L, q, fmt, rnd, sticky=sticky)


# ---------------------------------------------------------------------------
# comparisons
# ---------------------------------------------------------------------------

def _cmp_key_pair(fmt: Fmt, a: int, b: int):
    """Decode both; return (ka, sa, sig_a, ea), (kb, sb, sig_b, eb)."""
    return _decode(a, fmt), _decode(b, fmt)


def cmp(fmt: Fmt, a: int, b: int, cc: str) -> bool:
    """IEEE comparison with PTX's full modifier set.

    cc: eq ne lt le gt ge lo ls hi hs (int aliases), equ neu ltu leu gtu geu
    (unordered variants: True when either operand is NaN), num, nan.
    """
    ka, sa, sig_a, ea = _decode(a, fmt)
    kb, sb, sig_b, eb = _decode(b, fmt)
    if ka == _NAN or kb == _NAN:
        if cc == "nan":
            return True
        if cc == "num":
            return False
        if cc.endswith("u") and cc[:-1] in ("eq", "ne", "lt", "le", "gt", "ge"):
            # unordered variants (incl. .equ) are true when either input is NaN
            return True
        return False
    if cc == "num":
        return True
    if cc == "nan":
        return False
    base = cc[:-1] if cc.endswith("u") else cc
    base = {"lo": "lt", "ls": "le", "hi": "gt", "hs": "ge"}.get(base, base)
    # exact compare: align exponents. Infinities compare beyond every finite
    # value; give them a synthetic significand above the normal range.
    if ka == _INF:
        sig_a, ea = 1 << (fmt.mant + 2), fmt.emax - fmt.mant
    if kb == _INF:
        sig_b, eb = 1 << (fmt.mant + 2), fmt.emax - fmt.mant
    # exact compare: align exponents (bounded by the format's range)
    va = -sig_a if sa else sig_a
    vb = -sig_b if sb else sig_b
    d = ea - eb
    if d >= 0:
        va <<= d
    else:
        vb <<= -d
    if base == "eq":
        return va == vb
    if base == "ne":
        return va != vb
    if base == "lt":
        return va < vb
    if base == "le":
        return va <= vb
    if base == "gt":
        return va > vb
    if base == "ge":
        return va >= vb
    raise ValueError(f"unknown comparison {cc!r}")


# ---------------------------------------------------------------------------
# conversions
# ---------------------------------------------------------------------------

def cvt_ff(src: Fmt, dst: Fmt, bits: int, rnd: int = RNE, ftz: bool = False) -> int:
    """Float-to-float conversion. ftz flushes input and output subnormals."""
    ka, sa, sig, e = _decode(bits, src)
    if ka == _NAN:
        return canonical_nan(dst)
    if ka == _ZERO or (ftz and ka == _SUBNORMAL):
        return _bits(sa, 0, 0, dst)
    if ka == _INF:
        return _inf_bits(sa, dst)
    out = _encode(sa, e, sig, dst, rnd)
    if ftz:
        ok, osign, osig, oe = _decode(out, dst)
        if ok == _SUBNORMAL:
            return _bits(osign, 0, 0, dst)
    return out


def cvt_fi(dst_bits: int, dst_signed: bool, src: Fmt, bits: int, rnd: int = RTZ) -> int:
    """Float-to-integer conversion (saturating, per PTX). NaN -> 0.

    Returns the raw integer value (already the register value).
    """
    ka, sa, sig, e = _decode(bits, src)
    if ka == _NAN:
        return 0
    if ka == _ZERO:
        return 0
    if ka == _INF:
        if dst_signed:
            lo, hi = -(1 << (dst_bits - 1)), (1 << (dst_bits - 1)) - 1
        else:
            lo, hi = 0, (1 << dst_bits) - 1
        if sa:
            return lo & ((1 << dst_bits) - 1) if not dst_signed else lo & ((1 << dst_bits) - 1)
        return hi
    # exact integer with directed/nearest rounding
    if e >= 0:
        val = sig << e
    else:
        sh = -e
        q = sig >> sh
        rem = sig & ((1 << sh) - 1)
        if rnd == RNE:
            half = 1 << (sh - 1)
            if rem > half or (rem == half and (q & 1)):
                q += 1
        elif rnd == RDN:
            if sa and rem:
                q += 1
        elif rnd == RUP:
            if not sa and rem:
                q += 1
        val = q
    if sa:
        val = -val
    lo = -(1 << (dst_bits - 1)) if dst_signed else 0
    hi = (1 << (dst_bits - 1)) - 1 if dst_signed else (1 << dst_bits) - 1
    val = max(lo, min(hi, val))
    return val & ((1 << dst_bits) - 1)


def cvt_if(src_fmt: Fmt, value: int, signed: bool, src_bits: int, rnd: int = RNE) -> int:
    """Integer-to-float conversion, single rounded."""
    if signed and value >> (src_bits - 1):
        value -= 1 << src_bits
    if value == 0:
        return _bits(0, 0, 0, src_fmt)
    sign = 1 if value < 0 else 0
    return _encode(sign, 0, abs(value), src_fmt, rnd)


# ---------------------------------------------------------------------------
# host-side helpers (no numpy required)
# ---------------------------------------------------------------------------

import struct as _struct


def f32_of_float(x: float) -> int:
    return int.from_bytes(_struct.pack("<f", x), "little")


def bits_to_f32(bits: int) -> float:
    return _struct.unpack("<f", int(bits & 0xFFFFFFFF).to_bytes(4, "little"))[0]


def f64_of_float(x: float) -> int:
    return int.from_bytes(_struct.pack("<d", x), "little")


def bits_to_f64(bits: int) -> float:
    return _struct.unpack("<d", int(bits & ((1 << 64) - 1)).to_bytes(8, "little"))[0]


def from_pyfloat(x: float, fmt: Fmt, rnd: int = RNE) -> int:
    """Host float -> bit pattern (single rounded through f64)."""
    return cvt_ff(F64, fmt, f64_of_float(float(x)), rnd)


def to_pyfloat(bits: int, fmt: Fmt) -> float:
    """Bit pattern -> host float (exact for f32/f64; f16/bf16 via f32)."""
    if fmt is F32:
        return bits_to_f32(bits)
    if fmt is F64:
        return bits_to_f64(bits)
    return bits_to_f32(cvt_ff(fmt, F32, bits, RNE))


def parse_float_imm(text: str, fmt: Fmt) -> int:
    """Parse a PTX float immediate for `fmt`.

    Handles 0fXXXXXXXX (f32 bits), 0dXXXXXXXXXXXXXXXX (f64 bits), and
    decimal/scientific literals (rounded once through f64).
    """
    t = text.strip()
    if t.startswith("0f") or t.startswith("0F"):
        return int(t[2:], 16) & 0xFFFFFFFF
    if t.startswith("0d") or t.startswith("0D"):
        return int(t[2:], 16) & ((1 << 64) - 1)
    return from_pyfloat(float(t), fmt)
