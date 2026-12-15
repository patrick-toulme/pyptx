"""Opcode handlers for the simulator.

Each handler implements one PTX opcode for the lanes in `active`:

    def _op_add(eng, warp, tok, ins, active) -> None

Handlers never advance `tok.pc` themselves — the engine does that after the
call (branch/call/ret are implemented in the engine and manage pc, forks and
frames directly).  Values in registers are raw bit patterns; the *type
modifier* on each instruction decides signedness, width and float format.

LATER_TIERS maps opcodes the simulator recognizes but deliberately does not
implement yet to the milestone that will implement them, so error messages
can say "planned for M2" instead of just "unsupported".
"""

from __future__ import annotations

import itertools
import math
import re
from typing import Callable

from pyptx.ir.nodes import (
    AddressOperand,
    ImmediateOperand,
    LabelOperand,
    NegatedOperand,
    PipeOperand,
    RegisterOperand,
    Instruction,
    VectorOperand,
)
from pyptx.ir.types import ScalarType
from pyptx.sim import softfloat as sf
from pyptx.sim import gmma
from pyptx.sim.errors import SimError, UnsupportedPTXError
from pyptx.sim.program import type_size
from pyptx.sim.state import Mbarrier, TmaDescriptor, TmemState

HANDLERS: dict[str, Callable] = {}

LATER_TIERS: dict[str, str] = {
    # M2: remaining tensor-core & fragment pieces
    "stmatrix": "M2", "movmatrix": "M2", "match": "M2", "stack": "M2",
    # M3: TMA descriptors (cp.async bulk/tensor forms)
    "tensormap": "M3",
    # M5: cluster features (tcgen05 / TMEM is implemented)
    "cluster": "M5", "mapa": "M5",
}

# ---------------------------------------------------------------------------
# type helpers
# ---------------------------------------------------------------------------

_TYPE_NAMES = {t.value for t in ScalarType}
_VEC_SIZES = {".v2": 2, ".v4": 4, ".v8": 8}
_SPACES = {".global": "global", ".shared": "shared", ".shared::cta": "shared",
           ".local": "local", ".param": "param", ".const": "global"}
_CMP_OPS = {"eq", "ne", "lt", "le", "gt", "ge", "lo", "ls", "hi", "hs",
            "num", "nan", "equ", "neu", "ltu", "leu", "gtu", "geu"}
_ROUNDINGS = {".rn": sf.RNE, ".rni": sf.RNE, ".rz": sf.RTZ,
              ".rm": sf.RDN, ".rp": sf.RUP}
_FLOAT_FMTS = {
    "f32": sf.F32, "f64": sf.F64, "f16": sf.F16, "bf16": sf.BF16,
    "tf32": sf.TF32, "e4m3": sf.E4M3, "e5m2": sf.E5M2,
}
_SPACE_NAMES = ("global", "shared", "local", "param", "const")


def _type_of(ins: Instruction) -> ScalarType:
    """The instruction's scalar type: the last modifier naming a type."""
    for mod in reversed(ins.modifiers):
        name = mod.lstrip(".")
        if name in _TYPE_NAMES:
            return ScalarType.from_ptx(name)
    raise SimError(
        f"opcode '{ins.opcode}' has no type modifier "
        f"({''.join(ins.modifiers) or 'none'})"
    )


def _bits(ty: ScalarType) -> int:
    return type_size(ty) * 8


def _mask(ty: ScalarType) -> int:
    return (1 << _bits(ty)) - 1


def _is_float(ty: ScalarType) -> bool:
    return ty.value in _FLOAT_FMTS


def _fmt(ty: ScalarType) -> sf.Fmt:
    return _FLOAT_FMTS[ty.value]


def _signed(ty: ScalarType) -> bool:
    return ty.value.startswith("s")


def _to_signed(v: int, bits: int) -> int:
    return v - (1 << bits) if v >> (bits - 1) else v


def _rounding(ins: Instruction) -> int | None:
    for mod in ins.modifiers:
        if mod in _ROUNDINGS:
            return _ROUNDINGS[mod]
    return None


def _vec(ins: Instruction) -> int:
    for mod in ins.modifiers:
        if mod in _VEC_SIZES:
            return _VEC_SIZES[mod]
    return 1


def _space(ins: Instruction) -> str | None:
    for mod in ins.modifiers:
        if mod in _SPACES:
            return _SPACES[mod]
    return None


def _lanes(active: int):
    for lane in range(32):
        if (active >> lane) & 1:
            yield lane


def _wr(eng, warp, tok, lane, dest, value, ty):
    """Write a destination operand: register, or bare id (frame slot)."""
    value = value & _mask(ty)
    if isinstance(dest, RegisterOperand):
        eng.write_reg(warp, tok, lane, dest.name, value, _bits(ty))
    elif isinstance(dest, LabelOperand):
        # .func param/retval names are bare identifiers bound per-lane
        eng.current_frame(warp, tok, lane).slots[dest.name] = value
    else:
        raise SimError(f"unsupported destination operand {dest!r}")


# ---------------------------------------------------------------------------
# source resolution
# ---------------------------------------------------------------------------

def _src_int(eng, warp, tok, lane, op, ty) -> int:
    """Resolve an operand as an integer raw bit pattern (masked to `ty`)."""
    mask = _mask(ty)
    if isinstance(op, RegisterOperand):
        return eng.read_reg(warp, tok, lane, op.name) & mask
    if isinstance(op, ImmediateOperand):
        try:
            return int(op.text, 0) & mask
        except ValueError:
            raise SimError(f"integer opcode got non-integer immediate {op.text!r}")
    if isinstance(op, LabelOperand):
        return eng.sym_value(warp, tok, lane, op.name) & mask
    if isinstance(op, NegatedOperand):
        inner = op.operand
        if isinstance(inner, ImmediateOperand):
            return (-int(inner.text, 0)) & mask
        if isinstance(inner, RegisterOperand):
            return (-eng.read_reg(warp, tok, lane, inner.name)) & mask
    raise SimError(f"unsupported integer source operand {op!r}")


def _src_float(eng, warp, tok, lane, op, ty) -> int:
    """Resolve an operand as a float bit pattern in `ty`'s format."""
    if isinstance(op, RegisterOperand):
        return eng.read_reg(warp, tok, lane, op.name) & _mask(ty)
    if isinstance(op, ImmediateOperand):
        return sf.parse_float_imm(op.text, _fmt(ty))
    if isinstance(op, NegatedOperand) and isinstance(op.operand, ImmediateOperand):
        return sf.neg(sf.parse_float_imm(op.operand.text, _fmt(ty)), _fmt(ty))
    if isinstance(op, LabelOperand):
        # bare symbol (device-func param slot) holding raw float bits
        return eng.sym_value(warp, tok, lane, op.name) & _mask(ty)
    raise SimError(f"unsupported float source operand {op!r}")


def _src(eng, warp, tok, lane, op, ty) -> int:
    if _is_float(ty):
        return _src_float(eng, warp, tok, lane, op, ty)
    return _src_int(eng, warp, tok, lane, op, ty)


# ---------------------------------------------------------------------------
# data movement
# ---------------------------------------------------------------------------

def _op_mov(eng, warp, tok, ins, active):
    ty = _type_of(ins)
    dst, src = ins.operands[0], ins.operands[1]
    if isinstance(dst, RegisterOperand) and eng.is_special(dst.name):
        raise SimError(f"cannot write special register {dst.name}")
    # Register-pair pack / split: mov.b64 %rd, {%fA, %fB} and the inverse
    # mov.b64 {%rA, %rB}, %rd — the f32x2 SIMD idiom (and the mma operand
    # pack).  Elements are 32-bit registers; the b64 value is the
    # little-endian concatenation.
    if isinstance(src, VectorOperand) or isinstance(dst, VectorOperand):
        if len(ins.operands) != 2:
            raise SimError(f"register-pair mov takes exactly 2 operands, "
                           f"got {ins.operands!r}")
        b32 = ScalarType.from_ptx("b32")
        for lane in _lanes(active):
            if isinstance(src, VectorOperand):
                val = 0
                for i, el in enumerate(src.elements):
                    val |= (eng.read_reg(warp, tok, lane, el.name)
                            & 0xFFFFFFFF) << (32 * i)
                _wr(eng, warp, tok, lane, dst, val & _mask(ty), ty)
            else:
                raw = eng.read_reg(warp, tok, lane, src.name)
                for i, el in enumerate(dst.elements):
                    _wr(eng, warp, tok, lane, el,
                        (raw >> (32 * i)) & 0xFFFFFFFF, b32)
        return
    for lane in _lanes(active):
        if isinstance(src, AddressOperand):
            val = eng.effective_addr(warp, tok, lane, src)
        else:
            val = _src(eng, warp, tok, lane, src, ty)
        _wr(eng, warp, tok, lane, dst, val, ty)


def _apply_f32x2(eng, warp, tok, ins, active, scalar) -> None:
    """Packed SIMD: op.f32x2 on a b64 register holding two f32 lanes.

    FA's softmax runs fma/add/sub in f32x2 form; the scalar softfloat op
    is applied to each 32-bit half (the `.ftz`/rounding modifiers ride
    along, denormal flushing is not modeled — IEEE denormals throughout).
    """
    b64 = ScalarType.from_ptx("b64")
    fmt = _fmt(ScalarType.from_ptx("f32"))
    rnd = _rounding(ins) or sf.RNE
    d, *srcs = ins.operands
    for lane in _lanes(active):
        halves = ([], [])
        for op in srcs:
            raw = _src_int(eng, warp, tok, lane, op, b64)
            halves[0].append(raw & 0xFFFFFFFF)
            halves[1].append((raw >> 32) & 0xFFFFFFFF)
        lo = scalar(fmt, *halves[0], rnd)
        hi = scalar(fmt, *halves[1], rnd)
        _wr(eng, warp, tok, lane, d, (hi << 32) | lo, b64)


def _op_cvt(eng, warp, tok, ins, active):
    tys = [m for m in ins.modifiers if m.lstrip(".") in _TYPE_NAMES]
    if len(tys) != 2:
        raise SimError(f"cvt needs dst and src types, got {ins.modifiers}")
    dst_ty = ScalarType.from_ptx(tys[0])
    src_ty = ScalarType.from_ptx(tys[1])
    rnd = _rounding(ins)
    ftz = "ftz" in [m.lstrip(".") for m in ins.modifiers]
    dst, src = ins.operands[0], ins.operands[1]
    # Packed pair form: cvt.rn.{f16x2,bf16x2}.f32 d, a, b — convert each
    # .f32 source and pack; PTX puts a in the high half and b in the low
    # half (cf. __floats2bfloat162_rn's operand swap).
    if dst_ty in (ScalarType.F16X2, ScalarType.BF16X2):
        if len(ins.operands) != 3 or not _is_float(src_ty):
            raise SimError(
                f"cvt to {dst_ty.value} needs two float sources, got "
                f"{ins.operands!r}")
        half_fmt = sf.F16 if dst_ty is ScalarType.F16X2 else sf.BF16
        s1, s2 = ins.operands[1], ins.operands[2]
        for lane in _lanes(active):
            hi = sf.cvt_ff(_fmt(src_ty), half_fmt,
                           _src(eng, warp, tok, lane, s1, src_ty),
                           rnd if rnd is not None else sf.RNE, ftz=ftz)
            lo = sf.cvt_ff(_fmt(src_ty), half_fmt,
                           _src(eng, warp, tok, lane, s2, src_ty),
                           rnd if rnd is not None else sf.RNE, ftz=ftz)
            _wr(eng, warp, tok, lane, dst, (hi << 16) | lo, dst_ty)
        return
    for lane in _lanes(active):
        raw = _src(eng, warp, tok, lane, src, src_ty)  # masked to src bits
        if _is_float(dst_ty) and _is_float(src_ty):
            val = sf.cvt_ff(_fmt(src_ty), _fmt(dst_ty), raw,
                            rnd if rnd is not None else sf.RNE, ftz=ftz)
        elif _is_float(dst_ty):
            val = sf.cvt_if(_fmt(dst_ty), raw, _signed(src_ty),
                            _bits(src_ty), rnd if rnd is not None else sf.RNE)
        elif _is_float(src_ty):
            val = sf.cvt_fi(_bits(dst_ty), _signed(dst_ty), _fmt(src_ty),
                            raw, rnd if rnd is not None else sf.RTZ)
        else:
            v = raw & _mask(src_ty)
            if _signed(src_ty):
                v = _to_signed(v, _bits(src_ty))
            val = v & _mask(dst_ty)  # two's-complement truncation/extension
        _wr(eng, warp, tok, lane, dst, val, dst_ty)


def _op_cvta(eng, warp, tok, ins, active):
    mods = list(ins.modifiers)
    target = None
    to_generic_of = None
    if ".to" in mods:
        # cvta.to.<space>: generic -> that space's window (shared/local)
        i = mods.index(".to")
        if i + 1 < len(mods) and mods[i + 1].lstrip(".") in _SPACE_NAMES:
            target = mods[i + 1].lstrip(".")
    else:
        # cvta.<space>: window -> generic
        to_generic_of = next(
            (m.lstrip(".") for m in mods if m.lstrip(".") in _SPACE_NAMES),
            None,
        )
    dst, src = ins.operands[0], ins.operands[1]
    for lane in _lanes(active):
        if isinstance(src, RegisterOperand):
            addr = eng.read_reg(warp, tok, lane, src.name) & _mask(_u64)
        elif isinstance(src, AddressOperand):
            addr = eng.effective_addr(warp, tok, lane, src)
        else:
            raise SimError(f"unsupported cvta source {src!r}")
        if to_generic_of is not None:
            addr = eng.mem.to_generic(to_generic_of, addr)
        elif target is not None:
            if target in ("shared", "local"):
                addr = eng.mem.to_window(target, addr)
            else:
                region = eng.mem.region_of(addr)
                if region != target:
                    raise SimError(
                        f"cvta.to.{target}: address {addr:#x} is in region "
                        f"{region or 'unmapped'} — pointer space bug"
                    )
        eng.write_reg(warp, tok, lane, dst.name, addr, 64)


_u64 = ScalarType.from_ptx("u64")
_pred = ScalarType.from_ptx("pred")


def _op_ld(eng, warp, tok, ins, active):
    ty = _type_of(ins)
    space = _space(ins)
    n = _vec(ins)
    esize = type_size(ty)
    dst, src = ins.operands[0], ins.operands[1]
    if not isinstance(src, AddressOperand):
        raise SimError(f"ld source must be an address, got {src!r}")
    for lane in _lanes(active):
        addr = eng.effective_addr(warp, tok, lane, src)
        if n > 1:
            if not isinstance(dst, VectorOperand):
                raise SimError(f".v{n} load needs a vector destination")
            for k in range(n):
                raw = eng.mem_read(warp, tok, addr + k * esize, esize, space)
                _wr(eng, warp, tok, lane, dst.elements[k], raw, ty)
        else:
            raw = eng.mem_read(warp, tok, addr, esize, space)
            if ty.value in ("s8", "s16"):
                # sub-word signed loads sign-extend into the register
                eng.write_reg(warp, tok, lane, dst.name,
                              _to_signed(raw, _bits(ty)) & 0xFFFFFFFF, 32)
            else:
                _wr(eng, warp, tok, lane, dst, raw, ty)


def _op_st(eng, warp, tok, ins, active):
    ty = _type_of(ins)
    space = _space(ins)
    n = _vec(ins)
    esize = type_size(ty)
    dst, src = ins.operands[0], ins.operands[1]
    if not isinstance(dst, AddressOperand):
        raise SimError(f"st destination must be an address, got {dst!r}")
    for lane in _lanes(active):
        # st.param [name], val inside a device function writes the frame slot
        if space == "param" and not dst.base.startswith("%"):
            frame = eng.current_frame(warp, tok, lane, required=False)
            if frame is not None:
                frame.slots[dst.base] = _src(eng, warp, tok, lane, src, ty)
                continue
        addr = eng.effective_addr(warp, tok, lane, dst)
        if n > 1:
            if not isinstance(src, VectorOperand):
                raise SimError(f".v{n} store needs a vector source")
            for k in range(n):
                raw = _src(eng, warp, tok, lane, src.elements[k], ty)
                eng.mem_write(warp, tok, addr + k * esize, esize, raw, space)
        else:
            raw = _src(eng, warp, tok, lane, src, ty)
            eng.mem_write(warp, tok, addr, esize, raw, space)


# ---------------------------------------------------------------------------
# integer arithmetic (add/sub/and/or/xor are sign-agnostic on raw patterns,
# but add/sub must dispatch to softfloat when the type is a float)
# ---------------------------------------------------------------------------

def _op_add(eng, warp, tok, ins, active):
    if "f32x2" in [m.lstrip(".") for m in ins.modifiers]:
        return _apply_f32x2(eng, warp, tok, ins, active, sf.add)
    ty = _type_of(ins)
    d, a, b = ins.operands[0], ins.operands[1], ins.operands[2]
    if _is_float(ty):
        fmt, rnd = _fmt(ty), _rounding(ins) or sf.RNE
        for lane in _lanes(active):
            res = sf.add(fmt, _src_float(eng, warp, tok, lane, a, ty),
                         _src_float(eng, warp, tok, lane, b, ty), rnd)
            _wr(eng, warp, tok, lane, d, res, ty)
        return
    for lane in _lanes(active):
        av = _src_int(eng, warp, tok, lane, a, ty)
        bv = _src_int(eng, warp, tok, lane, b, ty)
        _wr(eng, warp, tok, lane, d, (av + bv) & _mask(ty), ty)


def _op_sub(eng, warp, tok, ins, active):
    if "f32x2" in [m.lstrip(".") for m in ins.modifiers]:
        return _apply_f32x2(eng, warp, tok, ins, active, sf.sub)
    ty = _type_of(ins)
    d, a, b = ins.operands[0], ins.operands[1], ins.operands[2]
    if _is_float(ty):
        fmt, rnd = _fmt(ty), _rounding(ins) or sf.RNE
        for lane in _lanes(active):
            res = sf.sub(fmt, _src_float(eng, warp, tok, lane, a, ty),
                         _src_float(eng, warp, tok, lane, b, ty), rnd)
            _wr(eng, warp, tok, lane, d, res, ty)
        return
    for lane in _lanes(active):
        av = _src_int(eng, warp, tok, lane, a, ty)
        bv = _src_int(eng, warp, tok, lane, b, ty)
        _wr(eng, warp, tok, lane, d, (av - bv) & _mask(ty), ty)


def _bitwise(name: str, fn):
    def handler(eng, warp, tok, ins, active):
        ty = _type_of(ins)
        d, a, b = ins.operands[0], ins.operands[1], ins.operands[2]
        for lane in _lanes(active):
            av = _src_int(eng, warp, tok, lane, a, ty)
            bv = _src_int(eng, warp, tok, lane, b, ty)
            _wr(eng, warp, tok, lane, d, fn(av, bv) & _mask(ty), ty)
    HANDLERS[name] = handler


_bitwise("and", lambda a, b: a & b)
_bitwise("or", lambda a, b: a | b)
_bitwise("xor", lambda a, b: a ^ b)


def _op_mul(eng, warp, tok, ins, active):
    ty = _type_of(ins)
    if _is_float(ty):
        fmt, rnd = _fmt(ty), _rounding(ins) or sf.RNE
        d, a, b = ins.operands[0], ins.operands[1], ins.operands[2]
        for lane in _lanes(active):
            res = sf.mul(fmt, _src_float(eng, warp, tok, lane, a, ty),
                         _src_float(eng, warp, tok, lane, b, ty), rnd)
            _wr(eng, warp, tok, lane, d, res, ty)
        return
    bits = _bits(ty)
    mask = _mask(ty)
    signed = _signed(ty)
    wide = ".wide" in ins.modifiers
    hi = ".hi" in ins.modifiers
    d, a, b = ins.operands[0], ins.operands[1], ins.operands[2]
    for lane in _lanes(active):
        av = _src_int(eng, warp, tok, lane, a, ty)
        bv = _src_int(eng, warp, tok, lane, b, ty)
        A = _to_signed(av, bits) if signed else av
        B = _to_signed(bv, bits) if signed else bv
        full = A * B
        if wide:
            eng.write_reg(warp, tok, lane, d.name,
                          full & ((1 << (2 * bits)) - 1), 2 * bits)
        elif hi:
            _wr(eng, warp, tok, lane, d, (full >> bits) & mask, ty)
        else:  # .lo (the default)
            _wr(eng, warp, tok, lane, d, full & mask, ty)


def _op_mad(eng, warp, tok, ins, active):
    ty = _type_of(ins)
    bits = _bits(ty)
    mask = _mask(ty)
    signed = _signed(ty)
    wide = ".wide" in ins.modifiers
    hi = ".hi" in ins.modifiers
    d, a, b, c = ins.operands[:4]
    for lane in _lanes(active):
        av = _src_int(eng, warp, tok, lane, a, ty)
        bv = _src_int(eng, warp, tok, lane, b, ty)
        A = _to_signed(av, bits) if signed else av
        B = _to_signed(bv, bits) if signed else bv
        cv = _src_int(eng, warp, tok, lane, c, ty)
        C = _to_signed(cv, bits) if signed else cv
        full = A * B + C
        if wide:
            eng.write_reg(warp, tok, lane, d.name,
                          full & ((1 << (2 * bits)) - 1), 2 * bits)
        elif hi:
            _wr(eng, warp, tok, lane, d, (full >> bits) & mask, ty)
        else:
            _wr(eng, warp, tok, lane, d, full & mask, ty)


def _op_fma(eng, warp, tok, ins, active):
    if "f32x2" in [m.lstrip(".") for m in ins.modifiers]:
        return _apply_f32x2(eng, warp, tok, ins, active, sf.fma)
    ty = _type_of(ins)
    fmt = _fmt(ty)
    rnd = _rounding(ins) or sf.RNE
    d, a, b, c = ins.operands[:4]
    for lane in _lanes(active):
        fa = _src_float(eng, warp, tok, lane, a, ty)
        fb = _src_float(eng, warp, tok, lane, b, ty)
        fc = _src_float(eng, warp, tok, lane, c, ty)
        _wr(eng, warp, tok, lane, d, sf.fma(fmt, fa, fb, fc, rnd), ty)


def _op_not(eng, warp, tok, ins, active):
    ty = _type_of(ins)
    d, a = ins.operands[0], ins.operands[1]
    for lane in _lanes(active):
        av = _src_int(eng, warp, tok, lane, a, ty)
        _wr(eng, warp, tok, lane, d, ~av & _mask(ty), ty)


def _op_shl(eng, warp, tok, ins, active):
    ty = _type_of(ins)
    d, a, b = ins.operands[:3]
    for lane in _lanes(active):
        av = _src_int(eng, warp, tok, lane, a, ty)
        amt = _src_int(eng, warp, tok, lane, b, _u64) & 0xFFFFFFFF
        res = (av << amt) & _mask(ty) if amt < _bits(ty) else 0
        _wr(eng, warp, tok, lane, d, res, ty)


def _op_shr(eng, warp, tok, ins, active):
    ty = _type_of(ins)
    bits = _bits(ty)
    d, a, b = ins.operands[:3]
    for lane in _lanes(active):
        av = _src_int(eng, warp, tok, lane, a, ty)
        amt = _src_int(eng, warp, tok, lane, b, _u64) & 0xFFFFFFFF
        if amt >= bits:
            res = _mask(ty) if _signed(ty) else 0  # sign fill / zero fill
        elif _signed(ty):
            res = (_to_signed(av, bits) >> amt) & _mask(ty)
        else:
            res = av >> amt
        _wr(eng, warp, tok, lane, d, res, ty)


# ---------------------------------------------------------------------------
# comparisons & selection
# ---------------------------------------------------------------------------

def _cmp_cc(ins: Instruction) -> str:
    for mod in ins.modifiers:
        name = mod.lstrip(".")
        if name in _CMP_OPS:
            return name
    raise SimError(f"setp without comparison modifier: {ins.modifiers}")


_INT_CC = {"lo": "lt", "ls": "le", "hi": "gt", "hs": "ge"}


def _int_cmp(cc: str, ty: ScalarType, av: int, bv: int) -> bool:
    if cc in _INT_CC:
        base = _INT_CC[cc]  # lo/ls/hi/hs: always unsigned
    else:
        base = cc
        if _signed(ty):
            av, bv = _to_signed(av, _bits(ty)), _to_signed(bv, _bits(ty))
        # u/b/pred types: raw unsigned compare
    if base == "eq":
        return av == bv
    if base == "ne":
        return av != bv
    if base == "lt":
        return av < bv
    if base == "le":
        return av <= bv
    if base == "gt":
        return av > bv
    return av >= bv


def _op_setp(eng, warp, tok, ins, active):
    ty = _type_of(ins)
    cc = _cmp_cc(ins)
    dest = ins.operands[0]
    a, b = ins.operands[1], ins.operands[2]
    p, q = (dest.left, dest.right) if isinstance(dest, PipeOperand) else (dest, None)
    for lane in _lanes(active):
        if _is_float(ty):
            r = sf.cmp(_fmt(ty), _src_float(eng, warp, tok, lane, a, ty),
                       _src_float(eng, warp, tok, lane, b, ty), cc)
        else:
            r = _int_cmp(cc, ty, _src_int(eng, warp, tok, lane, a, ty),
                         _src_int(eng, warp, tok, lane, b, ty))
        _wr(eng, warp, tok, lane, p, 1 if r else 0, _pred)
        if q is not None:
            _wr(eng, warp, tok, lane, q, 0 if r else 1, _pred)


def _op_selp(eng, warp, tok, ins, active):
    ty = _type_of(ins)
    d, a, b, c = ins.operands[:4]
    for lane in _lanes(active):
        cond = _src_int(eng, warp, tok, lane, c, _u64) & 0xFFFFFFFF
        chosen = a if cond else b
        _wr(eng, warp, tok, lane, d,
            _src(eng, warp, tok, lane, chosen, ty), ty)


# ---------------------------------------------------------------------------
# min / max / abs / neg
# ---------------------------------------------------------------------------

def _float_minmax(fmt, fa, fb, pick_first_if_le):
    if sf.is_nan(fa, fmt):
        return fb
    if sf.is_nan(fb, fmt):
        return fa  # PTX: a NaN input yields the other operand
    return fa if sf.cmp(fmt, fa, fb, "le" if pick_first_if_le else "ge") else fb


def _op_min(eng, warp, tok, ins, active):
    ty = _type_of(ins)
    d, a, b = ins.operands[:3]
    if _is_float(ty):
        for lane in _lanes(active):
            res = _float_minmax(_fmt(ty), _src_float(eng, warp, tok, lane, a, ty),
                                _src_float(eng, warp, tok, lane, b, ty), True)
            _wr(eng, warp, tok, lane, d, res, ty)
        return
    for lane in _lanes(active):
        av = _src_int(eng, warp, tok, lane, a, ty)
        bv = _src_int(eng, warp, tok, lane, b, ty)
        if _signed(ty):
            av, bv = _to_signed(av, _bits(ty)), _to_signed(bv, _bits(ty))
        _wr(eng, warp, tok, lane, d, min(av, bv) & _mask(ty), ty)


def _op_max(eng, warp, tok, ins, active):
    ty = _type_of(ins)
    d, a, b = ins.operands[:3]
    if _is_float(ty):
        for lane in _lanes(active):
            res = _float_minmax(_fmt(ty), _src_float(eng, warp, tok, lane, a, ty),
                                _src_float(eng, warp, tok, lane, b, ty), False)
            _wr(eng, warp, tok, lane, d, res, ty)
        return
    for lane in _lanes(active):
        av = _src_int(eng, warp, tok, lane, a, ty)
        bv = _src_int(eng, warp, tok, lane, b, ty)
        if _signed(ty):
            av, bv = _to_signed(av, _bits(ty)), _to_signed(bv, _bits(ty))
        _wr(eng, warp, tok, lane, d, max(av, bv) & _mask(ty), ty)


def _op_abs(eng, warp, tok, ins, active):
    ty = _type_of(ins)
    d, a = ins.operands[0], ins.operands[1]
    for lane in _lanes(active):
        if _is_float(ty):
            res = sf.abs_(_src_float(eng, warp, tok, lane, a, ty), _fmt(ty))
        else:
            av = _to_signed(_src_int(eng, warp, tok, lane, a, ty), _bits(ty))
            res = abs(av) & _mask(ty)
        _wr(eng, warp, tok, lane, d, res, ty)


def _op_neg(eng, warp, tok, ins, active):
    ty = _type_of(ins)
    d, a = ins.operands[0], ins.operands[1]
    for lane in _lanes(active):
        if _is_float(ty):
            res = sf.neg(_src_float(eng, warp, tok, lane, a, ty), _fmt(ty))
        else:
            res = (-_src_int(eng, warp, tok, lane, a, ty)) & _mask(ty)
        _wr(eng, warp, tok, lane, d, res, ty)


# ---------------------------------------------------------------------------
# warp-synchronous collectives (M1)
#
# In the token model every lane of a token executes these simultaneously, so
# each handler gathers the participating lanes' inputs first, then writes
# per-lane results.  `.sync` membermasks are validated per lane.
# ---------------------------------------------------------------------------

_u32 = ScalarType.from_ptx("u32")
_SHFL_MODES = ("up", "down", "bfly", "idx")
_VOTE_MODES = ("all", "any", "eq", "ballot")
_REDUX_OPS = ("add", "min", "max", "and", "or", "xor")


def _membermask(eng, warp, tok, lane: int, op) -> int:
    """Resolve and validate a .sync collective membermask for one lane."""
    mm = _src_int(eng, warp, tok, lane, op, _u32) & 0xFFFFFFFF
    if not (mm >> lane) & 1:
        raise SimError(
            f"lane {lane} is executing a .sync collective but is not in its "
            f"membermask {mm:#x} — undefined per the PTX ISA"
        )
    return mm


def _pred_bit(eng, warp, tok, lane: int, op) -> int:
    if isinstance(op, NegatedOperand):
        return 1 - _pred_bit(eng, warp, tok, lane, op.operand)
    if isinstance(op, ImmediateOperand):
        return int(op.text, 0) & 1
    return eng.read_reg(warp, tok, lane, op.name) & 1


def _op_shfl(eng, warp, tok, ins, active):
    """shfl{.sync}.mode.b32 d[|p], a, b, c, membermask.

    Implements the PTX ISA pseudo-code exactly: bval/cval/segmask from b and
    c (register c carries the segment mask in c[12:8]), then per-mode j and
    pval.  When pval is false the lane copies its own value; a computed
    source lane outside the participating set is UB for .sync — we copy the
    lane's own value and keep the arithmetic pval.
    """
    if len(ins.operands) != 5:
        raise SimError(
            f"shfl expects d[|p], a, b, c, membermask — got {len(ins.operands)}"
        )
    d_op = ins.operands[0]
    a_op, b_op, c_op, mm_op = ins.operands[1:5]
    ty = _type_of(ins)
    if _bits(ty) != 32:
        raise SimError(f"shfl supports .b32 only, got {ty.value}")
    mode = next(
        (m.lstrip(".") for m in ins.modifiers if m.lstrip(".") in _SHFL_MODES),
        None,
    )
    if mode is None:
        raise SimError(f"shfl without .up/.down/.bfly/.idx: {ins.modifiers}")
    a_vals = {lane: _src_int(eng, warp, tok, lane, a_op, ty)
              for lane in _lanes(active)}
    p_dest = d_op.right if isinstance(d_op, PipeOperand) else None
    d_dest = d_op.left if isinstance(d_op, PipeOperand) else d_op
    for lane in _lanes(active):
        _membermask(eng, warp, tok, lane, mm_op)
        bval = _src_int(eng, warp, tok, lane, b_op, ty) & 0x1F
        cv = _src_int(eng, warp, tok, lane, c_op, ty)
        cval = cv & 0x1F
        segmask = (cv >> 8) & 0x1F  # PTX: segmask comes from c[12:8] always
        lane5 = lane & 0x1F
        maxLane = (lane5 & segmask) | (cval & ~segmask & 0x1F)
        minLane = lane5 & segmask
        if mode == "up":
            j = lane5 - bval
            pval = j >= maxLane
        elif mode == "down":
            j = lane5 + bval
            pval = j <= maxLane
        elif mode == "bfly":
            j = lane5 ^ bval
            pval = j <= maxLane
        else:  # idx
            j = minLane | (bval & ~segmask & 0x1F)
            pval = j <= maxLane
        if not pval or not (active >> (j & 0x1F)) & 1:
            j = lane5
        _wr(eng, warp, tok, lane, d_dest, a_vals[j], ty)
        if p_dest is not None:
            _wr(eng, warp, tok, lane, p_dest, 1 if pval else 0, _pred)


def _op_vote(eng, warp, tok, ins, active):
    if len(ins.operands) != 3:
        raise SimError(f"vote expects d, a, membermask — got {len(ins.operands)}")
    d_op, a_op, mm_op = ins.operands
    mode = next(
        (m.lstrip(".") for m in ins.modifiers if m.lstrip(".") in _VOTE_MODES),
        None,
    )
    if mode is None:
        raise SimError(f"vote without .all/.any/.eq/.ballot: {ins.modifiers}")
    for lane in _lanes(active):
        _membermask(eng, warp, tok, lane, mm_op)
    votes = {lane: _pred_bit(eng, warp, tok, lane, a_op)
             for lane in _lanes(active)}
    if mode == "ballot":
        mask = 0
        for lane, v in votes.items():
            if v:
                mask |= 1 << lane
        for lane in _lanes(active):
            _wr(eng, warp, tok, lane, d_op, mask, _type_of(ins))
        return
    if mode == "all":
        res = all(votes.values())
    elif mode == "any":
        res = any(votes.values())
    else:  # eq
        res = len(set(votes.values())) == 1
    for lane in _lanes(active):
        _wr(eng, warp, tok, lane, d_op, 1 if res else 0, _pred)


def _op_redux(eng, warp, tok, ins, active):
    if len(ins.operands) != 3:
        raise SimError(f"redux expects d, a, membermask — got {len(ins.operands)}")
    d_op, a_op, mm_op = ins.operands
    op = next(
        (m.lstrip(".") for m in ins.modifiers if m.lstrip(".") in _REDUX_OPS),
        None,
    )
    if op is None:
        raise SimError(f"redux without .add/.min/.max/.and/.or/.xor: {ins.modifiers}")
    ty = _type_of(ins)
    for lane in _lanes(active):
        _membermask(eng, warp, tok, lane, mm_op)
    vals = [_src_int(eng, warp, tok, lane, a_op, ty) for lane in _lanes(active)]
    if op == "add":
        res = sum(vals)
    elif op == "and":
        res = vals[0]
        for v in vals[1:]:
            res &= v
    elif op == "or":
        res = 0
        for v in vals:
            res |= v
    elif op == "xor":
        res = 0
        for v in vals:
            res ^= v
    elif op == "min":
        res = min(_to_signed(v, _bits(ty)) if _signed(ty) else v for v in vals)
    else:
        res = max(_to_signed(v, _bits(ty)) if _signed(ty) else v for v in vals)
    res &= _mask(ty)
    for lane in _lanes(active):
        _wr(eng, warp, tok, lane, d_op, res, ty)


def _op_elect(eng, warp, tok, ins, active):
    if len(ins.operands) != 2:
        raise SimError(f"elect.sync expects d|p, membermask — got {len(ins.operands)}")
    d_op, mm_op = ins.operands
    p_dest = d_op.right if isinstance(d_op, PipeOperand) else None
    d_dest = d_op.left if isinstance(d_op, PipeOperand) else d_op
    for lane in _lanes(active):
        _membermask(eng, warp, tok, lane, mm_op)
    leader = (active & -active).bit_length() - 1  # lowest participating lane
    for lane in _lanes(active):
        _wr(eng, warp, tok, lane, d_dest, leader, _u32)
        if p_dest is not None:
            _wr(eng, warp, tok, lane, p_dest, 1 if lane == leader else 0, _pred)


def _op_activemask(eng, warp, tok, ins, active):
    if len(ins.operands) != 1:
        raise SimError(f"activemask expects d — got {len(ins.operands)}")
    for lane in _lanes(active):
        _wr(eng, warp, tok, lane, ins.operands[0], active, _u32)


# ---------------------------------------------------------------------------
# approximate float ops (M1)
#
# Tier C stand-ins (pyptx-sim.md §12): computed exactly through f64 and
# rounded once, NOT bit-matching the hardware's ~2-ulp approximations.
# ---------------------------------------------------------------------------

def _nan(fmt: sf.Fmt) -> int:
    return sf.from_pyfloat(float("nan"), fmt)


def _rsqrt_core(raw: int, fmt: sf.Fmt) -> int:
    if sf.is_nan(raw, fmt):
        return _nan(fmt)
    x = sf.to_pyfloat(raw, fmt)
    if x < 0:
        return _nan(fmt)
    if x == 0:
        return sf.from_pyfloat(float("inf"), fmt)
    if math.isinf(x):
        return sf.from_pyfloat(0.0, fmt)
    return sf.from_pyfloat(1.0 / math.sqrt(x), fmt)


def _rcp_core(raw: int, fmt: sf.Fmt) -> int:
    if sf.is_nan(raw, fmt):
        return _nan(fmt)
    x = sf.to_pyfloat(raw, fmt)
    if x == 0:
        return sf.from_pyfloat(
            float("-inf") if sf.sign_bit(raw, fmt) else float("inf"), fmt)
    return sf.from_pyfloat(1.0 / x, fmt)  # ±inf → ±0 falls out


def _sqrt_core(raw: int, fmt: sf.Fmt) -> int:
    if sf.is_nan(raw, fmt):
        return _nan(fmt)
    x = sf.to_pyfloat(raw, fmt)
    if x < 0:
        return _nan(fmt)
    if math.isinf(x):
        return sf.from_pyfloat(float("inf"), fmt)
    return sf.from_pyfloat(math.sqrt(x), fmt)


def _ex2_core(raw: int, fmt: sf.Fmt) -> int:
    if sf.is_nan(raw, fmt):
        return _nan(fmt)
    x = sf.to_pyfloat(raw, fmt)
    if x == float("-inf"):
        return sf.from_pyfloat(0.0, fmt)
    if math.isinf(x):
        return sf.from_pyfloat(float("inf"), fmt)
    try:
        r = 2.0 ** x
    except OverflowError:
        return sf.from_pyfloat(float("inf"), fmt)
    return sf.from_pyfloat(r, fmt)


def _lg2_core(raw: int, fmt: sf.Fmt) -> int:
    if sf.is_nan(raw, fmt):
        return _nan(fmt)
    x = sf.to_pyfloat(raw, fmt)
    if x < 0:
        return _nan(fmt)
    if x == 0:
        return sf.from_pyfloat(float("-inf"), fmt)
    if math.isinf(x):
        return sf.from_pyfloat(float("inf"), fmt)
    return sf.from_pyfloat(math.log2(x), fmt)


def _approx_unary(name: str, core) -> None:
    def handler(eng, warp, tok, ins, active):
        ty = _type_of(ins)
        fmt = _fmt(ty)
        d, a = ins.operands[0], ins.operands[1]
        for lane in _lanes(active):
            raw = _src_float(eng, warp, tok, lane, a, ty)
            _wr(eng, warp, tok, lane, d, core(raw, fmt), ty)
    HANDLERS[name] = handler


def _op_div(eng, warp, tok, ins, active):
    """div.rn is correctly rounded via softfloat; div.approx/.full and the
    directed-rounding forms (which PTX defines as fast/approximate) use the
    Tier C f64 stand-in."""
    ty = _type_of(ins)
    d, a, b = ins.operands[:3]
    mods = {m.lstrip(".") for m in ins.modifiers}
    if not mods & {"approx", "full", "rz", "rm", "rp"}:
        rnd = _rounding(ins) or sf.RNE
        fmt = _fmt(ty)
        for lane in _lanes(active):
            res = sf.div(fmt, _src_float(eng, warp, tok, lane, a, ty),
                         _src_float(eng, warp, tok, lane, b, ty), rnd)
            _wr(eng, warp, tok, lane, d, res, ty)
        return
    fmt = _fmt(ty)
    for lane in _lanes(active):
        ra = _src_float(eng, warp, tok, lane, a, ty)
        rb = _src_float(eng, warp, tok, lane, b, ty)
        if sf.is_nan(ra, fmt) or sf.is_nan(rb, fmt):
            res = _nan(fmt)
        else:
            fa, fb = sf.to_pyfloat(ra, fmt), sf.to_pyfloat(rb, fmt)
            if fb == 0:
                if fa == 0 or sf.is_nan(fa):
                    res = _nan(fmt)
                else:
                    sign = sf.sign_bit(ra, fmt) ^ sf.sign_bit(rb, fmt)
                    res = sf.from_pyfloat(
                        float("-inf") if sign else float("inf"), fmt)
            else:
                res = sf.from_pyfloat(fa / fb, fmt)
        _wr(eng, warp, tok, lane, d, res, ty)


# ---------------------------------------------------------------------------
# atomics (M1)
#
# Sequentially consistent per-token execution: the engine runs one token at a
# time, so a read-modify-write inside the handler is atomic by construction.
# ---------------------------------------------------------------------------

_ATOM_OPS = ("add", "min", "max", "and", "or", "xor", "exch", "cas")


def _atomic_new(op: str, old: int, b_val: int, c_val: int | None,
                ty: ScalarType) -> int:
    mask = _mask(ty)
    if op == "exch":
        return b_val
    if op == "cas":
        return c_val if old == b_val else old
    if op == "add":
        if _is_float(ty):
            return sf.add(_fmt(ty), old, b_val, sf.RNE)
        return (old + b_val) & mask
    if op in ("and", "or", "xor"):
        return {"and": old & b_val, "or": old | b_val,
                "xor": old ^ b_val}[op]
    # min / max
    if _is_float(ty):
        pick = _float_minmax(_fmt(ty), old, b_val, op == "min")
        return pick
    if _signed(ty):
        s_old, s_b = _to_signed(old, _bits(ty)), _to_signed(b_val, _bits(ty))
        return (min(s_old, s_b) if op == "min" else max(s_old, s_b)) & mask
    return min(old, b_val) if op == "min" else max(old, b_val)


def _atom_red(eng, warp, tok, ins, active, has_dest: bool) -> None:
    op = next(
        (m.lstrip(".") for m in ins.modifiers if m.lstrip(".") in _ATOM_OPS),
        None,
    )
    if op is None:
        raise SimError(f"atom/red without add/min/max/and/or/xor/exch/cas: "
                       f"{ins.modifiers}")
    ty = _type_of(ins)
    space = _space(ins)
    operands = list(ins.operands)
    dest = operands.pop(0) if has_dest else None
    addr_op = operands.pop(0)
    if not isinstance(addr_op, AddressOperand):
        raise SimError(f"atom/red address must be [addr], got {addr_op!r}")
    b_op = operands.pop(0) if operands else None
    c_op = operands.pop(0) if operands else None
    for lane in _lanes(active):
        addr = eng.effective_addr(warp, tok, lane, addr_op)
        esize = type_size(ty)
        old = eng.mem_read(warp, tok, addr, esize, space)
        if b_op is None:
            raise SimError(f"atom/red {op} needs a value operand")
        b_val = _src(eng, warp, tok, lane, b_op, ty)
        c_val = _src(eng, warp, tok, lane, c_op, ty) if c_op is not None else 0
        new = _atomic_new(op, old, b_val, c_val, ty)
        eng.mem_write(warp, tok, addr, esize, new & _mask(ty), space)
        if has_dest:
            _wr(eng, warp, tok, lane, dest, old, ty)


def _op_atom(eng, warp, tok, ins, active):
    _atom_red(eng, warp, tok, ins, active, has_dest=True)


def _op_red(eng, warp, tok, ins, active):
    _atom_red(eng, warp, tok, ins, active, has_dest=False)


# ---------------------------------------------------------------------------
# mma.sync — warp-level matrix multiply-accumulate (M2)
#
# The warp's A/B fragments *collectively* describe full matrices: each lane
# holds only a slice of the k range, so the warp-wide instruction combines
# registers across lanes.  The implementation gathers every lane's fragment
# (PTX ISA §9.7.16.5 fragment formulas), computes D = A·B + C once, and
# scatters each lane its D fragment.  Products are single-rounded through
# the softfloat core and accumulated in ascending-k order; hardware may
# tree-reduce the k sum, so results can differ by an ulp — the documented
# Tier C stand-in.  For 16-bit inputs into f32 every product is exact and
# only the addition order can differ from silicon.
# ---------------------------------------------------------------------------

_MMA_A_EPB = {"f16": 2, "bf16": 2, "tf32": 1, "f64": 1, "s8": 4, "u8": 4}


def _mma_lane_coords(kind: str, m: int, k: int, lane: int):
    """(reg, slot, row, col) per element of one lane's A and B fragments.

    Follows the PTX ISA fragment formulas: groupID = lane >> 2,
    threadID_in_group = lane & 3; A rows are g / g+8 (m16 shapes), B rows
    run along k, both columns interleave with t.
    """
    g, t = lane >> 2, lane & 3
    epb = _MMA_A_EPB[kind]
    n_a = (m * k // 32) // epb
    n_b = (k * 8 // 32) // epb  # n is always 8 for the supported shapes
    row_span = 8
    col0 = t * (2 if epb == 2 else epb)
    a: list[tuple[int, int, int, int]] = []
    b: list[tuple[int, int, int, int]] = []
    for r in range(n_a):
        row = g + (row_span if r & 1 else 0)
        for e in range(epb):
            a.append((r, e, row, col0 + e + (k // 2) * (r >> 1)))
    for r in range(n_b):
        for e in range(epb):
            b.append((r, e, col0 + e + (k // 2) * r, g))
    return a, b


def _mma_d_coords(d_kind: str, m: int, lane: int):
    """(reg, slot, row, col) per element of one lane's C/D fragment."""
    g, t = lane >> 2, lane & 3
    d_epb = 2 if d_kind == "f16" else 1
    n_d = (m * 8 // 32) // d_epb
    out: list[tuple[int, int, int, int]] = []
    for r in range(n_d):
        row = g + 8 * (r >> 1 if d_epb == 1 else r)
        for e in range(d_epb):
            col = 2 * t + (e if d_epb == 2 else (r & 1))
            out.append((r, e, row, col))
    return out


_MMA_SHAPES = {
    "f16": ((16, 8, 8), (16, 8, 16)),
    "bf16": ((16, 8, 8), (16, 8, 16)),
    "tf32": ((16, 8, 4), (16, 8, 8)),
    "s8": ((16, 8, 16), (16, 8, 32)),
    "u8": ((16, 8, 16), (16, 8, 32)),
    # Ampere fp64 tensor core.  The older mma.m8n8k4 (.f64) computes four
    # independent 8x8x4 sub-MMAs over lane groups, which does not fit the
    # warp-wide gather model -- deferred with the fp8 shapes (M4).
    "f64": ((16, 8, 4),),
}
_MMA_D_KINDS = {"f16": ("f32", "f16"), "bf16": ("f32",), "tf32": ("f32",),
                "s8": ("s32",), "u8": ("u32",), "f64": ("f64",)}


def _frag_reg(eng, warp, tok, lane, op, what: str) -> int:
    if not isinstance(op, RegisterOperand):
        raise SimError(f"mma.sync {what} fragment operands must be registers")
    return int(eng.read_reg(warp, tok, lane, op.name))


def _op_mma(eng, warp, tok, ins, active):
    if active != 0xFFFFFFFF:
        raise SimError("mma.sync requires a fully converged warp")
    if "sp" in [m.lstrip(".") for m in ins.modifiers]:
        raise SimError("sparse mma.sp is not supported by the simulator")
    shape_m = next(
        (m.lstrip(".") for m in ins.modifiers
         if re.fullmatch(r"m\d+n\d+k\d+", m.lstrip("."))), None)
    if shape_m is None:
        raise SimError(f"mma.sync without an m..n..k.. shape: {ins.modifiers}")
    m, n, k = (int(x) for x in
               re.fullmatch(r"m(\d+)n(\d+)k(\d+)", shape_m).groups())
    kinds = [m.lstrip(".") for m in ins.modifiers
             if m.lstrip(".") in _TYPE_NAMES]
    if len(kinds) != 4:
        raise SimError(f"mma.sync needs d.a.b.c type suffixes, "
                       f"got {ins.modifiers}")
    d_kind, a_kind, b_kind, c_kind = kinds
    if a_kind not in _MMA_D_KINDS:
        raise SimError(f"mma.sync unsupported multiplicand type .{a_kind}")
    if a_kind != b_kind:
        raise SimError(f"mma.sync A/B types differ: {a_kind}/{b_kind}")
    if d_kind not in _MMA_D_KINDS[a_kind] or c_kind != d_kind:
        raise SimError(f"mma.sync {a_kind} accumulates to "
                       f"{_MMA_D_KINDS[a_kind]}, got .{d_kind}.{c_kind}")
    if (m, n, k) not in _MMA_SHAPES[a_kind]:
        raise SimError(f"mma.sync shape m{m}n{n}k{k} not supported for "
                       f"{a_kind} (supported: {_MMA_SHAPES[a_kind]})")
    if "row" not in [m2.lstrip(".") for m2 in ins.modifiers] or \
            "col" not in [m2.lstrip(".") for m2 in ins.modifiers]:
        raise SimError("simulator supports mma.sync .row.col A/B layouts only")
    if len(ins.operands) != 4 or not all(
            isinstance(o, VectorOperand) for o in ins.operands):
        raise SimError("mma.sync expects {d}, {a}, {b}, {c} vector operands")
    d_vec, a_vec, b_vec, c_vec = ins.operands

    ab_bits = {"f16": 16, "bf16": 16, "tf32": 32, "f64": 64, "s8": 8,
               "u8": 8}[a_kind]
    d_ty = ScalarType.from_ptx(d_kind)
    d_bits = _bits(d_ty)
    d_epb = 2 if d_kind == "f16" else 1
    n_d = len(d_vec.elements)
    # expected register counts from the fragment size
    exp_a = (m * k // 32) // _MMA_A_EPB[a_kind]
    exp_b = (k * 8 // 32) // _MMA_A_EPB[a_kind]
    exp_d = (m * 8 // 32) // d_epb
    for what, vec, want in (("D", d_vec, exp_d), ("A", a_vec, exp_a),
                            ("B", b_vec, exp_b), ("C", c_vec, exp_d)):
        if len(vec.elements) != want:
            raise SimError(f"mma.sync {what} fragment has "
                           f"{len(vec.elements)} registers, expected {want}")

    # gather the full A / B / C matrices from the warp's fragments
    A: dict[tuple[int, int], int] = {}
    B: dict[tuple[int, int], int] = {}
    C: dict[tuple[int, int], int] = {}
    amask = (1 << ab_bits) - 1
    dmask = (1 << d_bits) - 1
    for lane in range(32):
        a_coords, b_coords = _mma_lane_coords(a_kind, m, k, lane)
        for r, e, row, col in a_coords:
            reg = _frag_reg(eng, warp, tok, lane, a_vec.elements[r], "A")
            A[(row, col)] = (reg >> (e * ab_bits)) & amask
        for r, e, row, col in b_coords:
            reg = _frag_reg(eng, warp, tok, lane, b_vec.elements[r], "B")
            B[(row, col)] = (reg >> (e * ab_bits)) & amask
        for r, e, row, col in _mma_d_coords(d_kind, m, lane):
            reg = _frag_reg(eng, warp, tok, lane, c_vec.elements[r], "C")
            C[(row, col)] = (reg >> (e * d_bits)) & dmask

    # D = A @ B + C, element by element
    D: dict[tuple[int, int], int] = {}
    if _is_float(d_ty):
        a_fmt = _fmt(ScalarType.from_ptx(a_kind))
        b_fmt = a_fmt  # PTX requires matching A/B types
        d_fmt = _fmt(d_ty)
        for row in range(m):
            for col in range(n):
                acc = C[(row, col)]
                for kk in range(k):
                    prod = sf.mul(
                        d_fmt,
                        _widen(A[(row, kk)], a_fmt, d_fmt),
                        _widen(B[(kk, col)], b_fmt, d_fmt),
                        sf.RNE,
                    )
                    acc = sf.add(d_fmt, acc, prod, sf.RNE)
                D[(row, col)] = acc
    else:
        for row in range(m):
            for col in range(n):
                acc = C[(row, col)]
                if a_kind == "s8":
                    acc = _to_signed(acc, 32)
                for kk in range(k):
                    sa = (_to_signed(A[(row, kk)], 8) if a_kind == "s8"
                          else A[(row, kk)])
                    sb = (_to_signed(B[(kk, col)], 8) if b_kind == "s8"
                          else B[(kk, col)])
                    acc += sa * sb
                D[(row, col)] = acc & 0xFFFFFFFF

    # scatter each lane's D fragment
    for lane in range(32):
        regs = [0] * n_d
        for r, e, row, col in _mma_d_coords(d_kind, m, lane):
            regs[r] |= D[(row, col)] << (e * d_bits)
        for r in range(n_d):
            dst = d_vec.elements[r]
            if not isinstance(dst, RegisterOperand):
                raise SimError("mma.sync D fragment operands must be registers")
            eng.write_reg(warp, tok, lane, dst.name, regs[r], d_epb * d_bits)


def _widen(bits: int, src_fmt: sf.Fmt, dst_fmt: sf.Fmt) -> int:
    """Re-encode a float bit pattern in dst_fmt (exact when widening)."""
    if src_fmt is dst_fmt:
        return bits
    return sf.from_pyfloat(sf.to_pyfloat(bits, src_fmt), dst_fmt)


# ---------------------------------------------------------------------------
# ldmatrix — warp-level matrix load (M2)
#
# ldmatrix.sync.aligned.m8n8.x{1,2,4}{.trans}.shared.b16 {d}, [p];
# Matrix j's row r comes from the address in lane 8j+r's register; lane L
# then receives b32 reg j = {row L>>2, cols 2*(L&3), 2*(L&3)+1}, which is
# exactly the mma fragment layout (verified against the PTX fragment
# formulas and the Ampere GEMM examples).  .trans hands out the transposed
# matrix's fragment instead.
# ---------------------------------------------------------------------------

def _op_ldmatrix(eng, warp, tok, ins, active):
    mods = [m.lstrip(".") for m in ins.modifiers]
    if "b16" not in mods:
        raise SimError("ldmatrix supports .b16 only (got %s)" % ins.modifiers)
    num_m = next((m for m in mods if re.fullmatch(r"x[1-4]", m)), None)
    if num_m is None:
        raise SimError(f"ldmatrix without .x1/.x2/.x4: {ins.modifiers}")
    num = int(num_m[1])
    trans = "trans" in mods
    if len(ins.operands) != 2 or not isinstance(ins.operands[0], VectorOperand) \
            or not isinstance(ins.operands[1], AddressOperand):
        raise SimError("ldmatrix expects {d}, [p]")
    d_vec, addr_op = ins.operands
    if len(d_vec.elements) != num:
        raise SimError(f"ldmatrix .x{num} needs {num} destination registers")
    if active != 0xFFFFFFFF:
        raise SimError("ldmatrix requires a fully converged warp")
    for j in range(num):
        rows = []
        for r in range(8):
            addr = eng.effective_addr(warp, tok, 8 * j + r, addr_op)
            rows.append([eng.mem_read(warp, tok, addr + 2 * c, 2, "shared")
                         for c in range(8)])
        for lane in range(32):
            row, col = lane >> 2, 2 * (lane & 3)
            if trans:
                lo, hi = rows[col][row], rows[col + 1][row]
            else:
                lo, hi = rows[row][col], rows[row][col + 1]
            dst = d_vec.elements[j]
            if not isinstance(dst, RegisterOperand):
                raise SimError("ldmatrix destinations must be registers")
            eng.write_reg(warp, tok, lane, dst.name,
                          (lo & 0xFFFF) | ((hi & 0xFFFF) << 16), 32)


_approx_unary("rsqrt", _rsqrt_core)
_approx_unary("rcp", _rcp_core)
_approx_unary("sqrt", _sqrt_core)
_approx_unary("ex2", _ex2_core)
_approx_unary("lg2", _lg2_core)


# ---------------------------------------------------------------------------
# cp.async — asynchronous global→shared copies (M3)
#
# Copies are *deferred*: the source bytes are snapshotted (and their addresses
# validated) at issue time, but they are written to shared memory only when
# the owning thread's group lands — at wait_group/wait_all, at
# cp.async.mbarrier.arrive, or at thread exit.  A shared read before the wait
# therefore sees stale data, which is exactly the hardware contract and what
# makes missing-wait bugs visible (pyptx-sim.md §5).
# ---------------------------------------------------------------------------

_CP_ASYNC_KINDS = ("ca", "cg")


def _land_lane_batch(eng, warp, tok, lane) -> list:
    """Collect every outstanding copy of `lane` (pending + all groups)."""
    st = warp.lanes[lane]
    copies = list(st.cp_pending)
    st.cp_pending = []
    while st.cp_groups:
        copies.extend(st.cp_groups.pop(0))
    return copies


def _op_cp(eng, warp, tok, ins, active):
    mods = [m.lstrip(".") for m in ins.modifiers]
    if "async" not in mods:
        raise SimError(f"'cp' without .async: {ins.opcode} {ins.modifiers}")
    if "commit_group" in mods:
        for lane in _lanes(active):
            st = warp.lanes[lane]
            st.cp_groups.append(st.cp_pending)  # empty commits count too
            st.cp_pending = []
        return
    if "wait_group" in mods:
        ops_ = list(ins.operands)
        if not ops_ or not isinstance(ops_[0], ImmediateOperand):
            raise SimError("cp.async.wait_group takes an integer constant N")
        n = int(ops_[0].text, 0)
        for lane in _lanes(active):
            st = warp.lanes[lane]
            while len(st.cp_groups) > n:
                eng._land_copies(warp, tok, lane, st.cp_groups.pop(0))
        return
    if "wait_all" in mods:
        # spec: wait_all == commit_group; wait_group 0 — uncommitted
        # copies are included
        for lane in _lanes(active):
            st = warp.lanes[lane]
            batch = list(st.cp_pending)
            st.cp_pending = []
            for group in st.cp_groups:
                batch.extend(group)
            st.cp_groups = []
            eng._land_copies(warp, tok, lane, batch)
        return
    if "reduce" in mods:
        raise UnsupportedPTXError(ins.opcode, ins.modifiers, tier="M5")
    if "bulk" in mods:
        _op_bulk(eng, warp, tok, ins, active, mods)
        return
    if "mbarrier" in mods:
        # cp.async.mbarrier.arrive: completion of all prior cp.asyncs of this
        # thread triggers an arrive-on.  Land the thread's copies now (the
        # deterministic stand-in for "upon completion"), then arrive.
        addr_op = ins.operands[0]
        if not isinstance(addr_op, AddressOperand):
            raise SimError("cp.async.mbarrier.arrive needs [addr]")
        noinc = "noinc" in mods
        for lane in _lanes(active):
            eng._land_copies(warp, tok, lane,
                             _land_lane_batch(eng, warp, tok, lane))
            addr = eng.effective_addr(warp, tok, lane, addr_op)
            mbar = eng.mbarrier_at(warp, tok, addr)
            if noinc:
                eng._mbar_arrive(warp, tok, mbar, 1)
            # without .noinc the pending +1 and the arrive-on -1 net to zero
        return

    # the copy itself: cp.async.{ca,cg}.shared.global [dst], [src], cp-size
    kind = next((m for m in mods if m in _CP_ASYNC_KINDS), None)
    if kind is None:
        raise SimError(f"unsupported cp.async form: {ins.opcode} {ins.modifiers}")
    dst_op, src_op = ins.operands[0], ins.operands[1]
    if not (isinstance(dst_op, AddressOperand) and isinstance(src_op, AddressOperand)):
        raise SimError("cp.async operands must be [dst], [src] addresses")
    cp_size_op = ins.operands[2] if len(ins.operands) > 2 else None
    if not isinstance(cp_size_op, ImmediateOperand):
        raise SimError("cp.async cp-size must be an immediate (4, 8 or 16)")
    cp_size = int(cp_size_op.text, 0)
    if cp_size not in (4, 8, 16):
        raise SimError(f"cp.async cp-size must be 4, 8 or 16, got {cp_size}")
    extra = list(ins.operands[3:])
    if extra and any(m.lstrip(".").lower() == "l2::cache_hint"
                     for m in ins.modifiers):
        extra.pop()  # trailing cache-policy register: a hint, ignored
    if extra and not isinstance(extra[0], (ImmediateOperand, RegisterOperand)):
        raise SimError(f"unsupported cp.async operand {extra[0]!r}")
    ignore_src = extra.pop(0) if extra and isinstance(
        extra[0], RegisterOperand) and extra[0].name.startswith("%p") else None
    src_size_op = extra.pop(0) if extra else None
    # remaining operand would be cache_policy: a performance hint, ignored
    for lane in _lanes(active):
        dst = eng.effective_addr(warp, tok, lane, dst_op)
        src = eng.effective_addr(warp, tok, lane, src_op)
        dst_win = eng.mem.to_window("shared", dst)
        data: bytes | None = None
        if ignore_src is not None:
            pv = eng.read_reg(warp, tok, lane, ignore_src.name)
            if pv & 1:
                data = bytes(cp_size)
        if data is None and src_size_op is not None:
            src_size = _src_int(eng, warp, tok, lane, src_size_op,
                                ScalarType.from_ptx("u32"))
            if src_size > cp_size:
                raise SimError(
                    f"cp.async src-size {src_size} > cp-size {cp_size} "
                    f"(undefined per the PTX spec)"
                )
            if src_size == 0:
                data = bytes(cp_size)
            else:
                eng.mem.check(src, src_size, "global")
                data = (eng.mem.read_bytes(src, src_size, "global")
                        + bytes(cp_size - src_size))
        if data is None:
            eng.mem.check(src, cp_size, "global")
            data = eng.mem.read_bytes(src, cp_size, "global")
        eng.mem.check(dst_win, cp_size, "shared")
        if not eng.strict_async:
            # fast mode: visible immediately (groups still tracked)
            eng._land_copies(warp, tok, lane, [(dst_win, data)])
            continue
        warp.lanes[lane].cp_pending.append((dst_win, data))


# -- TMA: cp.async.bulk(.tensor) ---------------------------------------------

_COORDS_RE = re.compile(r",\s*\{\s*([^}]*)\s*\}\s*$")


def _coords_regs(op) -> tuple[str, ...] | None:
    """Extract `{%r0, %r1}` coordinate registers from a parsed operand."""
    if isinstance(op, AddressOperand) and op.offset:
        m = _COORDS_RE.match(op.offset)
        if m:
            return tuple(s.strip().lstrip("%")
                         for s in m.group(1).split(",") if s.strip())
    return None


def _read_coord(eng, warp, tok, lane, text: str) -> int:
    """One coordinate: a register name or an integer literal."""
    t = text.strip()
    if t.startswith("%") or t.isidentifier():
        return eng.read_reg(warp, tok, lane,
                            t if t.startswith("%") else "%" + t)
    return int(t, 0)


def _tma_read_box(eng, desc: TmaDescriptor, coords: list[int]) -> bytes:
    """Read the descriptor's box at `coords` from global memory.

    Row-major layout; out-of-box coordinates (clipped against the tensor
    shape) read as zeros, the hardware's OOB fill.
    """
    if len(coords) != len(desc.shape):
        raise SimError(
            f"TMA copy with {len(coords)} coordinates but the descriptor is "
            f"rank {len(desc.shape)}"
        )
    if desc.layout != "row":
        raise SimError(
            f"TMA descriptor layout {desc.layout!r} is not supported by the "
            f"simulator (only row-major; swizzled layouts land in M4)"
        )
    out = bytearray()
    for off in itertools.product(*(range(b) for b in desc.box)):
        idx = tuple(c + o for c, o in zip(coords, off))
        if all(i < s for i, s in zip(idx, desc.shape)):
            elem = desc.base + sum(i * st for i, st
                                   in zip(idx, desc.strides)) * desc.elem_size
            eng.mem.check(elem, desc.elem_size, "global")
            out += eng.mem.read_bytes(elem, desc.elem_size, "global")
        else:
            out += bytes(desc.elem_size)
    return bytes(out)


def _tma_write_box(eng, desc: TmaDescriptor, coords: list[int],
                   data: bytes) -> None:
    """Write a box of row-major elements back to global memory."""
    if desc.layout != "row":
        raise SimError(
            f"TMA descriptor layout {desc.layout!r} is not supported by the "
            f"simulator (only row-major; swizzled layouts land in M4)"
        )
    elem = desc.elem_size
    pos = 0
    for off in itertools.product(*(range(b) for b in desc.box)):
        idx = tuple(c + o for c, o in zip(coords, off))
        if all(i < s for i, s in zip(idx, desc.shape)):
            addr = desc.base + sum(i * st for i, st
                                   in zip(idx, desc.strides)) * elem
            eng.mem.check(addr, elem, "global")
            eng.mem.write_bytes(addr, data[pos:pos + elem], "global")
        pos += elem


def _op_bulk(eng, warp, tok, ins, active, mods: list) -> None:
    """cp.async.bulk and cp.async.bulk.tensor: TMA-style global<->shared
    copies.

    Loads (dst .shared) read the box from global at issue time and land it
    when the mbarrier phase their complete_tx::bytes feeds completes — the
    same deferred-visibility contract as cp.async.  Stores (dst .global)
    write through at issue (the simulator is sequentially consistent; there
    is no consumer-side wait to defer visibility for).  Cross-CTA forms
    (multicast, cta_group, plain bulk into .shared::cluster) are tiered M5.
    """
    is_tensor = "tensor" in mods
    # Cross-CTA forms stay tiered (M5).  A *tensor* load with .dst
    # .shared::cluster is the standard single-CTA spelling (the DSL emits
    # it unconditionally); the simulator resolves it as own-CTA shared
    # memory — a genuinely remote address fails window resolution.
    if any(m.startswith("multicast") or m.startswith("cta_group")
           for m in mods):
        raise UnsupportedPTXError(ins.opcode, ins.modifiers, tier="M5")
    if "shared::cluster" in mods and not is_tensor:
        raise UnsupportedPTXError(ins.opcode, ins.modifiers, tier="M5")
    operands = list(ins.operands)
    # direction: the operand carrying the {coords} braces is descriptor-based
    coord_slots = [i for i, op in enumerate(operands)
                   if _coords_regs(op) is not None]
    to_shared = any(".shared" in m or m == "shared::cta" for m in mods) \
        and "global" in mods
    if is_tensor:
        if coord_slots and coord_slots[0] == 0:
            # store: [gdst_desc, {coords}], [ssrc]
            if len(operands) != 2:
                raise SimError("cp.async.bulk.tensor store takes "
                               "[gdst, {coords}], [ssrc]")
            desc_op, src_op = operands
            to_shared = False
        else:
            # load: [sdst], [gdesc, {coords}], [mbar]
            if len(operands) != 3:
                raise SimError("cp.async.bulk.tensor load takes "
                               "[sdst], [gdesc, {coords}], [mbar]")
            dst_op, desc_op, mbar_op = operands
            to_shared = True
        desc_slot = 0 if not to_shared else 1
        desc_op = operands[desc_slot]
        coords_regs = _coords_regs(desc_op)
        if coords_regs is None:
            raise SimError(f"cp.async.bulk.tensor without a {{coords}} "
                           f"descriptor operand: {ins.modifiers}")
        for lane in _lanes(active):
            if desc_op.base.startswith("%"):
                # descriptor address lives in a register; the {coords}
                # suffix is not an address offset
                desc_addr = eng.read_reg(warp, tok, lane, desc_op.base)
            else:
                desc_addr = eng.effective_addr(warp, tok, lane, desc_op)
            desc = eng.tma_descriptors.get(desc_addr)
            if desc is None:
                raise SimError(
                    f"no TMA descriptor registered at {desc_addr:#x} — the "
                    f"host must pass one (Kernel.simulate synthesizes them "
                    f"from the tensor arguments)"
                )
            # PTX tensorCoords are innermost-first; the descriptor is
            # row-major (outermost-first).  Flip so idx[i] pairs with
            # strides[i].  (The DSL emits coord=(k, m) for a row-major
            # (M, K) tensor — same innermost-first convention.)
            coords = [_read_coord(eng, warp, tok, lane, c)
                      for c in coords_regs][::-1]
            if to_shared:
                dst_win = eng.mem.to_window(
                    "shared", eng.effective_addr(warp, tok, lane, dst_op))
                data = _tma_read_box(eng, desc, coords)
                if desc.swizzle:
                    # Land the box in the swizzled GMMA image (M4): the
                    # bytes the mbarrier releases are already permuted, so
                    # wgmma reads with the same absolute-address swizzle
                    # compose back to the logical tile.
                    data = gmma.swizzle_box_image(
                        data, desc.box[-1] * desc.elem_size,
                        gmma.SWIZZLE_CODES[desc.swizzle], dst_win)
                eng.mem.check(dst_win, len(data), "shared")
                mbar = eng.mbarrier_at(
                    warp, tok, eng.effective_addr(warp, tok, lane, mbar_op))
                mbar.inflight.append((dst_win, data))
                eng._mbar_complete_tx(mbar, len(data))
            else:
                src_win = eng.mem.to_window(
                    "shared", eng.effective_addr(warp, tok, lane, src_op))
                nbytes = math.prod(desc.box) * desc.elem_size
                eng.mem.check(src_win, nbytes, "shared")
                data = eng.mem.read_bytes(src_win, nbytes, "shared")
                if desc.swizzle:
                    # The shared image is swizzled; un-permute it back to
                    # the logical row-major box before writing global.
                    data = gmma.swizzle_box_image(
                        data, desc.box[-1] * desc.elem_size,
                        gmma.SWIZZLE_CODES[desc.swizzle], src_win)
                _tma_write_box(eng, desc, coords, data)
        return

    # plain cp.async.bulk: [dst], [src], size{, [mbar]} — contiguous copy
    if len(operands) < 3:
        raise SimError(f"cp.async.bulk needs [dst], [src], size: {ins.modifiers}")
    dst_op, src_op, size_op = operands[0], operands[1], operands[2]
    mbar_op = operands[3] if len(operands) > 3 else None
    for lane in _lanes(active):
        size = _src_int(eng, warp, tok, lane, size_op,
                        ScalarType.from_ptx("u32"))
        if to_shared:
            src = eng.effective_addr(warp, tok, lane, src_op)
            eng.mem.check(src, size, "global")
            data = eng.mem.read_bytes(src, size, "global")
            dst_win = eng.mem.to_window(
                "shared", eng.effective_addr(warp, tok, lane, dst_op))
            eng.mem.check(dst_win, size, "shared")
            if mbar_op is not None:
                mbar = eng.mbarrier_at(
                    warp, tok, eng.effective_addr(warp, tok, lane, mbar_op))
                mbar.inflight.append((dst_win, data))
                eng._mbar_complete_tx(mbar, size)
            else:
                # bulk_group-completed load: land immediately (no group
                # state to model for loads — groups are per-store)
                eng._land_copies(warp, tok, lane, [(dst_win, data)])
        else:
            src_win = eng.mem.to_window(
                "shared", eng.effective_addr(warp, tok, lane, src_op))
            eng.mem.check(src_win, size, "shared")
            data = eng.mem.read_bytes(src_win, size, "shared")
            dst = eng.effective_addr(warp, tok, lane, dst_op)
            eng.mem.check(dst, size, "global")
            eng.mem.write_bytes(dst, data, "global")


def _noop_op(eng, warp, tok, ins, active):
    """fence / membar / nanosleep / griddepcontrol: no-ops under the
    deterministic sequential scheduler (no reordering to expose, no PDL)."""


def _op_mbarrier(eng, warp, tok, ins, active):
    """mbarrier: init/arrive/expect_tx/complete_tx/inval/test_wait/try_wait.

    Full phase model per PTX ISA §9.7.15.16: the phase completes when the
    pending arrival count and the tx-count both reach zero; try_wait parks
    the token (like bar.sync parks a warp) until the phase it waits on
    completes.  Scope/sem/relaxed qualifiers are accepted and ignored — the
    engine is sequentially consistent by construction.
    """
    mods = [m.lstrip(".") for m in ins.modifiers]
    if "b128" in mods:
        raise UnsupportedPTXError(ins.opcode, ins.modifiers, tier="M5")
    op = next((m for m in mods
               if m in ("init", "arrive", "arrive_drop", "expect_tx",
                        "complete_tx", "inval", "test_wait", "try_wait")), None)
    if op is None:
        raise SimError(f"unsupported mbarrier op: {ins.opcode} {ins.modifiers}")
    if op in ("test_wait", "try_wait"):
        _mbar_wait(eng, warp, tok, ins, active, op, mods)
        return
    if op == "init":
        ops_ = list(ins.operands)
        if len(ops_) != 2 or not isinstance(ops_[0], AddressOperand):
            raise SimError("mbarrier.init takes [addr], count")
        count = eng._expect_mbar_count(warp, tok, ops_[1], "init count")
        # A deferred tcgen05.commit arrive may target this very object and
        # is what makes it quiescent — land those first (pyptx-sim.md §12.6).
        eng._flush_deferred_arrives()
        # Validate every active lane against the *pre-init* state first:
        # the loop assigns as it goes, so a check-inside-the-loop would see
        # the object an earlier lane of this very instruction just created
        # (an all-lanes init would then always fail on lane 1).
        keys = []
        for lane in _lanes(active):
            key = eng.mem.to_window(
                "shared", eng.effective_addr(warp, tok, lane, ops_[0]))
            keys.append(key)
            existing = eng.cta.mbarriers.get(key)
            if existing is not None and not existing.dead:
                quiescent = (existing.completed > 0
                             and existing.pending == existing.expected
                             and existing.tx_pending == 0
                             and not existing.waiters
                             and not existing.inflight)
                if not quiescent:
                    raise SimError(
                        f"mbarrier.init on a live object at {key:#x} — invalidate "
                        f"first (undefined per the PTX spec)"
                    )
                # Re-init of a fully quiescent object (at least one phase
                # complete, nobody parked): undefined per the spec, but the
                # tcgen05 probes re-init between phases and hardware
                # tolerates it — model it as a fresh object.
        for key in keys:
            eng.cta.mbarriers[key] = Mbarrier(expected=count, pending=count)
        return
    if op == "inval":
        for lane in _lanes(active):
            addr = eng.effective_addr(warp, tok, lane, ins.operands[0])
            mbar = eng.mbarrier_at(warp, tok, addr)
            mbar.dead = True
        return

    # arrive / arrive_drop / expect_tx / complete_tx all start with [addr]
    ops_ = list(ins.operands)
    dest = None
    if op in ("arrive", "arrive_drop") and ops_ and not isinstance(
            ops_[0], AddressOperand):
        dest = ops_.pop(0)  # state register or the '_' sink
    if not ops_ or not isinstance(ops_[0], AddressOperand):
        raise SimError(f"mbarrier.{op} needs [addr]")
    addr_op = ops_.pop(0)
    count_op = ops_[0] if ops_ else None
    no_complete = "noComplete" in mods
    with_tx = "expect_tx" in mods
    for lane in _lanes(active):
        mbar = eng.mbarrier_at(
            warp, tok, eng.effective_addr(warp, tok, lane, addr_op))
        if op in ("expect_tx", "complete_tx"):
            if count_op is None:
                raise SimError(f"mbarrier.{op} needs a tx-count operand")
            tx = eng._expect_mbar_count(warp, tok, count_op, f"{op} tx-count")
            if op == "expect_tx":
                mbar.tx_pending += tx
            else:
                if tx > mbar.tx_pending:
                    raise SimError(
                        "mbarrier tx-count went negative — complete_tx of "
                        "more bytes than expected (undefined per the spec)"
                    )
                mbar.tx_pending -= tx
                eng._mbar_maybe_complete(mbar)
            continue
        if with_tx:
            if count_op is None:
                raise SimError("mbarrier.arrive.expect_tx needs a tx-count")
            mbar.tx_pending += eng._expect_mbar_count(
                warp, tok, count_op, "expect_tx tx-count")
            count = 1
        elif count_op is not None:
            count = eng._expect_mbar_count(warp, tok, count_op, "arrive count")
        else:
            count = 1
        state = mbar.phase  # the phase prior to the arrive-on operation
        eng._mbar_arrive(warp, tok, mbar, count, allow_complete=not no_complete)
        if dest is not None and not (isinstance(dest, LabelOperand)
                                     and dest.name == "_"):
            _wr(eng, warp, tok, lane, dest, state, ScalarType.from_ptx("b64"))


def _mbar_wait(eng, warp, tok, ins, active, op: str, mods: list) -> None:
    """test_wait / try_wait: poll or park on phase completion."""
    ops_ = list(ins.operands)
    if len(ops_) < 3 or not isinstance(ops_[1], AddressOperand):
        raise SimError(f"mbarrier.{op} takes dest, [addr], phase-parity")
    pred_op, addr_op, phase_op = ops_[0], ops_[1], ops_[2]
    if not isinstance(pred_op, RegisterOperand):
        raise SimError(f"mbarrier.{op} destination must be a predicate register")
    use_parity = "parity" in mods
    for lane in _lanes(active):
        mbar = eng.mbarrier_at(
            warp, tok, eng.effective_addr(warp, tok, lane, addr_op))
        if use_parity:
            p = _src_int(eng, warp, tok, lane, phase_op,
                         ScalarType.from_ptx("u32"))
            if p > 1:
                raise SimError(f"phase parity must be 0 or 1, got {p}")
        else:
            p = _src_int(eng, warp, tok, lane, phase_op,
                         ScalarType.from_ptx("b64")) & 1
        if mbar.phase != p:
            eng.write_reg(warp, tok, lane, pred_op.name, 1, 1)
            continue
        # this lane's phase has not completed yet
        if op == "test_wait":
            eng.write_reg(warp, tok, lane, pred_op.name, 0, 1)  # poll: false
            continue
        # try_wait: park the whole token until the phase completes.  The
        # async proxy's deferred arrives for *this* barrier are due by the
        # next synchronization point — land them (only them: other
        # barriers' arrives must not burst here, or a slow waiter gets
        # lapped by the whole commit stream), then re-evaluate (a landed
        # tcgen05.commit may complete the very phase this wait targets;
        # pyptx-sim.md §12.6).  Lanes already satisfied are written now;
        # the rest re-park on wake.
        eng._flush_deferred_arrives(eng.mem.to_window(
            "shared", eng.effective_addr(warp, tok, 0, addr_op)))
        parities = {}
        mask = 0
        for ln in _lanes(active):
            pv = (_src_int(eng, warp, tok, ln, phase_op,
                           ScalarType.from_ptx("u32" if use_parity else "b64"))
                  & 1)
            parities[ln] = pv
            if mbar.phase != pv:
                # this lane's phase already completed: satisfied
                eng.write_reg(warp, tok, ln, pred_op.name, 1, 1)
            else:
                mask |= 1 << ln
        if not mask:
            return  # the flush satisfied every lane: no park
        eng._park_mbar_waiter(warp, tok, mbar, pred_op.name, mask, parities)
        return  # token parked: remaining lanes handled on wake


# ---------------------------------------------------------------------------
# wgmma — asynchronous warpgroup MMA (M4)
#
# wgmma.mma_async computes a 64xN tile of D = A*B(+D); the four warps of
# a warpgroup each own rows [16*(w%4), +16).  A comes from registers
# (mma-style fragments) or a shared-memory descriptor, B always from a
# descriptor (PTX ISA §9.7.17.5).  Results land on wgmma.wait_group the
# way cp.async lands on its wait: reads before that raise
# ReadBeforeWriteError instead of silently passing.  The descriptor is
# major-agnostic (rows at stride SBO/8, columns contiguous, swizzle a
# fixed permutation of absolute shared addresses — pyptx/sim/gmma.py);
# imm-trans-a/b pick which logical dimension is the descriptor's row.
# ---------------------------------------------------------------------------

_WGMMA_AB = {"f16": 2, "bf16": 2, "tf32": 4, "e4m3": 1, "e5m2": 1}
_WGMMA_SHAPES = {(2, 16), (4, 8), (1, 32)}   # (operand elem bytes, k)


def _wgmma_desc_reader(eng, warp, tok, desc, elem: int, mn: bool):
    """read(row, col) -> raw bits, through the canonical layout + swizzle."""
    def read(row: int, col: int) -> int:
        off = gmma.canonical_offset(row, col, elem_size=elem, desc=desc,
                                    mn=mn)
        addr = gmma.apply_swizzle(desc.start + off, desc.layout)
        eng.mem.check(addr, elem, "shared")
        return int.from_bytes(eng.mem.read_bytes(addr, elem, "shared"),
                              "little")
    return read


def _wgmma_old_d(eng, warp, tok, lane: int, reg: str) -> int:
    """Accumulator read that sees this warp's own unlanded wgmma results.

    Hardware lets back-to-back wgmma.mma_async calls accumulate into the
    same registers without an intervening wait (the dependency is
    internal); the pending stash plays the same role here.  A plain
    (non-wgmma) read of a not-yet-landed accumulator still raises
    ReadBeforeWriteError — that is the strict contract.
    """
    open_writes = warp.wg_open.get(lane)
    if open_writes:
        for reg2, val, _bits in reversed(open_writes):
            if reg2 == reg:
                return val
    for group in reversed(warp.wg_groups):
        writes = group.get(lane)
        if writes:
            for reg2, val, _bits in reversed(writes):
                if reg2 == reg:
                    return val
    return eng.read_reg(warp, tok, lane, reg)


def _op_wgmma(eng, warp, tok, ins, active):
    mods = [m.lstrip(".") for m in ins.modifiers]
    ops_ = list(ins.operands)
    full = eng._warp_full_mask(warp)

    if "fence" in mods:
        # wgmma.fence: register/proxy dependency fence for the async unit.
        # Sequential execution never reorders, so there is nothing to do.
        return

    if "commit_group" in mods:
        if active != full:
            raise SimError(
                "wgmma.commit_group requires a fully converged warp (.aligned)")
        warp.wg_groups.append(dict(warp.wg_open))  # empty commits count too
        warp.wg_open = {}
        return

    if "wait_group" in mods:
        if active != full:
            raise SimError(
                "wgmma.wait_group requires a fully converged warp (.aligned)")
        if not ops_ or not isinstance(ops_[0], ImmediateOperand):
            raise SimError("wgmma.wait_group takes an integer constant N")
        keep = int(ops_[0].text, 0)
        while len(warp.wg_groups) > keep:
            eng._land_wgmma_group(warp, tok, warp.wg_groups.pop(0))
        return

    if "mma_async" not in mods:
        raise SimError(f"unsupported wgmma form: {ins.opcode} {ins.modifiers}")
    if active != full:
        raise SimError(
            "wgmma.mma_async requires a fully converged warp (.aligned)")

    shape_m = next((m for m in mods if re.fullmatch(r"m64n\d+k\d+", m)), None)
    if shape_m is None:
        raise SimError(
            f"wgmma.mma_async without an m64n..k.. shape: {ins.modifiers}")
    n, k = (int(x) for x in
            re.fullmatch(r"m64n(\d+)k(\d+)", shape_m).groups())
    kinds = [m for m in mods if m in _TYPE_NAMES]
    if len(kinds) != 3:
        raise SimError(
            f"wgmma.mma_async needs d.a.b type suffixes, got {ins.modifiers}")
    d_kind, a_kind, b_kind = kinds
    if a_kind != b_kind:
        raise SimError(f"wgmma A/B types differ: {a_kind}/{b_kind}")
    if a_kind not in _WGMMA_AB:
        raise UnsupportedPTXError(ins.opcode, ins.modifiers, tier="M4")
    a_elem = _WGMMA_AB[a_kind]
    if (a_elem, k) not in _WGMMA_SHAPES:
        raise UnsupportedPTXError(ins.opcode, ins.modifiers, tier="M4")
    if d_kind not in ("f32", "f16"):
        raise UnsupportedPTXError(ins.opcode, ins.modifiers, tier="M4")
    d_regs = n // 2 if d_kind == "f32" else n // 4
    d_vec = ops_[0]
    a_op = ops_[1]
    if not isinstance(d_vec, VectorOperand) or len(d_vec.elements) != d_regs:
        raise SimError(
            f"wgmma {d_kind} accumulator for n={n} needs {d_regs} registers")
    if len(ops_) < 4:
        raise SimError("wgmma.mma_async needs a scale-d operand")

    # Trailing operands: scale-d (predicate register or immediate), then
    # imm-scale-a/b, then imm-trans-a/b (descriptor-A 16-bit forms only;
    # the register-A form has just imm-trans-b).  Missing immediates
    # default (scales +1, no transpose) so lenient spellings still run.
    trail = ops_[3:]
    sd_op = trail[0]
    if isinstance(sd_op, ImmediateOperand):
        scale_d = int(sd_op.text, 0) & 1
    elif isinstance(sd_op, RegisterOperand):
        scale_d = eng.read_reg(warp, tok, 0, sd_op.name) & 1  # .aligned
    else:
        raise SimError(
            f"wgmma scale-d must be a predicate or immediate, got {sd_op}")

    def _imm(idx: int, default: int) -> int:
        if len(trail) <= idx or not isinstance(trail[idx], ImmediateOperand):
            return default
        return int(trail[idx].text, 0)

    scale_a, scale_b = _imm(1, 1), _imm(2, 1)
    if scale_a not in (1, -1) or scale_b not in (1, -1):
        raise SimError(
            f"wgmma imm-scale-a/b must be -1 or 1, got {scale_a}/{scale_b}")
    a_is_regs = isinstance(a_op, VectorOperand)
    if a_is_regs:
        # The register-A form has no imm-trans-a (A fragments are fixed);
        # imm-trans-b still selects B's storage major-ness.
        trans_a, trans_b = 0, _imm(3, 0)
    else:
        trans_a, trans_b = _imm(3, 0), _imm(4, 0)
    # Transpose immediates exist only for the 16-bit shapes; tf32 and
    # fp8 wgmma always read the canonical major-ness of their storage.
    if (a_elem, k) != (2, 16) and (trans_a or trans_b):
        raise SimError(
            "only 16-bit wgmma shapes take imm-trans-a/b operands")
    if trans_a not in (0, 1) or trans_b not in (0, 1):
        raise SimError(
            f"wgmma imm-trans-a/b must be 0 or 1, got {trans_a}/{trans_b}")

    def _desc(op, what: str):
        if not isinstance(op, RegisterOperand):
            raise SimError(f"wgmma {what} must be a .b64 descriptor register")
        # Descriptors are warpgroup-uniform (.aligned); lane 0's value is
        # the canonical read (an uninitialized descriptor raises
        # ReadBeforeWriteError, which is the point).
        return gmma.decode_descriptor(eng.read_reg(warp, tok, 0, op.name))

    b_desc = _desc(ops_[2], "B descriptor")
    # trans=0 -> K-major storage: the non-K dim is the descriptor's row
    # (n for B); trans=1 -> MN-major: k is the row.
    b_read = _wgmma_desc_reader(eng, warp, tok, b_desc, a_elem,
                                mn=bool(trans_b))

    row0 = 16 * (warp.wid % 4)
    f32_fmt = _fmt(ScalarType.from_ptx("f32"))
    a_fmt = _fmt(ScalarType.from_ptx(a_kind))

    A: dict[tuple[int, int], int] = {}
    if a_is_regs:
        for lane in range(32):
            for r, e, lrow, col in gmma.a_coords(a_elem, k, lane):
                val = int(eng.read_reg(warp, tok, lane,
                                       a_op.elements[r].name))
                A[(row0 + lrow, col)] = \
                    (val >> (e * a_elem * 8)) & ((1 << (a_elem * 8)) - 1)
    else:
        a_desc = _desc(a_op, "A descriptor")
        a_read = _wgmma_desc_reader(eng, warp, tok, a_desc, a_elem,
                                    mn=bool(trans_a))
        for lrow in range(16):
            for col in range(k):
                A[(row0 + lrow, col)] = a_read(row0 + lrow, col)
    B: dict[tuple[int, int], int] = {}
    for kk in range(k):
        for col in range(n):
            if trans_b:
                # MN-major: canonical rows are k, cols are n.
                B[(kk, col)] = b_read(kk, col)
            else:
                # K-major: canonical rows are n, cols are k.
                B[(kk, col)] = b_read(col, kk)

    # Widen once to f32 (accumulation is performed in at least single
    # precision per the spec); scale-a/b flip the sign bit, which is exact
    # for every input encoding including zeros and NaNs.
    A32 = {key: _widen(bits, a_fmt, f32_fmt) ^ (0x80000000 if scale_a < 0
           else 0) for key, bits in A.items()}
    B32 = {key: _widen(bits, a_fmt, f32_fmt) ^ (0x80000000 if scale_b < 0
           else 0) for key, bits in B.items()}

    results: dict[int, list] = {}
    for lane in range(32):
        writes: list[tuple[str, int, int]] = []
        if d_kind == "f32":
            for i, lrow, col in gmma.d_coords_f32(n, lane):
                reg = d_vec.elements[i].name
                rows = row0 + lrow
                acc = None
                if scale_d:
                    acc = _widen(_wgmma_old_d(eng, warp, tok, lane, reg),
                                 f32_fmt, f32_fmt)
                for kk in range(k):
                    prod = sf.mul(f32_fmt, A32[(rows, kk)], B32[(kk, col)],
                                  sf.RNE)
                    acc = prod if acc is None else sf.add(f32_fmt, acc, prod,
                                                          sf.RNE)
                writes.append((reg, acc if acc is not None else 0, 32))
        else:
            f16_fmt = _fmt(ScalarType.from_ptx("f16"))
            for i, lrow, col0 in gmma.d_coords_f16(n, lane):
                reg = d_vec.elements[i].name
                rows = row0 + lrow
                packed = 0
                for half, col in enumerate((col0, col0 + 1)):
                    acc = None
                    if scale_d:
                        raw = _wgmma_old_d(eng, warp, tok, lane, reg)
                        old = (raw >> (16 * (col & 1))) & 0xFFFF
                        acc = _widen(old, f16_fmt, f32_fmt)
                    for kk in range(k):
                        prod = sf.mul(f32_fmt, A32[(rows, kk)],
                                      B32[(kk, col)], sf.RNE)
                        acc = prod if acc is None else sf.add(f32_fmt, acc,
                                                              prod, sf.RNE)
                    val = sf.cvt_ff(f32_fmt, f16_fmt,
                                    acc if acc is not None else 0, sf.RNE)
                    packed |= val << (16 * half)
                writes.append((reg, packed, 32))
        results[lane] = writes

    if eng.strict_async:
        merged = dict(warp.wg_open)
        for lane, writes in results.items():
            merged[lane] = merged.get(lane, []) + writes
        warp.wg_open = merged
    else:
        eng._land_wgmma_group(warp, tok, results)


# ---------------------------------------------------------------------------
# tcgen05 — Blackwell Tensor Memory (PTX ISA §9.7.18), M5
#
# The arena itself lives in :class:`pyptx.sim.state.TmemState` (one per CTA,
# 128 lanes x 512 columns x 32-bit).  Async completion model (§9.7.18.6):
#
# * ``tcgen05.mma`` computes its result eagerly but keeps it in a pending
#   rectangle; ``tcgen05.commit`` lands pending rectangles into the arena
#   and *defers* its mbarrier arrive (the async unit performs the arrive
#   later — the probes poll a phase parity before that arrive lands and
#   rely on it not blocking).  Deferred arrives flush where landing is
#   needed or unobservable: a parking mbarrier wait, an mbarrier.init,
#   and the pre-deadlock check (engine._flush_deferred_arrives).
# * ``tcgen05.ld``/``tcgen05.st`` land eagerly; ``wait::ld``/``wait::st``
#   are accepted no-ops (the probes read destinations without waiting).
# * fences order nothing (sequential execution).
#
# A TMEM address is a 32-bit value: bits 31-16 lane field, bits 15-0 column.
# A thread of warp ``w`` accesses effective lane ``(lane_field & ~31) | laneid``
# (the lane field's low five bits are ignored); the §9.7.18.8.1 access
# restriction is *not* enforced — the probes' all-thread ld_only kernel
# relies on hardware leniency.

_TCGEN05_KIND_K = {"f16": 16, "tf32": 8}
_UMMA_AB_ELEM = {0: 2, 1: 2, 2: 4}      # idesc A/B format code -> byte width
_UMMA_SF_NAME = {0: "f16", 1: "bf16", 2: "tf32"}


def _tmem(eng, what: str) -> TmemState:
    tmem = eng.cta.tmem
    if tmem is None:
        raise SimError(
            f"{what} used before any tcgen05.alloc — the CTA has no "
            f"tensor memory arena")
    return tmem


def _taddr_value(eng, warp, tok, lane, op) -> int:
    """Resolve a 32-bit TMEM address operand (register [+ constant])."""
    if isinstance(op, RegisterOperand):
        return eng.read_reg(warp, tok, lane, op.name) & 0xFFFFFFFF
    if isinstance(op, AddressOperand):
        if not op.base.startswith("%"):
            raise SimError(
                f"TMEM address operand {op!r} must come from a register")
        val = eng.read_reg(warp, tok, lane, op.base) & 0xFFFFFFFF
        if op.offset is not None:
            try:
                val = (val + int(op.offset, 0)) & 0xFFFFFFFF
            except ValueError:
                raise SimError(
                    f"TMEM address operand {op!r} has a non-constant offset")
        return val
    if isinstance(op, ImmediateOperand):
        return int(op.text, 0) & 0xFFFFFFFF
    raise SimError(f"cannot resolve TMEM address operand {op!r}")


def _tmem_eff_lane(taddr: int, lane: int) -> int:
    """The effective TMEM lane a thread touches: the derived .32x32b rule
    (pyptx-sim.md §12.6) — ``(taddr.lane & ~0x1F) | laneid``.  The lane
    field's low 5 bits are ignored, so probes may encode either the warp
    chunk (``(tid << 16) & 0x600000``) or a bare laneid
    (``(lane << 16) & 0x1F0000``)."""
    return (((taddr >> 16) & 0x7F) & ~0x1F) | (lane & 0x1F)


def _reject_pending(eng, warp, tok, ins, tmem, lane_lo: int, lane_hi: int,
                    col_lo: int, col_hi: int) -> None:
    """Refuse to touch cells covered by an uncommitted mma result."""
    for l0, c0, m, n, _vals in tmem.mma_pending:
        if l0 < lane_hi and lane_lo < l0 + m and c0 < col_hi and col_lo < c0 + n:
            raise SimError(
                f"{ins.opcode} {ins.modifiers}: TMEM range (lanes "
                f"{lane_lo}..{lane_hi}, columns {col_lo}..{col_hi}) overlaps "
                f"an uncommitted tcgen05.mma result — commit (and observe "
                f"the mbarrier) first")


def _count_of(eng, warp, tok, op, what: str) -> int:
    if isinstance(op, ImmediateOperand):
        return int(op.text, 0)
    if isinstance(op, RegisterOperand):
        return eng.read_reg(warp, tok, 0, op.name) & 0xFFFFFFFF
    raise SimError(f"tcgen05 {what} must be an immediate or register")


def _tcgen05_alloc(eng, warp, tok, ins, active, mods) -> None:
    ops_ = list(ins.operands)
    if len(ops_) != 2 or not isinstance(ops_[0], AddressOperand):
        raise SimError("tcgen05.alloc takes [tmem_addr-slot], ncols")
    if "cta_group::2" in mods:
        raise UnsupportedPTXError(ins.opcode, ins.modifiers, tier="M5")
    slot_addrs = {eng.effective_addr(warp, tok, lane, ops_[0])
                  for lane in _lanes(active)}
    if len(slot_addrs) != 1:
        raise SimError(
            "tcgen05.alloc result slot must be warp-uniform "
            "(.sync.aligned), got divergent addresses")
    ncols = _count_of(eng, warp, tok, ops_[1], "alloc ncols")
    tmem = eng.cta.tmem
    if tmem is None:
        tmem = eng.cta.tmem = TmemState()
    base_col = tmem.alloc(ncols, warp.wid)
    slot_win = eng.mem.to_window("shared", slot_addrs.pop())
    eng.mem.check(slot_win, 4, "shared")
    eng.mem.write_bytes(slot_win,
                        (base_col & 0xFFFFFFFF).to_bytes(4, "little"),
                        "shared")


def _tcgen05_dealloc(eng, warp, tok, ins, active, mods) -> None:
    ops_ = list(ins.operands)
    if len(ops_) != 2 or not isinstance(ops_[0], RegisterOperand):
        raise SimError("tcgen05.dealloc takes a taddr register, ncols")
    if "cta_group::2" in mods:
        raise UnsupportedPTXError(ins.opcode, ins.modifiers, tier="M5")
    taddrs = {eng.read_reg(warp, tok, lane, ops_[0].name) & 0xFFFFFFFF
              for lane in _lanes(active)}
    if len(taddrs) != 1:
        raise SimError("tcgen05.dealloc taddr must be warp-uniform")
    ncols = _count_of(eng, warp, tok, ops_[1], "dealloc ncols")
    tmem = _tmem(eng, "tcgen05.dealloc")
    taddr = taddrs.pop()
    _reject_pending(eng, warp, tok, ins, tmem, 0, tmem.LANES, 0, tmem.COLS)
    tmem.dealloc(taddr, ncols)


def _tcgen05_relinquish(eng, warp, tok, ins, active, mods) -> None:
    if "cta_group::2" in mods:
        raise UnsupportedPTXError(ins.opcode, ins.modifiers, tier="M5")
    _tmem(eng, "tcgen05.relinquish_alloc_permit").permit = False


def _tcgen05_commit(eng, warp, tok, ins, active, mods) -> None:
    """Land pending mma results; defer the mbarrier arrive (async unit)."""
    if "cta_group::2" in mods:
        raise UnsupportedPTXError(ins.opcode, ins.modifiers, tier="M5")
    tmem = _tmem(eng, "tcgen05.commit")
    while tmem.mma_pending:
        l0, c0, m, n, vals = tmem.mma_pending.pop(0)
        for (lm, ln), v in vals.items():
            tmem.write_word(l0 + lm, c0 + ln, v)
    ops_ = list(ins.operands)
    if not ops_ or not isinstance(ops_[0], AddressOperand):
        raise SimError("tcgen05.commit needs an [mbarrier] operand")
    for lane in _lanes(active):
        addr = eng.effective_addr(warp, tok, lane, ops_[0])
        eng.cta.deferred_arrives.append((eng.mem.to_window("shared", addr), 1))


def _tcgen05_shape_count(mods, what: str) -> tuple[str, int]:
    shape = next((m for m in mods
                  if re.fullmatch(r"\d+x\d+b", m)), None)
    if shape != "32x32b":
        raise UnsupportedPTXError("tcgen05", [what, shape or "?"], tier="M5")
    xm = next((m for m in mods if re.fullmatch(r"x\d+", m)), None)
    if xm is None:
        raise SimError(f"tcgen05.{what} without an .x<count>: {mods}")
    return shape, int(xm[1:])


def _tcgen05_ld(eng, warp, tok, ins, active, mods) -> None:
    shape, count = _tcgen05_shape_count(mods, "ld")
    ops_ = list(ins.operands)
    if len(ops_) != 2 or not isinstance(ops_[0], VectorOperand) \
            or not isinstance(ops_[1], AddressOperand):
        raise SimError(f"unexpected tcgen05.ld operands: {ins.modifiers}")
    dst = ops_[0]
    if len(dst.elements) != count:
        raise SimError(f"tcgen05.ld .x{count} needs {count} destination "
                       f"registers, got {len(dst.elements)}")
    # taddr is warp-uniform (spec); lane 0's value is the canonical read.
    # taddr is warp-uniform (spec); lane 0's value is the canonical read.
    taddr = _taddr_value(eng, warp, tok, 0, ops_[1])
    col0 = taddr & 0xFFFF
    tmem = _tmem(eng, "tcgen05.ld")
    _reject_pending(eng, warp, tok, ins, tmem, warp.wid * 32,
                    warp.wid * 32 + 32, col0, col0 + count)
    # Eager landing: hardware's tcgen05.ld is async (dest visible at
    # wait::ld), but the probes read destinations without waiting and rely
    # on the load having completed — the sim models the load as
    # synchronous and treats wait::ld as a no-op (pyptx-sim.md §12.6).
    for lane in _lanes(active):
        eff = _tmem_eff_lane(taddr, lane)
        for i in range(count):
            eng.write_reg(warp, tok, lane, dst.elements[i].name,
                          tmem.word(eff, col0 + i), 32)


def _tcgen05_st(eng, warp, tok, ins, active, mods) -> None:
    shape, count = _tcgen05_shape_count(mods, "st")
    ops_ = list(ins.operands)
    if len(ops_) != 2 or not isinstance(ops_[1], VectorOperand) \
            or not isinstance(ops_[0], AddressOperand):
        raise SimError(f"unexpected tcgen05.st operands: {ins.modifiers}")
    src = ops_[1]
    if len(src.elements) != count:
        raise SimError(f"tcgen05.st .x{count} needs {count} source "
                       f"registers, got {len(src.elements)}")
    taddr = _taddr_value(eng, warp, tok, 0, ops_[0])
    col0 = taddr & 0xFFFF
    tmem = _tmem(eng, "tcgen05.st")
    _reject_pending(eng, warp, tok, ins, tmem, warp.wid * 32,
                    warp.wid * 32 + 32, col0, col0 + count)
    for lane in _lanes(active):
        eff = _tmem_eff_lane(taddr, lane)
        for i in range(count):
            val = eng.read_reg(warp, tok, lane, src.elements[i].name)
            tmem.write_word(eff, col0 + i, val & 0xFFFFFFFF)


def _tcgen05_shift(eng, warp, tok, ins, active, mods) -> None:
    """Shift the 32-byte column segment down one lane within the 32-lane
    window the address selects (documented stand-in, pyptx-sim.md §12.6):
    the PTX text fixes neither the per-instruction column scope nor the
    direction; the public references agree on one 32-byte segment per
    instruction, and we take ``.down`` literally — row L receives row
    L-1's value and the window's first row keeps its own."""
    if "cta_group::2" in mods:
        raise UnsupportedPTXError(ins.opcode, ins.modifiers, tier="M5")
    ops_ = list(ins.operands)
    if len(ops_) != 1 or not isinstance(ops_[0], AddressOperand):
        raise SimError("tcgen05.shift takes [taddr]")
    # Single-thread semantics: identical re-issues dedup to one shift.
    issues = sorted({_taddr_value(eng, warp, tok, lane, ops_[0])
                     for lane in _lanes(active)})
    tmem = _tmem(eng, "tcgen05.shift")
    for taddr in issues:
        lo = ((taddr >> 16) & 0x7F) & ~0x1F
        col0 = (taddr & 0xFFFF) & ~0x7
        hi = lo + 32
        _reject_pending(eng, warp, tok, ins, tmem, lo, hi, col0, col0 + 8)
        for lane in range(hi - 1, lo, -1):
            for col in range(col0, col0 + 8):
                tmem.write_word(lane, col, tmem.word(lane - 1, col))


def _tcgen05_mma(eng, warp, tok, ins, active, mods) -> None:
    kind = next((m.split("::")[1] for m in mods if m.startswith("kind::")),
                None)
    if kind not in _TCGEN05_KIND_K:
        raise UnsupportedPTXError(ins.opcode, ins.modifiers, tier="M5")
    if ("cta_group::2" in mods or "sp" in mods or "ashift" in mods
            or any(m.startswith("collector") or m.startswith("block_scale")
                   for m in mods)):
        raise UnsupportedPTXError(ins.opcode, ins.modifiers, tier="M5")
    ops_ = list(ins.operands)
    if len(ops_) < 4:
        raise SimError(f"tcgen05.mma needs [d], a, b, idesc: {ins.modifiers}")
    d_op, a_op, b_op, idesc_op = ops_[0], ops_[1], ops_[2], ops_[3]
    if not isinstance(d_op, AddressOperand):
        raise SimError(f"tcgen05.mma D must be a [tmem] address, got {d_op!r}")
    if not isinstance(idesc_op, RegisterOperand):
        raise SimError(f"tcgen05.mma idesc must be a .b32 register")

    # Trailing operands: {disable-output-lane} mask words, enable-input-d
    # predicate, optional scale-input-d immediate.
    mask_words: list[RegisterOperand] = []
    pred_op = None
    scale_input_d = 0
    for op in ops_[4:]:
        if isinstance(op, VectorOperand):
            mask_words = list(op.elements)
        elif isinstance(op, RegisterOperand) and pred_op is None:
            pred_op = op
        elif isinstance(op, ImmediateOperand):
            scale_input_d = int(op.text, 0)
    if pred_op is None:
        raise SimError("tcgen05.mma needs an enable-input-d predicate")
    if not 0 <= scale_input_d <= 15:
        raise SimError(f"scale-input-d must be in [0, 15], got {scale_input_d}")

    k = _TCGEN05_KIND_K[kind]
    tmem = _tmem(eng, "tcgen05.mma")

    # Single-thread semantics: dedup identical issues across active lanes.
    seen = set()
    for lane in _lanes(active):
        d_taddr = _taddr_value(eng, warp, tok, lane, d_op)
        if isinstance(a_op, AddressOperand):
            a_bits = _taddr_value(eng, warp, tok, lane, a_op)
        elif isinstance(a_op, RegisterOperand):
            a_bits = eng.read_reg(warp, tok, lane, a_op.name)
        else:
            raise SimError(f"tcgen05.mma A must be a descriptor register or "
                           f"[tmem], got {a_op!r}")
        if not isinstance(b_op, RegisterOperand):
            raise SimError(f"tcgen05.mma B must be a descriptor register, "
                           f"got {b_op!r}")
        b_bits = eng.read_reg(warp, tok, lane, b_op.name)
        idesc = eng.read_reg(warp, tok, lane, idesc_op.name) & 0xFFFFFFFF
        enable = eng.read_reg(warp, tok, lane, pred_op.name) & 1
        mask_bits = 0
        for wi, wreg in enumerate(mask_words[:4]):
            mask_bits |= (eng.read_reg(warp, tok, lane, wreg.name)
                          & 0xFFFFFFFF) << (32 * wi)
        key = (d_taddr, a_bits, b_bits, idesc, enable, mask_bits,
               scale_input_d)
        if key in seen:
            continue
        seen.add(key)
        _tcgen05_mma_once(eng, warp, tok, ins, tmem, kind, k, a_op, d_taddr,
                          a_bits, b_bits, idesc, enable, mask_bits,
                          scale_input_d)


def _tcgen05_mma_once(eng, warp, tok, ins, tmem, kind, k, a_op, d_taddr,
                      a_bits, b_bits, idesc, enable, mask_bits,
                      scale_input_d) -> None:
    c_fmt = (idesc >> 4) & 0x7
    if c_fmt != 1:
        raise SimError(
            f"tcgen05.mma C format code {c_fmt} is not f32 — only the "
            f"f32-D path is modeled")
    a_code, b_code = (idesc >> 7) & 0x7, (idesc >> 10) & 0x7
    if a_code != b_code:
        raise SimError(
            f"tcgen05.mma A/B format codes differ: {a_code}/{b_code}")
    if a_code not in _UMMA_AB_ELEM:
        raise UnsupportedPTXError(ins.opcode, ins.modifiers, tier="M5")
    a_elem = _UMMA_AB_ELEM[a_code]
    a_sf = _fmt(ScalarType.from_ptx(_UMMA_SF_NAME[a_code]))
    neg_a = (idesc >> 13) & 1
    neg_b = (idesc >> 14) & 1
    a_mn = (idesc >> 15) & 1
    b_mn = (idesc >> 16) & 1
    n = ((idesc >> 17) & 0x7F) << 3
    m = ((idesc >> 24) & 0x3F) << 4
    if m not in (64, 128, 256) or not (8 <= n <= 256 and n % 8 == 0):
        raise SimError(f"tcgen05.mma idesc decodes to M={m}, N={n}")
    if m == 256:
        # M=256 is the cta_group::2 datapath layout (two CTAs' arenas).
        raise UnsupportedPTXError(ins.opcode, ins.modifiers, tier="M5")

    d_lane0 = (d_taddr >> 16) & 0x7F
    d_col0 = d_taddr & 0xFFFF
    if d_lane0 + m > tmem.LANES or d_col0 + n > tmem.COLS:
        raise SimError(
            f"tcgen05.mma D tile (lanes {d_lane0}..{d_lane0 + m}, columns "
            f"{d_col0}..{d_col0 + n}) does not fit the TMEM arena")

    f32_fmt = _fmt(ScalarType.from_ptx("f32"))

    def widen(bits: int) -> int:
        return _widen(bits, a_sf, f32_fmt)

    # -- A source -------------------------------------------------------
    if isinstance(a_op, AddressOperand):
        # A lives in TMEM: MxK with elements packed two-per-word for
        # 16-bit types (element k in word column a_col0 + k//2, half k%2;
        # PTX packs the low half first).  4-byte types take one column.
        a_taddr = a_bits
        a_col0 = a_taddr & 0xFFFF
        a_lane0 = (a_taddr >> 16) & 0x7F
        if a_lane0 + m > tmem.LANES or a_col0 + (k >> 1 if a_elem == 2 else k) > tmem.COLS:
            raise SimError("tcgen05.mma A tile does not fit the TMEM arena")
        a_words = {}
        for mi in range(m):
            for kk in range(k):
                if a_elem == 2:
                    word = tmem.word(a_lane0 + mi, a_col0 + (kk >> 1))
                    a_words[(mi, kk)] = (word >> (16 * (kk & 1))) & 0xFFFF
                else:
                    a_words[(mi, kk)] = tmem.word(a_lane0 + mi, a_col0 + kk)
    else:
        a_desc = gmma.decode_umma_desc(a_bits)
        a_reader = _wgmma_desc_reader(eng, warp, tok, a_desc, a_elem,
                                      mn=bool(a_mn))
        a_words = {}
        for mi in range(m):
            for kk in range(k):
                # K-major: canonical rows are M; MN-major: rows are K.
                a_words[(mi, kk)] = (a_reader(mi, kk) if not a_mn
                                     else a_reader(kk, mi))

    b_desc = gmma.decode_umma_desc(b_bits)
    b_reader = _wgmma_desc_reader(eng, warp, tok, b_desc, a_elem,
                                  mn=bool(b_mn))
    b_words = {}
    for kk in range(k):
        for ni in range(n):
            # K-major: canonical rows are N, cols are K (same convention
            # as the wgmma model); MN-major: rows are K, cols are N.
            b_words[(kk, ni)] = (b_reader(ni, kk) if not b_mn
                                 else b_reader(kk, ni))

    a32 = {key: widen(bits) ^ (0x80000000 if neg_a else 0)
           for key, bits in a_words.items()}
    b32 = {key: widen(bits) ^ (0x80000000 if neg_b else 0)
           for key, bits in b_words.items()}
    # 2^-scale_input_d as an exact power-of-two f32 constant.
    dscale = (127 - scale_input_d) << 23

    def old_d(lane: int, col: int) -> int:
        for l0, c0, mm, nn, vals in reversed(tmem.mma_pending):
            if l0 <= lane < l0 + mm and c0 <= col < c0 + nn:
                return vals[(lane - l0, col - c0)]
        return tmem.word(lane, col)

    values: dict[tuple[int, int], int] = {}
    for mi in range(m):
        lane = d_lane0 + mi
        if (mask_bits >> (lane % 128)) & 1:
            continue  # disable-output-lane
        for ni in range(n):
            acc = None
            for kk in range(k):
                prod = sf.mul(f32_fmt, a32[(mi, kk)], b32[(kk, ni)], sf.RNE)
                acc = prod if acc is None else sf.add(f32_fmt, acc, prod,
                                                      sf.RNE)
            if enable:
                scaled = old_d(lane, d_col0 + ni)
                if scale_input_d:
                    scaled = sf.mul(f32_fmt, scaled, dscale, sf.RNE)
                acc = scaled if acc is None else sf.add(f32_fmt, acc, scaled,
                                                        sf.RNE)
            values[(mi, ni)] = acc if acc is not None else 0
    tmem.mma_pending.append((d_lane0, d_col0, m, n, values))


def _op_tcgen05(eng, warp, tok, ins, active):
    mods = [m.lstrip(".") for m in ins.modifiers]
    if any(m.startswith("fence") for m in mods):
        return  # sequential execution: nothing to order
    if "wait::ld" in mods or "wait::st" in mods:
        return  # ld/st landed eagerly; the waits are accepted no-ops
    for sub, handler in (
        ("alloc", _tcgen05_alloc),
        ("dealloc", _tcgen05_dealloc),
        ("relinquish_alloc_permit", _tcgen05_relinquish),
        ("commit", _tcgen05_commit),
        ("ld", _tcgen05_ld),
        ("st", _tcgen05_st),
        ("shift", _tcgen05_shift),
        ("mma", _tcgen05_mma),
    ):
        if sub in mods:
            handler(eng, warp, tok, ins, active, mods)
            return
    if "cp" in mods:
        raise UnsupportedPTXError(ins.opcode, ins.modifiers, tier="M5")
    raise SimError(f"unsupported tcgen05 form: {ins.opcode} {ins.modifiers}")


HANDLERS.update({
    "cp": _op_cp,
    "mbarrier": _op_mbarrier,
    "wgmma": _op_wgmma,
    "tcgen05": _op_tcgen05,
    "setmaxnreg": _noop_op,
    "fence": _noop_op, "membar": _noop_op,
    "nanosleep": _noop_op, "griddepcontrol": _noop_op,
})


HANDLERS.update({
    "mov": _op_mov, "cvt": _op_cvt, "cvta": _op_cvta,
    "ld": _op_ld, "st": _op_st,
    "add": _op_add, "sub": _op_sub,
    "mul": _op_mul, "mad": _op_mad, "fma": _op_fma,
    "not": _op_not, "shl": _op_shl, "shr": _op_shr,
    "setp": _op_setp, "selp": _op_selp,
    "min": _op_min, "max": _op_max, "abs": _op_abs, "neg": _op_neg,
    "shfl": _op_shfl, "vote": _op_vote, "redux": _op_redux,
    "elect": _op_elect, "activemask": _op_activemask,
    "div": _op_div, "atom": _op_atom, "red": _op_red,
    "mma": _op_mma, "ldmatrix": _op_ldmatrix,
})
