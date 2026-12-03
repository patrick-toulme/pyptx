"""GPU tests for the NVFP4 path: block-scaled mma, packed cvt, ldmatrix.

Each test compares hardware results with a numpy reference that decodes
e2m1 / e4m3 / ue4m3 (tables from ``pyptx.codecs``). The scale
metadata layout follows PTX ISA 9.7.16.4 Figures 46-48:

- ``SF_A[i][c]`` = byte ``c`` of lane ``4*(i % 8)`` (rows 0-7) or
  ``4*(i % 8) + 1`` (rows 8-15) when ``thread-id-a=0``; threads 2/3
  when ``thread-id-a=1``;
- ``SF_B[c][j]`` = byte ``c`` of lane ``4*j + thread-id-b``;
- byte 0 (bits 0-7) of the metadata register is chunk 0.

The random-scale test gives every row and every 16-wide block its own
scale, so a swapped ``byte_id`` or ``thread_id`` fails. Unselected
lanes' metadata registers are poisoned with the ue4m3 NaN encoding, so
if the hardware reads them the result goes NaN and the test fails.
Skips gracefully on machines without a CUDA device + launch shim.
"""
from __future__ import annotations

import numpy as np
import pytest

from pyptx import kernel, ptx, reg, smem, Tile
from pyptx.codecs import (
    E2M1_VALUES,
    E4M3_VALUES,
    UE4M3_VALUES,
    encode_e2m1,
    encode_e2m1_rn,
    encode_e4m3_rn,
    encode_ue4m3,
)
from pyptx.emitter import emit
from pyptx.types import b8, b16, b32, b64, e2m1, e2m1x2, e4m3, e4m3x2, f16x2, f32, ue4m3, u32

# ---------------------------------------------------------------------------
# Host-side codec: tables + encoders come from pyptx.codecs, shared with
# examples/blackwell/nvfp4_gemm.py. numpy views for table-indexed refs.
# ---------------------------------------------------------------------------

E2M1 = np.asarray(E2M1_VALUES)
E4M3 = np.asarray(E4M3_VALUES)
UE4M3 = np.asarray(UE4M3_VALUES)
enc_e2m1 = encode_e2m1
enc_ue4m3 = encode_ue4m3
enc_e2m1_rn = encode_e2m1_rn
enc_e4m3_rn = encode_e4m3_rn


def _f16_bits(v: float) -> int:
    return int(np.array([v], np.float16).view(np.uint16)[0])


# ---------------------------------------------------------------------------
# Fragment / metadata layouts (PTX ISA 9.7.16.5.11, 9.7.16.5.10, 9.7.16.4)
# ---------------------------------------------------------------------------

def _lane_geo(lane: int) -> tuple[int, int]:
    """(groupID, threadID_in_group) for a lane."""
    return lane >> 2, lane & 3


def pack_a_fragments_e2m1(A_enc: np.ndarray) -> np.ndarray:
    """A (16, 64) of e2m1 codes -> (32, 4) u32 fragment regs.

    m16n8k64 .e2m1: four .b32 registers, eight e2m1 each (low to high).
    row = groupID for i in 0-7 / 16-23, groupID+8 for 8-15 / 24-31;
    col = tg*8 + (i & 7) for i < 16, + 32 for i >= 16.
    """
    out = np.zeros((32, 4), np.uint32)
    for lane in range(32):
        q, tg = _lane_geo(lane)
        for i in range(32):
            if i < 8:
                row, col = q, tg * 8 + i
            elif i < 16:
                row, col = q + 8, tg * 8 + (i - 8)
            elif i < 24:
                row, col = q, 32 + tg * 8 + (i - 16)
            else:
                row, col = q + 8, 32 + tg * 8 + (i - 24)
            out[lane, i // 8] |= np.uint32(int(A_enc[row, col]) << (4 * (i % 8)))
    return out


def pack_b_fragments_e2m1(B_enc: np.ndarray) -> np.ndarray:
    """B (64, 8) of e2m1 codes -> (32, 2) u32 fragment regs.

    row = tg*8 + (i & 7) for i < 8, + 32 for i >= 8; col = groupID.
    """
    out = np.zeros((32, 2), np.uint32)
    for lane in range(32):
        q, tg = _lane_geo(lane)
        for i in range(16):
            row = tg * 8 + (i & 7) + (32 if i >= 8 else 0)
            out[lane, i // 8] |= np.uint32(int(B_enc[row, q]) << (4 * (i % 8)))
    return out


def pack_a_fragments_e4m3(A_enc: np.ndarray) -> np.ndarray:
    """A (16, 32) of e4m3 codes -> (32, 4) u32 regs (m16n8k32, 4/byte).

    row = groupID for i in 0-3 / 8-11, groupID+8 for 4-7 / 12-15;
    col = tg*4 + (i & 3) for i < 8, + 16 for i >= 8.
    """
    out = np.zeros((32, 4), np.uint32)
    for lane in range(32):
        q, tg = _lane_geo(lane)
        for i in range(16):
            row = q if (i < 4) or (8 <= i < 12) else q + 8
            col = tg * 4 + (i & 3) + (16 if i >= 8 else 0)
            out[lane, i // 4] |= np.uint32(int(A_enc[row, col]) << (8 * (i % 4)))
    return out


def pack_b_fragments_e4m3(B_enc: np.ndarray) -> np.ndarray:
    """B (32, 8) of e4m3 codes -> (32, 2) u32 regs.

    row = tg*4 + (i & 3) for i < 4, + 16 for i >= 4; col = groupID.
    """
    out = np.zeros((32, 2), np.uint32)
    for lane in range(32):
        q, tg = _lane_geo(lane)
        for i in range(8):
            row = tg * 4 + (i & 3) + (16 if i >= 4 else 0)
            out[lane, i // 4] |= np.uint32(int(B_enc[row, q]) << (8 * (i % 4)))
    return out


def pack_c_fragments(C: np.ndarray) -> np.ndarray:
    """C/D (16, 8) f32 -> (32, 4) per-lane accumulator regs.

    row = groupID for i < 2, groupID+8 for i >= 2; col = tg*2 + (i & 1).
    """
    out = np.zeros((32, 4), np.float32)
    for lane in range(32):
        q, tg = _lane_geo(lane)
        for i in range(4):
            row = q + (8 if i >= 2 else 0)
            out[lane, i] = C[row, tg * 2 + (i & 1)]
    return out


def unpack_d_fragments(d_frag: np.ndarray) -> np.ndarray:
    """Inverse of pack_c_fragments: (32, 4) per-lane regs -> (16, 8)."""
    D = np.zeros((16, 8), np.float64)
    for lane in range(32):
        q, tg = _lane_geo(lane)
        for i in range(4):
            row = q + (8 if i >= 2 else 0)
            D[row, tg * 2 + (i & 1)] = d_frag[lane, i]
    return D


_NAN_META = np.uint32(0x7F7F7F7F)  # ue4m3 NaN in all four bytes


def pack_scale_metadata(SFA: np.ndarray, SFB: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """scale_A (16, 4) / scale_B (4, 8) values -> per-lane .b32 registers.

    Figures 46-48 with thread-id-a=0, thread-id-b=3: lane 4q+0 holds row
    q's four chunk scales, lane 4q+1 row q+8's, and lane 4j+3 column j's.
    Unselected lanes get the NaN encoding so that a wrong selector shows
    up as NaN instead of silently passing.
    """
    sfa = np.full(32, _NAN_META, np.uint32)
    sfb = np.full(32, _NAN_META, np.uint32)
    for lane in range(32):
        q, tg = _lane_geo(lane)
        if tg < 2:  # thread-id-a = 0: threads 0/1 carry rows q / q+8
            row = q + 8 * tg
            b = [enc_ue4m3(SFA[row, c]) for c in range(4)]
            sfa[lane] = np.uint32(b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24)
        if tg == 3:  # thread-id-b = 3: thread 3 carries column q
            b = [enc_ue4m3(SFB[c, q]) for c in range(4)]
            sfb[lane] = np.uint32(b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24)
    return sfa, sfb


# ---------------------------------------------------------------------------
# Reference (fp64, decoded by table)
# ---------------------------------------------------------------------------

def ref_block_scaled_mma(A_enc, B_enc, SFA, SFB, C) -> np.ndarray:
    """D = (A * scale_A) . (B * scale_B) + C for the mxf4nvf4 4X shape."""
    A = E2M1[A_enc].astype(np.float64)
    B = E2M1[B_enc].astype(np.float64)
    D = np.array(C, np.float64)
    for c in range(4):  # K = 64 -> four 16-wide chunks
        A_blk = A[:, 16 * c:16 * c + 16] * SFA[:, c:c + 1]
        B_blk = B[16 * c:16 * c + 16, :] * SFB[c:c + 1, :]
        D += A_blk @ B_blk
    return D


def ref_fp8_mma(A_enc, B_enc, C) -> np.ndarray:
    """D = A @ B + C for m16n8k32 with e4m3 operands."""
    A = E4M3[A_enc].astype(np.float64)
    B = E4M3[B_enc].astype(np.float64)
    return np.array(C, np.float64) + A @ B


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------

def _load_param_ptrs(names: tuple[str, ...]) -> dict:
    """Declare b64 pointers and pull each kernel param's address."""
    ptrs = {}
    for n in names:
        p = reg.scalar(b64)
        ptx.inst.ld.param.u64(p, ptx.addr(n))
        ptx.inst.cvta.to.global_.u64(p, p)
        ptrs[n] = p
    return ptrs


@kernel(
    in_specs=(Tile(32, 4, u32), Tile(32, 2, u32), Tile(32, u32), Tile(32, u32), Tile(32, 4, f32)),
    out_specs=(Tile(32, 4, f32),),
    grid=(1, 1, 1),
    block=(32, 1, 1),
    arch="sm_120a",
)
def nvfp4_mma_kernel(a_frag, b_frag, scale_a, scale_b, c_frag, d_out):
    """Single warp: per-lane fragments from global, one mxf4nvf4 4X mma."""
    ptrs = _load_param_ptrs(("a_frag", "b_frag", "scale_a", "scale_b", "c_frag", "d_out"))
    lane = reg.scalar(u32)
    ptx.inst.mov.u32(lane, ptx.special.laneid())
    off16 = reg.scalar(b64)
    off8 = reg.scalar(b64)
    off4 = reg.scalar(b64)
    ptx.inst.mul.wide.u32(off16, lane, 16)
    ptx.inst.mul.wide.u32(off8, lane, 8)
    ptx.inst.mul.wide.u32(off4, lane, 4)
    ptx.inst.add.s64(ptrs["a_frag"], ptrs["a_frag"], off16)
    ptx.inst.add.s64(ptrs["b_frag"], ptrs["b_frag"], off8)
    ptx.inst.add.s64(ptrs["scale_a"], ptrs["scale_a"], off4)
    ptx.inst.add.s64(ptrs["scale_b"], ptrs["scale_b"], off4)
    ptx.inst.add.s64(ptrs["c_frag"], ptrs["c_frag"], off16)
    ptx.inst.add.s64(ptrs["d_out"], ptrs["d_out"], off16)

    a0, a1, a2, a3 = (reg.scalar(b32) for _ in range(4))
    b0, b1 = reg.scalar(b32), reg.scalar(b32)
    sa, sb = reg.scalar(b32), reg.scalar(b32)
    c0, c1, c2, c3 = (reg.scalar(f32) for _ in range(4))
    ptx.inst.ld.global_.v4.u32([a0, a1, a2, a3], ptx.addr(ptrs["a_frag"]))
    ptx.inst.ld.global_.v2.u32([b0, b1], ptx.addr(ptrs["b_frag"]))
    ptx.inst.ld.global_.u32(sa, ptx.addr(ptrs["scale_a"]))
    ptx.inst.ld.global_.u32(sb, ptx.addr(ptrs["scale_b"]))
    ptx.inst.ld.global_.v4.f32([c0, c1, c2, c3], ptx.addr(ptrs["c_frag"]))

    d0, d1, d2, d3 = (reg.scalar(f32) for _ in range(4))
    ptx.mma.sync_block_scale(
        kind="mxf4nvf4", scale_vec=4, dtype_scale=ue4m3,
        d=[d0, d1, d2, d3], a=[a0, a1, a2, a3], b=[b0, b1], c=[c0, c1, c2, c3],
        scale_a=sa, byte_id_a=0, thread_id_a=0,
        scale_b=sb, byte_id_b=0, thread_id_b=3,
    )
    ptx.inst.st.global_.v4.f32(ptx.addr(ptrs["d_out"]), [d0, d1, d2, d3])
    ptx.ret()


@kernel(
    in_specs=(Tile(32, 4, u32), Tile(32, 2, u32), Tile(32, 4, f32)),
    out_specs=(Tile(32, 4, f32),),
    grid=(1, 1, 1),
    block=(32, 1, 1),
    arch="sm_120a",
)
def fp8_mma_kernel(a_frag, b_frag, c_frag, d_out):
    """Single warp: mma.sync.m16n8k32 with e4m3 A/B (W8A8 form)."""
    ptrs = _load_param_ptrs(("a_frag", "b_frag", "c_frag", "d_out"))
    lane = reg.scalar(u32)
    ptx.inst.mov.u32(lane, ptx.special.laneid())
    off16 = reg.scalar(b64)
    off8 = reg.scalar(b64)
    ptx.inst.mul.wide.u32(off16, lane, 16)
    ptx.inst.mul.wide.u32(off8, lane, 8)
    ptx.inst.add.s64(ptrs["a_frag"], ptrs["a_frag"], off16)
    ptx.inst.add.s64(ptrs["b_frag"], ptrs["b_frag"], off8)
    ptx.inst.add.s64(ptrs["c_frag"], ptrs["c_frag"], off16)
    ptx.inst.add.s64(ptrs["d_out"], ptrs["d_out"], off16)

    a0, a1, a2, a3 = (reg.scalar(b32) for _ in range(4))
    b0, b1 = reg.scalar(b32), reg.scalar(b32)
    ptx.inst.ld.global_.v4.u32([a0, a1, a2, a3], ptx.addr(ptrs["a_frag"]))
    ptx.inst.ld.global_.v2.u32([b0, b1], ptx.addr(ptrs["b_frag"]))
    c0, c1, c2, c3 = (reg.scalar(f32) for _ in range(4))
    ptx.inst.ld.global_.v4.f32([c0, c1, c2, c3], ptx.addr(ptrs["c_frag"]))

    d0, d1, d2, d3 = (reg.scalar(f32) for _ in range(4))
    ptx.mma.sync(
        shape=(16, 8, 32), dtype_d=f32, dtype_a=e4m3, dtype_b=e4m3, dtype_c=f32,
        d=[d0, d1, d2, d3], a=[a0, a1, a2, a3], b=[b0, b1], c=[c0, c1, c2, c3],
    )
    ptx.inst.st.global_.v4.f32(ptx.addr(ptrs["d_out"]), [d0, d1, d2, d3])
    ptx.ret()


@kernel(
    in_specs=(Tile("N", 2, f32),),
    out_specs=(Tile("N", 2, u32),),
    grid=lambda N: (N // 64, 1, 1),
    block=(64, 1, 1),
    arch="sm_120a",
)
def cvt_sweep_kernel(pairs, out):
    """Per thread: pack two f32 into e2m1x2 (.b8) and e4m3x2 (.b16), then
    expand both back to f16 pairs. PTX puts the first source (hi=) in the
    upper half, so the expansion's low f16 is the lo= input."""
    ptrs = _load_param_ptrs(("pairs", "out"))
    tid = reg.scalar(u32)
    ctaid = reg.scalar(u32)
    ptx.inst.mov.u32(tid, ptx.special.tid.x())
    ptx.inst.mov.u32(ctaid, ptx.special.ctaid.x())
    gtid = reg.scalar(u32)
    ptx.inst.mad.lo.u32(gtid, ctaid, 64, tid)
    off8 = reg.scalar(b64)
    ptx.inst.mul.wide.u32(off8, gtid, 8)
    ptx.inst.add.s64(ptrs["pairs"], ptrs["pairs"], off8)
    ptx.inst.add.s64(ptrs["out"], ptrs["out"], off8)

    va = reg.scalar(f32)
    vb = reg.scalar(f32)
    ptx.inst.ld.global_.f32(va, ptx.addr(ptrs["pairs"]))
    ptx.inst.ld.global_.f32(vb, ptx.addr(ptrs["pairs"], 4))

    p8 = reg.scalar(b8)
    p16 = reg.scalar(b16)
    ptx.cvt(e2m1x2, f32, p8, hi=va, lo=vb, rounding="rn", satfinite=True)
    ptx.cvt(e4m3x2, f32, p16, hi=va, lo=vb, rounding="rn", satfinite=True)

    e8 = reg.scalar(b32)
    e16 = reg.scalar(b32)
    ptx.cvt(f16x2, e2m1x2, e8, p8, rounding="rn")
    ptx.cvt(f16x2, e4m3x2, e16, p16, rounding="rn")
    ptx.inst.st.global_.u32(ptx.addr(ptrs["out"]), e8)
    ptx.inst.st.global_.u32(ptx.addr(ptrs["out"], 4), e16)
    ptx.ret()


@kernel(
    in_specs=(Tile(32, 4, u32), Tile(32, 2, u32), Tile(32, u32), Tile(32, u32), Tile(32, 4, f32)),
    out_specs=(Tile(32, 4, f32),),
    grid=(1, 1, 1),
    block=(32, 1, 1),
    arch="sm_120a",
)
def nvfp4_mma_smem_kernel(tile_g, b_frag, scale_a, scale_b, c_frag, d_out):
    """Same mma as nvfp4_mma_kernel but the A fragment comes from smem
    through ldmatrix.x4: the 16x64 FP4 tile is 16 rows of 32 bytes;
    lane l stages half-row l (16 bytes), then supplies the canonical
    m16n8k16-style address so ldmatrix.x4 deals the 32 half-rows into
    the exact m16n8k64 e2m1 A-fragment layout."""
    ptrs = _load_param_ptrs(("tile_g", "b_frag", "scale_a", "scale_b", "c_frag", "d_out"))
    lane = reg.scalar(u32)
    ptx.inst.mov.u32(lane, ptx.special.laneid())
    off16 = reg.scalar(b64)
    off8 = reg.scalar(b64)
    off4 = reg.scalar(b64)
    ptx.inst.mul.wide.u32(off16, lane, 16)
    ptx.inst.mul.wide.u32(off8, lane, 8)
    ptx.inst.mul.wide.u32(off4, lane, 4)
    ptx.inst.add.s64(ptrs["tile_g"], ptrs["tile_g"], off16)
    ptx.inst.add.s64(ptrs["b_frag"], ptrs["b_frag"], off8)
    ptx.inst.add.s64(ptrs["scale_a"], ptrs["scale_a"], off4)
    ptx.inst.add.s64(ptrs["scale_b"], ptrs["scale_b"], off4)
    ptx.inst.add.s64(ptrs["c_frag"], ptrs["c_frag"], off16)
    ptx.inst.add.s64(ptrs["d_out"], ptrs["d_out"], off16)

    sA = smem.alloc(b8, 512)

    # Stage the tile: lane l copies half-row l (16 bytes) into smem.
    t0, t1, t2, t3 = (reg.scalar(b32) for _ in range(4))
    ptx.inst.ld.global_.v4.u32([t0, t1, t2, t3], ptx.addr(ptrs["tile_g"]))
    dst = reg.scalar(b64)
    ptx.inst.mov.u64(dst, sA)
    ptx.inst.add.s64(dst, dst, off16)
    ptx.inst.st.shared_.v4.u32(ptx.addr(dst), [t0, t1, t2, t3])
    ptx.bar.sync(0)

    # ldmatrix.x4 address pattern — same as the canonical m16n8k16 A
    # load, because the packed 16x64 FP4 tile is byte-for-byte a 16x16
    # b16 tile (16 rows of 32 bytes). Lane 8m+s supplies the 16-byte
    # group at tile offset 32*s + 16*(m>>1) + 256*(m&1): row s,
    # k-half (m>>1), row-block (m&1). ldmatrix deals each group to the
    # four lanes of a quad, so a0..a3 match the direct u32 loads.
    s7 = reg.scalar(u32)
    ptx.inst.and_.b32(s7, lane, 7)
    m3 = reg.scalar(u32)
    ptx.inst.shr.u32(m3, lane, 3)
    par = reg.scalar(u32)
    ptx.inst.and_.b32(par, m3, 1)
    half = reg.scalar(u32)
    ptx.inst.shr.u32(half, m3, 1)
    grp = reg.scalar(u32)
    ptx.inst.shl.b32(grp, s7, 1)        # 2*s
    tmp = reg.scalar(u32)
    ptx.inst.shl.b32(tmp, par, 4)       # 16*(m & 1)
    ptx.inst.add.u32(grp, grp, tmp)
    ptx.inst.add.u32(grp, grp, half)    # + (m >> 1)
    src = reg.scalar(b64)
    ptx.inst.mov.u64(src, sA)
    off_g = reg.scalar(b64)
    ptx.inst.mul.wide.u32(off_g, grp, 16)
    ptx.inst.add.s64(src, src, off_g)
    a0, a1, a2, a3 = (reg.scalar(b32) for _ in range(4))
    ptx.ldmatrix(dst=[a0, a1, a2, a3], src=ptx.addr(src), layout="m8n8.x4")

    b0, b1 = reg.scalar(b32), reg.scalar(b32)
    sa, sb = reg.scalar(b32), reg.scalar(b32)
    ptx.inst.ld.global_.v2.u32([b0, b1], ptx.addr(ptrs["b_frag"]))
    ptx.inst.ld.global_.u32(sa, ptx.addr(ptrs["scale_a"]))
    ptx.inst.ld.global_.u32(sb, ptx.addr(ptrs["scale_b"]))
    c0, c1, c2, c3 = (reg.scalar(f32) for _ in range(4))
    ptx.inst.ld.global_.v4.f32([c0, c1, c2, c3], ptx.addr(ptrs["c_frag"]))

    d0, d1, d2, d3 = (reg.scalar(f32) for _ in range(4))
    ptx.mma.sync_block_scale(
        kind="mxf4nvf4", scale_vec=4, dtype_scale=ue4m3,
        d=[d0, d1, d2, d3], a=[a0, a1, a2, a3], b=[b0, b1], c=[c0, c1, c2, c3],
        scale_a=sa, byte_id_a=0, thread_id_a=0,
        scale_b=sb, byte_id_b=0, thread_id_b=3,
    )
    ptx.inst.st.global_.v4.f32(ptx.addr(ptrs["d_out"]), [d0, d1, d2, d3])
    ptx.ret()


# ---------------------------------------------------------------------------
# Host-side data builders
# ---------------------------------------------------------------------------

_SCALE_CHOICES = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]


def _random_case(seed: int):
    """Random NVFP4 case: e2m1 A/B, per-row/per-block scales, C = 0.

    All values stay exact in f32 (dyadic with small significands), so
    the fp64 reference matches the f32 hardware result bit-for-bit.
    """
    rng = np.random.default_rng(seed)
    A_enc = rng.integers(0, 16, size=(16, 64)).astype(np.uint8)
    B_enc = rng.integers(0, 16, size=(64, 8)).astype(np.uint8)
    SFA = np.array(rng.choice(_SCALE_CHOICES, size=(16, 4)))
    SFB = np.array(rng.choice(_SCALE_CHOICES, size=(4, 8)))
    return A_enc, B_enc, SFA, SFB


def _random_fp8_case(seed: int):
    """Random W8A8 case: e4m3 A/B with 0.5 <= |v| <= 16 so f32 stays exact."""
    codes = [c for c in range(256)
             if not np.isnan(E4M3[c]) and 0.5 <= abs(E4M3[c]) <= 16.0]
    rng = np.random.default_rng(seed)
    A_enc = rng.choice(codes, size=(16, 32)).astype(np.uint8)
    B_enc = rng.choice(codes, size=(32, 8)).astype(np.uint8)
    C = (rng.integers(-256, 256, size=(16, 8)) * 2).astype(np.float64)
    return A_enc, B_enc, C


def tile_to_frag_input(tile: np.ndarray) -> np.ndarray:
    """(16, 32) uint8 tile -> (32, 4) u32: row l = half-row l's 16 bytes."""
    flat = np.ascontiguousarray(tile).reshape(-1)
    assert flat.size == 512
    return flat.view(np.uint32).reshape(32, 4)


# ---------------------------------------------------------------------------
# Emission tests (no GPU needed)
# ---------------------------------------------------------------------------

def test_nvfp4_mma_kernel_emits_expected_ops():
    text = emit(nvfp4_mma_kernel._trace())
    assert (
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale"
        ".scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3" in text
    )
    assert "%laneid" in text
    assert "ld.global.v4.u32" in text


def test_fp8_mma_kernel_emits_expected_ops():
    text = emit(fp8_mma_kernel._trace())
    assert "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32" in text


def test_cvt_sweep_kernel_emits_expected_ops():
    text = emit(cvt_sweep_kernel._trace())
    assert "cvt.rn.satfinite.e2m1x2.f32" in text
    assert "cvt.rn.satfinite.e4m3x2.f32" in text
    assert "cvt.rn.f16x2.e2m1x2" in text
    assert "cvt.rn.f16x2.e4m3x2" in text


def test_smem_kernel_emits_ldmatrix_and_mma():
    text = emit(nvfp4_mma_smem_kernel._trace())
    assert "ldmatrix.sync.aligned.m8n8.x4.shared.b16" in text
    assert "kind::mxf4nvf4" in text
    assert "st.shared.v4.u32" in text


def test_e2m1_table_pins_known_values():
    """Subnormals are 0.5 — a wrong bias here is self-consistent in every
    local roundtrip and only the GPU random test could catch it."""
    np.testing.assert_array_equal(
        E2M1[:8], [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    np.testing.assert_array_equal(
        E2M1[8:], [-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def test_fragment_packers_round_trip_through_layouts():
    """The packers must place every matrix element in exactly one
    (lane, reg, nibble) slot — unpacking through the layout formulas
    must recover the original matrices."""
    A_enc = (np.arange(16 * 64).reshape(16, 64) % 16).astype(np.uint8)
    frag = pack_a_fragments_e2m1(A_enc)
    back = np.zeros((16, 64), np.int64)
    for lane in range(32):
        q, tg = _lane_geo(lane)
        for i in range(32):
            if i < 8:
                row, col = q, tg * 8 + i
            elif i < 16:
                row, col = q + 8, tg * 8 + (i - 8)
            elif i < 24:
                row, col = q, 32 + tg * 8 + (i - 16)
            else:
                row, col = q + 8, 32 + tg * 8 + (i - 24)
            back[row, col] = (int(frag[lane, i // 8]) >> (4 * (i % 8))) & 0xF
    np.testing.assert_array_equal(back, A_enc)

    B_enc = (np.arange(64 * 8).reshape(64, 8) % 16).astype(np.uint8)
    bfrag = pack_b_fragments_e2m1(B_enc)
    back_b = np.zeros((64, 8), np.int64)
    for lane in range(32):
        q, tg = _lane_geo(lane)
        for i in range(16):
            row = tg * 8 + (i & 7) + (32 if i >= 8 else 0)
            back_b[row, q] = (int(bfrag[lane, i // 8]) >> (4 * (i % 8))) & 0xF
    np.testing.assert_array_equal(back_b, B_enc)


# ---------------------------------------------------------------------------
# GPU correctness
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


def _run_nvfp4(A_enc, B_enc, SFA, SFB, jnp, c=None):
    sfa, sfb = pack_scale_metadata(SFA, SFB)
    return nvfp4_mma_kernel(
        jnp.asarray(pack_a_fragments_e2m1(A_enc)),
        jnp.asarray(pack_b_fragments_e2m1(B_enc)),
        jnp.asarray(sfa), jnp.asarray(sfb),
        jnp.asarray(np.zeros((32, 4), np.float32) if c is None else c),
    )


def test_gpu_nvfp4_mma_random_scales():
    """Random e2m1 + per-row/per-block scales vs fp64.

    Scale patterns differ per row and per block, so a swapped byte_id
    or thread_id (or a wrong lane->row mapping) cannot pass.
    """
    jnp = _require_gpu()
    A_enc, B_enc, SFA, SFB = _random_case(seed=7)
    d = _run_nvfp4(A_enc, B_enc, SFA, SFB, jnp)
    got = unpack_d_fragments(np.asarray(d.block_until_ready(), np.float64))
    expected = ref_block_scaled_mma(A_enc, B_enc, SFA, SFB, np.zeros((16, 8)))
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)


def test_gpu_nvfp4_mma_uniform_scales_baseline():
    """All-ones scales: D must be exactly 64 (= 4 chunks x 16 products)."""
    jnp = _require_gpu()
    A_enc = np.full((16, 64), enc_e2m1(1.0), np.uint8)
    B_enc = np.full((64, 8), enc_e2m1(1.0), np.uint8)
    d = _run_nvfp4(A_enc, B_enc, np.ones((16, 4)), np.ones((4, 8)), jnp)
    np.testing.assert_allclose(np.asarray(d.block_until_ready()), 64.0, rtol=1e-6)


def test_gpu_nvfp4_mma_zero_scale_kills_result():
    jnp = _require_gpu()
    A_enc = np.full((16, 64), enc_e2m1(1.0), np.uint8)
    B_enc = np.full((64, 8), enc_e2m1(1.0), np.uint8)
    d = _run_nvfp4(A_enc, B_enc, np.ones((16, 4)), np.zeros((4, 8)), jnp)
    np.testing.assert_allclose(np.asarray(d.block_until_ready()), 0.0, atol=0.0)


def test_gpu_nvfp4_mma_chunk_scales_all_contribute():
    """scale-a bytes [1, 2, 4, 8], scale-b all 1: D = 16*(1+2+4+8) = 240
    regardless of byte->chunk order — proves all four bytes are read."""
    jnp = _require_gpu()
    A_enc = np.full((16, 64), enc_e2m1(1.0), np.uint8)
    B_enc = np.full((64, 8), enc_e2m1(1.0), np.uint8)
    d = _run_nvfp4(A_enc, B_enc, np.full((16, 4), [1.0, 2.0, 4.0, 8.0]),
                   np.ones((4, 8)), jnp)
    np.testing.assert_allclose(np.asarray(d.block_until_ready()), 240.0, rtol=1e-6)


def test_gpu_nvfp4_mma_accumulates_c():
    """D = 64 + C with C varying per lane position."""
    jnp = _require_gpu()
    A_enc = np.full((16, 64), enc_e2m1(1.0), np.uint8)
    B_enc = np.full((64, 8), enc_e2m1(1.0), np.uint8)
    c_frag = (np.arange(32 * 4, dtype=np.float32) * 0.25).reshape(32, 4)
    d = _run_nvfp4(A_enc, B_enc, np.ones((16, 4)), np.ones((4, 8)), jnp, c=c_frag)
    got = unpack_d_fragments(np.asarray(d.block_until_ready(), np.float64))
    expected = 64.0 + unpack_d_fragments(c_frag.astype(np.float64))
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_gpu_fp8_mma_random():
    jnp = _require_gpu()
    A_enc, B_enc, C = _random_fp8_case(seed=11)
    d = fp8_mma_kernel(
        jnp.asarray(pack_a_fragments_e4m3(A_enc)),
        jnp.asarray(pack_b_fragments_e4m3(B_enc)),
        jnp.asarray(pack_c_fragments(C.astype(np.float32))),
    )
    got = unpack_d_fragments(np.asarray(d.block_until_ready(), np.float64))
    expected = ref_fp8_mma(A_enc, B_enc, C)
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)


def _assert_f16_pair(bits: int, lo_code: int, hi_code: int, table, ctx: str):
    """f16x2 bits: low half = lo code's value, high half = hi code's."""
    for half_bits, code, name in ((bits & 0xFFFF, lo_code, "low"),
                                  ((bits >> 16) & 0xFFFF, hi_code, "high")):
        v = table[code]
        if np.isnan(v):
            got = np.array([half_bits], np.uint16).view(np.float16)[0]
            assert np.isnan(got), f"{ctx}: {name} half should be NaN, got {got}"
        else:
            assert half_bits == _f16_bits(float(v)), (
                f"{ctx}: {name} half {half_bits:#06x} != f16({v})"
            )


def test_gpu_cvt_sweep_all_code_points():
    """Every e2m1 and e4m3 code point through cvt both ways, plus
    saturation at +/-6 / +/-448 and rounding ties.

    Each thread gets one (a, b) pair: cvt packs a into the upper half
    and b into the lower half, then the expansion back to f16 pins the
    code points. The low f16 of the result corresponds to the lo= input.
    """
    jnp = _require_gpu()
    pairs: list[tuple[float, float]] = []
    exp8: list[tuple[int, int] | None] = []   # (low half code, high half code)
    exp16: list[tuple[int, int] | None] = []

    def add(a: float, b: float, e8, e16):
        pairs.append((a, b))
        exp8.append(e8)
        exp16.append(e16)

    # All 16 e2m1 codes as consecutive pairs; e4m3 expectation by rn.
    for k in range(8):
        a, b = float(E2M1[2 * k]), float(E2M1[2 * k + 1])
        add(a, b, (enc_e2m1(b), enc_e2m1(a)),
            (enc_e4m3_rn(b), enc_e4m3_rn(a)))
    # All 256 e4m3 codes as consecutive pairs; NaN inputs skip the e2m1
    # expectation (the spec does not pin NaN -> e2m1).
    for k in range(128):
        a, b = float(E4M3[2 * k]), float(E4M3[2 * k + 1])
        skip = np.isnan(a) or np.isnan(b)
        add(a, b, None if skip else (enc_e2m1_rn(b), enc_e2m1_rn(a)),
            (2 * k + 1, 2 * k))  # low half = b, high half = a
    # Saturation beyond +/-6 (e2m1) and +/-448 (e4m3), and rn ties.
    add(7.3, -7.3, (enc_e2m1_rn(-7.3), enc_e2m1_rn(7.3)),
        (enc_e4m3_rn(-7.3), enc_e4m3_rn(7.3)))
    add(1e30, -1e30, (15, 7), (0xFE, 0x7E))
    add(0.25, -0.25, (8, 0), (enc_e4m3_rn(-0.25), enc_e4m3_rn(0.25)))
    add(7.25, -7.25, (15, 7), (enc_e4m3_rn(-7.25), enc_e4m3_rn(7.25)))

    n = len(pairs)
    assert n <= 256, f"too many pairs for one block: {n}"
    inp = jnp.asarray(np.array(pairs + [(0.0, 0.0)] * (256 - n), np.float32))
    out = np.asarray(cvt_sweep_kernel(inp).block_until_ready())

    for idx in range(n):
        if exp8[idx] is not None:
            _assert_f16_pair(int(out[idx, 0]), exp8[idx][0], exp8[idx][1],
                             E2M1, f"e2m1 pair {idx} {pairs[idx]}")
        if exp16[idx] is not None:
            _assert_f16_pair(int(out[idx, 1]), exp16[idx][0], exp16[idx][1],
                             E4M3, f"e4m3 pair {idx} {pairs[idx]}")


def test_gpu_ldmatrix_feeds_mma_from_smem():
    """ldmatrix.x4 on the packed FP4 tile must produce the same D as the
    direct-fragment path — this pins the 3.5 layout on hardware."""
    jnp = _require_gpu()
    A_enc, B_enc, SFA, SFB = _random_case(seed=23)
    tile = np.zeros((16, 32), np.uint8)
    for r in range(16):
        for cb in range(32):  # byte cb holds e2m1 cols 2*cb (low) and 2*cb+1
            v = int(A_enc[r, 2 * cb]) | (int(A_enc[r, 2 * cb + 1]) << 4)
            tile[r, cb] = v
    sfa, sfb = pack_scale_metadata(SFA, SFB)
    d = nvfp4_mma_smem_kernel(
        jnp.asarray(tile_to_frag_input(tile)),
        jnp.asarray(pack_b_fragments_e2m1(B_enc)),
        jnp.asarray(sfa), jnp.asarray(sfb),
        jnp.asarray(np.zeros((32, 4), np.float32)),
    )
    got = unpack_d_fragments(np.asarray(d.block_until_ready(), np.float64))
    expected = ref_block_scaled_mma(A_enc, B_enc, SFA, SFB, np.zeros((16, 8)))
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)
