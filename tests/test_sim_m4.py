"""M4: Hopper wgmma — matrix descriptors, swizzled GMMA smem, async groups.

Covers the pure descriptor math (pyptx.sim.gmma), the wgmma async-group
landing model (commit / wait_group / accumulate-from-pending / strict
unlanded-read contract), TMA-fed swizzled tiles, every supported operand
form (descriptor A/B, A-in-registers, MN-major B via imm-trans-b, tf32
and fp8 shapes), and the purpose-built wgmma GEMM kernels verified
bit-exact against numpy — plus corpus wgmma fixtures.
"""

import re
import types
from pathlib import Path

import numpy as np
import pytest

from pyptx import Tile, kernel, ptx, smem
from pyptx.reg import array as reg_array, scalar as reg_scalar
from pyptx.sim import ReadBeforeWriteError, run, run_ptx
from pyptx.sim import gmma
from pyptx.sim import softfloat as sf
from pyptx.sim.errors import SimError, UnsupportedPTXError
from pyptx.types import bf16, e4m3, f32, f16, tf32, u32
from pyptx.specs import Layout

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# host-side helpers
# ---------------------------------------------------------------------------

def _to_bf16_bits(a: np.ndarray) -> np.ndarray:
    b = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def _from_bf16(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _to_tf32(a: np.ndarray) -> np.ndarray:
    """Round f32 values to tf32 precision (zero the low 13 mantissa
    bits) — exactly what the hardware's tf32 storage holds."""
    b = np.ascontiguousarray(a, np.float32).copy()
    b.view(np.uint32)[:] &= np.uint32(0xFFFFE000)
    return b


def _to_e4m3(a: np.ndarray):
    """Quantize to e4m3; returns (bits u8, quantized f32)."""
    flat = np.ascontiguousarray(a, np.float32).ravel()
    bits = np.empty(flat.size, np.uint8)
    q = np.empty(flat.size, np.float32)
    for i, v in enumerate(flat):
        b = int(sf.cvt_ff(sf.F32, sf.E4M3,
                          int(np.asarray([v], np.float32).view(np.uint32)[0]),
                          sf.RNE))
        bits[i] = b
        q[i] = sf.to_pyfloat(b, sf.E4M3)
    return bits.reshape(a.shape), q.reshape(a.shape)


def _ref_matmul(a_f32: np.ndarray, b_f32: np.ndarray) -> np.ndarray:
    """numpy reference in the simulator's own order: per-k outer products
    accumulated into f32 (matches sf.mul + sf.add chaining exactly).
    ``b_f32`` is the (K, N) B matrix."""
    k = a_f32.shape[1]
    ref = np.zeros((a_f32.shape[0], b_f32.shape[1]), np.float32)
    for kk in range(k):
        ref += np.outer(a_f32[:, kk], b_f32[kk, :])
    return ref


def _expect_exact(out: np.ndarray, ref: np.ndarray, what: str) -> None:
    diff = np.abs(out.astype(np.float64) - ref.astype(np.float64)).max()
    assert diff == 0.0, f"{what}: max |diff| = {diff}"


# ---------------------------------------------------------------------------
# pure descriptor math (pyptx.sim.gmma)
# ---------------------------------------------------------------------------

def test_descriptor_roundtrip():
    """Encode per PTX ISA §9.7.17.5.1.2.2, decode, compare fields."""
    start, lbo, sbo, base, sw = 0x12340, 16, 1024, 5, 1
    desc = (((start >> 4) & 0x3FFF)
            | ((lbo >> 4) << 16)
            | ((sbo >> 4) << 32)
            | (base << 49)
            | (sw << 62))
    d = gmma.decode_descriptor(desc)
    assert (d.start, d.lbo, d.sbo, d.base_offset, d.layout) == \
        (start, lbo, sbo, base, sw)


def test_descriptor_decode_128b_single_stripe():
    """The (64,64) B128 single-stripe K-major descriptor the GEMM kernels
    build: LBO=16 (field 1), SBO=1024 (field 64), swizzle 128B."""
    desc = (1 << 16) | (64 << 32) | (1 << 62)
    d = gmma.decode_descriptor(desc)
    assert (d.start, d.lbo, d.sbo, d.layout) == (0, 16, 1024, 1)


@pytest.mark.parametrize("layout", [1, 2, 3])
def test_swizzle_is_an_involution(layout):
    for addr in range(0, 4096, 16):
        assert gmma.apply_swizzle(
            gmma.apply_swizzle(addr, layout), layout) == addr


def test_swizzle_known_vectors():
    # 128B: 16B-chunk index ^ (addr >> 7 & 7)
    assert gmma.apply_swizzle(0x090, 1) == 0x080
    assert gmma.apply_swizzle(0x010, 1) == 0x010   # row 0: unchanged
    # 64B
    assert gmma.apply_swizzle(0x050, 2) == 0x040
    # 32B
    assert gmma.apply_swizzle(0x030, 3) == 0x020
    # none
    assert gmma.apply_swizzle(0x090, 0) == 0x090


def test_canonical_offset_collapses_to_row_major():
    """For tiles whose row width equals the layout's atom row, the
    canonical layout is plain row-major (before the swizzle)."""
    # (64,16) bf16 K-major -> B32 (W=2, T=8, LBO=16, SBO=256)
    desc = gmma.SmemDesc(start=0, lbo=16, sbo=256, base_offset=0, layout=3)
    for m in range(64):
        for k in range(16):
            assert gmma.canonical_offset(m, k, elem_size=2, desc=desc,
                                         mn=False) == m * 32 + k * 2
    # (16,64) bf16 MN-major -> B128 (W=8, T=8, LBO=16, SBO=1024)
    desc = gmma.SmemDesc(start=0, lbo=16, sbo=1024, base_offset=0, layout=1)
    for k in range(16):
        for n in range(64):
            assert gmma.canonical_offset(k, n, elem_size=2, desc=desc,
                                         mn=True) == k * 128 + n * 2
    # (64,8) tf32 K-major -> B32 (W=2, T=4)
    desc = gmma.SmemDesc(start=0, lbo=16, sbo=256, base_offset=0, layout=3)
    for m in range(64):
        for k in range(8):
            assert gmma.canonical_offset(m, k, elem_size=4, desc=desc,
                                         mn=False) == m * 32 + k * 4
    # (32,16) e4m3 MN-major -> INTERLEAVE (W=1, T=16, LBO=128, SBO=16)
    desc = gmma.SmemDesc(start=0, lbo=128, sbo=16, base_offset=0, layout=0)
    for k in range(32):
        for n in range(16):
            assert gmma.canonical_offset(k, n, elem_size=1, desc=desc,
                                         mn=True) == k * 16 + n


def test_d_coords_cover_the_warp_tile():
    """Every D register of a lane maps to a distinct (row, col); the
    union over the 32 registers is the warp's full 16 x N tile."""
    n = 64
    for lane in range(32):
        coords = [(r, row, col)
                  for r, row, col in gmma.d_coords_f32(n, lane)]
        assert [r for r, _, _ in coords] == list(range(n // 2))
        cells = {(row, col) for _, row, col in coords}
        assert len(cells) == n // 2
        g, t = lane >> 2, lane & 3
        assert coords[0][1:] == (g, 2 * t)
    # for a fixed register, the 32 lanes cover 8 rows x 4 columns:
    # rows g + 8*((reg>>1)&1), columns 8*(reg>>2) + 2t + (reg&1) (fixed
    # column parity — the neighboring column lives in register reg^1)
    for reg in range(n // 2):
        cells = {(row, col)
                 for lane in range(32)
                 for r, row, col in gmma.d_coords_f32(n, lane)
                 if r == reg}
        assert len(cells) == 32
        assert {row for row, _ in cells} == \
            set(range(8 * ((reg >> 1) & 1), 8 * ((reg >> 1) & 1) + 8))
        assert {col for _, col in cells} == \
            {8 * (reg >> 2) + 2 * t + (reg & 1) for t in range(4)}


def test_a_coords_k16_and_k32():
    """A-fragment maps: (elem=2,k=16) -> 4 f16x2 regs; (elem=1,k=32) ->
    4 packed-b32 regs with 4 elements each; both cover rows {g, g+8}."""
    for elem, k in ((2, 16), (1, 32)):
        for lane in range(32):
            g, t = lane >> 2, lane & 3
            by_reg: dict[int, list] = {}
            for r, e, row, col in gmma.a_coords(elem, k, lane):
                by_reg.setdefault(r, []).append((e, row, col))
            assert sorted(by_reg) == [0, 1, 2, 3]
            epb = 2 if elem == 2 else 4
            for r, items in by_reg.items():
                assert [e for e, _, _ in items] == list(range(epb))
                rows = {row for _, row, _ in items}
                assert rows == {g + 8 * (r & 1)}
                base = t * epb + (k // 2) * (r >> 1)
                assert [col for _, _, col in items] == \
                    [base + e for e in range(epb)]


# ---------------------------------------------------------------------------
# the purpose-built GEMM kernels (bit-exact vs numpy)
# ---------------------------------------------------------------------------

def build_wgmma_gemm(*, scale_a: int = 1, scale_b: int = 1, slices: int = 4):
    """C[64, 64] = A[64, 64] @ B^T[64, 64] via one warpgroup of wgmma.

    A and B^T land in swizzled smem via one TMA box each (Layout.TMA_128B
    = B128 canonical tiles); the k16 slices are addressed by sub-tile
    descriptors whose start address is offset 32B per slice — the
    examples/hopper/gemm_highperf_hopper.py pattern.
    """
    @kernel(
        in_specs=(Tile("M", "K", bf16, Layout.TMA_128B, tma_box=None),
                  Tile("N", "K", bf16, Layout.TMA_128B, tma_box=None)),
        out_specs=(Tile("M", "N", f32),),
        grid=(1, 1, 1),
        block=(128, 1, 1),
        arch="sm_90a",
    )
    def wg_gemm(A, BT, C):
        sA = smem.wgmma_tile(bf16, (64, 64), major="K")
        sBT = smem.wgmma_tile(bf16, (64, 64), major="K")
        mbar = smem.mbarrier(1)

        tid = reg_scalar(u32)
        ptx.inst.mov.u32(tid, ptx.special.tid.x())
        tma_A = A.tma_desc()
        tma_BT = BT.tma_desc()

        with ptx.if_(tid == 0):
            ptx.mbarrier.init(mbar[0], 1)
        ptx.bar.sync(0)
        ptx.fence.proxy_async_shared_cta()

        with ptx.if_(tid == 0):
            ptx.mbarrier.arrive_expect_tx(mbar[0], 2 * 64 * 64 * 2)
            ptx.cp.async_bulk.tensor_2d(dst=sA, src=tma_A, coord=(0, 0),
                                        mbar=mbar[0])
            ptx.cp.async_bulk.tensor_2d(dst=sBT, src=tma_BT, coord=(0, 0),
                                        mbar=mbar[0])
        ptx.mbarrier.wait(mbar[0], 0)

        la = sA.gmma_layout
        lb = sBT.gmma_layout
        ptx.wgmma.fence()
        acc = reg_array(f32, 32)
        for j in range(slices):
            a_desc = ptx.wgmma.make_descriptor(
                sA, leading_byte_offset=la.leading_byte_offset,
                stride_byte_offset=la.stride_byte_offset,
                swizzle=la.swizzle_code, addr_byte_offset=32 * j)
            b_desc = ptx.wgmma.make_descriptor(
                sBT, leading_byte_offset=lb.leading_byte_offset,
                stride_byte_offset=lb.stride_byte_offset,
                swizzle=lb.swizzle_code, addr_byte_offset=32 * j)
            ptx.wgmma.mma_async(
                shape=(64, 64, 16), dtype_d=f32, dtype_a=bf16, dtype_b=bf16,
                d=acc, a=a_desc, b=b_desc,
                scale_d=(j > 0), scale_a=scale_a, scale_b=scale_b,
                trans_a=0, trans_b=0)
        ptx.wgmma.commit_group()
        ptx.wgmma.wait_group(0)

        # Epilogue: PTX D-fragment order -> row-major global C.
        warp = tid >> 5
        g = (tid & 31) >> 2
        t2 = (tid & 3) * 2
        (py,) = ptx.global_ptrs(C)
        grow = warp * 16 * 64 + g * 64  # warp's 16 rows * 64 cols, elements
        for i in range(32):
            off = grow + 8 * ((i >> 1) & 1) * 64 + 8 * (i >> 2) + t2 + (i & 1)
            ptx.inst.st.global_.f32(ptx.addr(py + off * 4), acc[i])
        ptx.ret()

    return wg_gemm


def test_wgmma_tma_gemm_bf16_bit_exact():
    rng = np.random.default_rng(7)
    A = _to_bf16_bits(rng.standard_normal((64, 64)) * 0.5)
    BT = _to_bf16_bits(rng.standard_normal((64, 64)) * 0.5)
    out = build_wgmma_gemm().simulate(A, BT)
    ref = _ref_matmul(_from_bf16(A.ravel()).reshape(64, 64),
                      _from_bf16(BT.ravel()).reshape(64, 64).T)
    _expect_exact(out, ref, "wgmma m64n64k64 bf16 TMA GEMM")


def test_wgmma_single_slice_and_accumulate_from_pending():
    """slices=1 (scale_d=False only) and slices=2: the second wgmma must
    accumulate onto its own unlanded predecessor's result (the
    accumulate-from-pending contract), which the exact match proves."""
    rng = np.random.default_rng(11)
    A = _to_bf16_bits(rng.standard_normal((64, 64)) * 0.5)
    BT = _to_bf16_bits(rng.standard_normal((64, 64)) * 0.5)
    Af = _from_bf16(A.ravel()).reshape(64, 64)
    BTf = _from_bf16(BT.ravel()).reshape(64, 64)
    for slices in (1, 2):
        out = build_wgmma_gemm(slices=slices).simulate(A, BT)
        ref = np.zeros((64, 64), np.float32)
        for kk in range(16 * slices):
            ref += np.outer(Af[:, kk], BTf[:, kk])
        _expect_exact(out, ref, f"wgmma slices={slices}")


def test_wgmma_negative_scale():
    rng = np.random.default_rng(13)
    A = _to_bf16_bits(rng.standard_normal((64, 64)) * 0.5)
    BT = _to_bf16_bits(rng.standard_normal((64, 64)) * 0.5)
    out = build_wgmma_gemm(scale_a=-1, slices=2).simulate(A, BT)
    Af = _from_bf16(A.ravel()).reshape(64, 64)
    BTf = _from_bf16(BT.ravel()).reshape(64, 64)
    ref = -_ref_matmul(Af[:, :32], BTf[:, :32].T)
    _expect_exact(out, ref, "wgmma scale-a=-1")


def test_wgmma_chaos_schedule_invariance():
    rng = np.random.default_rng(17)
    A = _to_bf16_bits(rng.standard_normal((64, 64)) * 0.5)
    BT = _to_bf16_bits(rng.standard_normal((64, 64)) * 0.5)
    out = build_wgmma_gemm().simulate(A, BT, chaos=42)
    ref = _ref_matmul(_from_bf16(A.ravel()).reshape(64, 64),
                      _from_bf16(BT.ravel()).reshape(64, 64).T)
    _expect_exact(out, ref, "wgmma GEMM under chaos scheduling")


def build_probe_gemm():
    """No TMA: lanes store a (64,16) bf16 tile pair into swizzled smem
    with plain st.shared at software-swizzled byte offsets (the tile's
    32B swizzle, applied by hand), then one descriptor wgmma computes
    C = A @ BT^T.  Isolates the wgmma reader + swizzle from TMA."""
    @kernel(
        in_specs=(Tile("M", "K", bf16), Tile("N", "K", bf16)),
        out_specs=(Tile("M", "N", f32),),
        grid=(1, 1, 1),
        block=(128, 1, 1),
        arch="sm_90a",
    )
    def probe(A, BT, C):
        sA = smem.wgmma_tile(bf16, (64, 16), major="K")
        sBT = smem.wgmma_tile(bf16, (64, 16), major="K")

        tid = reg_scalar(u32)
        ptx.inst.mov.u32(tid, ptx.special.tid.x())
        (pA,) = ptx.global_ptrs(A)
        (pBT,) = ptx.global_ptrs(BT)
        a_base = reg_scalar(u32)
        b_base = reg_scalar(u32)
        ptx.inst.mov.u32(a_base, sA)
        ptx.inst.mov.u32(b_base, sBT)

        # fill sA, sBT: 64*16 = 1024 elems / 128 lanes = 8 each, stored
        # through the tile's 32B swizzle: phys(o) = o ^ ((o >> 5) & 1) << 4
        for w in range(8):
            idx = tid * 8 + w
            o = idx * 2
            phys = o ^ ((o & 32) >> 1)
            av = reg_scalar(bf16)
            bv = reg_scalar(bf16)
            ptx.inst.ld.global_.b16(av, ptx.addr(pA + o))
            ptx.inst.ld.global_.b16(bv, ptx.addr(pBT + o))
            ptx.inst.st.shared.u16(ptx.addr(a_base + phys), av)
            ptx.inst.st.shared.u16(ptx.addr(b_base + phys), bv)
        ptx.bar.sync(0)

        ptx.wgmma.fence()
        acc = reg_array(f32, 32)
        a_desc = ptx.wgmma.auto_descriptor(sA, dtype=bf16, shape=(64, 16),
                                           major="K")
        b_desc = ptx.wgmma.auto_descriptor(sBT, dtype=bf16, shape=(64, 16),
                                           major="K")
        ptx.wgmma.mma_async(
            shape=(64, 64, 16), dtype_d=f32, dtype_a=bf16, dtype_b=bf16,
            d=acc, a=a_desc, b=b_desc, scale_d=False,
            trans_a=0, trans_b=0)
        ptx.wgmma.commit_group()
        ptx.wgmma.wait_group(0)

        warp = tid >> 5
        g = (tid & 31) >> 2
        t2 = (tid & 3) * 2
        (py,) = ptx.global_ptrs(C)
        grow = warp * 16 * 64 + g * 64
        for i in range(32):
            off = grow + 8 * ((i >> 1) & 1) * 64 + 8 * (i >> 2) + t2 + (i & 1)
            ptx.inst.st.global_.f32(ptx.addr(py + off * 4), acc[i])
        ptx.ret()

    return probe


def test_wgmma_plain_smem_fill_bit_exact():
    """wgmma reading a tile the lanes stored with plain st.shared at
    hand-swizzled offsets — the descriptor's swizzle must compose with
    the fill's to the identity."""
    rng = np.random.default_rng(19)
    A = _to_bf16_bits(rng.standard_normal((64, 16)) * 0.5)
    BT = _to_bf16_bits(rng.standard_normal((64, 16)) * 0.5)
    out = build_probe_gemm().simulate(A, BT)
    ref = _ref_matmul(_from_bf16(A.ravel()).reshape(64, 16),
                      _from_bf16(BT.ravel()).reshape(64, 16).T)
    _expect_exact(out, ref, "wgmma over lane-filled swizzled smem")


def build_aregs_gemm():
    """A-in-registers form: m64n64k16 f32.f16.f16 with A fragments loaded
    straight from global (one aligned b32 per register packs the f16x2
    column pair) and B fed from a TMA-loaded K-major (64,16) tile."""
    @kernel(
        in_specs=(Tile("M", "K", f16), Tile("N", "K", f16, Layout.TMA_32B,
                                            tma_box=None)),
        out_specs=(Tile("M", "N", f32),),
        grid=(1, 1, 1),
        block=(128, 1, 1),
        arch="sm_90a",
    )
    def k(A, BT, C):
        sBT = smem.wgmma_tile(f16, (64, 16), major="K")
        mbar = smem.mbarrier(1)
        tid = reg_scalar(u32)
        ptx.inst.mov.u32(tid, ptx.special.tid.x())
        (pA,) = ptx.global_ptrs(A)
        tma_BT = BT.tma_desc()

        with ptx.if_(tid == 0):
            ptx.mbarrier.init(mbar[0], 1)
        ptx.bar.sync(0)
        ptx.fence.proxy_async_shared_cta()
        with ptx.if_(tid == 0):
            ptx.mbarrier.arrive_expect_tx(mbar[0], 64 * 16 * 2)
            ptx.cp.async_bulk.tensor_2d(dst=sBT, src=tma_BT, coord=(0, 0),
                                        mbar=mbar[0])

        # A fragments: reg r holds the f16x2 at
        # (warp*16 + g + 8*(r&1), 2t + 8*(r>>1)) — adjacent columns.
        lane = tid & 31
        warp = tid >> 5
        g = lane >> 2
        t2 = (lane & 3) * 2
        frags = []
        for r in range(4):
            row = warp * 16 + g + 8 * (r & 1)
            col = t2 + 8 * (r >> 1)
            off = row * 16 * 2 + col * 2
            v = reg_scalar(u32)
            ptx.inst.ld.global_.b32(v, ptx.addr(pA + off))
            frags.append(v)

        ptx.mbarrier.wait(mbar[0], 0)
        ptx.wgmma.fence()
        acc = reg_array(f32, 32)
        b_desc = ptx.wgmma.auto_descriptor(sBT, dtype=f16, shape=(64, 16),
                                           major="K")
        ptx.inst.wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16(
            [acc[i] for i in range(32)], frags, b_desc, 0, 1, 1, 0)
        ptx.wgmma.commit_group()
        ptx.wgmma.wait_group(0)

        (py,) = ptx.global_ptrs(C)
        grow = warp * 16 * 64 + g * 64
        for i in range(32):
            off = grow + 8 * ((i >> 1) & 1) * 64 + 8 * (i >> 2) + t2 + (i & 1)
            ptx.inst.st.global_.f32(ptx.addr(py + off * 4), acc[i])
        ptx.ret()

    return k


def test_wgmma_a_in_registers_bit_exact():
    rng = np.random.default_rng(23)
    A = (rng.standard_normal((64, 16)) * 0.7).astype(np.float16)
    BT = (rng.standard_normal((64, 16)) * 0.7).astype(np.float16)
    out = build_aregs_gemm().simulate(A, BT)
    ref = _ref_matmul(A.astype(np.float32), BT.astype(np.float32).T)
    _expect_exact(out, ref, "wgmma A-in-registers m64n64k16 f16")


def build_mn_major_gemm():
    """MN-major B via imm-trans-b=1: m64n64k16 bf16, B tile (16,64)
    row-major in global (N contiguous) landing as a B128 swizzled tile."""
    @kernel(
        in_specs=(Tile("M", "K", bf16, Layout.TMA_32B, tma_box=None),
                  Tile("K", "N", bf16, Layout.TMA_128B, tma_box=None)),
        out_specs=(Tile("M", "N", f32),),
        grid=(1, 1, 1),
        block=(128, 1, 1),
        arch="sm_90a",
    )
    def k(A, B, C):
        sA = smem.wgmma_tile(bf16, (64, 16), major="K")
        sB = smem.wgmma_tile(bf16, (16, 64), major="MN")
        mbar = smem.mbarrier(2)
        tid = reg_scalar(u32)
        ptx.inst.mov.u32(tid, ptx.special.tid.x())
        tma_A = A.tma_desc()
        tma_B = B.tma_desc()

        with ptx.if_(tid == 0):
            ptx.mbarrier.init(mbar[0], 1)
            ptx.mbarrier.init(mbar[1], 1)
        ptx.bar.sync(0)
        ptx.fence.proxy_async_shared_cta()
        with ptx.if_(tid == 0):
            ptx.mbarrier.arrive_expect_tx(mbar[0], 64 * 16 * 2)
            ptx.mbarrier.arrive_expect_tx(mbar[1], 16 * 64 * 2)
            ptx.cp.async_bulk.tensor_2d(dst=sA, src=tma_A, coord=(0, 0),
                                        mbar=mbar[0])
            ptx.cp.async_bulk.tensor_2d(dst=sB, src=tma_B, coord=(0, 0),
                                        mbar=mbar[1])
        ptx.mbarrier.wait(mbar[0], 0)
        ptx.mbarrier.wait(mbar[1], 0)

        ptx.wgmma.fence()
        acc = reg_array(f32, 32)
        a_desc = ptx.wgmma.auto_descriptor(sA, dtype=bf16, shape=(64, 16),
                                           major="K")
        b_desc = ptx.wgmma.auto_descriptor(sB, dtype=bf16, shape=(16, 64),
                                           major="MN")
        ptx.wgmma.mma_async(
            shape=(64, 64, 16), dtype_d=f32, dtype_a=bf16, dtype_b=bf16,
            d=acc, a=a_desc, b=b_desc, scale_d=False,
            trans_a=0, trans_b=1)
        ptx.wgmma.commit_group()
        ptx.wgmma.wait_group(0)

        warp = tid >> 5
        g = (tid & 31) >> 2
        t2 = (tid & 3) * 2
        (py,) = ptx.global_ptrs(C)
        grow = warp * 16 * 64 + g * 64
        for i in range(32):
            off = grow + 8 * ((i >> 1) & 1) * 64 + 8 * (i >> 2) + t2 + (i & 1)
            ptx.inst.st.global_.f32(ptx.addr(py + off * 4), acc[i])
        ptx.ret()

    return k


def test_wgmma_mn_major_b_bit_exact():
    rng = np.random.default_rng(29)
    A = _to_bf16_bits(rng.standard_normal((64, 16)) * 0.5)
    B = _to_bf16_bits(rng.standard_normal((16, 64)) * 0.5)
    out = build_mn_major_gemm().simulate(A, B)
    ref = _ref_matmul(_from_bf16(A.ravel()).reshape(64, 16),
                      _from_bf16(B.ravel()).reshape(16, 64))
    _expect_exact(out, ref, "wgmma MN-major B (imm-trans-b=1)")


def build_small_gemm(dtype, n, kk):
    """tf32 k8 / e4m3 k32 single-wgmma kernels.

    Per the PTX spec these variants take no imm-trans operands: A is
    always K-major (row-major MxK) and B is always K-major (column-
    major KxN, stored here as the (n, kk) array BT with k contiguous).
    """
    d_regs = n // 2
    a_shape = (64, kk)
    b_shape = (n, kk)
    row_bytes = kk * (dtype.bits // 8)
    b_layout = {16: Layout.ROW, 32: Layout.TMA_32B,
                64: Layout.TMA_64B}.get(row_bytes, Layout.TMA_128B)

    @kernel(
        in_specs=(Tile.wgmma_a(64, kk, dtype, tile_k=kk),
                  Tile(n, kk, dtype, b_layout, tma_box=(n, kk))),
        out_specs=(Tile(64, n, f32),),
        grid=(1, 1, 1),
        block=(128, 1, 1),
        arch="sm_90a",
    )
    def k(A, BT, C):
        sA = smem.wgmma_tile(dtype, a_shape, major="K")
        sBT = smem.wgmma_tile(dtype, b_shape, major="K")
        mbar = smem.mbarrier(2)
        tid = reg_scalar(u32)
        ptx.inst.mov.u32(tid, ptx.special.tid.x())
        tma_A = A.tma_desc()
        tma_BT = BT.tma_desc()

        a_bytes = a_shape[0] * a_shape[1] * dtype.bits // 8
        b_bytes = b_shape[0] * b_shape[1] * dtype.bits // 8
        with ptx.if_(tid == 0):
            ptx.mbarrier.init(mbar[0], 1)
            ptx.mbarrier.init(mbar[1], 1)
        ptx.bar.sync(0)
        ptx.fence.proxy_async_shared_cta()
        with ptx.if_(tid == 0):
            ptx.mbarrier.arrive_expect_tx(mbar[0], a_bytes)
            ptx.mbarrier.arrive_expect_tx(mbar[1], b_bytes)
            ptx.cp.async_bulk.tensor_2d(dst=sA, src=tma_A, coord=(0, 0),
                                        mbar=mbar[0])
            ptx.cp.async_bulk.tensor_2d(dst=sBT, src=tma_BT, coord=(0, 0),
                                        mbar=mbar[1])
        ptx.mbarrier.wait(mbar[0], 0)
        ptx.mbarrier.wait(mbar[1], 0)

        ptx.wgmma.fence()
        acc = reg_array(f32, d_regs)
        a_desc = ptx.wgmma.auto_descriptor(sA, dtype=dtype, shape=a_shape,
                                           major="K")
        b_desc = ptx.wgmma.auto_descriptor(sBT, dtype=dtype, shape=b_shape,
                                           major="K")
        ptx.wgmma.mma_async(
            shape=(64, n, kk), dtype_d=f32, dtype_a=dtype, dtype_b=dtype,
            d=acc, a=a_desc, b=b_desc, scale_d=False)
        ptx.wgmma.commit_group()
        ptx.wgmma.wait_group(0)

        warp = tid >> 5
        g = (tid & 31) >> 2
        t2 = (tid & 3) * 2
        (py,) = ptx.global_ptrs(C)
        grow = warp * 16 * n + g * n
        for i in range(d_regs):
            off = grow + 8 * ((i >> 1) & 1) * n + 8 * (i >> 2) + t2 + (i & 1)
            ptx.inst.st.global_.f32(ptx.addr(py + off * 4), acc[i])
        ptx.ret()

    return k


def test_wgmma_tf32_m64n8k8_bit_exact():
    rng = np.random.default_rng(31)
    A = _to_tf32(rng.standard_normal((64, 8)) * 0.5)
    BT = _to_tf32(rng.standard_normal((8, 8)) * 0.5)
    out = build_small_gemm(tf32, 8, 8).simulate(A, BT)
    ref = _ref_matmul(A, BT.T)
    _expect_exact(out, ref, "wgmma m64n8k8 tf32")


def test_wgmma_e4m3_m64n16k32_bit_exact():
    rng = np.random.default_rng(37)
    Ab, Aq = _to_e4m3(rng.standard_normal((64, 32)) * 1.5)
    Bb, Bq = _to_e4m3(rng.standard_normal((16, 32)) * 1.5)
    out = build_small_gemm(e4m3, 16, 32).simulate(Ab, Bb)
    ref = _ref_matmul(Aq, Bq.T)
    _expect_exact(out, ref, "wgmma m64n16k32 e4m3")


# ---------------------------------------------------------------------------
# the async contract: strict unlanded reads, landing modes, convergence
# ---------------------------------------------------------------------------

def build_early_read_gemm(*, read_early: bool):
    """C = A @ A^T through one wgmma whose A and B descriptors name the
    same (64,16) tile.  With read_early the epilogue stores accumulators
    BEFORE wgmma.commit_group — legal PTX only if the results have
    landed, which the strict model refuses."""
    @kernel(
        in_specs=(Tile("M", "K", bf16, Layout.TMA_32B, tma_box=None),),
        out_specs=(Tile(64, 64, f32),),
        grid=(1, 1, 1),
        block=(128, 1, 1),
        arch="sm_90a",
    )
    def k(A, C):
        sA = smem.wgmma_tile(bf16, (64, 16), major="K")
        mbar = smem.mbarrier(1)
        tid = reg_scalar(u32)
        ptx.inst.mov.u32(tid, ptx.special.tid.x())
        tma_A = A.tma_desc()

        with ptx.if_(tid == 0):
            ptx.mbarrier.init(mbar[0], 1)
        ptx.bar.sync(0)
        ptx.fence.proxy_async_shared_cta()
        with ptx.if_(tid == 0):
            ptx.mbarrier.arrive_expect_tx(mbar[0], 64 * 16 * 2)
            ptx.cp.async_bulk.tensor_2d(dst=sA, src=tma_A, coord=(0, 0),
                                        mbar=mbar[0])
        ptx.mbarrier.wait(mbar[0], 0)

        ptx.wgmma.fence()
        acc = reg_array(f32, 32)
        desc = ptx.wgmma.auto_descriptor(sA, dtype=bf16, shape=(64, 16),
                                         major="K")
        ptx.wgmma.mma_async(
            shape=(64, 64, 16), dtype_d=f32, dtype_a=bf16, dtype_b=bf16,
            d=acc, a=desc, b=desc, scale_d=False, trans_a=0, trans_b=0)

        def _store_acc():
            warp = tid >> 5
            g = (tid & 31) >> 2
            t2 = (tid & 3) * 2
            (py,) = ptx.global_ptrs(C)
            grow = warp * 16 * 64 + g * 64
            for i in range(32):
                off = (grow + 8 * ((i >> 1) & 1) * 64 + 8 * (i >> 2)
                       + t2 + (i & 1))
                ptx.inst.st.global_.f32(ptx.addr(py + off * 4), acc[i])

        if read_early:
            # store before commit/wait: only defined once results landed
            _store_acc()
            ptx.wgmma.commit_group()
            ptx.wgmma.wait_group(0)
        else:
            ptx.wgmma.commit_group()
            ptx.wgmma.wait_group(0)
            _store_acc()
        ptx.ret()

    return k


def test_wgmma_read_before_wait_is_a_strict_error():
    k = build_early_read_gemm(read_early=True)
    A = _to_bf16_bits(np.ones((64, 16)))
    with pytest.raises(ReadBeforeWriteError) as ei:
        k.simulate(A)
    assert "unlanded wgmma" in str(ei.value)


def test_wgmma_lenient_mode_lands_at_issue():
    """strict_async=False models 'results available immediately': the
    early store is legal and the result is still exact."""
    k = build_early_read_gemm(read_early=True)
    rng = np.random.default_rng(41)
    A = _to_bf16_bits(rng.standard_normal((64, 16)) * 0.5)
    out = k.simulate(A, strict_async=False)
    Af = _from_bf16(A.ravel()).reshape(64, 16)
    _expect_exact(out, _ref_matmul(Af, Af.T), "lenient wgmma early read")


def test_wgmma_requires_converged_warp():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry k()
{
	.reg .b32 %r<8>;
	.reg .b64 %rd<8>;
	.reg .pred %p<8>;
	.reg .f32 %f<40>;
	mov.u32 %r0, %tid.x;
	setp.eq.s32 %p1, %r0, 0;
	@%p1 wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16
	     {%f0, %f1, %f2, %f3, %f4, %f5, %f6, %f7, %f8, %f9, %f10, %f11,
	      %f12, %f13, %f14, %f15, %f16, %f17, %f18, %f19, %f20, %f21,
	      %f22, %f23, %f24, %f25, %f26, %f27, %f28, %f29, %f30, %f31},
	     %rd0, %rd1, 0, 1, 1, 0, 0;
	ret;
}
"""
    with pytest.raises(SimError) as ei:
        run(src, grid=(1, 1, 1), block=(128, 1, 1))
    assert "fully converged" in str(ei.value)


def test_wgmma_s8_is_tiered_m4():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry k()
{
	.reg .b32 %r<8>;
	.reg .b64 %rd<8>;
	.reg .f32 %f<8>;
	wgmma.mma_async.sync.aligned.m64n8k16.f32.s8.s8
	     {%f0, %f1, %f2, %f3}, %rd0, %rd1, 0, 1, 1;
	ret;
}
"""
    with pytest.raises(UnsupportedPTXError) as ei:
        run(src, grid=(1, 1, 1), block=(128, 1, 1))
    assert ei.value.tier == "M4"


# ---------------------------------------------------------------------------
# raw-PTX descriptor plumbing: PTX-computed swizzle + runtime descriptor
# ---------------------------------------------------------------------------

_DESC_32B = (1 << 16) | (16 << 32) | (3 << 62)   # LBO=16, SBO=256, swz 32B


def _swizzle_fill_src() -> str:
    """A warp fills two (64,16) bf16 B32 tiles element-wise with plain
    st.shared at *software-swizzled* addresses (phys = o ^ ((o & 32)>>1),
    the 32B swizzle), then runs one descriptor wgmma m64n64k16 and dumps
    the raw accumulator registers to C[i*32 + lane]."""
    fill = []
    for w in range(32):     # element idx = lane*32 + w -> byte lane*64+2w
        fill.append(f"""
\tmad.lo.u32 %r10, %r0, 64, {w * 2};
\tand.b32 %r20, %r10, 32;
\tshr.b32 %r20, %r20, 1;
\txor.b32 %r21, %r10, %r20;
\tcvt.u64.u32 %rd6, %r10;
\tadd.u64 %rd7, %rd0, %rd6;
\tld.global.u16 %r11, [%rd7];
\tadd.u32 %r12, %r1, %r21;
\tst.shared.u16 [%r12], %r11;
\tadd.u64 %rd7, %rd1, %rd6;
\tld.global.u16 %r11, [%rd7];
\tadd.u32 %r12, %r2, %r21;
\tst.shared.u16 [%r12], %r11;
""")
    dregs = ", ".join(f"%f{i}" for i in range(32))
    dump = []
    for i in range(32):
        dump.append(f"""
\tmad.lo.u32 %r14, %r0, 4, {i * 128};
\tcvt.u64.u32 %rd8, %r14;
\tadd.u64 %rd9, %rd2, %rd8;
\tst.global.f32 [%rd9], %f{i};
""")
    return f"""
.version 8.5
.target sm_90a
.address_size 64
.visible .entry k(.param .u64 A, .param .u64 BT, .param .u64 C)
{{
	.reg .b32 %r<40>;
	.reg .b64 %rd<12>;
	.reg .f32 %f<32>;
	.shared .align 1024 .b8 sA[2048];
	.shared .align 1024 .b8 sBT[2048];
	ld.param.u64 %rd0, [A];
	ld.param.u64 %rd1, [BT];
	ld.param.u64 %rd2, [C];
	mov.u32 %r0, %tid.x;
	mov.b32 %r1, sA;
	mov.b32 %r2, sBT;
{"".join(fill)}
	bar.sync 0;
	cvt.u64.u32 %rd3, %r1;
	shr.u64 %rd3, %rd3, 4;
	and.b64 %rd3, %rd3, 0x3FFF;
	mov.b64 %rd4, {_DESC_32B};
	or.b64 %rdA, %rd3, %rd4;
	cvt.u64.u32 %rd3, %r2;
	shr.u64 %rd3, %rd3, 4;
	and.b64 %rd3, %rd3, 0x3FFF;
	or.b64 %rdB, %rd3, %rd4;
	wgmma.fence.sync.aligned;
	wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16
	     {{{dregs}}}, %rdA, %rdB, 0, 1, 1, 0, 0;
	wgmma.commit_group.sync.aligned;
	wgmma.wait_group.sync.aligned 0;
{"".join(dump)}
	ret;
}}
"""


def test_raw_ptx_swizzled_fill_matches_fragment_map():
    """The wgmma reader must apply exactly the swizzle the stores applied
    — element (m, k) of the logical tile lands in register (i) of lane
    (g*4+t) per gmma.d_coords_f32."""
    src = _swizzle_fill_src()
    rng = np.random.default_rng(43)
    A = _to_bf16_bits(rng.standard_normal((64, 16)) * 0.5)
    BT = _to_bf16_bits(rng.standard_normal((64, 16)) * 0.5)
    res = run(src, grid=(1, 1, 1), block=(32, 1, 1),
              buffers={0: A.tobytes(), 1: BT.tobytes(),
                       2: np.zeros(32 * 32 * 4, np.uint8)})
    dump = np.frombuffer(res.buffers["C"], np.float32).reshape(32, 32)
    Af = _from_bf16(A.ravel()).reshape(64, 16)
    BTf = _from_bf16(BT.ravel()).reshape(64, 16)
    ref = _ref_matmul(Af, BTf.T)
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        for p in range(32):
            lrow = g + 8 * ((p >> 1) & 1)
            col = 8 * (p >> 2) + 2 * t + (p & 1)
            assert dump[p, lane] == ref[lrow, col], \
                f"lane {lane} reg {p}: got {dump[p, lane]} " \
                f"want {ref[lrow, col]}"


# ---------------------------------------------------------------------------
# corpus smoke: the parser fixtures must reach the M4 handler
# ---------------------------------------------------------------------------

def test_corpus_wgmma_simple_shape_tiered():
    """wgmma_simple.ptx asks for m64n256k16 .e4m3 — not a Hopper fp8
    shape (fp8 wgmma is k32): parsing succeeds, the M4 handler
    dispatches, and the shape is rejected as tiered-unsupported."""
    with pytest.raises(UnsupportedPTXError) as ei:
        run_ptx(ROOT / "tests" / "corpus" / "wgmma_simple.ptx",
                grid=(1, 1, 1), block=(32, 1, 1))
    assert ei.value.tier == "M4"
    assert "m64n256k16" in "".join(ei.value.modifiers)


def test_corpus_wgmma_gemm_tile_dispatches():
    """wgmma_gemm_tile.ptx is a spec-count m64n128k16 bf16 tile: it runs
    until the (deliberately unbound) descriptor registers are read —
    proving the whole fence/setmaxnreg/mma_async path dispatches."""
    with pytest.raises(ReadBeforeWriteError) as ei:
        run_ptx(ROOT / "tests" / "corpus" / "wgmma_gemm_tile.ptx",
                grid=(1, 1, 1), block=(128, 1, 1))
    assert ei.value.reg in ("%rd0", "%rd1")
