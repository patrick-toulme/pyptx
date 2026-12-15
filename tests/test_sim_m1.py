"""M1 tests: warp-synchronous collectives, atomics, approx ops, cvta windows.

Milestone target (pyptx-sim.md §10): rms_norm — a real kernel with a
butterfly shfl reduction, cross-warp smem reduction via bar.sync, and
rsqrt.approx — runs through Kernel.simulate() and matches its numpy
reference.
"""

import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from pyptx.sim import run
from pyptx.sim.errors import DivergentBarrierError, SimError

ROOT = Path(__file__).resolve().parent.parent


def _butterfly_src():
    return """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry bf(.param .u64 out)
{
	.reg .b32 %r<20>;
	.reg .b64 %rd<5>;
	ld.param.u64 %rd0, [out];
	mov.u32 %r0, %laneid;
	add.u32 %r1, %r0, 1;
	shfl.sync.bfly.b32 %r2, %r1, 16, 31, -1;
	add.u32 %r1, %r1, %r2;
	shfl.sync.bfly.b32 %r2, %r1, 8, 31, -1;
	add.u32 %r1, %r1, %r2;
	shfl.sync.bfly.b32 %r2, %r1, 4, 31, -1;
	add.u32 %r1, %r1, %r2;
	shfl.sync.bfly.b32 %r2, %r1, 2, 31, -1;
	add.u32 %r1, %r1, %r2;
	shfl.sync.bfly.b32 %r2, %r1, 1, 31, -1;
	add.u32 %r1, %r1, %r2;
	mov.u32 %r5, %laneid;
	cvt.u64.u32 %rd3, %r5;
	shl.b64 %rd3, %rd3, 2;
	add.u64 %rd4, %rd0, %rd3;
	st.global.u32 [%rd4], %r1;
	ret;
}
"""


def test_shfl_bfly_warp_reduction():
    out = np.zeros(32, dtype=np.uint32)
    result = run(_butterfly_src(), grid=(1, 1, 1), block=(32, 1, 1),
                 buffers={0: out})
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    np.testing.assert_array_equal(vals, np.full(32, 528))  # sum(1..32)


def test_shfl_bfly_predicate_dest():
    """d|p form: p is true exactly when the source lane was in range."""
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry bp(.param .u64 out, .param .u64 pred)
{
	.reg .b32 %r<10>;
	.reg .pred %p<5>;
	.reg .b64 %rd<5>;
	ld.param.u64 %rd0, [out];
	ld.param.u64 %rd1, [pred];
	mov.u32 %r0, %laneid;
	shfl.sync.bfly.b32 %r1|%p0, %r0, 1, 31, -1;
	selp.b32 %r2, 1, 0, %p0;
	mov.u32 %r3, %laneid;
	cvt.u64.u32 %rd2, %r3;
	shl.b64 %rd2, %rd2, 2;
	add.u64 %rd3, %rd0, %rd2;
	add.u64 %rd4, %rd1, %rd2;
	st.global.u32 [%rd3], %r1;
	st.global.u32 [%rd4], %r2;
	ret;
}
"""
    out = np.zeros(32, dtype=np.uint32)
    pred = np.zeros(32, dtype=np.uint32)
    result = run(src, grid=(1, 1, 1), block=(32, 1, 1),
                 buffers={0: out, 1: pred})
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    p = np.frombuffer(result.buffers["pred"], dtype=np.uint32)
    # bfly b=1: lanes pair (0,1),(2,3),... every source lane is valid
    expect = np.arange(32) ^ 1
    np.testing.assert_array_equal(vals, expect)
    np.testing.assert_array_equal(p, np.ones(32, np.uint32))


def test_shfl_down_out_of_range_keeps_own():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry dn(.param .u64 out, .param .u64 pred)
{
	.reg .b32 %r<10>;
	.reg .pred %p<5>;
	.reg .b64 %rd<5>;
	ld.param.u64 %rd0, [out];
	ld.param.u64 %rd1, [pred];
	mov.u32 %r0, %laneid;
	shfl.sync.down.b32 %r1|%p0, %r0, 1, 31, -1;
	selp.b32 %r2, 1, 0, %p0;
	mov.u32 %r3, %laneid;
	cvt.u64.u32 %rd2, %r3;
	shl.b64 %rd2, %rd2, 2;
	add.u64 %rd3, %rd0, %rd2;
	add.u64 %rd4, %rd1, %rd2;
	st.global.u32 [%rd3], %r1;
	st.global.u32 [%rd4], %r2;
	ret;
}
"""
    out = np.zeros(32, dtype=np.uint32)
    pred = np.zeros(32, dtype=np.uint32)
    result = run(src, grid=(1, 1, 1), block=(32, 1, 1),
                 buffers={0: out, 1: pred})
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    p = np.frombuffer(result.buffers["pred"], dtype=np.uint32)
    expect = np.arange(1, 33, dtype=np.uint32)
    expect[31] = 31  # j=32 > maxLane=31 -> own value, p=false
    np.testing.assert_array_equal(vals, expect)
    expect_p = np.ones(32, np.uint32)
    expect_p[31] = 0
    np.testing.assert_array_equal(p, expect_p)


def test_shfl_up_segmented_8wide():
    """c=0x1f07: segmask=0x1f, cval=7 -> 8-lane segments, up by 1."""
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry up(.param .u64 out)
{
	.reg .b32 %r<10>;
	.reg .b64 %rd<5>;
	ld.param.u64 %rd0, [out];
	mov.u32 %r0, %laneid;
	shfl.sync.up.b32 %r1, %r0, 1, 0x1f07, -1;
	mov.u32 %r5, %laneid;
	cvt.u64.u32 %rd1, %r5;
	shl.b64 %rd1, %rd1, 2;
	add.u64 %rd2, %rd0, %rd1;
	st.global.u32 [%rd2], %r1;
	ret;
}
"""
    out = np.zeros(32, dtype=np.uint32)
    result = run(src, grid=(1, 1, 1), block=(32, 1, 1), buffers={0: out})
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    expect = np.arange(32, dtype=np.uint32)
    expect[0::8] = [0, 8, 16, 24]  # segment-bottom lanes keep own value
    np.testing.assert_array_equal(vals, expect)


def test_shfl_idx_segmented_gather():
    """c=0x071f: segmask=7, cval=31 -> idx gathers bval&0x18 within segments."""
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry ix(.param .u64 out)
{
	.reg .b32 %r<10>;
	.reg .b64 %rd<5>;
	ld.param.u64 %rd0, [out];
	mov.u32 %r0, %laneid;
	shfl.sync.idx.b32 %r1, %r0, 16, 0x071f, -1;
	mov.u32 %r5, %laneid;
	cvt.u64.u32 %rd1, %r5;
	shl.b64 %rd1, %rd1, 2;
	add.u64 %rd2, %rd0, %rd1;
	st.global.u32 [%rd2], %r1;
	ret;
}
"""
    out = np.zeros(32, dtype=np.uint32)
    result = run(src, grid=(1, 1, 1), block=(32, 1, 1), buffers={0: out})
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    # j = (lane & 7) | (16 & ~7) = (lane&7) | 16
    expect = np.array([(lane & 7) | 16 for lane in range(32)], np.uint32)
    np.testing.assert_array_equal(vals, expect)


def test_shfl_membermask_violation_raises():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry bad(.param .u64 out)
{
	.reg .b32 %r<10>;
	ld.param.u64 %rd0, [out];
	mov.u32 %r0, %laneid;
	shfl.sync.bfly.b32 %r1, %r0, 16, 31, 0x0000ffff;
	ret;
}
"""
    with pytest.raises(SimError, match="membermask"):
        run(src, grid=(1, 1, 1), block=(32, 1, 1),
            buffers={0: np.zeros(4, np.uint8)})


def test_vote_all_any_eq_ballot():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry vt(.param .u64 out)
{
	.reg .b32 %r<10>;
	.reg .pred %p<5>;
	.reg .b64 %rd<5>;
	ld.param.u64 %rd0, [out];
	mov.u32 %r0, %laneid;
	and.b32 %r1, %r0, 1;
	setp.eq.u32 %p0, %r1, 0;         // even lanes true
	vote.sync.all.pred %p1, %p0, 0xffffffff;
	vote.sync.any.pred %p2, %p0, 0xffffffff;
	vote.sync.eq.pred %p3, %p0, 0xffffffff;
	vote.sync.ballot.b32 %r2, %p0, 0xffffffff;
	selp.b32 %r3, 1, 0, %p1;
	selp.b32 %r4, 1, 0, %p2;
	selp.b32 %r5, 1, 0, %p3;
	mov.u32 %r6, %laneid;
	shl.b32 %r7, %r6, 2;
	cvt.u64.u32 %rd1, %r7;
	add.u64 %rd2, %rd0, %rd1;
	st.global.u32 [%rd2], %r3;        // all  -> [0:32]
	add.u64 %rd3, %rd2, 128;
	st.global.u32 [%rd3], %r4;        // any  -> [32:64]
	add.u64 %rd4, %rd2, 256;
	st.global.u32 [%rd4], %r5;        // eq   -> [64:96]
	add.u64 %rd5, %rd2, 384;
	st.global.u32 [%rd5], %r2;        // ballot -> [96]
	ret;
}
"""
    out = np.zeros(128, dtype=np.uint32)
    result = run(src, grid=(1, 1, 1), block=(32, 1, 1), buffers={0: out})
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    np.testing.assert_array_equal(vals[0:32], 0)      # all: not all even
    np.testing.assert_array_equal(vals[32:64], 1)     # any: some even
    np.testing.assert_array_equal(vals[64:96], 0)     # eq: votes differ
    assert vals[96] == 0x55555555                     # ballot


def test_redux_ops():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry rx(.param .u64 out)
{
	.reg .b32 %r<10>;
	.reg .b64 %rd<5>;
	ld.param.u64 %rd0, [out];
	mov.u32 %r0, %laneid;
	redux.sync.add.u32 %r1, %r0, 0xffffffff;
	redux.sync.max.s32 %r2, %r0, 0xffffffff;
	redux.sync.min.s32 %r3, %r0, 0xffffffff;
	redux.sync.and.b32 %r4, %r0, 0xffffffff;
	redux.sync.or.b32 %r5, %r0, 0xffffffff;
	redux.sync.xor.b32 %r6, %r0, 0xffffffff;
	mov.u32 %r7, %laneid;
	shl.b32 %r8, %r7, 2;
	cvt.u64.u32 %rd1, %r8;
	add.u64 %rd2, %rd0, %rd1;
	st.global.u32 [%rd2], %r1;
	st.global.u32 [%rd0+128], %r2;
	st.global.u32 [%rd0+132], %r3;
	st.global.u32 [%rd0+136], %r4;
	st.global.u32 [%rd0+140], %r5;
	st.global.u32 [%rd0+144], %r6;
	ret;
}
"""
    out = np.zeros(64, dtype=np.uint32)
    result = run(src, grid=(1, 1, 1), block=(32, 1, 1), buffers={0: out})
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    np.testing.assert_array_equal(vals[:32], np.full(32, 496))   # sum 0..31
    assert vals[32] == 31    # max
    assert vals[33] == 0     # min
    assert vals[34] == 0     # and of 0..31
    assert vals[35] == 31    # or of 0..31
    assert vals[36] == 0     # xor 0..31 (each bit appears 16 times)


def test_elect_sync_leader():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry el(.param .u64 out)
{
	.reg .b32 %r<10>;
	.reg .pred %p<5>;
	.reg .b64 %rd<5>;
	ld.param.u64 %rd0, [out];
	mov.u32 %r0, %laneid;
	elect.sync %r1|%p0, 0xffffffff;
	selp.b32 %r2, 1, 0, %p0;
	mov.u32 %r3, %laneid;
	cvt.u64.u32 %rd1, %r3;
	shl.b64 %rd1, %rd1, 2;
	add.u64 %rd2, %rd0, %rd1;
	st.global.u32 [%rd2], %r1;
	add.u64 %rd3, %rd2, 128;
	st.global.u32 [%rd3], %r2;
	ret;
}
"""
    out = np.zeros(64, dtype=np.uint32)
    result = run(src, grid=(1, 1, 1), block=(32, 1, 1), buffers={0: out})
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    np.testing.assert_array_equal(vals[:32], 0)       # leader is lane 0
    np.testing.assert_array_equal(vals[32:64],
                                  (np.arange(32) == 0).astype(np.uint32))


def test_elect_and_activemask_under_divergence():
    """Diverged halves elect their own leader; activemask sees half-warp."""
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry dv(.param .u64 out)
{
	.reg .b32 %r<10>;
	.reg .pred %p<5>;
	.reg .b64 %rd<5>;
	ld.param.u64 %rd0, [out];
	mov.u32 %r0, %tid.x;
	setp.lt.u32 %p0, %r0, 16;
	@%p0 bra TOP;
	// bottom half: lanes 16..31
	elect.sync %r1|%p1, 0xffff0000;
	activemask %r2;
	selp.b32 %r3, 1, 0, %p1;
	mov.u32 %r4, 1;
	bra END;
TOP:
	elect.sync %r1|%p1, 0x0000ffff;
	activemask %r2;
	selp.b32 %r3, 1, 0, %p1;
	mov.u32 %r4, 0;
END:
	st.global.u32 [%rd0], %r1;        // leader lane
	st.global.u32 [%rd0+4], %r2;      // activemask
	@%p1 st.global.u32 [%rd0+8], %r4; // half marker, stored by the leader only
	ret;
}
"""
    out = np.zeros(4, dtype=np.uint32)
    # both halves write the same slots; deterministic token order means the
    # bottom half (lane 16 leader, mask 0xffff0000) lands last
    result = run(src, grid=(1, 1, 1), block=(32, 1, 1),
                 buffers={0: np.zeros(16, np.uint8)})
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    assert vals[0] == 16            # bottom-half leader
    assert vals[1] == 0xFFFF0000    # bottom-half activemask
    assert vals[2] == 1             # half marker via predicated store


def test_bar_warp_sync_allowed_under_divergence():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry bw(.param .u64 out)
{
	.reg .b32 %r<10>;
	.reg .pred %p<5>;
	ld.param.u64 %rd0, [out];
	mov.u32 %r0, %tid.x;
	setp.lt.u32 %p0, %r0, 16;
	@%p0 bra TOP;
	bar.warp.sync 0xffff0000;
	bra END;
TOP:
	bar.warp.sync 0x0000ffff;
END:
	ret;
}
"""
    run(src, grid=(1, 1, 1), block=(32, 1, 1),
        buffers={0: np.zeros(4, np.uint8)})  # no DivergentBarrierError


def test_bar_sync_still_rejected_under_divergence():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry bs(.param .u64 out)
{
	.reg .b32 %r<10>;
	.reg .pred %p<5>;
	ld.param.u64 %rd0, [out];
	mov.u32 %r0, %tid.x;
	setp.lt.u32 %p0, %r0, 16;
	@%p0 bra TOP;
	bra END;
TOP:
	bar.sync 0;
END:
	ret;
}
"""
    with pytest.raises(DivergentBarrierError):
        run(src, grid=(1, 1, 1), block=(32, 1, 1),
            buffers={0: np.zeros(4, np.uint8)})


def test_activemask_converged():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry am(.param .u64 out)
{
	.reg .b32 %r<5>;
	ld.param.u64 %rd0, [out];
	activemask %r0;
	st.global.u32 [%rd0], %r0;
	ret;
}
"""
    result = run(src, grid=(1, 1, 1), block=(32, 1, 1),
                 buffers={0: np.zeros(4, np.uint8)})
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    assert vals[0] == 0xFFFFFFFF


# -- atomics ---------------------------------------------------------------

_ATOM_SRC = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry at(.param .u64 out, .param .u64 acc)
{
	.reg .b32 %r<10>;
	.reg .b64 %rd<10>;
	.reg .pred %p<5>;
	ld.param.u64 %rd0, [out];
	ld.param.u64 %rd1, [acc];
	mov.u32 %r0, %laneid;
	setp.eq.u32 %p0, %r0, 0;
	mov.u32 %r1, 1;
	atom.global.add.u32 %r2, [%rd1], %r1;    // all lanes: old = lane index
	mov.u32 %r3, 100;
	red.global.add.u32 [%rd1], %r3;          // all lanes: +100
	@%p0 atom.global.cas.u32 %r4, [%rd1], 132, 7;   // no match
	@%p0 atom.global.cas.u32 %r6, [%rd1], 3232, 99; // match -> acc = 99
	@%p0 atom.global.exch.u32 %r5, [%rd1], 55;      // acc = 55, old = 99
	cvt.u64.u32 %rd2, %r0;
	shl.b64 %rd2, %rd2, 2;
	add.u64 %rd3, %rd0, %rd2;
	st.global.u32 [%rd3], %r2;
	@%p0 st.global.u32 [%rd0+128], %r4;
	@%p0 st.global.u32 [%rd0+132], %r5;
	@%p0 st.global.u32 [%rd0+136], %r6;
	ret;
}
"""


def test_atomics_serial_semantics():
    out = np.zeros(64, dtype=np.uint32)
    acc = np.zeros(1, dtype=np.uint32)
    result = run(_ATOM_SRC, grid=(1, 1, 1), block=(32, 1, 1),
                 buffers={0: out, 1: acc})
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    accv = np.frombuffer(result.buffers["acc"], dtype=np.uint32)
    # atom.add returns the OLD value; 32 serialized lanes see 0..31
    np.testing.assert_array_equal(vals[:32], np.arange(32))
    # acc: 32 adds + 32*100 reds = 3232; cas(132) no-match; cas(3232->99);
    # exch(55) returns the pre-exch value 99
    assert accv[0] == 55
    assert vals[32] == 3232  # cas(132) old (no match, unchanged)
    assert vals[33] == 99    # exch old (acc was 99 after the matched cas)
    assert vals[34] == 3232  # matched-cas old


def test_atom_shared_window_address():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry as(.param .u64 out)
{
	.reg .b32 %r<10>;
	.reg .b64 %rd<10>;
	ld.param.u64 %rd0, [out];
	mov.u32 %r0, %tid.x;
	mov.b32 %r1, smem0;
	atom.shared.add.u32 %r2, [%r1], 1;
	bar.sync 0;
	ld.shared.u32 %r3, [%r1];
	cvt.u64.u32 %rd1, %r0;
	shl.b64 %rd1, %rd1, 2;
	add.u64 %rd2, %rd0, %rd1;
	st.global.u32 [%rd2], %r3;
	ret;
	.shared .b32 smem0;
}
"""
    out = np.zeros(32, dtype=np.uint32)
    result = run(src, grid=(1, 1, 1), block=(32, 1, 1), buffers={0: out})
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    np.testing.assert_array_equal(vals, np.full(32, 32))


def test_atom_float_add():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry af(.param .u64 acc)
{
	.reg .f32 %f<5>;
	.reg .b64 %rd<5>;
	ld.param.u64 %rd0, [acc];
	atom.global.add.f32 %f0, [%rd0], 0f3F800000;
	ret;
}
"""
    acc = np.zeros(1, dtype=np.float32)
    result = run(src, grid=(1, 1, 1), block=(32, 1, 1), buffers={0: acc})
    vals = np.frombuffer(result.buffers["acc"], dtype=np.float32)
    assert vals[0] == np.float32(32.0)


# -- cvta window conversions ----------------------------------------------

def test_cvta_shared_window_roundtrip():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.extern .shared .b8 dyn_smem[];
.visible .entry cv(.param .u64 out)
{
	.reg .b32 %r<10>;
	.reg .b64 %rd<10>;
	.reg .pred %p<5>;
	ld.param.u64 %rd0, [out];
	mov.u64 %rd1, dyn_smem;
	cvta.to.shared.u64 %rd2, %rd1;   // generic -> window offset
	cvta.shared.u64 %rd3, %rd2;      // window -> generic
	setp.eq.u64 %p0, %rd3, %rd1;
	selp.b32 %r0, 1, 0, %p0;
	st.global.u32 [%rd0], %r0;
	ret;
}
"""
    result = run(src, grid=(1, 1, 1), block=(32, 1, 1),
                 buffers={0: np.zeros(4, np.uint8)}, dyn_smem=64)
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    assert vals[0] == 1


def test_cvta_to_shared_yields_window_offset():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.extern .shared .b8 dyn_smem[];
.visible .entry cw(.param .u64 out)
{
	.reg .b32 %r<10>;
	.reg .b64 %rd<10>;
	ld.param.u64 %rd0, [out];
	mov.u64 %rd1, dyn_smem;
	cvta.to.shared.u64 %rd2, %rd1;
	// window offset must fit in 32 bits and be small
	setp.lt.u64 %p0, %rd2, 0x100000000;
	selp.b32 %r0, 1, 0, %p0;
	st.global.u32 [%rd0], %r0;
	ret;
}
"""
    result = run(src, grid=(1, 1, 1), block=(32, 1, 1),
                 buffers={0: np.zeros(4, np.uint8)}, dyn_smem=64)
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    assert vals[0] == 1


# -- approx float ops -------------------------------------------------------

def test_rsqrt_approx_matches_numpy():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry rs(.param .u64 a, .param .u64 out)
{
	.reg .f32 %f<5>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd0, [a];
	ld.param.u64 %rd1, [out];
	mov.u32 %r0, %tid.x;
	cvt.u64.u32 %rd2, %r0;
	shl.b64 %rd2, %rd2, 2;
	add.u64 %rd3, %rd0, %rd2;
	ld.global.f32 %f0, [%rd3];
	rsqrt.approx.f32 %f1, %f0;
	add.u64 %rd4, %rd1, %rd2;
	st.global.f32 [%rd4], %f1;
	ret;
}
"""
    a = np.abs(np.random.randn(64).astype(np.float32)) + 0.1
    out = np.zeros(64, dtype=np.float32)
    result = run(src, grid=(1, 1, 1), block=(64, 1, 1),
                 buffers={0: a, 1: out})
    vals = np.frombuffer(result.buffers["out"], dtype=np.float32)
    # Tier C stand-in: correctly rounded from exact input (hardware differs
    # by its ~2ulp approx error)
    np.testing.assert_allclose(vals, 1 / np.sqrt(a), rtol=1e-6)


def test_rsqrt_specials():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry sp(.param .u64 out)
{
	.reg .f32 %f<5>;
	ld.param.u64 %rd0, [out];
	mov.f32 %f0, 0fC0000000;        // -2.0 -> NaN
	rsqrt.approx.f32 %f1, %f0;
	mov.f32 %f2, 0f00000000;        // +0 -> +inf
	rsqrt.approx.f32 %f3, %f2;
	mov.u32 %r0, %tid.x;
	setp.eq.u32 %p0, %r0, 0;
	selp.b32 %f4, %f1, %f3, %p0;
	st.global.f32 [%rd0], %f4;
	ret;
}
"""
    result = run(src, grid=(1, 1, 1), block=(2, 1, 1),
                 buffers={0: np.zeros(8, np.uint8)})
    vals = np.frombuffer(result.buffers["out"], dtype=np.float32)
    # deterministic token order: last writer is lane 1 (+0 -> +inf)
    assert vals[0] == np.float32("inf")


def test_div_rn_bit_exact_vs_numpy():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry dv(.param .u64 a, .param .u64 out)
{
	.reg .f32 %f<5>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd0, [a];
	ld.param.u64 %rd1, [out];
	mov.u32 %r0, %tid.x;
	cvt.u64.u32 %rd2, %r0;
	shl.b64 %rd2, %rd2, 2;
	add.u64 %rd3, %rd0, %rd2;
	ld.global.f32 %f0, [%rd3];
	div.rn.f32 %f1, %f0, 0f40200000;
	add.u64 %rd4, %rd1, %rd2;
	st.global.f32 [%rd4], %f1;
	ret;
}
"""
    a = (np.random.randn(64).astype(np.float32) * np.float32(7.0))
    out = np.zeros(64, dtype=np.float32)
    result = run(src, grid=(1, 1, 1), block=(64, 1, 1),
                 buffers={0: a, 1: out})
    vals = np.frombuffer(result.buffers["out"], dtype=np.float32)
    np.testing.assert_array_equal(vals, a / np.float32(2.5))


# -- the M1 milestone: real-kernel rms_norm --------------------------------

def _load_build_rms_norm():
    """Import examples/hopper/rms_norm.py without jax installed.

    Only main()/rms_norm_ref touch jax; build_rms_norm is pure pyptx.  Stub
    the jax modules only when jax is genuinely absent so dev machines with
    jax keep their real module.
    """
    try:
        import jax  # noqa: F401
    except ImportError:
        for name in ("jax", "jax.numpy"):
            stub = types.ModuleType(name)
            stub.__spec__ = importlib.machinery.ModuleSpec(name, None)
            stub.__path__ = []
            sys.modules[name] = stub
        sys.modules["jax"].numpy = sys.modules["jax.numpy"]
    spec = importlib.util.spec_from_file_location(
        "rms_norm_example", ROOT / "examples" / "hopper" / "rms_norm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_rms_norm


@pytest.mark.parametrize("B,N", [(3, 64), (2, 256), (2, 1024)])
def test_rms_norm_matches_numpy(B, N):
    build = _load_build_rms_norm()
    k = build(B, N)
    x = np.random.randn(B, N).astype(np.float32)
    w = np.random.randn(N).astype(np.float32)
    y = k.simulate(x, w)
    ref = x * (1 / np.sqrt((x * x).mean(axis=1, keepdims=True) + 1e-6)) * w
    # rsqrt.approx stand-in is correctly rounded; allow tiny slack
    assert np.allclose(y, ref, rtol=1e-5, atol=1e-6), \
        np.abs(y - ref).max()
