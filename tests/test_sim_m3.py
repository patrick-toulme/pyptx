"""M3: asynchronous copies, mbarriers, chaos mode.

Covers the cp.async group model (issue-time read / landing-time write),
the mbarrier phase model with token parking, the cross-token producer /
consumer patterns these enable, and chaos-mode schedule invariance —
including the Ampere *pipelined* GEMM (examples/ampere/
gemm_highperf_ampere.py) running bit-exact through Kernel.simulate().
"""

import re
import types
from pathlib import Path

import numpy as np
import pytest

from pyptx.sim import run
from pyptx.sim.errors import SimError, SimDeadlockError, UnsupportedPTXError
from pyptx.sim.state import TmaDescriptor

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _bytes_view(res, name, dtype):
    return np.frombuffer(res.buffers[name], dtype)


PROLOG = """
.version 8.5
.target sm_80
.address_size 64
.visible .entry k(.param .u64 G, .param .u64 out)
{
	.reg .b32 %r<20>;
	.reg .b64 %rd<10>;
	.reg .pred %p<5>;
	.shared .align 16 .b8 sm[256];
	ld.param.u64 %rd0, [G];
	ld.param.u64 %rd1, [out];
	mov.u32 %r0, %laneid;
	mov.b32 %r2, sm;
"""


def _copy_kernel(body: str, *, sm_bytes: int = 256) -> str:
    return f"""
.version 8.5
.target sm_80
.address_size 64
.visible .entry k(.param .u64 G, .param .u64 out)
{{
	.reg .b32 %r<20>;
	.reg .b64 %rd<10>;
	.reg .pred %p<5>;
	.shared .align 16 .b8 sm[{sm_bytes}];
	ld.param.u64 %rd0, [G];
	ld.param.u64 %rd1, [out];
	mov.u32 %r0, %laneid;
	mov.u32 %r7, %tid.x;
	mov.b32 %r2, sm;
{body}
}}
"""


# ---------------------------------------------------------------------------
# cp.async: basic copies, zero-fill variants, group ordering
# ---------------------------------------------------------------------------

def test_cp_async_basic_copy():
    """Each lane copies 16B; after wait_group 0 the data is in smem."""
    body = """
	mul.lo.u32 %r1, %r0, 16;
	cvt.u64.u32 %rd2, %r1;
	add.s64 %rd3, %rd0, %rd2;
	add.u32 %r4, %r2, %r1;
	cp.async.cg.shared.global [%r4], [%rd3], 16;
	cp.async.commit_group;
	cp.async.wait_group 0;
	// lane 0 dumps three words of what landed
	setp.eq.u32 %p0, %r0, 0;
	@!%p0 bra DONE;
	ld.shared.u32 %r8, [%r2+0];
	ld.shared.u32 %r9, [%r2+4];
	ld.shared.u32 %r10, [%r2+496];
	st.global.u32 [%rd1], %r8;
	st.global.u32 [%rd1+4], %r9;
	st.global.u32 [%rd1+8], %r10;
DONE:
	ret;
"""
    g = np.arange(1024, dtype=np.uint8) + 1
    res = run(_copy_kernel(body, sm_bytes=1024),
              grid=(1, 1, 1), block=(32, 1, 1),
              buffers={0: g, 1: np.zeros(12, np.uint8)})
    v = _bytes_view(res, "out", np.uint32)
    assert v[0] == int.from_bytes(g[0:4], "little")    # lane 0, smem[0:4]
    assert v[1] == int.from_bytes(g[4:8], "little")    # lane 0, smem[4:8]
    assert v[2] == int.from_bytes(g[496:500], "little")  # lane 31's copy


def test_cp_async_src_size_zero_fill():
    """cp-size 16 with src-size 4: 4 real bytes + 12 zeros."""
    body = """
	mul.lo.u32 %r1, %r0, 16;
	cvt.u64.u32 %rd2, %r1;
	add.s64 %rd3, %rd0, %rd2;
	add.u32 %r4, %r2, %r1;
	cp.async.cg.shared.global [%r4], [%rd3], 16, 4;
	cp.async.commit_group;
	cp.async.wait_group 0;
	setp.eq.u32 %p0, %r0, 0;
	@!%p0 bra DONE;
	ld.shared.u32 %r8, [%r2+0];
	ld.shared.u32 %r9, [%r2+4];
	st.global.u32 [%rd1], %r8;
	st.global.u32 [%rd1+4], %r9;
DONE:
	ret;
"""
    g = np.arange(16, dtype=np.uint8) + 0x50
    res = run(_copy_kernel(body), grid=(1, 1, 1), block=(4, 1, 1),
              buffers={0: g, 1: np.zeros(8, np.uint8)})
    v = _bytes_view(res, "out", np.uint32)
    assert v[0] == int.from_bytes(g[0:4], "little")
    assert v[1] == 0


def test_cp_async_src_size_zero_skips_source():
    """src-size 0: all zeros and the source is not read at all."""
    body = """
	mov.u32 %r1, 16;
	cvt.u64.u32 %rd2, %r1;
	add.s64 %rd3, %rd0, %rd2;   // out-of-bounds source!
	add.u32 %r4, %r2, %r0;
	cp.async.cg.shared.global [%r4], [%rd3], 16, 0;
	cp.async.commit_group;
	cp.async.wait_group 0;
	setp.eq.u32 %p0, %r0, 0;
	@!%p0 bra DONE;
	ld.shared.u32 %r8, [%r2+0];
	st.global.u32 [%rd1], %r8;
DONE:
	ret;
"""
    g = np.arange(16, dtype=np.uint8) + 1
    res = run(_copy_kernel(body), grid=(1, 1, 1), block=(4, 1, 1),
              buffers={0: g, 1: np.zeros(4, np.uint8)})
    assert _bytes_view(res, "out", np.uint32)[0] == 0


def test_cp_async_ignore_src_predicate():
    """A .pred 4th operand means ignore-src: pred true -> zeros, no read."""
    body = """
	setp.eq.u32 %p1, %r0, 0;    // lane 0 ignores the source
	mul.lo.u32 %r1, %r0, 16;
	cvt.u64.u32 %rd2, %r1;
	add.s64 %rd3, %rd0, %rd2;
	add.u32 %r4, %r2, %r1;
	cp.async.cg.shared.global [%r4], [%rd3], 16, %p1;
	cp.async.commit_group;
	cp.async.wait_group 0;
	setp.eq.u32 %p0, %r0, 0;
	@!%p0 bra DONE;
	ld.shared.u32 %r8, [%r2+0];
	ld.shared.u32 %r9, [%r2+16];
	st.global.u32 [%rd1], %r8;
	st.global.u32 [%rd1+4], %r9;
DONE:
	ret;
"""
    g = np.arange(32, dtype=np.uint8) + 0x60
    res = run(_copy_kernel(body), grid=(1, 1, 1), block=(2, 1, 1),
              buffers={0: g, 1: np.zeros(8, np.uint8)})
    v = _bytes_view(res, "out", np.uint32)
    assert v[0] == 0            # lane 0: ignored source -> zeros
    assert v[1] == int.from_bytes(g[16:20], "little")  # lane 1: real copy


def test_cp_async_wait_group_keeps_newest_pending():
    """wait_group N lands all but the newest N groups of this thread."""
    body = """
	// stage 1: copy to sm+0, commit; stage 2: copy to sm+128, commit
	cvt.u64.u32 %rd2, %r0;
	add.s64 %rd3, %rd0, %rd2;
	mov.b32 %r4, 0;
	add.u32 %r5, %r2, 0;
	cp.async.cg.shared.global [%r5], [%rd3], 16;
	cp.async.commit_group;
	add.u32 %r5, %r2, 128;
	add.s64 %rd3, %rd0, 128;
	cp.async.cg.shared.global [%r5], [%rd3], 16;
	cp.async.commit_group;
	cp.async.wait_group 1;      // newest group (sm+128) stays pending
	setp.eq.u32 %p0, %r0, 0;
	@!%p0 bra DONE;
	ld.shared.u32 %r8, [%r2+0];
	ld.shared.u32 %r9, [%r2+128];
	st.global.u32 [%rd1], %r8;
	st.global.u32 [%rd1+4], %r9;
DONE:
	ret;
"""
    g = np.arange(256, dtype=np.uint8) + 1
    res = run(_copy_kernel(body), grid=(1, 1, 1), block=(1, 1, 1),
              buffers={0: g, 1: np.zeros(8, np.uint8)})
    v = _bytes_view(res, "out", np.uint32)
    assert v[0] == int.from_bytes(g[0:4], "little")   # landed group
    assert v[1] == 0                                   # pending group: stale


def test_cp_async_wait_all_lands_everything():
    body = """
	cvt.u64.u32 %rd2, %r0;
	add.s64 %rd3, %rd0, %rd2;
	add.u32 %r5, %r2, 0;
	cp.async.cg.shared.global [%r5], [%rd3], 16;
	add.u32 %r5, %r2, 128;
	add.s64 %rd3, %rd0, 128;
	cp.async.cg.shared.global [%r5], [%rd3], 16;
	cp.async.wait_all;          // includes uncommitted copies
	setp.eq.u32 %p0, %r0, 0;
	@!%p0 bra DONE;
	ld.shared.u32 %r8, [%r2+0];
	ld.shared.u32 %r9, [%r2+128];
	st.global.u32 [%rd1], %r8;
	st.global.u32 [%rd1+4], %r9;
DONE:
	ret;
"""
    g = np.arange(256, dtype=np.uint8) + 1
    res = run(_copy_kernel(body), grid=(1, 1, 1), block=(1, 1, 1),
              buffers={0: g, 1: np.zeros(8, np.uint8)})
    v = _bytes_view(res, "out", np.uint32)
    assert v[0] == int.from_bytes(g[0:4], "little")
    assert v[1] == int.from_bytes(g[128:132], "little")


def test_cp_async_groups_are_per_lane():
    """Each thread's groups are independent: lane 0 waits, lane 1 doesn't."""
    body = """
	mul.lo.u32 %r1, %r0, 16;
	cvt.u64.u32 %rd2, %r1;
	add.s64 %rd3, %rd0, %rd2;
	add.u32 %r4, %r2, %r1;
	cp.async.cg.shared.global [%r4], [%rd3], 16;
	cp.async.commit_group;
	setp.eq.u32 %p1, %r0, 0;
	@!%p1 bra SKIP_WAIT;
	cp.async.wait_group 0;
SKIP_WAIT:
	bar.sync 0;                 // everyone meets; lane 1 copy still pending
	setp.eq.u32 %p0, %r0, 0;
	@!%p0 bra DONE;
	ld.shared.u32 %r8, [%r2+0];
	ld.shared.u32 %r9, [%r2+16];
	st.global.u32 [%rd1], %r8;
	st.global.u32 [%rd1+4], %r9;
DONE:
	ret;
"""
    g = np.arange(32, dtype=np.uint8) + 1
    res = run(_copy_kernel(body), grid=(1, 1, 1), block=(2, 1, 1),
              buffers={0: g, 1: np.zeros(8, np.uint8)})
    v = _bytes_view(res, "out", np.uint32)
    assert v[0] == int.from_bytes(g[0:4], "little")   # lane 0 waited
    assert v[1] == 0                                   # lane 1 did not


def test_cp_async_pending_copies_land_at_thread_exit():
    """A thread that retires with unwaited copies still lands them: warp 0
    issues and exits without any wait; warp 1 (scheduled after warp 0 runs
    to completion) reads what landed."""
    body = """
	setp.lt.u32 %p3, %r7, 32;      // warp 0 produces, warp 1 checks
	@!%p3 bra CHECK;
	mul.lo.u32 %r1, %r0, 4;
	cvt.u64.u32 %rd2, %r1;
	add.s64 %rd3, %rd0, %rd2;
	add.u32 %r4, %r2, %r1;
	cp.async.ca.shared.global [%r4], [%rd3], 4;
	cp.async.commit_group;
	// no wait at all: the copy must land when the thread retires
	ret;
CHECK:
	bar.sync 0;                    // warp 0 has retired; copies landed
	setp.eq.u32 %p0, %r7, 32;
	@!%p0 bra DONE;
	ld.shared.u32 %r8, [%r2+0];
	st.global.u32 [%rd1], %r8;
DONE:
	ret;
"""
    g = np.arange(16, dtype=np.uint8) + 0x90
    res = run(_copy_kernel(body), grid=(1, 1, 1), block=(64, 1, 1),
              buffers={0: g, 1: np.zeros(4, np.uint8)})
    assert _bytes_view(res, "out", np.uint32)[0] == int.from_bytes(g[0:4], "little")


def test_cp_async_bulk_cluster_tiered():
    """cp.async.bulk into .shared::cluster (and .reduce) stay tiered (M5)."""
    body = """
	cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r2], [%rd0], %r1, [%r2];
	ret;
"""
    with pytest.raises(UnsupportedPTXError) as ei:
        run(_copy_kernel(body), grid=(1, 1, 1), block=(1, 1, 1),
            buffers={0: np.zeros(16, np.uint8), 1: np.zeros(4, np.uint8)})
    assert "M5" in str(ei.value)


def test_cp_async_reduce_tiered():
    body = """
	cp.async.bulk.reduce.add.shared::cta.global [%r2], [%rd0], 4;
	ret;
"""
    with pytest.raises(UnsupportedPTXError) as ei:
        run(_copy_kernel(body), grid=(1, 1, 1), block=(1, 1, 1),
            buffers={0: np.zeros(16, np.uint8), 1: np.zeros(4, np.uint8)})
    assert "M5" in str(ei.value)


def test_cp_async_bad_cp_size_rejected():
    body = """
	cvt.u64.u32 %rd2, %r0;
	add.s64 %rd3, %rd0, %rd2;
	add.u32 %r4, %r2, 0;
	cp.async.cg.shared.global [%r4], [%rd3], 7;
	ret;
"""
    with pytest.raises(SimError, match="cp-size"):
        run(_copy_kernel(body), grid=(1, 1, 1), block=(1, 1, 1),
            buffers={0: np.zeros(16, np.uint8), 1: np.zeros(4, np.uint8)})


def test_cp_async_fast_mode_lands_at_issue():
    """strict_async=False: the copy is visible before the wait."""
    body = """
	cvt.u64.u32 %rd2, %r0;
	add.s64 %rd3, %rd0, %rd2;
	add.u32 %r4, %r2, 0;
	cp.async.cg.shared.global [%r4], [%rd3], 16;
	cp.async.commit_group;      // intentionally NOT waited
	setp.eq.u32 %p0, %r0, 0;
	@!%p0 bra DONE;
	ld.shared.u32 %r8, [%r2+0];
	st.global.u32 [%rd1], %r8;
DONE:
	ret;
"""
    g = np.arange(16, dtype=np.uint8) + 1
    res = run(_copy_kernel(body), grid=(1, 1, 1), block=(1, 1, 1),
              buffers={0: g, 1: np.zeros(4, np.uint8)}, strict_async=False)
    assert _bytes_view(res, "out", np.uint32)[0] == int.from_bytes(g[0:4], "little")


# ---------------------------------------------------------------------------
# fence / membar / nanosleep / griddepcontrol are accepted no-ops
# ---------------------------------------------------------------------------

def test_memory_ordering_ops_are_noops():
    body = """
	fence.acq_rel.cta;
	membar.gl;
	nanosleep.u32 100;
	griddepcontrol.wait;
	setp.eq.u32 %p0, %r0, 0;
	@!%p0 bra DONE;
	add.u32 %r4, %r2, 0;
	ld.global.u32 %r8, [%rd0];
	st.shared.u32 [%r4], %r8;
	fence.acquire.gpu;
	ld.shared.u32 %r9, [%r2+0];
	st.global.u32 [%rd1], %r9;
DONE:
	ret;
"""
    g = np.array([0xDEADBEEF], np.uint32).view(np.uint8).tobytes()
    res = run(_copy_kernel(body), grid=(1, 1, 1), block=(4, 1, 1),
              buffers={0: g, 1: np.zeros(4, np.uint8)})
    assert _bytes_view(res, "out", np.uint32)[0] == 0xDEADBEEF


# ---------------------------------------------------------------------------
# mbarrier: init / arrive / tx-count / phases
# ---------------------------------------------------------------------------

MBAR_PROLOG = """
.version 8.5
.target sm_80
.address_size 64
.visible .entry k(.param .u64 G, .param .u64 out)
{
	.reg .b32 %r<20>;
	.reg .b64 %rd<10>;
	.reg .pred %p<5>;
	.shared .align 16 .b8 sm[256];
	.shared .align 8 .b64 mbar;
	ld.param.u64 %rd0, [G];
	ld.param.u64 %rd1, [out];
	mov.u32 %r6, %tid.x;
	setp.eq.u32 %p3, %r6, 0;
	mov.b32 %r2, sm;
	mov.b32 %r3, mbar;
"""


def test_mbarrier_arrive_completes_phase_and_rearms():
    """32 lanes arrive on count-32; the phase completes and re-arms."""
    body = MBAR_PROLOG + """
	@%p3 mbarrier.init.shared.b64 [%r3], 32;
	bar.sync 0;
	mbarrier.arrive.shared.b64 %rd5, [%r3];      // all 32 lanes
	mbarrier.test_wait.parity.shared.b64 %p0, [%r3], 0;
	selp.u32 %r8, 1, 0, %p0;
	setp.eq.u32 %p4, %r6, 0;
	@!%p4 bra SKIP;
	st.global.u32 [%rd1], %r8;
SKIP:
	// second phase: everyone arrives again, parity 1 completes
	mbarrier.arrive.shared.b64 %rd6, [%r3];
	mbarrier.test_wait.parity.shared.b64 %p1, [%r3], 1;
	selp.u32 %r9, 7, 0, %p1;
	@!%p4 bra SKIP2;
	st.global.u32 [%rd1+4], %r9;
SKIP2:
	ret;
}
"""
    res = run(body, grid=(1, 1, 1), block=(32, 1, 1),
              buffers={0: np.zeros(4, np.uint8), 1: np.zeros(8, np.uint8)})
    v = _bytes_view(res, "out", np.uint32)
    assert v[0] == 1   # phase 0 completed
    assert v[1] == 7   # phase 1 completed (parity reuse)


def test_mbarrier_arrive_count_mismatch_is_error():
    body = MBAR_PROLOG + """
	@%p3 mbarrier.init.shared.b64 [%r3], 4;
	mbarrier.arrive.shared.b64 %rd5, [%r3], 8;   // > expected: negative
	ret;
}
"""
    with pytest.raises(SimError, match="negative|expected"):
        run(body, grid=(1, 1, 1), block=(1, 1, 1),
            buffers={0: np.zeros(4, np.uint8), 1: np.zeros(4, np.uint8)})


def test_mbarrier_nocomplete_may_not_complete_phase():
    body = MBAR_PROLOG + """
	@%p3 mbarrier.init.shared.b64 [%r3], 1;
	mbarrier.arrive.noComplete.shared.b64 %rd5, [%r3], 1;
	ret;
}
"""
    with pytest.raises(SimError, match="noComplete"):
        run(body, grid=(1, 1, 1), block=(1, 1, 1),
            buffers={0: np.zeros(4, np.uint8), 1: np.zeros(4, np.uint8)})


def test_mbarrier_expect_tx_complete_tx():
    """expect_tx raises the tx-count; complete_tx lowers it; phase completes."""
    body = MBAR_PROLOG + """
	@%p3 mbarrier.init.shared.b64 [%r3], 1;
	bar.sync 0;
	@%p3 bra PROD;
WAIT:
	mbarrier.try_wait.parity.shared.b64 %p2, [%r3], 0;
	@%p2 bra GOTIT;
	bra WAIT;
GOTIT:
	ld.shared.u32 %r8, [%r2+0];
	st.global.u32 [%rd1], %r8;
	bra DONE;
PROD:
	st.shared.u32 [%r2+0], %r6;
	mbarrier.arrive.expect_tx.shared.b64 %rd5, [%r3], 16;
	mbarrier.complete_tx.relaxed.shared.b64 [%r3], 16;
DONE:
	ret;
}
"""
    res = run(body, grid=(1, 1, 1), block=(64, 1, 1),
              buffers={0: np.zeros(4, np.uint8), 1: np.zeros(4, np.uint8)})
    assert _bytes_view(res, "out", np.uint32)[0] == 0  # phase completed, smem read


def test_mbarrier_complete_tx_overrun_is_error():
    body = MBAR_PROLOG + """
	@%p3 mbarrier.init.shared.b64 [%r3], 1;
	mbarrier.arrive.expect_tx.shared.b64 %rd5, [%r3], 8;
	mbarrier.complete_tx.relaxed.shared.b64 [%r3], 16;
	ret;
}
"""
    with pytest.raises(SimError, match="negative|expected"):
        run(body, grid=(1, 1, 1), block=(1, 1, 1),
            buffers={0: np.zeros(4, np.uint8), 1: np.zeros(4, np.uint8)})


def test_mbarrier_init_on_live_object_is_error():
    body = MBAR_PROLOG + """
	@%p3 mbarrier.init.shared.b64 [%r3], 1;
	mbarrier.init.shared.b64 [%r3], 1;
	ret;
}
"""
    with pytest.raises(SimError, match="invalidate"):
        run(body, grid=(1, 1, 1), block=(1, 1, 1),
            buffers={0: np.zeros(4, np.uint8), 1: np.zeros(4, np.uint8)})


def test_mbarrier_inval_allows_reinit():
    body = MBAR_PROLOG + """
	@%p3 mbarrier.init.shared.b64 [%r3], 1;
	mbarrier.inval.shared.b64 [%r3];
	@%p3 mbarrier.init.shared.b64 [%r3], 2;
	mbarrier.arrive.shared.b64 %rd5, [%r3];
	mbarrier.test_wait.parity.shared.b64 %p0, [%r3], 0;
	selp.u32 %r8, 1, 0, %p0;
	@!%p3 bra SKIP;
	st.global.u32 [%rd1], %r8;
SKIP:
	ret;
}
"""
    # expected=2, one arrive -> phase not complete
    res = run(body, grid=(1, 1, 1), block=(1, 1, 1),
              buffers={0: np.zeros(4, np.uint8), 1: np.zeros(4, np.uint8)})
    assert _bytes_view(res, "out", np.uint32)[0] == 0


def test_mbarrier_use_without_init_is_error():
    body = MBAR_PROLOG + """
	mbarrier.arrive.shared.b64 %rd5, [%r3];
	ret;
}
"""
    with pytest.raises(SimError, match="mbarrier.init"):
        run(body, grid=(1, 1, 1), block=(1, 1, 1),
            buffers={0: np.zeros(4, np.uint8), 1: np.zeros(4, np.uint8)})


# ---------------------------------------------------------------------------
# mbarrier + cp.async: producer / consumer across warps (parking model)
# ---------------------------------------------------------------------------

PIPELINE = """
.version 8.5
.target sm_80
.address_size 64
.visible .entry k(.param .u64 G, .param .u64 out)
{
	.reg .b32 %r<20>;
	.reg .b64 %rd<10>;
	.reg .pred %p<5>;
	.shared .align 16 .b8 sm[256];
	.shared .align 8 .b64 mbar0;
	.shared .align 8 .b64 mbar1;
	ld.param.u64 %rd0, [G];
	ld.param.u64 %rd1, [out];
	mov.u32 %r6, %tid.x;
	setp.eq.u32 %p3, %r6, 0;
	mov.b32 %r2, sm;
	mov.b32 %r3, mbar0;
	mov.b32 %r4, mbar1;
	@%p3 mbarrier.init.shared.b64 [%r3], 1;
	@%p3 mbarrier.init.shared.b64 [%r4], 63;
	bar.sync 0;
	@%p3 bra PROD;
WAIT1:
	mbarrier.try_wait.parity.shared.b64 %p2, [%r3], 0;
	@%p2 bra GOT1;
	bra WAIT1;
GOT1:
	ld.shared.u32 %r8, [%r2+0];
	st.global.u32 [%rd1+0], %r8;
	mbarrier.arrive.shared.b64 %rd5, [%r4];
WAIT2:
	mbarrier.try_wait.parity.shared.b64 %p4, [%r3], 1;
	@%p4 bra GOT2;
	bra WAIT2;
GOT2:
	ld.shared.u32 %r9, [%r2+4];
	st.global.u32 [%rd1+4], %r9;
	bra DONE;
PROD:
	cp.async.cg.shared.global [%r2], [%rd0], 16;
	cp.async.mbarrier.arrive.shared.b64 [%r3];
	mbarrier.arrive.shared.b64 %rd6, [%r3];
WAITP:
	mbarrier.try_wait.parity.shared.b64 %p5, [%r4], 0;
	@%p5 bra GOTP;
	bra WAITP;
GOTP:
	st.shared.u32 [%r2+4], %r6;
	mbarrier.arrive.shared.b64 %rd7, [%r3];
DONE:
	ret;
}
"""


def test_producer_consumer_pipeline():
    """The full async pipeline: cp.async lands, cp.async.mbarrier.arrive
    (net-zero without .noinc) + explicit arrive complete phase 0; the
    consumers wake, read the landed copy, signal mbar1; the producer wakes
    on mbar1, overwrites smem slot 4 and completes phase 1; consumers read
    the new value (parity reuse across two phases)."""
    g = np.arange(16, dtype=np.uint8) + 0x30
    out = np.zeros(8, np.uint8)
    res = run(PIPELINE, grid=(1, 1, 1), block=(64, 1, 1),
              buffers={0: g, 1: out})
    v = _bytes_view(res, "out", np.uint32)
    assert v[0] == int.from_bytes(g[0:4], "little")   # phase 0: landed copy
    assert v[1] == 0                                   # phase 1: producer wrote tid 0


def test_cp_async_mbarrier_arrive_noinc_arrives():
    """With .noinc the arrive-on really arrives (no explicit arrive needed)."""
    body = PIPELINE.replace(
        "\tcp.async.mbarrier.arrive.shared.b64 [%r3];\n\tmbarrier.arrive.shared.b64 %rd6, [%r3];\n",
        "\tcp.async.mbarrier.arrive.noinc.shared.b64 [%r3];\n")
    g = np.arange(16, dtype=np.uint8) + 0x30
    out = np.zeros(8, np.uint8)
    res = run(body, grid=(1, 1, 1), block=(64, 1, 1), buffers={0: g, 1: out})
    v = _bytes_view(res, "out", np.uint32)
    assert v[0] == int.from_bytes(g[0:4], "little")


def test_cp_async_mbarrier_arrive_lands_copies():
    """The arrive-on lands this thread's copies: a consumer woken by a
    LATER arrive still sees the data (completion precedes the arrival)."""
    body = PIPELINE.replace(
        "\tcp.async.cg.shared.global [%r2], [%rd0], 16;\n\tcp.async.mbarrier.arrive.shared.b64 [%r3];\n",
        "\tcp.async.cg.shared.global [%r2], [%rd0], 16;\n\tcp.async.mbarrier.arrive.shared.b64 [%r3];\n"
        "\tcp.async.cg.shared.global [%r2+64], [%rd0+64], 16;\n\tcp.async.mbarrier.arrive.noinc.shared.b64 [%r3];\n")
    g = np.arange(128, dtype=np.uint8) + 0x40
    out = np.zeros(8, np.uint8)
    res = run(body, grid=(1, 1, 1), block=(64, 1, 1), buffers={0: g, 1: out})
    v = _bytes_view(res, "out", np.uint32)
    assert v[0] == int.from_bytes(g[0:4], "little")


# ---------------------------------------------------------------------------
# test_wait poll semantics (documented starvation)
# ---------------------------------------------------------------------------

def test_test_wait_polls_without_parking():
    """test_wait returns immediately: satisfied when the phase is done."""
    body = MBAR_PROLOG + """
	@%p3 mbarrier.init.shared.b64 [%r3], 32;
	bar.sync 0;
	mbarrier.arrive.shared.b64 %rd5, [%r3];
	mbarrier.test_wait.parity.shared.b64 %p0, [%r3], 0;
	selp.u32 %r8, 1, 0, %p0;
	@!%p3 bra SKIP;
	st.global.u32 [%rd1], %r8;
SKIP:
	ret;
}
"""
    res = run(body, grid=(1, 1, 1), block=(32, 1, 1),
              buffers={0: np.zeros(4, np.uint8), 1: np.zeros(4, np.uint8)})
    assert _bytes_view(res, "out", np.uint32)[0] == 1


def test_test_wait_spin_starves_documented():
    """A test_wait spin loop cannot make progress under the sequential
    scheduler (the waiting token never yields) — the documented stand-in
    for hardware.  Use try_wait (parks) for cross-token waits."""
    body = MBAR_PROLOG + """
	@%p3 mbarrier.init.shared.b64 [%r3], 1;
	bar.sync 0;
	@%p3 bra PROD;
WAIT:
	mbarrier.test_wait.parity.shared.b64 %p2, [%r3], 0;
	@%p2 bra GOTIT;
	bra WAIT;
GOTIT:
	bra DONE;
PROD:
	mbarrier.arrive.shared.b64 %rd5, [%r3];
DONE:
	ret;
}
"""
    with pytest.raises(SimError, match="step limit"):
        run(body, grid=(1, 1, 1), block=(2, 1, 1),
            buffers={0: np.zeros(4, np.uint8), 1: np.zeros(4, np.uint8)},
            max_steps=50_000)


# ---------------------------------------------------------------------------
# chaos mode
# ---------------------------------------------------------------------------

def _chaos_body() -> str:
    """Producer/consumer pipeline whose result depends on sync correctness."""
    return PIPELINE


@pytest.mark.parametrize("seed", [1, 7, 42, 12345])
def test_chaos_schedule_invariance_pipeline(seed):
    g = np.arange(16, dtype=np.uint8) + 0x30
    out = np.zeros(8, np.uint8)
    res = run(_chaos_body(), grid=(1, 1, 1), block=(64, 1, 1),
              buffers={0: g, 1: out}, chaos=seed)
    v = _bytes_view(res, "out", np.uint32)
    assert v[0] == int.from_bytes(g[0:4], "little")
    assert v[1] == 0


def test_chaos_matches_deterministic_pipeline():
    g = np.arange(16, dtype=np.uint8) + 0x30
    det = run(_chaos_body(), grid=(1, 1, 1), block=(64, 1, 1),
              buffers={0: g, 1: np.zeros(8, np.uint8)})
    for seed in (3, 99):
        cha = run(_chaos_body(), grid=(1, 1, 1), block=(64, 1, 1),
                  buffers={0: g, 1: np.zeros(8, np.uint8)}, chaos=seed)
        assert bytes(det.buffers["out"]) == bytes(cha.buffers["out"])


def test_chaos_detects_missing_sync():
    """Without a barrier between the writer warp and the reader warp, the
    deterministic schedule hides the race (writer runs first) but chaos
    scheduling can run the reader first, exposing it."""
    racy = """
.version 8.5
.target sm_80
.address_size 64
.visible .entry k(.param .u64 out)
{
	.reg .b32 %r<20>;
	.reg .b64 %rd<10>;
	.reg .pred %p<5>;
	.shared .align 16 .b8 sm[256];
	ld.param.u64 %rd1, [out];
	mov.u32 %r6, %tid.x;
	mov.b32 %r2, sm;
	setp.lt.u32 %p3, %r6, 32;
	@%p3 bra WRITER;
	// reader warp: no sync of any kind
	ld.shared.u32 %r8, [%r2+0];
	st.global.u32 [%rd1], %r8;
	bra DONE;
WRITER:
	setp.eq.u32 %p4, %r6, 0;
	@!%p4 bra DONE;
	mov.u32 %r7, 305419896;
	st.shared.u32 [%r2+0], %r7;
DONE:
	ret;
}
"""
    def launch(**kw):
        return run(racy, grid=(1, 1, 1), block=(64, 1, 1),
                   buffers={0: np.zeros(4, np.uint8)}, **kw)

    # deterministic: warp 0 (writer) runs to completion before warp 1 reads
    det = _bytes_view(launch(), "out", np.uint32)[0]
    assert det == 305419896
    # chaos: some schedule runs the reader warp first -> pre-write smem
    results = {_bytes_view(launch(chaos=seed), "out", np.uint32)[0]
               for seed in range(1, 17)}
    assert 0 in results, (
        f"chaos never exposed the race; results={results}")
    assert det in results


# ---------------------------------------------------------------------------
# partial warps: block sizes that are not multiples of 32
# ---------------------------------------------------------------------------

PARTIAL_WARP_KERNEL = """
.version 8.5
.target sm_80
.address_size 64
.visible .entry k(.param .u64 out)
{
	.reg .b32 %r<20>;
	.reg .b64 %rd<10>;
	.reg .pred %p<5>;
	.shared .align 4 .b8 sm[256];
	ld.param.u64 %rd1, [out];
	mov.u32 %r6, %tid.x;
	mov.b32 %r2, sm;
	mul.lo.u32 %r1, %r6, 4;
	add.u32 %r4, %r2, %r1;
	st.shared.u32 [%r4], %r6;
	bar.sync 0;
	setp.eq.u32 %p0, %r6, 0;
	@!%p0 bra DONE;
	mov.u32 %r8, 188;
	add.u32 %r5, %r2, %r8;
	ld.shared.u32 %r9, [%r5];
	st.global.u32 [%rd1], %r9;
DONE:
	ret;
}
"""


def test_partial_warp_block_48():
    """block=(48,1,1): warp 1 holds threads 32..47 only.  Lanes 16..31 of
    warp 1 do not exist and must not execute (they would compute tid 0..15
    and never write tid 47's slot); the barrier spans exactly 48 threads."""
    res = run(PARTIAL_WARP_KERNEL, grid=(1, 1, 1), block=(48, 1, 1),
              buffers={0: np.zeros(4, np.uint8)})
    assert _bytes_view(res, "out", np.uint32)[0] == 47


def test_partial_warp_single_thread_block():
    """block=(1,1,1): one thread.  If phantom lanes ran, the laneid write
    would be overwritten by lane 31."""
    body = PARTIAL_WARP_KERNEL.replace("st.shared.u32 [%r4], %r6;",
                                       "st.shared.u32 [%r2+0], %laneid;")
    res = run(body, grid=(1, 1, 1), block=(1, 1, 1),
              buffers={0: np.zeros(4, np.uint8)})
    assert _bytes_view(res, "out", np.uint32)[0] == 0


def test_barrier_after_full_warp_retire():
    """bar.sync after another warp fully retired: the default expectation
    is nthreads minus retired threads (warp 0's 32 count)."""
    body = """
	setp.lt.u32 %p3, %r7, 32;
	@%p3 bra EARLY;
	// warp 1: write own slot, then arrive after warp 0 is long gone
	mul.lo.u32 %r1, %r7, 4;
	add.u32 %r4, %r2, %r1;
	st.shared.u32 [%r4], %r7;
	bar.sync 0;
	setp.eq.u32 %p0, %r7, 32;
	@!%p0 bra DONE;
	mov.u32 %r8, 188;              // tid 47's slot
	add.u32 %r5, %r2, %r8;
	ld.shared.u32 %r9, [%r5];
	st.global.u32 [%rd1], %r9;
DONE:
	ret;
EARLY:
	ret;
"""
    res = run(_copy_kernel(body), grid=(1, 1, 1), block=(64, 1, 1),
              buffers={0: np.zeros(4, np.uint8), 1: np.zeros(4, np.uint8)})
    assert _bytes_view(res, "out", np.uint32)[0] == 47


# ---------------------------------------------------------------------------
# M3 exit criterion: the Ampere *pipelined* GEMM, bit-exact, chaos-invariant
# ---------------------------------------------------------------------------

def _load_build_gemm_highperf():
    text = (ROOT / "examples" / "ampere" / "gemm_highperf_ampere.py").read_text()
    text = re.sub(r"^import jax\n|^import jax\.numpy as jnp\n", "",
                  text, flags=re.M)
    for name in ("gemm_ref", "_run_jax_case", "_run_torch_case", "main"):
        text = re.sub(rf"def {name}\(.*?(?=\ndef |\Z)", "", text, flags=re.S)
    mod = types.ModuleType("gemm_hp_example")
    mod.__file__ = str(ROOT / "examples" / "ampere" / "gemm_highperf_ampere.py")
    exec(compile(text, mod.__file__, "exec"), mod.__dict__)
    return mod.build_gemm_highperf


def _to_bf16_bits(a: np.ndarray) -> np.ndarray:
    b = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def _from_bf16(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _gemm_case(M: int, N: int, K: int):
    build = _load_build_gemm_highperf()
    k = build(M, N, K)
    rng = np.random.default_rng(M * 7919 + N * 31 + K)
    A_f32 = (rng.standard_normal((M, K)) * 0.5).astype(np.float32)
    BT_f32 = (rng.standard_normal((N, K)) * 0.5).astype(np.float32)
    A_bits = _to_bf16_bits(A_f32).reshape(M, K)
    BT_bits = _to_bf16_bits(BT_f32).reshape(N, K)
    return k, A_bits, BT_bits


def _gemm_ref(A_bits, BT_bits, M, N, K):
    A = _from_bf16(A_bits.ravel()).reshape(M, K)
    BT = _from_bf16(BT_bits.ravel()).reshape(N, K)
    ref = np.zeros((M, N), np.float32)
    for kk in range(K):
        ref += np.outer(A[:, kk], BT[:, kk])
    return ref


@pytest.mark.parametrize("M,N,K", [(128, 128, 32), (128, 128, 64), (128, 128, 128)])
def test_gemm_highperf_simulate_bit_exact(M, N, K):
    """M3 exit criterion: 4-stage cp.async pipeline (64KB dynamic smem),
    wait_group(STAGES-2) + bar.sync, bit-exact vs ascending-k reference."""
    k, A_bits, BT_bits = _gemm_case(M, N, K)
    out = k.simulate(A_bits, BT_bits)
    ref = _gemm_ref(A_bits, BT_bits, M, N, K)
    assert out.shape == (M, N)
    assert np.array_equal(out, ref), np.abs(out - ref).max()


def test_gemm_highperf_chaos_invariance():
    """Same result under every scheduler seed — the pipeline has no races."""
    k, A_bits, BT_bits = _gemm_case(128, 128, 32)
    base = k.simulate(A_bits, BT_bits)
    for seed in (1, 7, 42):
        out = k.simulate(A_bits, BT_bits, chaos=seed)
        assert np.array_equal(out, base), f"seed {seed} diverged"


def test_extern_smem_budget_reaches_engine():
    """A kernel with extern .shared + smem= budget simulates (the 64KB
    dynamic shared memory the pipelined GEMM needs)."""
    k, A_bits, BT_bits = _gemm_case(128, 128, 32)
    out = k.simulate(A_bits, BT_bits)   # would raise on dyn_smem=0
    assert out.shape == (128, 128)


# ---------------------------------------------------------------------------
# M3 exit criterion: row-wise softmax (two-pass max/sum, cross-warp smem)
# ---------------------------------------------------------------------------

def _load_build_softmax():
    text = (ROOT / "examples" / "hopper" / "softmax.py").read_text()
    text = re.sub(r"^import jax\n|^import jax\.numpy as jnp\n", "",
                  text, flags=re.M)
    for name in ("softmax_ref", "main"):
        text = re.sub(rf"def {name}\(.*?(?=\ndef |\Z)", "", text, flags=re.S)
    mod = types.ModuleType("softmax_example")
    mod.__file__ = str(ROOT / "examples" / "hopper" / "softmax.py")
    exec(compile(text, mod.__file__, "exec"), mod.__dict__)
    return mod.build_softmax


def _softmax_ref(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


@pytest.mark.parametrize("B, N", [(4, 64), (16, 512), (32, 1024)])
def test_softmax_simulate_matches_numpy(B, N):
    k = _load_build_softmax()(B, N, arch="sm_80")
    rng = np.random.default_rng(B * 7919 + N)
    x = (rng.standard_normal((B, N)) * 2.0).astype(np.float32)
    out = np.asarray(k.simulate(x))
    ref = _softmax_ref(x)
    assert out.shape == (B, N)
    assert np.allclose(out, ref, atol=1e-5, rtol=1e-5), \
        np.abs(out - ref).max()


def test_softmax_chaos_invariance():
    k = _load_build_softmax()(4, 64, arch="sm_80")
    rng = np.random.default_rng(4 * 7919 + 64)
    x = (rng.standard_normal((4, 64)) * 2.0).astype(np.float32)
    base = np.asarray(k.simulate(x))
    for seed in (1, 7, 42):
        out = np.asarray(k.simulate(x, chaos=seed))
        assert np.array_equal(out, base), f"seed {seed} diverged"


# ---------------------------------------------------------------------------
# TMA: cp.async.bulk(.tensor) with sim-side descriptors
# ---------------------------------------------------------------------------

# Fake address a descriptor param carries; the engine resolves it through
# tma_descriptors (Kernel.simulate synthesizes descriptors at this base).
_TMA_DESC_BASE = 0x5A7A_0000

# 4 rows x 8 cols of u32, value = r*8+c.  The 2x2 box at coords (x, y)
# covers rows y..y+1, cols x..x+1 and lands into shared memory row-major.
_TMA_TENSOR = np.arange(4 * 8, dtype=np.uint32).reshape(4, 8)
_TMA_DESC = TmaDescriptor(shape=(4, 8), strides=(8, 1), elem_size=4,
                          box=(2, 2), base=0, base_buffer="G", layout="row")

# Producer (tid 0) issues a 2x2 box TMA load at coords (CX, CY); the rest
# of the warp spins on the mbarrier and dumps the first 4 words of smem.
_TMA_LOAD = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry k(.param .u64 G, .param .u64 tmap, .param .u64 out)
{
	.reg .b32 %r<20>;
	.reg .b64 %rd<10>;
	.reg .pred %p<5>;
	.shared .align 16 .b8 sm[256];
	.shared .align 8 .b64 mbar[1];
	ld.param.u64 %rd0, [G];
	ld.param.u64 %rd1, [tmap];
	ld.param.u64 %rd2, [out];
	mov.u32 %r6, %tid.x;
	mov.u32 %r12, CX;
	mov.u32 %r13, CY;
	setp.eq.u32 %p3, %r6, 0;
	mov.b32 %r2, sm;
	mov.b32 %r3, mbar;
	@%p3 mbarrier.init.shared.b64 [%r3], 1;
	bar.sync 0;
	@%p3 bra PROD;
WAIT:
	mbarrier.try_wait.parity.shared.b64 %p2, [%r3], 0;
	@%p2 bra GOTIT;
	bra WAIT;
GOTIT:
	ld.shared.u32 %r8, [%r2+0];
	ld.shared.u32 %r9, [%r2+4];
	ld.shared.u32 %r10, [%r2+8];
	ld.shared.u32 %r11, [%r2+12];
	st.global.u32 [%rd2+0], %r8;
	st.global.u32 [%rd2+4], %r9;
	st.global.u32 [%rd2+8], %r10;
	st.global.u32 [%rd2+12], %r11;
	bra DONE;
PROD:
	mbarrier.arrive.expect_tx.shared.b64 %rd5, [%r3], 16;
	cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%r2], [%rd1, {%r12, %r13}], [%r3];
DONE:
	ret;
}
"""


def _tma_load(coord_x: int, coord_y: int, *, racy: bool = False,
              extra_prod: str = "", no_desc: bool = False) -> np.ndarray:
    src = _TMA_LOAD.replace("CX", str(coord_x)).replace("CY", str(coord_y))
    if extra_prod:
        src = src.replace("DONE:\n\tret;", extra_prod + "DONE:\n\tret;")
    if racy:
        # drop the wait: readers proceed on stale shared memory
        src = src.replace("""WAIT:
	mbarrier.try_wait.parity.shared.b64 %p2, [%r3], 0;
	@%p2 bra GOTIT;
	bra WAIT;
GOTIT:
""", "")
    res = run(src, grid=(1, 1, 1), block=(32, 1, 1),
              buffers={0: _TMA_TENSOR.tobytes(), 2: np.zeros(16, np.uint8)},
              params={1: _TMA_DESC_BASE},
              tma_descriptors={} if no_desc else
              {_TMA_DESC_BASE: _TMA_DESC})
    return np.frombuffer(res.buffers["out"], np.uint32)


def test_tma_2d_load_via_complete_tx():
    """Canonical pattern: expect_tx + bulk.tensor + complete_tx::bytes; the
    box lands row-major and the waiters see it after the phase flips."""
    v = _tma_load(0, 0)
    assert list(v) == [0, 1, 8, 9]


def test_tma_coords_are_innermost_first():
    """PTX tensorCoords are (innermost, outermost): (x=4, y=1) reads rows
    1-2, cols 4-5 -> [12, 13, 20, 21] in shared memory."""
    v = _tma_load(4, 1)
    assert list(v) == [12, 13, 20, 21]


def test_tma_oob_coords_zero_fill():
    """The box hangs off the tensor's last row: clipped elements zero-fill
    (hardware OOB behavior)."""
    v = _tma_load(0, 3)
    assert list(v) == [24, 25, 0, 0]


def test_tma_load_race_is_stale():
    """A consumer that skips the mbarrier wait reads pre-copy shared
    memory — the deferred-visibility contract the sim enforces."""
    v = _tma_load(0, 0, racy=True)
    assert list(v) == [0, 0, 0, 0]


def test_tma_missing_descriptor_raises():
    with pytest.raises(SimError, match="no TMA descriptor registered"):
        _tma_load(0, 0, no_desc=True)


def test_tma_tx_overrun_raises():
    """Two 16-byte copies against one expect_tx(16): the second complete_tx
    drives the tx-count negative — a strict error."""
    second = ("\tcp.async.bulk.tensor.2d.shared::cta.global."
              "mbarrier::complete_tx::bytes [%r2], [%rd1, {%r12, %r13}], "
              "[%r3];\n")
    with pytest.raises(SimError, match="tx-count"):
        _tma_load(0, 0, extra_prod=second)


def test_tma_store_s2g():
    """bulk.tensor store: the box is read from shared (row-major) and
    written through to global at the descriptor coordinates."""
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry k(.param .u64 G, .param .u64 tmap, .param .u64 out)
{
	.reg .b32 %r<20>;
	.reg .b64 %rd<10>;
	.reg .pred %p<5>;
	.shared .align 16 .b8 sm[256];
	ld.param.u64 %rd0, [G];
	ld.param.u64 %rd1, [tmap];
	ld.param.u64 %rd2, [out];
	mov.u32 %r12, 4;
	mov.u32 %r13, 1;
	mov.b32 %r2, sm;
	mov.u32 %r0, %laneid;
	mul.lo.u32 %r1, %r0, 4;
	add.u32 %r4, %r2, %r1;
	add.u32 %r5, %r0, 100;
	st.shared.u32 [%r4], %r5;
	bar.sync 0;
	cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd1, {%r12, %r13}], [%r2];
	cp.async.bulk.commit_group;
	cp.async.bulk.wait_group 0;
	setp.eq.u32 %p0, %r0, 0;
	@!%p0 bra DONE;
	mov.u32 %r8, 48;
	cvt.u64.u32 %rd3, %r8;
	add.u64 %rd4, %rd0, %rd3;
	ld.global.u32 %r9, [%rd4];
	st.global.u32 [%rd2+0], %r9;
	mov.u32 %r8, 84;
	cvt.u64.u32 %rd3, %r8;
	add.u64 %rd4, %rd0, %rd3;
	ld.global.u32 %r9, [%rd4];
	st.global.u32 [%rd2+4], %r9;
DONE:
	ret;
}
"""
    g = np.zeros(4 * 8, np.uint32)
    res = run(src, grid=(1, 1, 1), block=(32, 1, 1),
              buffers={0: g.tobytes(), 2: np.zeros(8, np.uint8)},
              params={1: _TMA_DESC_BASE},
              tma_descriptors={_TMA_DESC_BASE: _TMA_DESC})
    gv = np.frombuffer(res.buffers["G"], np.uint32).reshape(4, 8)
    # smem words 100..103 landed at rows 1-2, cols 4-5
    assert gv[1, 4] == 100 and gv[1, 5] == 101
    assert gv[2, 4] == 102 and gv[2, 5] == 103
    ov = np.frombuffer(res.buffers["out"], np.uint32)
    assert list(ov) == [100, 103]      # readback of words 48 / 84


def test_tma_plain_bulk_g2s():
    """Contiguous cp.async.bulk with complete_tx::bytes (no tensor map)."""
    src = _TMA_LOAD.replace(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%r2], [%rd1, {%r12, %r13}], [%r3];",
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r2], [%rd0], 16, [%r3];",
    ).replace("CX", "0").replace("CY", "0")
    g = np.array([1, 2, 3, 4], np.uint32)
    res = run(src, grid=(1, 1, 1), block=(32, 1, 1),
              buffers={0: g.tobytes(), 2: np.zeros(16, np.uint8)},
              params={1: _TMA_DESC_BASE},
              tma_descriptors={_TMA_DESC_BASE: _TMA_DESC})
    v = np.frombuffer(res.buffers["out"], np.uint32)
    assert list(v) == [1, 2, 3, 4]


def _build_tma_roundtrip():
    """DSL kernel: TMA-load X (4x8 u32, full-tile box) into shared memory,
    wait on the mbarrier, then each thread copies one element to Y."""
    from pyptx import kernel, ptx, reg, smem, Tile
    from pyptx.types import u32, pred

    @kernel(
        in_specs=(Tile(4, 8, u32),),
        out_specs=(Tile(4, 8, u32),),
        grid=(1, 1, 1),
        block=(32, 1, 1),
        smem=136,
        extern_smem=True,
    )
    def tma_copy(X, Y):
        base = smem.base()
        buf = base + 0
        bar = base + 128
        px, py = ptx.global_ptrs(X, Y)

        tid = reg.scalar(u32)
        ptx.inst.mov.u32(tid, ptx.special.tid.x())
        is0 = reg.scalar(pred)
        ptx.inst.setp.eq.u32(is0, tid, 0)

        with ptx.if_(is0):
            ptx.mbarrier.init(bar, 1)
        ptx.bar.sync(0)

        with ptx.if_(is0):
            ptx.mbarrier.arrive_expect_tx(bar, 128)
            ptx.cp.async_.bulk.tensor_2d(dst=buf, src=X.tma_desc(),
                                         coord=(0, 0), mbar=bar)

        ptx.label("W")
        ready = reg.scalar(pred)
        ptx.inst.mbarrier.try_wait.parity.shared__cta.b64(
            ready, ptx.addr(bar), 0)
        ptx.bra("DONE", pred=ready)
        ptx.bra("W")
        ptx.label("DONE")

        off = reg.scalar(u32)
        ptx.inst.shl.b32(off, tid, 2)
        v = smem.load(u32, ptx.addr(buf + off))
        ptx.inst.st.global_.u32(ptx.addr(py + off), v)

    return tma_copy


def test_tma_roundtrip_kernel_simulate():
    """Kernel.simulate synthesizes the descriptor from the Tile spec and
    wires the <name>_tma_desc param: X round-trips through shared memory."""
    k = _build_tma_roundtrip()
    x = np.arange(32, dtype=np.uint32).reshape(4, 8)
    out = np.asarray(k.simulate(x))
    assert np.array_equal(out, x)


def test_tma_roundtrip_kernel_simulate_chaos():
    k = _build_tma_roundtrip()
    x = np.arange(32, dtype=np.uint32).reshape(4, 8)
    for seed in (1, 7, 42):
        out = np.asarray(k.simulate(x, chaos=seed))
        assert np.array_equal(out, x), f"seed {seed} diverged"
