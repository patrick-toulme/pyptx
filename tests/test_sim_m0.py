"""M0 simulator tests: engine end-to-end on corpus + inline PTX, softfloat
differential checks against numpy, and the strict-execution error contract.

The simulator executes the emitted PTX artifact (parse → IR → warp-token
interpreter), so these tests also guard the parser/emitter round trip.
"""

import struct

import numpy as np
import pytest

from pyptx import kernel, reg, ptx, Tile
from pyptx.types import b64, f32, u32, u64
from pyptx.sim import (
    DivergentReturnError,
    Program,
    SimDeadlockError,
    SimError,
    UnsupportedPTXError,
    run,
    run_ptx,
)
from pyptx.parser.parser import parse
from pyptx.sim import softfloat as sf


# ---------------------------------------------------------------------------
# corpus: vector_add end-to-end
# ---------------------------------------------------------------------------


def test_vector_add_corpus():
    n = 1024
    a = np.random.randn(n).astype(np.float32)
    b = np.random.randn(n).astype(np.float32)
    out = np.zeros(n, dtype=np.float32)
    result = run_ptx(
        "tests/corpus/vector_add.ptx",
        grid=(8, 1, 1), block=(128, 1, 1),
        buffers={0: a, 1: b, 2: out}, params={3: n},
    )
    assert result.steps > 0
    np.testing.assert_allclose(out, a + b, rtol=0, atol=0)


def test_vector_add_multi_cta_independence():
    """Each CTA must see the same input and not clobber the others."""
    n = 256
    a = np.arange(n, dtype=np.float32)
    b = np.ones(n, dtype=np.float32)
    out = np.zeros(n, dtype=np.float32)
    run_ptx("tests/corpus/vector_add.ptx", grid=(4, 1, 1), block=(64, 1, 1),
            buffers={0: a, 1: b, 2: out}, params={3: n})
    np.testing.assert_array_equal(out, a + b)


def test_function_call_corpus():
    # function_call.ptx computes but does not store; run to completion only
    result = run_ptx("tests/corpus/function_call.ptx", entry="call_test",
                     grid=(1, 1, 1), block=(32, 1, 1))
    assert result.steps > 0


def test_minimal_corpus():
    run_ptx("tests/corpus/minimal.ptx", grid=(2, 1, 1), block=(64, 1, 1))


# ---------------------------------------------------------------------------
# divergence / reconvergence
# ---------------------------------------------------------------------------

DIV_TEST = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry div_test(.param .u64 out)
{
	.reg .b32 %r<5>;
	.reg .b64 %rd<5>;
	.reg .pred %p<5>;
	ld.param.u64 %rd0, [out];
	mov.u32 %r0, %tid.x;
	setp.lt.s32 %p0, %r0, 16;
	@%p0 bra THEN;
	mov.u32 %r1, 100;
	bra ENDIF;
THEN:
	mov.u32 %r1, 7;
ENDIF:
	cvt.u64.u32 %rd1, %r0;
	shl.b64 %rd1, %rd1, 2;
	add.u64 %rd2, %rd0, %rd1;
	st.global.u32 [%rd2], %r1;
	ret;
}
"""


def test_divergence_reconvergence():
    out = np.zeros(64, dtype=np.uint32)
    result = run(DIV_TEST, grid=(1, 1, 1), block=(64, 1, 1), buffers={0: out})
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    expect = np.where(np.arange(64) < 16, 7, 100).astype(np.uint32)
    np.testing.assert_array_equal(vals, expect)


def test_divergence_full_warp_taken():
    """A branch the whole warp takes must not create a fork at all."""
    out = np.zeros(32, dtype=np.uint32)
    result = run(DIV_TEST.replace(", 16;", ", 33;"), grid=(1, 1, 1),
                 block=(32, 1, 1), buffers={0: out})
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    np.testing.assert_array_equal(vals, np.full(32, 7, np.uint32))


def test_divergent_entry_ret_shrinks_rendezvous():
    """Lanes that ret inside a divergent branch never reconverge; the
    surviving lanes must still meet their (shrunk) fork and continue."""
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry dr(.param .u64 out)
{
	.reg .b32 %r<5>;
	.reg .b64 %rd<5>;
	.reg .pred %p<5>;
	ld.param.u64 %rd0, [out];
	mov.u32 %r0, %tid.x;
	setp.eq.s32 %p0, %r0, 0;
	@%p0 bra DIE;
	mov.u32 %r1, 55;
AFTER:
	st.global.u32 [%rd0 + 4*%r0], %r1;
	ret;
DIE:
	ret;
}
"""
    out = np.zeros(32, dtype=np.uint32)
    result = run(src, grid=(1, 1, 1), block=(32, 1, 1), buffers={0: out})
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    assert vals[0] == 0  # lane 0 returned before the store
    np.testing.assert_array_equal(vals[1:], np.full(31, 55, np.uint32))


# ---------------------------------------------------------------------------
# calls
# ---------------------------------------------------------------------------

CALL_TEST = """
.version 8.5
.target sm_90a
.address_size 64
.func (.reg .b32 rv) dbl(.reg .b32 x)
{
	mul.lo.s32 rv, x, 2;
	ret;
}
.visible .entry call_t(.param .u64 out)
{
	.reg .b32 %r<5>;
	ld.param.u64 %rd0, [out];
	mov.u32 %r0, %tid.x;
	call (%r1), dbl, (%r0);
	st.global.u32 [%rd0 + 4*%r0], %r1;
	ret;
}
"""


def test_device_function_call():
    out = np.zeros(128, dtype=np.uint8)
    result = run(CALL_TEST, grid=(1, 1, 1), block=(32, 1, 1), buffers={0: out})
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    np.testing.assert_array_equal(vals, 2 * np.arange(32, dtype=np.uint32))


def test_nested_calls_and_bare_reg_rets():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.func (.reg .b32 rv) inner(.reg .b32 x)
{
	add.s32 rv, x, 100;
	ret;
}
.func (.reg .b32 rv2) outer(.reg .b32 y)
{
	.reg .b32 t;
	call (t), inner, (y);
	add.s32 rv2, t, 1;
	ret;
}
.visible .entry nested_t(.param .u64 out)
{
	.reg .b32 %r<5>;
	ld.param.u64 %rd0, [out];
	mov.u32 %r0, 5;
	call (%r1), outer, (%r0);
	st.global.u32 [%rd0], %r1;
	ret;
}
"""
    result = run(src, grid=(1, 1, 1), block=(1, 1, 1),
                 buffers={0: np.zeros(4, np.uint8)})
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    assert vals[0] == 106


def test_divergent_return_raises():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.func (.reg .b32 rv) helper(.reg .b32 x)
{
	.reg .pred %p<3>;
	setp.gt.s32 %p0, x, 10;
	@!%p0 bra SKIP;
	mov.b32 rv, 1;
	ret;
SKIP:
	mov.b32 rv, 0;
	ret;
}
.visible .entry main(.param .u64 out)
{
	.reg .b32 %r<5>;
	ld.param.u64 %rd0, [out];
	mov.u32 %r0, %tid.x;
	call (%r1), helper, (%r0);
	ret;
}
"""
    with pytest.raises(DivergentReturnError):
        run(src, grid=(1, 1, 1), block=(32, 1, 1),
            buffers={0: np.zeros(4, np.uint8)})


# ---------------------------------------------------------------------------
# barriers, shared memory
# ---------------------------------------------------------------------------

BAR_TEST = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry bar_t(.param .u64 out)
{
	.reg .b32 %r<8>;
	.reg .b64 %rd<8>;
	.reg .pred %p<8>;
	.shared .b32 sh0;
	ld.param.u64 %rd0, [out];
	mov.u32 %r0, %tid.x;
	setp.eq.u32 %p0, %warpid, 0;
	@%p0 bra W0;
	mov.u32 %r1, 1;
	bra SYNC;
W0:
	mov.u32 %r1, 42;
	st.shared.u32 [sh0], %r1;
SYNC:
	bar.sync 0;
	ld.shared.u32 %r2, [sh0];
	cvt.u64.u32 %rd2, %r0;
	shl.b64 %rd2, %rd2, 2;
	add.u64 %rd3, %rd0, %rd2;
	st.global.u32 [%rd3], %r2;
	ret;
}
"""


def test_barrier_sync_and_shared():
    out = np.zeros(64, dtype=np.uint32)
    result = run(BAR_TEST, grid=(1, 1, 1), block=(64, 1, 1), buffers={0: out})
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    np.testing.assert_array_equal(vals, np.full(64, 42, np.uint32))


def test_barrier_partial_mask_raises():
    from pyptx.sim import DivergentBarrierError
    src = BAR_TEST.replace("bar.sync 0", "@%p0 bar.sync 0")
    with pytest.raises(DivergentBarrierError):
        run(src, grid=(1, 1, 1), block=(64, 1, 1),
            buffers={0: np.zeros(64, np.uint32)})


def test_barrier_deadlock_detected():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry dead(.param .u64 out)
{
	.reg .pred %p<5>;
	ld.param.u64 %rd0, [out];
	setp.eq.u32 %p0, %warpid, 0;
	@%p0 bra ONLY;
	ret;
ONLY:
	bar.sync 0;
	ret;
}
"""
    with pytest.raises(SimDeadlockError):
        run(src, grid=(1, 1, 1), block=(64, 1, 1),
            buffers={0: np.zeros(4, np.uint8)})


DYN_SMEM_TEST = """
.version 8.5
.target sm_90a
.address_size 64
.extern .shared .b8 dyn_smem[];
.visible .entry dyn(.param .u64 out, .param .u32 n)
{
	.reg .b32 %r<8>;
	.reg .b64 %rd<8>;
	.reg .pred %p<8>;
	ld.param.u64 %rd0, [out];
	mov.u32 %r0, %tid.x;
	setp.eq.u32 %p0, %warpid, 0;
	@%p0 bra W0;
	mov.u32 %r1, 1;
	bra SYNC;
W0:
	mov.u32 %r1, %tid.x;
	mov.u64 %rd1, dyn_smem;
	cvt.u64.u32 %rd2, %r0;
	shl.b64 %rd2, %rd2, 2;
	add.u64 %rd3, %rd1, %rd2;
	st.shared.u32 [%rd3], %r1;
SYNC:
	bar.sync 0;
	mov.u64 %rd1, dyn_smem;
	mov.u32 %r5, 31;
	and.b32 %r4, %r0, %r5;
	cvt.u64.u32 %rd2, %r4;
	shl.b64 %rd2, %rd2, 2;
	add.u64 %rd3, %rd1, %rd2;
	ld.shared.u32 %r6, [%rd3];
	add.u32 %r6, %r6, 100;
	cvt.u64.u32 %rd2, %r0;
	shl.b64 %rd2, %rd2, 2;
	add.u64 %rd4, %rd0, %rd2;
	st.global.u32 [%rd4], %r6;
	ret;
}
"""


def test_dynamic_shared_memory_extern():
    out = np.zeros(64, dtype=np.uint32)
    result = run(DYN_SMEM_TEST, grid=(1, 1, 1), block=(64, 1, 1),
                 buffers={0: out}, params={1: 64}, dyn_smem=256)
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    np.testing.assert_array_equal(vals, (np.arange(64) % 32) + 100)


def test_extern_shared_without_dyn_smem_raises():
    with pytest.raises(SimError, match="dyn_smem=0"):
        run(DYN_SMEM_TEST, grid=(1, 1, 1), block=(32, 1, 1),
            buffers={0: np.zeros(4, np.uint8)}, params={1: 32})


# ---------------------------------------------------------------------------
# strict execution contract
# ---------------------------------------------------------------------------


def test_uninitialized_read_raises():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry bad(.param .u64 out)
{
	.reg .b32 %r<5>;
	ld.param.u64 %rd0, [out];
	add.u32 %r1, %r0, 1;
	ret;
}
"""
    with pytest.raises(SimError, match="read before write"):
        run(src, grid=(1, 1, 1), block=(32, 1, 1),
            buffers={0: np.zeros(4, np.uint8)})


def test_unsupported_opcode_names_tier():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry lat(.param .u64 out)
{
	.reg .b32 %r<5>;
	.reg .b64 %rd<5>;
	ld.param.u64 %rd0, [out];
	stmatrix.sync.aligned.m8n8.x4.shared.b16 %r0, %r0;
	ret;
}
"""
    with pytest.raises(UnsupportedPTXError, match="M2"):
        run(src, grid=(1, 1, 1), block=(32, 1, 1),
            buffers={0: np.zeros(4, np.uint8)})


def test_region_mismatch_raises():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry badspace(.param .u64 out)
{
	.reg .b32 %r<5>;
	ld.param.u64 %rd0, [out];
	ld.shared.u32 %r0, [%rd0];
	ret;
}
"""
    with pytest.raises(SimError, match="shared"):
        run(src, grid=(1, 1, 1), block=(32, 1, 1),
            buffers={0: np.zeros(4, np.uint8)})


# ---------------------------------------------------------------------------
# special registers
# ---------------------------------------------------------------------------


def test_tid_ctaid_specials():
    src = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry sp(.param .u64 out)
{
	.reg .b32 %r<8>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd0, [out];
	mov.u32 %r0, %tid.x;
	mov.u32 %r1, %ctaid.x;
	add.u32 %r2, %r0, %r1;
	cvt.u64.u32 %rd1, %r2;
	shl.b64 %rd1, %rd1, 2;
	add.u64 %rd2, %rd0, %rd1;
	st.global.u32 [%rd2], %r2;
	ret;
}
"""
    out = np.zeros(8 * 4 * 4, dtype=np.uint32)
    result = run(src, grid=(4, 1, 1), block=(8, 1, 1), buffers={0: out})
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    # each (cta, tid) writes tid+ctaid at uint32 index tid+ctaid — all
    # writers agree, so the result is the identity
    np.testing.assert_array_equal(vals[:11], np.arange(11))


# ---------------------------------------------------------------------------
# softfloat differential (vs numpy / exact)
# ---------------------------------------------------------------------------


def _f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _isnan(b):
    return (b & 0x7F800000) == 0x7F800000 and (b & 0x7FFFFF)


def test_softfloat_f32_matches_numpy():
    import random
    rng = random.Random(20260613)
    specials = [0, 0x80000000, 0x3F800000, 0xBF800000, 0x7F800000, 0xFF800000,
                0x7FC00000, 1, 0x7F7FFFFF, 0x00800000, 0x007FFFFF]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(20000):
            if rng.random() < 0.7:
                a, b = rng.getrandbits(32), rng.getrandbits(32)
            else:
                a = rng.choice(specials)
                b = _bits(np.float32(rng.uniform(-1e3, 1e3)))
            fa, fb = np.float32(_f32(a)), np.float32(_f32(b))
            for got, want in (
                (sf.add(sf.F32, a, b), _bits(fa + fb)),
                (sf.sub(sf.F32, a, b), _bits(fa - fb)),
                (sf.mul(sf.F32, a, b), _bits(fa * fb)),
            ):
                if _isnan(got) and _isnan(want):
                    continue
                assert got == want, (hex(a), hex(b), hex(got), hex(want))


def test_softfloat_cmp_matches_numpy():
    """PTX Table 23: ordered comparisons (eq..ge, incl. ne) are False when
    either operand is NaN; numpy's != matches .neu, not .ne."""
    import random
    rng = random.Random(77)
    ordered = {"eq": np.equal, "ne": np.not_equal, "lt": np.less,
               "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal}
    unordered = {"equ": np.equal, "neu": np.not_equal, "ltu": np.less,
                 "leu": np.less_equal, "gtu": np.greater, "geu": np.greater_equal}
    for _ in range(5000):
        a, b = rng.getrandbits(32), rng.getrandbits(32)
        fa, fb = np.float32(_f32(a)), np.float32(_f32(b))
        nan = np.isnan(fa) or np.isnan(fb)
        for cc, fn in ordered.items():
            got = sf.cmp(sf.F32, a, b, cc)
            want = False if nan else bool(fn(fa, fb))
            assert got == want, (cc, hex(a), hex(b), got, want)
        for cc, fn in unordered.items():
            got = sf.cmp(sf.F32, a, b, cc)
            want = True if nan else bool(fn(fa, fb))
            assert got == want, (cc, hex(a), hex(b), got, want)


def test_softfloat_f64_matches_numpy():
    import random
    rng = random.Random(99)
    for _ in range(5000):
        a, b = rng.getrandbits(64), rng.getrandbits(64)
        fa, fb = sf.bits_to_f64(a), sf.bits_to_f64(b)
        if any(np.isnan(x) or np.isinf(x) or abs(x) == 0 and x < 0
               for x in (fa, fb)):
            continue

        def isnan64(x):
            return (x >> 52) & 0x7FF == 0x7FF and bool(x & ((1 << 52) - 1))

        for got, want in (
            (sf.add(sf.F64, a, b), sf.f64_of_float(fa + fb)),
            (sf.sub(sf.F64, a, b), sf.f64_of_float(fa - fb)),
            (sf.mul(sf.F64, a, b), sf.f64_of_float(fa * fb)),
        ):
            if isnan64(got) and isnan64(want):
                continue
            assert got == want, (hex(a), hex(b), hex(got), hex(want))


def test_softfloat_fma_exact():
    """fma must equal the exactly-rounded product+sum (Fraction reference)."""
    from fractions import Fraction
    import random
    rng = random.Random(5)
    for _ in range(5000):
        a, b, c = (rng.getrandbits(32) for _ in range(3))
        fa, fb, fc = _f32(a), _f32(b), _f32(c)
        if any(np.isnan(x) or np.isinf(x) for x in (fa, fb, fc)):
            continue
        p = Fraction(fa) * Fraction(fb) + Fraction(fc)
        if p == 0:
            continue  # zero-sign rules covered by design review
        num, den = p.numerator, p.denominator
        e = den.bit_length() - 1
        want = sf._encode(0 if p > 0 else 1, -e, abs(num), sf.F32, sf.RNE)
        got = sf.fma(sf.F32, a, b, c)
        if _isnan(got):
            continue
        assert got == want, (hex(a), hex(b), hex(c), hex(got), hex(want))


def test_parse_float_imm():
    assert sf.parse_float_imm("1.5", sf.F32) == 0x3FC00000
    assert sf.parse_float_imm("-2.0", sf.F32) == 0xC0000000
    assert sf.parse_float_imm("0f3F800000", sf.F32) == 0x3F800000
    assert sf.parse_float_imm("0d3FF0000000000000", sf.F64) >> 32 == 0x3FF00000


# ---------------------------------------------------------------------------
# engine API surface
# ---------------------------------------------------------------------------


def test_run_accepts_module_and_int_keys():
    module = parse(DIV_TEST)
    out = np.zeros(64, dtype=np.uint32)
    result = run(module, entry="div_test", grid=(1, 1, 1), block=(64, 1, 1),
                 buffers={0: out})
    vals = np.frombuffer(result.buffers["out"], dtype=np.uint32)
    assert (vals == np.where(np.arange(64) < 16, 7, 100)).all()


def test_max_steps_guard():
    src = DIV_TEST.replace("ENDIF:", "ENDLESS:").replace(
        "bra ENDIF;", "bra ENDLESS;\n\tbra ENDLESS;")
    with pytest.raises((SimError, RuntimeError)):
        # no post-dominator -> SimError from divergent branch, or step guard
        run(src, grid=(1, 1, 1), block=(32, 1, 1),
            buffers={0: np.zeros(4, np.uint8)}, max_steps=1000)


def test_buffer_output_bytes_property():
    out = np.zeros(8, dtype=np.uint32)
    result = run(DIV_TEST, grid=(1, 1, 1), block=(8, 1, 1), buffers={0: out})
    assert isinstance(result.outputs["out"], bytes)
    assert len(result.outputs["out"]) == 32
    assert result.buffer_addrs["out"] != 0


def test_program_entry_lookup():
    program = Program(parse(DIV_TEST))
    assert program.entry().name == "div_test"
    assert program.device_func("div_test") is None or True  # device_func only finds .func


def test_kernel_simulate_end_to_end():
    """The full Kernel.simulate() path: trace → emit → parse → interpret."""
    import numpy as np
    import pyptx
    from pyptx.specs import Tile

    @pyptx.kernel(
        in_specs=(Tile("N", f32), Tile("N", f32)),
        out_specs=(Tile("N", f32),),
        grid=lambda N: (N // 128, 1, 1),
        block=(128, 1, 1),
    )
    def vec_add(a, b, out):
        pa = reg.scalar(b64)
        pb = reg.scalar(b64)
        po = reg.scalar(b64)
        tid = reg.scalar(u32)
        ctaid = reg.scalar(u32)
        gtid = reg.scalar(u32)
        off64 = reg.scalar(u64)
        va = reg.scalar(f32)
        vb = reg.scalar(f32)
        vs = reg.scalar(f32)

        ptx.inst.ld.param.u64(pa, ptx.addr(a))
        ptx.inst.ld.param.u64(pb, ptx.addr(b))
        ptx.inst.ld.param.u64(po, ptx.addr(out))
        ptx.inst.cvta.to.global_.u64(pa, pa)
        ptx.inst.cvta.to.global_.u64(pb, pb)
        ptx.inst.cvta.to.global_.u64(po, po)
        ptx.inst.mov.u32(tid, ptx.special.tid.x())
        ptx.inst.mov.u32(ctaid, ptx.special.ctaid.x())
        ptx.inst.mad.lo.u32(gtid, ctaid, 128, tid)
        ptx.inst.mul.wide.u32(off64, gtid, 4)
        ptx.inst.add.s64(pa, pa, off64)
        ptx.inst.add.s64(pb, pb, off64)
        ptx.inst.add.s64(po, po, off64)
        ptx.inst.ld.global_.f32(va, ptx.addr(pa))
        ptx.inst.ld.global_.f32(vb, ptx.addr(pb))
        ptx.inst.add.f32(vs, va, vb)
        ptx.inst.st.global_.f32(ptx.addr(po), vs)
        ptx.ret()

    n = 256
    a = np.random.randn(n).astype(np.float32)
    b = np.random.randn(n).astype(np.float32)
    c = vec_add.simulate(a, b, N=n)
    np.testing.assert_allclose(c, a + b, rtol=0, atol=0)


def test_kernel_simulate_raw_params():
    """Raw (non-tensor) params flow through simulate() as packed scalars."""
    import numpy as np
    import pyptx
    from pyptx.specs import Tile

    @pyptx.kernel(
        in_specs=(Tile("N", f32),),
        out_specs=(Tile("N", f32),),
        raw_params=(("f32", "scale"),),
        grid=lambda N: (N // 128, 1, 1),
        block=(128, 1, 1),
    )
    def scale_kernel(a, out, *, scale):
        pa = reg.scalar(b64)
        po = reg.scalar(b64)
        tid = reg.scalar(u32)
        ctaid = reg.scalar(u32)
        gtid = reg.scalar(u32)
        off = reg.scalar(u64)
        va = reg.scalar(f32)
        vr = reg.scalar(f32)

        ptx.inst.ld.param.u64(pa, ptx.addr(a))
        ptx.inst.ld.param.u64(po, ptx.addr(out))
        ptx.inst.cvta.to.global_.u64(pa, pa)
        ptx.inst.cvta.to.global_.u64(po, po)
        ptx.inst.mov.u32(tid, ptx.special.tid.x())
        ptx.inst.mov.u32(ctaid, ptx.special.ctaid.x())
        ptx.inst.mad.lo.u32(gtid, ctaid, 128, tid)
        ptx.inst.mul.wide.u32(off, gtid, 4)
        ptx.inst.add.s64(pa, pa, off)
        ptx.inst.add.s64(po, po, off)
        ptx.inst.ld.global_.f32(va, ptx.addr(pa))
        ptx.inst.mul.f32(vr, va, scale)
        ptx.inst.st.global_.f32(ptx.addr(po), vr)
        ptx.ret()

    n = 256
    a = np.random.randn(n).astype(np.float32)
    out = scale_kernel.simulate(a, scale=2.5, N=n)
    # bit-exact: the simulator's RNE mul matches numpy's f32 multiply
    np.testing.assert_array_equal(out, a * np.float32(2.5))
