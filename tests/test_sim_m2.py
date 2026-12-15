"""M2 tests: mma.sync fragment layouts, ldmatrix, cvt .ftz, and the
milestone Ampere bf16 GEMM (examples/ampere/gemm.py) running bit-exact
through Kernel.simulate().

Fragment expectations come from the PTX ISA 9.7.16.5 formulas (groupID =
lane >> 2, threadID_in_group = lane & 3).  For f32/f64 accumulators the
products are exact or correctly rounded in the accumulator format, so the
reference (ascending-k accumulate, one rounding op per step) is
bit-comparable with the simulator; only the k-sum ordering can differ from
real tensor cores (the documented stand-in).

The (128, 64, 128) GEMM was verified bit-exact out of band (~10 s); the
suite keeps to sizes that run in well under a second.
"""

import re
import types
from pathlib import Path

import numpy as np
import pytest

from pyptx.sim import run
from pyptx.sim.errors import SimError

ROOT = Path(__file__).resolve().parent.parent

HEADER = """
.version 8.5
.target sm_80
.address_size 64
.visible .entry mk(.param .u64 A, .param .u64 B, .param .u64 D)
{
\t.reg .b32 %r<40>;
\t.reg .f32 %f<10>;
\t.reg .f64 %fd<4>;
\t.reg .f64 %fdA<4>;
\t.reg .f64 %fdB<2>;
\t.reg .b32 %rA<8>;
\t.reg .b32 %rB<4>;
\t.reg .b32 %rD<4>;
\t.reg .b64 %rd<20>;
\tld.param.u64 %rd0, [A];
\tld.param.u64 %rd1, [B];
\tld.param.u64 %rd2, [D];
\tmov.u32 %r0, %laneid;
\tand.b32 %r1, %r0, 3;        // t = lane & 3
\tshr.u32 %r2, %r0, 2;        // g = lane >> 2
\tmov.b32 %r3, 2;
\tmul.lo.u32 %r3, %r3, %r1;   // 2t
"""


def _mma_counts(k: int, a_kind: str):
    """(#A regs, #B regs, elements per register) for m16n8k<k>."""
    epb = {"bf16": 2, "f16": 2, "tf32": 1, "f64": 1, "s8": 4}[a_kind]
    return (16 * k // 32) // epb, (k * 8 // 32) // epb, epb


def _frag_load(dst: str, base: str, ty: str) -> str:
    """Emit address widening + one global load of the fragment register."""
    return f"""
\tcvt.u64.u32 %rd5, %r10;
\tadd.u64 %rd6, {base}, %rd5;
\tld.global.{ty} {dst}, [%rd6];"""


def _mma_kernel(m: int, n: int, k: int, a_kind: str, d_kind: str) -> str:
    """Kernel whose lane L loads its A/B fragment registers straight from
    global memory per the PTX fragment formulas and runs one mma.sync.

    A is stored row-major (M, K); B is stored (N, K) so each B fragment
    register is one contiguous load (B col-major == B^T row-major).
    """
    ab = {"bf16": 2, "f16": 2, "tf32": 4, "f64": 8, "s8": 1}[a_kind]
    n_a, n_b, epb = _mma_counts(k, a_kind)
    is_f64 = a_kind == "f64"
    aregs = ([f"%fdA{j}" for j in range(n_a)] if is_f64
             else [f"%rA{j}" for j in range(n_a)])
    bregs = ([f"%fdB{j}" for j in range(n_b)] if is_f64
             else [f"%rB{j}" for j in range(n_b)])
    load_ty = "f64" if is_f64 else "b32"

    src = HEADER
    # A fragment reg j: row = g + 8*(j&1), cols epb*t + (k//2)*(j>>1) ...
    for j in range(n_a):
        rsel = 8 * (j & 1)
        cblk = (k // 2) * (j >> 1)
        src += f"""
\tmad.lo.u32 %r10, %r2, {k * ab}, {rsel * k * ab};
\tmad.lo.u32 %r11, %r1, {epb * ab}, {cblk * ab};
\tadd.u32 %r10, %r10, %r11;"""
        src += _frag_load(aregs[j], "%rd0", load_ty)
    # B fragment reg j: rows epb*t + (k//2)*j ..., col g  (in the (N, K) buffer)
    for j in range(n_b):
        src += f"""
\tmad.lo.u32 %r10, %r2, {k * ab}, {(k // 2) * j * ab};
\tmad.lo.u32 %r11, %r1, {epb * ab}, 0;
\tadd.u32 %r10, %r10, %r11;"""
        src += _frag_load(bregs[j], "%rd1", load_ty)

    # zero accumulators, then the mma
    if d_kind == "f32":
        dregs = [f"%f{i}" for i in range(4)]
        init = "\n".join(f"\tmov.f32 {r}, 0f00000000;" for r in dregs)
    elif d_kind == "f64":
        dregs = [f"%fd{i}" for i in range(4)]
        init = "\n".join(f"\tmov.b64 {r}, 0;" for r in dregs)
    else:
        dregs = [f"%rD{i}" for i in range(4 if d_kind == "s32" else 2)]
        init = "\n".join(f"\tmov.b32 {r}, 0;" for r in dregs)
    quad = ("f64.f64.f64.f64" if is_f64
            else f"{d_kind}.{a_kind}.{a_kind}.{d_kind}")
    src += f"""
{init}
\tmma.sync.aligned.m{m}n{n}k{k}.row.col.{quad} \
{{{", ".join(dregs)}}}, {{{", ".join(aregs)}}}, \
{{{", ".join(bregs)}}}, {{{", ".join(dregs)}}};"""

    # store D: reg j -> element (g + 8*(j>>1), 2t + (j&1)) of the (m, n)
    # matrix; f16 packs two elements per b32 reg (row g + 8*j, cols 2t..2t+1)
    if d_kind == "f16":
        item = 2
        roff = [8 * j * n * 2 for j in range(2)]
    else:
        item = 8 if d_kind == "f64" else 4
        roff = [8 * (j >> 1) * n * item + (j & 1) * item for j in range(4)]
    st_ty = "f64" if d_kind == "f64" else ("f32" if d_kind == "f32" else "b32")
    src += f"""
\tmad.lo.u32 %r14, %r2, {n * item}, 0;
\tmad.lo.u32 %r15, %r3, {item}, 0;
\tadd.u32 %r14, %r14, %r15;
\tcvt.u64.u32 %rd5, %r14;
\tadd.u64 %rd6, %rd2, %rd5;"""
    for j, off in enumerate(roff):
        src += f"\n\tst.global.{st_ty} [%rd6+{off}], {dregs[j]};"
    return src + "\n\tret;\n}\n"


def _seq_ref(A: np.ndarray, B: np.ndarray, d_kind: str) -> np.ndarray:
    """Ascending-k accumulate; one rounding op per step in the D format."""
    if d_kind == "s32":
        return (A.astype(np.int64) @ B.astype(np.int64)).astype(np.int32)
    if d_kind == "f16":
        acc = np.zeros((A.shape[0], B.shape[1]), np.float16)
        for kk in range(A.shape[1]):
            prod = (A[:, kk].astype(np.float32)[:, None]
                    * B[kk, :].astype(np.float32)[None, :]).astype(np.float16)
            acc = (acc.astype(np.float32) + prod.astype(np.float32)
                   ).astype(np.float16)
        return acc
    dt = np.float32 if d_kind == "f32" else np.float64
    acc = np.zeros((A.shape[0], B.shape[1]), dt)
    for kk in range(A.shape[1]):
        acc += A[:, kk].astype(dt)[:, None] * B[kk, :].astype(dt)[None, :]
    return acc


def _rand_frag_bits(rng, shape, kind):
    """Random values -> (bit buffer bytes, decoded f64 array)."""
    m, n = shape
    if kind in ("bf16", "f16"):
        vals = (rng.standard_normal((m, n)) * 0.7).astype(np.float32)
        b32 = vals.view(np.uint32)
        bits = ((b32 + 0x7FFF + ((b32 >> 16) & 1)) >> 16).astype(np.uint16)
        if kind == "bf16":
            decoded = (bits.astype(np.uint32) << 16).view(np.float32)
        else:
            decoded = bits.view(np.float16)
        return bits.tobytes(), decoded.astype(np.float64)
    if kind == "tf32":
        vals = (rng.standard_normal((m, n)) * 0.7).astype(np.float32)
        b32 = vals.view(np.uint32)
        bits = (b32 + 0x0FFF + ((b32 >> 13) & 1)) & np.uint32(0xFFFFE000)
        return bits.tobytes(), bits.view(np.float32).astype(np.float64)
    if kind == "s8":
        vals = (rng.integers(0, 7, (m, n)) - 3).astype(np.int8)
        return vals.tobytes(), vals.astype(np.float64)
    vals = rng.standard_normal((m, n)) * 0.7
    return vals.astype(np.float64).tobytes(), vals


_KIND_SEED = {"bf16": 1, "f16": 2, "tf32": 3, "s8": 4, "f64": 5}
_D_SEED = {"f32": 11, "s32": 12, "f16": 13, "f64": 14}


# ---------------------------------------------------------------------------
# mma.sync per-type fragment tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("a_kind,d_kind,shape", [
    ("bf16", "f32", (16, 8, 16)),
    ("f16", "f32", (16, 8, 16)),
    ("tf32", "f32", (16, 8, 8)),
    ("s8", "s32", (16, 8, 16)),
    ("f16", "f16", (16, 8, 16)),
    ("f64", "f64", (16, 8, 4)),
])
def test_mma_fragments_match_reference(a_kind, d_kind, shape):
    m, n, k = shape
    seed = (_KIND_SEED[a_kind] * 100003 + _D_SEED[d_kind] * 977
            + m * 7919 + n * 31 + k)
    rng = np.random.default_rng(seed)
    a_buf, A = _rand_frag_bits(rng, (m, k), a_kind)
    bt_buf, BT = _rand_frag_bits(rng, (n, k), a_kind)  # B col-major: (N, K)
    B = BT.T  # the reference consumes (K, N)

    src = _mma_kernel(m, n, k, a_kind, d_kind)
    item = 2 if d_kind == "f16" else (8 if d_kind == "f64" else 4)
    res = run(src, grid=(1, 1, 1), block=(32, 1, 1),
              buffers={0: np.frombuffer(a_buf, np.uint8),
                       1: np.frombuffer(bt_buf, np.uint8),
                       2: np.zeros(m * n * item, np.uint8)})
    out = res.buffers["D"]

    if d_kind == "f16":
        dt = np.uint16
        D = np.frombuffer(out, dt).reshape(m, n)
        ref = _seq_ref(A, B, "f16").view(dt)
    else:
        dt = {4: np.float32 if d_kind == "f32" else np.int32,
              8: np.float64}[item]
        D = np.frombuffer(out, dt).reshape(m, n)
        ref = _seq_ref(A, B, d_kind)
    assert np.array_equal(D, ref), (
        f"{a_kind}->{d_kind} m{m}n{n}k{k}: maxdiff "
        f"{np.abs(D.astype(np.float64) - ref.astype(np.float64)).max()}")


def test_mma_requires_converged_warp():
    src = """
.version 8.5
.target sm_80
.address_size 64
.visible .entry dv(.param .u64 D)
{
\t.reg .b32 %r<10>;
\t.reg .f32 %f<10>;
\t.reg .pred %p<5>;
\t.reg .b64 %rd<5>;
\tld.param.u64 %rd0, [D];
\tmov.f32 %f0, 0f00000000;
\tmov.f32 %f1, 0f00000000;
\tmov.f32 %f2, 0f00000000;
\tmov.f32 %f3, 0f00000000;
\tmov.u32 %r0, %tid.x;
\tsetp.lt.u32 %p0, %r0, 16;
\t@%p0 bra SKIP;
\tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f0, %f1, %f2, %f3}, {%r0, %r0, %r0, %r0}, {%r0, %r0}, {%f0, %f1, %f2, %f3};
SKIP:
\tret;
}
"""
    with pytest.raises(SimError, match="converged"):
        run(src, grid=(1, 1, 1), block=(32, 1, 1),
            buffers={0: np.zeros(16, np.uint8)})


def test_mma_rejects_wrong_fragment_size():
    src = """
.version 8.5
.target sm_80
.address_size 64
.visible .entry bad(.param .u64 D)
{
\t.reg .b32 %r<10>;
\t.reg .f32 %f<10>;
\t.reg .b64 %rd<5>;
\tld.param.u64 %rd0, [D];
\tmov.f32 %f0, 0f00000000;
\tmov.f32 %f1, 0f00000000;
\tmov.f32 %f2, 0f00000000;
\tmov.f32 %f3, 0f00000000;
\tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f0, %f1, %f2, %f3}, {%r0, %r0}, {%r0, %r0}, {%f0, %f1, %f2, %f3};
\tret;
}
"""
    with pytest.raises(SimError, match="fragment has 2 registers"):
        run(src, grid=(1, 1, 1), block=(32, 1, 1),
            buffers={0: np.zeros(16, np.uint8)})


# ---------------------------------------------------------------------------
# ldmatrix: must produce exactly the fragments mma consumes.  One kernel
# fills smem with A (16x16), BT (N,K)-major and BKN (K,N)-major, then runs
# two mmas over the same A: one with ldmatrix (no .trans) fragments from BT
# and one with ldmatrix.trans fragments from BKN.  Both D matrices must be
# correct and identical -- the hardware-verified idiom (highperf GEMM) is
# no-.trans from (N, K) smem; .trans from (K, N) smem must agree.
# ---------------------------------------------------------------------------

def _ldmatrix_kernel() -> str:
    fills = []
    for i in range(8):  # A: 512 bytes, lane L covers [16L, 16L+16)
        fills.append(f"""
\tmad.lo.u32 %r8, %r0, 16, {2 * i};
\tcvt.u64.u32 %rd5, %r8;
\tadd.u64 %rd6, %rd0, %rd5;
\tld.global.u16 %r20, [%rd6];
\tadd.b32 %r9, %r5, %r8;
\tst.shared.u16 [%r9], %r20;""")
    for base, reg, pbase in (("smBT", "%r6", "%rd1"),
                             ("smBKN", "%r7", "%rd2")):
        for i in range(4):  # 256 bytes, lane L covers [8L, 8L+8)
            fills.append(f"""
\tmad.lo.u32 %r8, %r0, 8, {2 * i};
\tcvt.u64.u32 %rd5, %r8;
\tadd.u64 %rd6, {pbase}, %rd5;
\tld.global.u16 %r20, [%rd6];
\tadd.b32 %r9, {reg}, %r8;
\tst.shared.u16 [%r9], %r20;""")

    return """
.version 8.5
.target sm_80
.address_size 64
.visible .entry lm(.param .u64 A, .param .u64 BT, .param .u64 BKN,
                   .param .u64 D1, .param .u64 D2)
{
\t.reg .b32 %r<40>;
\t.reg .f32 %f<10>;
\t.reg .b64 %rd<20>;
\t.shared .align 16 .b8 smA[512];
\t.shared .align 16 .b8 smBT[256];
\t.shared .align 16 .b8 smBKN[256];
\tld.param.u64 %rd0, [A];
\tld.param.u64 %rd1, [BT];
\tld.param.u64 %rd2, [BKN];
\tld.param.u64 %rd3, [D1];
\tld.param.u64 %rd4, [D2];
\tmov.u32 %r0, %laneid;
\tand.b32 %r1, %r0, 3;        // t = lane & 3
\tshr.u32 %r2, %r0, 2;        // g = lane >> 2
\tmov.b32 %r3, 2;
\tmul.lo.u32 %r3, %r3, %r1;   // 2t
\tmov.b32 %r5, smA;
\tmov.b32 %r6, smBT;
\tmov.b32 %r7, smBKN;
""" + "".join(fills) + """
\tbar.sync 0;
\t// ldmatrix.x4 (no trans) A: lane L -> smA + (L&7)*32 + (L&8)*32 + (L&16)
\tand.b32 %r8, %r0, 7;
\tshl.b32 %r8, %r8, 5;
\tand.b32 %r9, %r0, 8;
\tshl.b32 %r9, %r9, 5;
\tadd.b32 %r8, %r8, %r9;
\tand.b32 %r9, %r0, 16;
\tadd.b32 %r8, %r8, %r9;
\tadd.b32 %r8, %r8, %r5;
\tldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r24, %r25, %r26, %r27}, [%r8];
\t// ldmatrix.x2 (no trans) from BT (N,K): lane L -> (L&7)*32 + (L&8)*2
\tand.b32 %r10, %r0, 7;
\tshl.b32 %r10, %r10, 5;
\tand.b32 %r11, %r0, 8;
\tshl.b32 %r11, %r11, 1;
\tadd.b32 %r10, %r10, %r11;
\tadd.b32 %r10, %r10, %r6;
\tldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r28, %r29}, [%r10];
\t// ldmatrix.x2.trans from BKN (K,N): lane L -> (L&7)*16 + (L&24)*16
\tand.b32 %r12, %r0, 7;
\tshl.b32 %r12, %r12, 4;
\tand.b32 %r13, %r0, 24;
\tshl.b32 %r13, %r13, 4;
\tadd.b32 %r12, %r12, %r13;
\tadd.b32 %r12, %r12, %r7;
\tldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%r30, %r31}, [%r12];
\tmov.f32 %f0, 0f00000000;
\tmov.f32 %f1, 0f00000000;
\tmov.f32 %f2, 0f00000000;
\tmov.f32 %f3, 0f00000000;
\tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f0, %f1, %f2, %f3}, {%r24, %r25, %r26, %r27}, {%r28, %r29}, {%f0, %f1, %f2, %f3};
\tmov.f32 %f4, 0f00000000;
\tmov.f32 %f5, 0f00000000;
\tmov.f32 %f6, 0f00000000;
\tmov.f32 %f7, 0f00000000;
\tmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f4, %f5, %f6, %f7}, {%r24, %r25, %r26, %r27}, {%r30, %r31}, {%f4, %f5, %f6, %f7};
\t// D fragment: lane L -> rows g,g+8 x cols 2t,2t+1 (row stride 32 bytes)
\tmad.lo.u32 %r14, %r2, 32, 0;
\tmad.lo.u32 %r15, %r3, 4, 0;
\tadd.b32 %r14, %r14, %r15;
\tcvt.u64.u32 %rd5, %r14;
\tadd.u64 %rd6, %rd3, %rd5;
\tst.global.f32 [%rd6], %f0;
\tst.global.f32 [%rd6+4], %f1;
\tst.global.f32 [%rd6+256], %f2;
\tst.global.f32 [%rd6+260], %f3;
\tadd.u64 %rd7, %rd4, %rd5;
\tst.global.f32 [%rd7], %f4;
\tst.global.f32 [%rd7+4], %f5;
\tst.global.f32 [%rd7+256], %f6;
\tst.global.f32 [%rd7+260], %f7;
\tret;
}
"""


def test_ldmatrix_produces_mma_fragments():
    rng = np.random.default_rng(1234)
    a_buf, A = _rand_frag_bits(rng, (16, 16), "bf16")
    bt_buf, BT = _rand_frag_bits(rng, (8, 16), "bf16")  # (N, K) bits
    B = BT.T                                            # (K, N) values
    bkn_bits = np.frombuffer(bt_buf, np.uint16).reshape(8, 16).T.copy()

    d1 = np.zeros(16 * 8 * 4, np.uint8)
    d2 = np.zeros(16 * 8 * 4, np.uint8)
    res = run(_ldmatrix_kernel(), grid=(1, 1, 1), block=(32, 1, 1),
              buffers={0: np.frombuffer(a_buf, np.uint8),
                       1: np.frombuffer(bt_buf, np.uint8),
                       2: np.frombuffer(bkn_bits.tobytes(), np.uint8),
                       3: d1, 4: d2})
    D1 = np.frombuffer(res.buffers["D1"], np.float32).reshape(16, 8)
    D2 = np.frombuffer(res.buffers["D2"], np.float32).reshape(16, 8)
    ref = _seq_ref(A, B, "f32")
    assert np.array_equal(D1, ref), np.abs(D1 - ref).max()
    assert np.array_equal(D2, ref), np.abs(D2 - ref).max()
    assert np.array_equal(D1, D2)


# ---------------------------------------------------------------------------
# cvt .ftz flushes subnormal inputs and outputs
# ---------------------------------------------------------------------------

def test_cvt_ftz_flushes_subnormals():
    src = """
.version 8.5
.target sm_80
.address_size 64
.visible .entry fz(.param .u64 out)
{
\t.reg .f32 %f<10>;
\t.reg .f16 %h<10>;
\t.reg .b64 %rd<5>;
\tld.param.u64 %rd1, [out];
\tmov.f32 %f0, 0f33800000;      // 2^-24: normal f32, subnormal f16
\tmov.f32 %f4, 0f3F800000;      // 1.0
\tcvt.rn.f16.f32 %h0, %f0;      // plain: keeps the f16 subnormal
\tcvt.rn.ftz.f16.f32 %h1, %f0;  // ftz: flushes to +0
\tcvt.rn.ftz.f16.f32 %h2, %f4;  // ftz leaves normals alone
\tcvt.f32.f16 %f1, %h0;
\tcvt.f32.f16 %f2, %h1;
\tcvt.f32.f16 %f3, %h2;
\tst.global.f32 [%rd1], %f1;
\tst.global.f32 [%rd1+4], %f2;
\tst.global.f32 [%rd1+8], %f3;
\tret;
}
"""
    res = run(src, grid=(1, 1, 1), block=(1, 1, 1), buffers={0: np.zeros(12, np.uint8)})
    vals = np.frombuffer(res.buffers["out"], dtype=np.float32)
    assert 0.0 < vals[0] < 1e-7    # f16 subnormal kept: exactly 2^-24
    assert vals[0] == np.float32(2.0 ** -24)
    assert vals[1] == 0.0          # ftz flushed the subnormal result
    assert vals[2] == 1.0          # ftz does not touch normals


# ---------------------------------------------------------------------------
# the M2 milestone: examples/ampere/gemm.py through Kernel.simulate()
# ---------------------------------------------------------------------------

def _load_build_gemm():
    """Import examples/ampere/gemm.py without jax/torch entry points."""
    text = (ROOT / "examples" / "ampere" / "gemm.py").read_text()
    text = re.sub(r"^import jax\n|^import jax\.numpy as jnp\n", "",
                  text, flags=re.M)
    for name in ("gemm_ref", "_run_jax_case", "_run_torch_case", "main"):
        text = re.sub(rf"def {name}\(.*?(?=\ndef |\Z)", "", text, flags=re.S)
    mod = types.ModuleType("gemm_example")
    mod.__file__ = str(ROOT / "examples" / "ampere" / "gemm.py")
    exec(compile(text, mod.__file__, "exec"), mod.__dict__)
    return mod.build_gemm


def _to_bf16_bits(a: np.ndarray) -> np.ndarray:
    """f32 -> bf16 bits (RNE), as uint16."""
    b = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def _from_bf16(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


@pytest.mark.parametrize("M,N,K", [(16, 8, 16), (32, 16, 32), (64, 32, 64)])
def test_gemm_simulate_bit_exact(M, N, K):
    build_gemm = _load_build_gemm()
    k = build_gemm(M, N, K)
    rng = np.random.default_rng(M * 7919 + N * 31 + K)
    A_f32 = (rng.standard_normal((M, K)) * 0.5).astype(np.float32)
    BT_f32 = (rng.standard_normal((N, K)) * 0.5).astype(np.float32)
    A_bits = _to_bf16_bits(A_f32).reshape(M, K)
    BT_bits = _to_bf16_bits(BT_f32).reshape(N, K)

    out = k.simulate(A_bits, BT_bits)

    # reference: decode bf16 (exact), products are exact in f32, accumulate
    # ascending-k with one rounding add per step == the mma semantics
    A = _from_bf16(A_bits.ravel()).reshape(M, K)
    BT = _from_bf16(BT_bits.ravel()).reshape(N, K)
    ref = np.zeros((M, N), np.float32)
    for kk in range(K):
        ref += np.outer(A[:, kk], BT[:, kk])
    assert out.shape == (M, N)
    assert np.array_equal(out, ref), np.abs(out - ref).max()
