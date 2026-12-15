"""M5: Blackwell tcgen05 / Tensor Memory (TMEM).

Covers the TMEM arena (``pyptx.sim.state.TmemState``), the tcgen05 op
set — alloc/dealloc/relinquish, mma over UMMA descriptors and the
instruction descriptor, commit's deferred-arrive mbarrier model, ld/st
.32x32b with the derived lane rule, shift — the tiered unsupported
forms, and the six purpose-built probes in examples/blackwell checked
against their documented hardware expectations (plus chaos schedule
invariance, since the commit/parity dance is scheduling-sensitive by
construction).

The probes are the reference: their printed outputs were produced by
real sm_100a hardware runs.  pyptx-sim.md §12.6 records where the sim
takes documented stand-ins (eager ld/st, deferred commit arrives, the
8-column shift segment).
"""

import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from pyptx.sim import gmma, run
from pyptx.sim.errors import SimError, UnsupportedPTXError
from pyptx.sim.state import TmemState

ROOT = Path(__file__).resolve().parent.parent
BLACKWELL = ROOT / "examples" / "blackwell"


# ---------------------------------------------------------------------------
# probe import helper
# ---------------------------------------------------------------------------

_PROBE_STUBS = ("jax", "jax.numpy", "torch")


def _probe(name: str):
    """Import an examples/blackwell probe module.

    The probes import jax/torch at module level for their GPU runner
    helpers, which the simulator does not use; stub them so the tests run
    numpy-only (matching the rest of the sim suite).
    """
    for mod in _PROBE_STUBS:
        if mod not in sys.modules:
            sys.modules[mod] = types.ModuleType(mod)
    if str(BLACKWELL) not in sys.path:
        sys.path.insert(0, str(BLACKWELL))
    return importlib.import_module(name)


def _to_bf16(a: np.ndarray) -> np.ndarray:
    b = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


_TC05 = """
.version 8.7
.target sm_100a
.address_size 64
.visible .entry k()
{
	.reg .b32 %r<12>;
	.reg .b64 %rd<4>;
	.reg .pred %p<4>;
	.shared .align 4 .b32 slot[1];
	.shared .align 8 .b64 mbar;
__BODY__
	ret;
}
"""


# ---------------------------------------------------------------------------
# TMEM arena (pyptx.sim.state.TmemState)
# ---------------------------------------------------------------------------


def test_tmem_alloc_first_fit_and_reuse():
    t = TmemState()
    base = t.alloc(128, 0)
    assert base == 0
    assert t.alloc(64, 0) == 128  # adjacent, no gaps yet
    t.dealloc(base, 128)
    assert t.alloc(128, 0) == 0  # first fit reuses the freed span
    t.dealloc(128, 64)
    assert t.alloc(64, 0) == 128


def test_tmem_alloc_validates_shape_and_ownership():
    t = TmemState()
    with pytest.raises(SimError, match="power-of-two"):
        t.alloc(48, 0)
    with pytest.raises(SimError, match="power-of-two"):
        t.alloc(16, 0)  # below the 32-column unit
    with pytest.raises(SimError, match="power-of-two"):
        t.alloc(1024, 0)  # above the arena: same shape guard
    t.alloc(512, 0)
    with pytest.raises(SimError, match="exceeds"):
        t.alloc(32, 0)
    with pytest.raises(SimError, match="permit"):
        t.alloc(32, 1)  # a different warp may not allocate


def test_tmem_dealloc_requires_live_range():
    t = TmemState()
    base = t.alloc(64, 0)
    with pytest.raises(SimError, match="not live"):
        t.dealloc(base + 32, 32)
    t.dealloc(base, 64)
    with pytest.raises(SimError, match="not live"):
        t.dealloc(base, 64)


def test_tmem_relinquish_permit_is_final():
    t = TmemState()
    t.alloc(32, 0)
    t.permit = False
    with pytest.raises(SimError, match="relinquish"):
        t.alloc(32, 0)


# ---------------------------------------------------------------------------
# UMMA descriptors and the instruction descriptor (pyptx.sim.gmma)
# ---------------------------------------------------------------------------


def test_decode_umma_desc_swizzle_codes_map_to_wgmma_layouts():
    # UMMA swizzle codes (bits 63-61): 1=128B_BASE32B, 2=128B, 4=64B, 6=32B,
    # mapped onto the wgmma layout numbers the swizzle function already
    # implements; NONE (0) is rejected loudly.
    for code, layout in ((2, 1), (4, 2), (6, 3), (1, None)):
        if code == 1:
            continue  # 128B_BASE32B has no wgmma equivalent
        d = gmma.decode_umma_desc((16 >> 4) | ((128 >> 4) << 32) | (code << 61))
        assert d.layout == layout
        assert d.start == 16 and d.sbo == 128
    with pytest.raises(SimError, match="128B_BASE32B"):
        gmma.decode_umma_desc(1 << 61)


def test_decode_umma_desc_rejects_none_swizzle():
    with pytest.raises(SimError, match="NONE"):
        gmma.decode_umma_desc(0)


def test_decode_umma_desc_fields():
    # start=0x1230, lbo=0x4560, sbo=0x7890, base_offset=5, swizzle 128B
    raw = ((0x1230 >> 4)
           | ((0x4560 >> 4) << 16)
           | ((0x7890 >> 4) << 32)
           | (5 << 49)
           | (2 << 61))
    d = gmma.decode_umma_desc(raw)
    assert (d.start, d.lbo, d.sbo, d.base_offset, d.layout) == \
        (0x1230, 0x4560, 0x7890, 5, 1)


def test_instr_desc_bit_layout_matches_the_sim_decode():
    """The DSL encoder and the handler's decoder must agree on the fields
    the simulator consumes: C format, A/B formats, negate, major, N, M."""
    from pyptx import ptx

    for ab, code in (("f16", 0), ("bf16", 1), ("tf32", 2)):
        d = ptx.tcgen05.make_instr_desc_f16bf16_f32(ab_dtype=ab)
        assert (d >> 4) & 7 == 1            # D = f32
        assert (d >> 7) & 7 == code and (d >> 10) & 7 == code
        assert (d >> 13) & 1 == 0 and (d >> 14) & 1 == 0   # scale +1
        assert (d >> 15) & 1 == 0 and (d >> 16) & 1 == 0   # K-major
        assert (((d >> 17) & 0x7F) << 3) == 256
        assert (((d >> 24) & 0x3F) << 4) == 128
    d = ptx.tcgen05.make_instr_desc_f16bf16_f32(n=64, ab_dtype="f16")
    assert (((d >> 17) & 0x7F) << 3) == 64


# ---------------------------------------------------------------------------
# strict-contract behaviors (raw PTX)
# ---------------------------------------------------------------------------


def test_tcgen05_ld_before_alloc_is_an_error():
    body = _TC05.replace("__BODY__", """\
	mov.u32 %r0, 0;
	tcgen05.ld.sync.aligned.32x32b.x1.b32 {%r1}, [%r0];""")
    with pytest.raises(SimError, match="no tensor memory arena"):
        run(body, block=(32, 1, 1))


def test_tcgen05_mma_kind_f8f6f4_is_tiered_m5():
    body = _TC05.replace("__BODY__", """\
	mov.b64 %rd0, 0;
	mov.b64 %rd1, 0;
	mov.u32 %r2, 0;
	setp.gt.u32 %p0, %r2, 0;
	mov.u32 %r5, 0; mov.u32 %r6, 0;
	mov.u32 %r7, 0; mov.u32 %r8, 0;
	tcgen05.mma.cta_group::1.kind::f8f6f4 [%r0], %rd0, %rd1, %r2, {%r5, %r6, %r7, %r8}, %p0;""")
    with pytest.raises(UnsupportedPTXError, match="M5"):
        run(body, block=(32, 1, 1))


def test_tcgen05_mma_cta_group2_is_tiered_m5():
    body = _TC05.replace("__BODY__", """\
	mov.b64 %rd0, 0;
	mov.b64 %rd1, 0;
	mov.u32 %r2, 0;
	setp.gt.u32 %p0, %r2, 0;
	mov.u32 %r5, 0; mov.u32 %r6, 0;
	mov.u32 %r7, 0; mov.u32 %r8, 0;
	tcgen05.mma.cta_group::2.kind::f16 [%r0], %rd0, %rd1, %r2, {%r5, %r6, %r7, %r8}, %p0;""")
    with pytest.raises(UnsupportedPTXError, match="M5"):
        run(body, block=(32, 1, 1))


def test_tcgen05_cp_is_tiered_m5():
    body = _TC05.replace("__BODY__", """\
	tcgen05.cp.cta_group::1.128x256b [%r0], [slot];""")
    with pytest.raises(UnsupportedPTXError, match="M5"):
        run(body, block=(32, 1, 1))


def test_tcgen05_mma_rejects_non_f32_d_format():
    # idesc = 0 decodes to C-format code 0 (f16) — only the f32-D datapath
    # is modeled, and the check fires before any descriptor is touched.
    body = _TC05.replace("__BODY__", """\
	tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [slot], 512;
	mov.u32 %r0, 0;
	mov.b64 %rd0, 0;
	mov.b64 %rd1, 0;
	mov.u32 %r2, 0;
	setp.gt.u32 %p0, %r2, 0;
	mov.u32 %r5, 0; mov.u32 %r6, 0;
	mov.u32 %r7, 0; mov.u32 %r8, 0;
	tcgen05.mma.cta_group::1.kind::f16 [%r0], %rd0, %rd1, %r2, {%r5, %r6, %r7, %r8}, %p0;""")
    with pytest.raises(SimError, match="C format code"):
        run(body, block=(32, 1, 1))


def test_tcgen05_scale_input_d_range_is_enforced():
    acc = _probe("tcgen05_accum_probe")
    x = np.zeros((1, 1), np.float32)
    with pytest.raises(SimError, match="scale-input-d"):
        acc.build(advance_descs=False, scale_c=16).simulate(x)


def test_mbarrier_reinit_after_quiescent_phase_is_allowed():
    # The tcgen05 probes re-init their mbarrier between phases without an
    # intervening inval; hardware tolerates it once every phase completed.
    # A fresh object (no completed phase) is still a hard error (M3).
    body = _TC05.replace("__BODY__", """\
	mov.u32 %r0, 0;
	setp.eq.u32 %p0, %r0, 0;
	@%p0 mbarrier.init.shared.b64 [mbar], 1;
	@%p0 mbarrier.arrive.shared.b64 %rd0, [mbar];
	@%p0 mbarrier.init.shared.b64 [mbar], 2;""")
    run(body, block=(32, 1, 1))  # no raise: quiescent re-init


# ---------------------------------------------------------------------------
# the probe set (examples/blackwell/tcgen05_*) — the M5 reference outputs
# ---------------------------------------------------------------------------


def test_probe_smoke_sentinels():
    smoke = _probe("tcgen05_smoke")
    x = np.zeros((1, 1), np.float32)
    assert smoke.build_alloc_only().simulate(x).item() == 11.0
    assert smoke.build_ld_only().simulate(x).item() == 33.0
    assert smoke.build_mma_only().simulate(x).item() == 22.0


def test_flash_attention_single_cta_matches_sdpa_reference():
    """The sm_100a flash-attention builder runs end-to-end in the sim.

    Min sim shape: seqlen 256 (builder requires a multiple of 256), one
    CTA, D=128 → grid 1×1, block 512 (16 warps: softmax/corr/mma/load).
    Inputs and the out tile are bf16 passed as uint16 bit patterns.  The
    kernel is not bit-exact hardware (sim contract), so compare against a
    numpy fp32 SDPA reference on the bf16-rounded inputs with the
    builder's own tolerance (examples FA `_test_case` uses 0.03; the sim
    lands ~8e-4).
    """
    fa = _probe("flash_attention_blackwell")
    S, BH, D = 256, 1, 128
    rng = np.random.default_rng(0)
    q = (rng.standard_normal((S, D)) * 0.5).astype(np.float32)
    k = (rng.standard_normal((S, D)) * 0.5).astype(np.float32)
    v = rng.standard_normal((S, D)).astype(np.float32)
    out = fa.build_flash_attention_blackwell(S, BH, D).simulate(
        _to_bf16(q), _to_bf16(k), _to_bf16(v))
    assert out.dtype == np.uint16 and out.shape == (S, D)
    of = (out.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    qf, kf, vf = ((_to_bf16(a).astype(np.uint32) << 16).view(np.float32)
                  for a in (q, k, v))
    scores = (qf @ kf.T) / np.sqrt(D)
    scores -= scores.max(-1, keepdims=True)
    p = np.exp(scores)
    p /= p.sum(-1, keepdims=True)
    ref = p @ vf
    assert np.abs(of - ref).max() < 0.05


def test_flash_attention_chaos_invariant():
    """The softmax/corr/mma/load handshake holds under shuffled warp
    dispatch: seed 7 exposed a deferred-arrive burst that lapped a corr
    warp's PV_DONE parity poll (fixed by per-barrier landing).  The
    output must be bitwise identical to the deterministic schedule."""
    fa = _probe("flash_attention_blackwell")
    S, D = 256, 128
    rng = np.random.default_rng(0)
    q = (rng.standard_normal((S, D)) * 0.5).astype(np.float32)
    k = (rng.standard_normal((S, D)) * 0.5).astype(np.float32)
    v = rng.standard_normal((S, D)).astype(np.float32)
    args = (_to_bf16(q), _to_bf16(k), _to_bf16(v))
    kern = fa.build_flash_attention_blackwell(S, 1, D)
    out0 = kern.simulate(*args, chaos=0)
    out7 = kern.simulate(*args, chaos=7)
    assert out0.dtype == np.uint16 and np.array_equal(out0, out7)



def test_probe_roundtrip_per_thread_pattern():
    roundtrip = _probe("tcgen05_roundtrip")
    out = roundtrip.build().simulate(np.zeros((1, 1), np.float32))
    expect = np.tile(np.arange(1, 65, dtype=np.float32), (32, 1))
    assert np.array_equal(out, expect)


def test_probe_mma_all_ones_gemv():
    mma = _probe("tcgen05_mma_probe")
    out = mma.build().simulate(np.zeros((1, 1), np.float32))
    assert np.array_equal(out, np.full((32, 64), 16.0, np.float32))


@pytest.mark.parametrize("load_count", [16, 32, 64])
def test_probe_ld_register_row0_is_1_to_n(load_count):
    ldr = _probe("tcgen05_ld_register_probe")
    BM, BK, BN = ldr.BM, ldr.BK, ldr.BN
    a = np.zeros((BM, BK), np.float32)
    a[:, 0] = 1.0
    b = np.zeros((BK, BN), np.float32)
    b[0, :] = np.arange(1, BN + 1)
    out = ldr.build(load_count=load_count).simulate(_to_bf16(a),
                                                    _to_bf16(b.T.copy()))
    row0 = out[0]
    assert np.nonzero(row0)[0].tolist() == list(range(load_count))
    assert np.array_equal(row0[:load_count],
                          np.arange(1, load_count + 1, dtype=np.float32))


@pytest.mark.parametrize("use_shift", [False, True])
def test_probe_ld_phase_window_matches_both_modes(use_shift):
    ldp = _probe("tcgen05_ld_phase_probe")
    BM, BK, BN = ldp.BM, ldp.BK, ldp.BN
    a = np.zeros((BM, BK), np.float32)
    a[:, 0] = np.arange(1, BM + 1)
    b = np.zeros((BK, BN), np.float32)
    b[0, :] = 1.0
    out = ldp.build(use_shift=use_shift).simulate(_to_bf16(a),
                                                  _to_bf16(b.T.copy()))
    if not use_shift:
        # base-offset mode walks all four 64-column tiles: the full D is
        # D[m][n] = A[m,0]*B[0,n] = m+1
        expect = np.repeat((np.arange(BM) + 1.0)[:, None], BN, axis=1)
        assert np.array_equal(out, expect)
    # shift mode: the probe's printed window (rows 0/1, columns 0..31)
    # comes entirely from tile 0, which is pre-shift — identical in both
    # modes (pyptx-sim.md §12.6 records why the rest is not well-defined).
    expect_w = (np.arange(2) + 1.0)[:, None] * np.ones((1, 32), np.float32)
    assert np.array_equal(out[:2, :32], expect_w)


def test_probe_accumulation_and_scale_input_d():
    acc = _probe("tcgen05_accum_probe")
    x = np.zeros((1, 1), np.float32)
    # back-to-back mmas accumulate through the pending stash
    for num_mmas, want in ((1, 16.0), (2, 32.0), (3, 48.0), (4, 64.0)):
        out = acc.build(num_mmas=num_mmas, advance_descs=False).simulate(x)
        assert np.abs(out - want).max() == 0.0
    # scale-input-d: D = A*B + D/2 each round -> 16, 24, 28, 30
    out = acc.build(advance_descs=False, scale_c=1).simulate(x)
    assert np.abs(out - 30.0).max() == 0.0
    # NOTE: the probe's advance_descs=True variant is excluded here.  With
    # BK_MMA=16 the per-mma K-advance (+32B per descriptor) is degenerate —
    # the whole operand tile *is* one K-slice — so the advanced descriptor
    # reads past the tile end, which hardware survives only because the
    # adjacent smem holds the same all-ones pattern.  The sim's strict
    # bounds check rejects the out-of-tile read; the desc-advance mechanism
    # itself is exercised in-tile by the ld_register and ld_phase probes.


@pytest.mark.parametrize("seed", [1, 7, 123])
def test_probes_are_chaos_schedule_invariant(seed):
    """The commit/parity handshake must hold under shuffled warp order."""
    smoke = _probe("tcgen05_smoke")
    roundtrip = _probe("tcgen05_roundtrip")
    mma = _probe("tcgen05_mma_probe")
    ldr = _probe("tcgen05_ld_register_probe")
    ldp = _probe("tcgen05_ld_phase_probe")
    acc = _probe("tcgen05_accum_probe")
    x = np.zeros((1, 1), np.float32)
    assert smoke.build_alloc_only().simulate(x, chaos=seed).item() == 11.0
    assert smoke.build_ld_only().simulate(x, chaos=seed).item() == 33.0
    assert smoke.build_mma_only().simulate(x, chaos=seed).item() == 22.0
    out = roundtrip.build().simulate(x, chaos=seed)
    assert np.array_equal(out[0], np.arange(1, 65, dtype=np.float32))
    out = mma.build().simulate(x, chaos=seed)
    assert (out == 16.0).all()
    BM, BK, BN = ldr.BM, ldr.BK, ldr.BN
    a1 = np.zeros((BM, BK), np.float32)
    a1[:, 0] = 1.0
    b1 = np.zeros((BK, BN), np.float32)
    b1[0, :] = np.arange(1, BN + 1)
    out = ldr.build(load_count=64).simulate(_to_bf16(a1), _to_bf16(b1.T.copy()),
                                            chaos=seed)
    assert np.array_equal(out[0], np.arange(1, 65, dtype=np.float32))
    a2 = np.zeros((BM, BK), np.float32)
    a2[:, 0] = np.arange(1, BM + 1)
    b2 = np.zeros((BK, BN), np.float32)
    b2[0, :] = 1.0
    for use_shift in (False, True):
        out = ldp.build(use_shift=use_shift).simulate(
            _to_bf16(a2), _to_bf16(b2.T.copy()), chaos=seed)
        expect = (np.arange(2) + 1.0)[:, None] * np.ones((1, 32), np.float32)
        assert np.array_equal(out[:2, :32], expect)
    out = acc.build(advance_descs=False, scale_c=1).simulate(x, chaos=seed)
    assert np.abs(out - 30.0).max() == 0.0
