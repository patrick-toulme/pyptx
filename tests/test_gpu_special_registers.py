"""GPU test for the profiling stamps.

One CTA per SM. Each CTA spins on the global timer until 10 us have
elapsed since a pre-loop read, then records [t0, t1, smid, nsmid]
into a (n_sm, 4) u32 result buffer, one row per CTA. The test checks:

  * the smids are distinct — the launch is exactly one CTA per SM —
    and every smid is below nsmid;
  * every t1 - t0 difference lies between 10 us (enforced by the
    spin loop itself) and 1 ms (a generous scheduler-jitter ceiling).

Why a spin loop and not a single nanosleep? The PTX ISA only
guarantees a nanosleep within [0, 2*t], so a single sleep cannot
bound the delta. The spin loop's lower bound comes from the volatile
timer read instead: the loop re-reads %globaltimer_lo every iteration,
so the test fails if the optimizer merges the loop-carried read
with the pre-loop one or hoists it out of the loop. A broken read
leaves the delta short and fails the assert; the iteration counter
keeps the loop self-limiting instead of hanging. The delta is
computed in u32 with wraparound, so the timer's low-word wrap is
handled on both sides.

arch="auto" so any sm_70+ device works (nanosleep needs sm_70, the
timers are ancient). Skips without a GPU + launch shim, like the
other GPU runtime tests.
"""
from __future__ import annotations

import numpy as np
import pytest


def _require_gpu():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from pyptx.jax_support import shim_is_available

    if jax.default_backend() != "gpu" or not shim_is_available():
        pytest.skip(
            "GPU runtime tests require jax[cuda], the C++ launch shim, "
            "and a real NVIDIA device"
        )
    return jnp


def _sm_count() -> int:
    """Number of SMs on device 0 (torch first, then cuda-python)."""
    try:
        import torch  # type: ignore[import-not-found]
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).multi_processor_count
    except Exception:
        pass
    try:
        try:
            from cuda.bindings import driver as cuda  # cuda-python >= 12.8
        except ImportError:
            from cuda import cuda  # type: ignore[no-redef]
        cuda.cuInit(0)
        _, dev = cuda.cuDeviceGet(0)
        attr = cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
        _, n = cuda.cuDeviceGetAttribute(attr, dev)
        return int(n)
    except Exception:
        pass
    pytest.skip("cannot query the device's SM count")


def _build_stamp_kernel(n_sm: int, arch: str = "auto"):
    """One CTA per SM; each CTA writes one row of `out`:

        out[ctaid] = [t0, t1, smid, nsmid]

    where t0 is a %globaltimer_lo read before the spin loop and t1 the
    last read of the loop, which exits once t1 - t0 >= 10 us (u32
    arithmetic, wraparound-correct). The loop is bounded at 200k
    iterations so a hypothetically broken (merged/hoisted) timer read
    fails the delta assert below instead of hanging the test. The
    dummy `_cfg` input exists because the dispatch path requires at
    least one in_spec.
    """
    from pyptx import kernel, ptx, reg, Tile
    from pyptx.types import b64, pred, u32, u64

    @kernel(
        in_specs=(Tile(1, u32),),
        out_specs=(Tile(n_sm, 4, u32),),
        grid=(n_sm, 1, 1),
        block=(1, 1, 1),
        arch=arch,
    )
    def stamp(_cfg, out):
        po = reg.scalar(b64)
        ptx.inst.ld.param.u64(po, ptx.addr(out))
        ptx.inst.cvta.to.global_.u64(po, po)

        ct = reg.scalar(u32)
        ptx.inst.mov.u32(ct, ptx.special.ctaid.x())
        row = reg.scalar(u64)
        ptx.inst.mul.wide.u32(row, ct, 16)  # 4 u32 = 16 bytes per row
        ptx.inst.add.s64(po, po, row)

        t0 = reg.scalar(u32)
        t = reg.scalar(u32)
        d = reg.scalar(u32)
        it = reg.scalar(u32)
        pd = reg.scalar(pred)
        pi = reg.scalar(pred)

        ptx.inst.mov.u32(t0, ptx.special.globaltimer_lo())
        ptx.inst.mov.u32(it, 0)
        ptx.label("wait")
        # The volatile read: a fresh sample every iteration. GVN must
        # not merge it with the pre-loop t0 and LICM must not hoist it.
        ptx.inst.mov.u32(t, ptx.special.globaltimer_lo())
        ptx.inst.sub.u32(d, t, t0)
        ptx.setp("ge", u32, pd, d, 10_000)  # 10 us elapsed?
        ptx.bra("done", pred=pd)
        ptx.inst.add.u32(it, it, 1)
        ptx.setp("lt", u32, pi, it, 200_000)
        ptx.inst.nanosleep.u32(500)
        ptx.bra("wait", pred=pi)
        ptx.label("done")

        ptx.inst.st.global_.u32(ptx.addr(po, 0), t0)
        ptx.inst.st.global_.u32(ptx.addr(po, 4), t)
        s = reg.scalar(u32)
        ptx.inst.mov.u32(s, ptx.special.smid())
        ptx.inst.st.global_.u32(ptx.addr(po, 8), s)
        n = reg.scalar(u32)
        ptx.inst.mov.u32(n, ptx.special.nsmid())
        ptx.inst.st.global_.u32(ptx.addr(po, 12), n)
        ptx.ret()

    return stamp


def test_one_cta_per_sm_stamps():
    jax = pytest.importorskip("jax")  # bound here: @jax.jit below
    jnp = _require_gpu()
    n_sm = _sm_count()
    stamp = _build_stamp_kernel(n_sm)

    cfg = jnp.zeros((1,), dtype=jnp.uint32)

    @jax.jit
    def run(cfg):
        return stamp(cfg)

    res = np.asarray(run(cfg).block_until_ready())
    assert res.shape == (n_sm, 4)

    t0 = res[:, 0].astype(np.int64)
    t1 = res[:, 1].astype(np.int64)
    smids = res[:, 2]
    nsmid = int(res[0, 3])

    # One CTA per SM: every CTA reports a distinct SM identity, and each
    # identity is a real SM id (below the device's upper bound).
    assert len(set(smids.tolist())) == n_sm, f"smids not distinct: {smids}"
    assert bool((smids < nsmid).all()), f"smid >= nsmid ({nsmid}): {smids}"

    # The spin loop exits only once t1 - t0 >= 10 us (or the iteration
    # bound trips, which lands here as a short delta). 1 ms is a
    # generous ceiling for scheduler jitter.
    delta = (t1 - t0) & 0xFFFFFFFF
    assert bool(((delta >= 10_000) & (delta <= 1_000_000)).all()), \
        f"deltas out of range: {delta}"
