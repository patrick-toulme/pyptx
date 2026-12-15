"""Differential-testing helpers for the simulator (pyptx-sim.md §7).

Three assertions cover the sim-vs-truth matrix:

    import pyptx.testing as pt

    # sim vs a numpy oracle (CPU, always available)
    pt.assert_matches_reference(gemm, np_ref, a, b, rtol=1e-2, atol=1e-3)

    # sim vs a real-GPU run of the same PTX — validates the sim itself.
    # Raises unittest.SkipTest (honored by pytest) without a GPU.
    pt.assert_matches_gpu(gemm, a, b)

    # race detector: `chaos`-seeded schedules must agree bitwise
    pt.assert_schedule_invariant(gemm, a, b, runs=50)

bf16 plumbing is handled for you: numpy float inputs are rounded to
bf16 bit patterns (uint16) for ``simulate()`` and to ``jnp.bfloat16``
for the GPU path; bf16 out tiles (uint16 from the sim, ``bfloat16``
from jax) are widened to float32 before comparing.

The assertions return the simulator's output, so a test can keep
inspecting it after the check.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

__all__ = [
    "assert_matches_reference",
    "assert_matches_gpu",
    "assert_schedule_invariant",
]


# ---------------------------------------------------------------------------
# dtype plumbing
# ---------------------------------------------------------------------------

def _f32_to_bf16_bits(a: np.ndarray) -> np.ndarray:
    """Round float32 to bfloat16, returning the uint16 bit patterns."""
    b = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def _bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    """Widen uint16 bf16 bit patterns to float32."""
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _np_dtype(spec) -> np.dtype:
    from pyptx.specs import _PTX_TO_NUMPY_DTYPE
    name = spec.dtype.name
    return np.dtype("uint16" if name == "bf16"
                    else _PTX_TO_NUMPY_DTYPE.get(name, name))


def _sim_input(arr: np.ndarray, spec) -> np.ndarray:
    """Prepare one input for Kernel.simulate()."""
    if spec.dtype.name == "bf16" and arr.dtype != np.uint16:
        return _f32_to_bf16_bits(arr)
    return np.ascontiguousarray(arr, dtype=_np_dtype(spec))


def _widened(out: Any) -> Any:
    """Normalize a sim output for comparison: bf16 bits -> float32."""
    if isinstance(out, tuple):
        return tuple(_widened(o) for o in out)
    if isinstance(out, np.ndarray) and out.dtype == np.uint16:
        return _bf16_bits_to_f32(out)
    return np.asarray(out)


def _bit_pattern(out: Any) -> Any:
    """A dtype-agnostic bitwise view of a sim output (chaos comparison)."""
    if isinstance(out, tuple):
        return tuple(_bit_pattern(o) for o in out)
    if isinstance(out, np.ndarray) and out.dtype == np.uint16:
        return out.view(np.uint16)  # already bit patterns
    return np.ascontiguousarray(np.asarray(out)).view(np.uint8)


def _assert_close(got: Any, want: Any, rtol: float, atol: float,
                  label: str) -> None:
    got_t, want_t = isinstance(got, tuple), isinstance(want, tuple)
    if got_t or want_t:
        got_l = list(got) if got_t else [got]
        want_l = list(want) if want_t else [want]
        assert len(got_l) == len(want_l), \
            f"{label}: {len(got_l)} vs {len(want_l)} outputs"
        for i, (g, w) in enumerate(zip(got_l, want_l)):
            _assert_close(g, w, rtol, atol, f"{label}[{i}]")
        return
    np.testing.assert_allclose(
        np.asarray(got), np.asarray(want), rtol=rtol, atol=atol,
        err_msg=label)


# ---------------------------------------------------------------------------
# the three assertions
# ---------------------------------------------------------------------------

def _name(kern) -> str:
    """Kernel label for messages, tolerant of duck-typed stand-ins."""
    fn = getattr(kern, "_fn", None)
    return getattr(fn, "__name__", None) or type(kern).__name__


def assert_matches_reference(kern, ref: Callable[..., Any], *inputs: np.ndarray,
                             rtol: float = 1e-2, atol: float = 1e-3,
                             **kwargs: Any) -> Any:
    """Run `kern` in the simulator and check it against a numpy oracle.

    `ref` is called with the *logical* inputs as given (numpy float
    arrays) and must return the expected array (or tuple of arrays).
    Comparison is np.testing.assert_allclose with `rtol`/`atol`.
    Returns the simulator's output.
    """
    out = kern.simulate(*(_sim_input(np.asarray(a), s)
                          for a, s in zip(inputs, kern._in_specs)), **kwargs)
    expected = ref(*inputs)
    if not isinstance(expected, tuple):
        expected = (expected,)
    _assert_close(_widened(out), expected, rtol, atol,
                  f"{_name(kern)} (sim) vs reference")
    return out


def _gpu_available() -> tuple[bool, str]:
    """(available, reason) for the jax[cuda]+shim GPU path."""
    try:
        import jax
    except ImportError as e:
        return False, f"jax is not installed ({e})"
    # A test file may have stubbed sys.modules["jax"] with a bare module:
    # anything without the expected API counts as "not installed".
    backend = getattr(jax, "default_backend", None)
    if not callable(backend):
        return False, "jax is stubbed or incomplete"
    if backend() != "gpu":
        return False, (f"jax default backend is {backend()!r}, not 'gpu'")
    try:
        from pyptx.jax_support import shim_is_available
    except ImportError as e:
        return False, f"jax_support unavailable ({e})"
    if not shim_is_available():
        return False, "the pyptx C++ launch shim is not built"
    return True, ""


def assert_matches_gpu(kern, *inputs: np.ndarray, rtol: float = 1e-2,
                       atol: float = 1e-2, **kwargs: Any) -> Any:
    """Run `kern` on a real GPU and in the simulator, check they agree.

    Validates the simulator against hardware.  Raises ``unittest.SkipTest``
    (pytest turns it into a skip) when the GPU stack is missing: no jax,
    no CUDA backend, or no launch shim.

    The GPU run goes through the production dispatch chain (jax.ffi ->
    cuLaunchKernel of the same emitted PTX the simulator interprets).
    Tolerance defaults are looser than the reference check because
    hardware and softfloat may differ in accumulation order.
    """
    import unittest

    ok, reason = _gpu_available()
    if not ok:
        raise unittest.SkipTest(f"GPU conformance skipped: {reason}")

    import jax.numpy as jnp

    def _gpu_input(arr: np.ndarray, spec):
        if spec.dtype.name == "bf16":
            if arr.dtype == np.uint16:
                arr = _bf16_bits_to_f32(arr)
            return jnp.asarray(arr, jnp.bfloat16)
        return jnp.asarray(arr, _np_dtype(spec))

    gpu_out = kern(*(_gpu_input(np.asarray(a), s)
                     for a, s in zip(inputs, kern._in_specs)), **kwargs)
    gpu_out = jax_block(gpu_out)
    gpu_np = tuple(np.asarray(o) for o in gpu_out) \
        if isinstance(gpu_out, tuple) else (np.asarray(gpu_out),)

    out = kern.simulate(*(_sim_input(np.asarray(a), s)
                          for a, s in zip(inputs, kern._in_specs)), **kwargs)
    _assert_close(_widened(out), gpu_np, rtol, atol,
                  f"{_name(kern)} (sim) vs GPU")
    return out


def jax_block(out: Any) -> Any:
    """block_until_ready on jax output(s), tolerating plain arrays."""
    if isinstance(out, tuple):
        return tuple(jax_block(o) for o in out)
    block = getattr(out, "block_until_ready", None)
    return block() if callable(block) else out


def assert_schedule_invariant(kern, *inputs: np.ndarray, runs: int = 50,
                              **kwargs: Any) -> Any:
    """Bitwise-stability across `chaos` schedules — the race detector.

    Runs the kernel `runs` times under seeded-random warp scheduling
    (``chaos=0 .. runs-1``) and requires every result to match the first
    bitwise.  A mismatch means the kernel reads memory that is still in
    flight: a race the schedule shuffle exposed.

    Returns the first run's output.
    """
    sim_in = [(_sim_input(np.asarray(a), s), s)
              for a, s in zip(inputs, kern._in_specs)]
    args0 = [a for a, _ in sim_in]
    raw0 = kern.simulate(*args0, chaos=0, **kwargs)
    out0 = _bit_pattern(raw0)
    for seed in range(1, runs):
        out = _bit_pattern(kern.simulate(
            *[a for a, _ in sim_in], chaos=seed, **kwargs))
        _assert_close(out, out0, 0, 0,
                      f"{_name(kern)} chaos seed {seed} "
                      f"diverged from seed 0 (race?)")
    return raw0
