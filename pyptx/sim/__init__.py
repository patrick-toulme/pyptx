"""pyptx.sim — run pyptx kernels and PTX on the CPU.

The engine executes the *emitted PTX artifact* (parse → IR → warp-token
interpreter) with bit-exact IEEE-754 arithmetic via :mod:`pyptx.sim.softfloat`.
No dependencies: numpy is only needed by the host glue (`run_ptx`) and is
imported lazily.

    from pyptx.sim import run, run_ptx

    result = run(ptx_text, entry="vector_add", grid=(2, 1, 1), block=(128, 1, 1),
                 buffers={0: a_bytes, ...}, params={3: 1024})

See pyptx-sim.md for the fidelity contract and the SIMT execution model.
"""

from __future__ import annotations

from pyptx.ir.nodes import Module
from pyptx.parser.parser import parse
from pyptx.sim.engine import Engine, SimResult
from pyptx.sim.errors import (
    DivergentBarrierError,
    DivergentReturnError,
    ReadBeforeWriteError,
    SimDeadlockError,
    SimError,
    UnknownRegisterError,
    UnsupportedPTXError,
)
from pyptx.sim.program import Program

__all__ = [
    "run", "run_ptx", "Engine", "Program", "SimResult",
    "SimError", "UnsupportedPTXError", "ReadBeforeWriteError",
    "UnknownRegisterError", "SimDeadlockError", "DivergentReturnError",
    "DivergentBarrierError",
]


def run(source, entry: str | None = None, grid=(1, 1, 1), block=(1, 1, 1),
        *, params: dict | None = None, buffers: dict | None = None,
        dyn_smem: int = 0, max_steps: int | None = None,
        chaos: int | None = None, strict_async: bool = True,
        tma_descriptors: dict | None = None) -> SimResult:
    """Simulate a kernel launch.

    `source` is PTX text or a parsed IR Module.  `buffers` maps a pointer
    parameter (name or positional int) to its initial bytes; `params` maps
    scalar parameters (name or positional int) to int/float values.  The
    engine itself is numpy-free; `run_ptx` adds the numpy host glue.

    `chaos` seeds randomized warp/CTA scheduling (race hunting: a correct
    kernel returns the same result for every seed).  `strict_async=False`
    makes cp.async copies visible at issue time instead of at their
    wait/commit point.
    """
    module = parse(source) if isinstance(source, str) else source
    if not isinstance(module, Module):
        raise TypeError(f"run() expects PTX text or an IR Module, got {type(source)}")
    program = Program(module)
    engine = Engine(program, entry=entry, grid=grid, block=block,
                    params=params, buffers=buffers, dyn_smem=dyn_smem,
                    max_steps=max_steps, chaos=chaos, strict_async=strict_async,
                    tma_descriptors=tma_descriptors)
    return engine.run()


def run_ptx(path: str, entry: str | None = None, grid=None, block=None,
            *, buffers: dict | None = None, params: dict | None = None,
            dyn_smem: int = 0) -> SimResult:
    """Simulate a .ptx file with numpy arrays as buffers.

    Buffer values may be numpy arrays (or bytes); numpy arrays are uploaded
    before the run and copied back in place afterwards.  Scalar `params`
    values are packed per the kernel's declared parameter types.
    """
    import numpy as np

    with open(path) as f:
        source = f.read()
    program = Program(parse(source))
    fn = program.entry(entry)
    grid = tuple(grid) if grid is not None else (1, 1, 1)
    block = tuple(block) if block is not None else (1, 1, 1)

    buf_bytes: dict[str, bytes] = {}
    arrays: dict[str, "np.ndarray"] = {}
    for k, v in (buffers or {}).items():
        name = f"param{k}" if isinstance(k, int) else k
        if hasattr(v, "tobytes"):
            arr = np.ascontiguousarray(v)
            buf_bytes[name] = arr.tobytes()
            arrays[name] = arr
        else:
            buf_bytes[name] = bytes(v)

    packed: dict[str, int | float] = {}
    for k, v in (params or {}).items():
        name = f"param{k}" if isinstance(k, int) else k
        packed[name] = v  # Engine._pack_param handles typing

    engine = Engine(program, entry=fn.name, grid=grid, block=block,
                    params=packed, buffers=buf_bytes, dyn_smem=dyn_smem)
    result = engine.run()

    for name, arr in arrays.items():
        data = result.buffers.get(name)
        if data is not None:
            arr[...] = np.frombuffer(data, dtype=arr.dtype).reshape(arr.shape)
    return result
