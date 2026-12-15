# Select Op

[:material-github: View on GitHub](https://github.com/patrick-toulme/pyptx/blob/dev/examples/select_op.py){ .md-button } 
[:material-file-code: `examples/select_op.py`](https://github.com/patrick-toulme/pyptx/blob/dev/examples/select_op.py){ .md-button }

## Overview

Select one of N code paths at run time — ptx.switch.

The simplest dispatch there is: a grid of CTAs, each applying one of
three ops to its own output slot. Which op a CTA applies is decided at
run time from its CTA id (in a real kernel the selector would come
from memory, another kernel's output, or an argument) — so the case
taken is genuinely a run-time property, not something the compiler
could fold.

Under the hood `ptx.switch` emits a bounds check, a `.branchtargets`
table and a single `brx.idx` — one register-indexed jump instead of a
compare chain. `mode="chain"` emits the compare chain instead; both
are shown below.

Run (no GPU needed — it prints the PTX):

    python examples/select_op.py

tests/test_dispatch_gpu.py runs the same shape on a real device.

## Source

??? example "Full source"

    ```python
    """Select one of N code paths at run time — ptx.switch.

    The simplest dispatch there is: a grid of CTAs, each applying one of
    three ops to its own output slot. Which op a CTA applies is decided at
    run time from its CTA id (in a real kernel the selector would come
    from memory, another kernel's output, or an argument) — so the case
    taken is genuinely a run-time property, not something the compiler
    could fold.

    Under the hood `ptx.switch` emits a bounds check, a `.branchtargets`
    table and a single `brx.idx` — one register-indexed jump instead of a
    compare chain. `mode="chain"` emits the compare chain instead; both
    are shown below.

    Run (no GPU needed — it prints the PTX):

        python examples/select_op.py

    tests/test_dispatch_gpu.py runs the same shape on a real device.
    """
    from __future__ import annotations

    from pyptx import kernel, ptx, reg
    from pyptx.types import u32, u64

    N_OPS = 3


    def build_select_op(*, mode: str = "table"):
        """One CTA per op instance; CTA ``c`` takes case ``c``.

        Case 0 adds one, case 1 doubles, case 2 writes a fixed marker —
        stand-ins for the real op bodies. The default catches op ids
        outside ``[0, n_ops)`` (the grid launches one extra CTA for this).
        """

        @kernel(
            arch="sm_90",
            raw_params=[("u64", "out")],
            grid=(N_OPS + 1, 1, 1),  # +1: exercises the default
            block=(1, 1, 1),
        )
        def select_op():
            po = ptx.param(u64, "out")
            ptx.inst.cvta.to.global_.u64(po, po)

            # which op does this CTA run? (grid = one CTA per op id)
            op = reg.from_(ptx.sreg("%ctaid.x"), u32)
            slot = reg.scalar(u64)
            ptx.inst.mul.wide.u32(slot, op, 4)
            ptx.inst.add.s64(po, po, slot)

            with ptx.switch(op, n=N_OPS, mode=mode) as sw:
                with sw.case(0):
                    v = reg.scalar(u32)
                    ptx.inst.mov.u32(v, 111)  # out[op] = op + 1, say
                    ptx.inst.st.global_.u32(ptx.addr(po), v)
                with sw.case(1):
                    v = reg.scalar(u32)
                    ptx.inst.mov.u32(v, 222)  # out[op] = op * 2, say
                    ptx.inst.st.global_.u32(ptx.addr(po), v)
                with sw.case(2):
                    v = reg.scalar(u32)
                    ptx.inst.mov.u32(v, 333)  # out[op] = marker, say
                    ptx.inst.st.global_.u32(ptx.addr(po), v)
                with sw.default():
                    # op id outside [0, n_ops): fail loudly instead of
                    # storing garbage. Omit the default (or leave it
                    # empty) to ignore unknown ids instead.
                    v = reg.scalar(u32)
                    ptx.inst.mov.u32(v, 0xDEAD)
                    ptx.inst.st.global_.u32(ptx.addr(po), v)

        return select_op


    def main() -> None:
        for mode in ("table", "chain"):
            k = build_select_op(mode=mode)
            marker = "brx.idx" if mode == "table" else "setp.eq"
            print(f"=== mode={mode!r} ({marker} in the listing) ===")
            print(k.ptx())


    if __name__ == "__main__":
        main()
    ```
