"""Errors raised by the CPU simulator.

The simulator's job is to catch kernel bugs, so failures are loud and
specific: an opcode the simulator doesn't implement, a register read
before it was written, a barrier that can never be satisfied. Each error
carries the PTX context (function, pc, opcode) needed to locate it.
"""

from __future__ import annotations


class SimError(RuntimeError):
    """Base class for simulator failures."""


class UnsupportedPTXError(SimError):
    """A PTX instruction the simulator does not implement (yet).

    `tier` names the milestone that implements it (see pyptx-sim.md) so the
    message can say whether it is a real gap or a planned one.
    """

    def __init__(self, opcode: str, modifiers: tuple[str, ...] = (),
                 function: str = "", pc: int = -1, tier: str = ""):
        self.opcode = opcode
        self.modifiers = tuple(modifiers)
        self.function = function
        self.pc = pc
        self.tier = tier
        mods = "".join(modifiers)
        where = f" in {function!r} at pc {pc}" if function else ""
        plan = f" (planned for {tier})" if tier else ""
        super().__init__(
            f"pyptx.sim: unsupported PTX instruction '{opcode}{mods}'{where}{plan}"
        )


class ReadBeforeWriteError(SimError):
    """A declared register was read before any write defined its value."""

    def __init__(self, reg: str, function: str = "", pc: int = -1,
                 detail: str = ""):
        self.reg = reg
        self.function = function
        self.pc = pc
        where = f" in {function!r} at pc {pc}" if function else ""
        extra = f" ({detail})" if detail else ""
        super().__init__(
            f"pyptx.sim: register {reg} read before write{where} — this is a "
            f"use-before-def bug in the kernel (or an uninitialized "
            f"register).{extra}"
        )


class UnknownRegisterError(SimError):
    """A register name was referenced that is neither declared nor special."""


class SimDeadlockError(SimError):
    """Execution stalled: warps are blocked on a barrier that cannot complete."""


class DivergentReturnError(SimError):
    """Some lanes of a warp returned from a device function while others
    were still executing it (divergent early return) — not supported."""


class DivergentBarrierError(SimError):
    """bar.sync executed with a partial warp mask (divergent barrier)."""
