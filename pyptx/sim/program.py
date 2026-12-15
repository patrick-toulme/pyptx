"""Executable representation of a parsed PTX module.

`Program` flattens each function's body (through Block/IntrinsicScope
grouping) into a plain instruction list with a label→pc map, collects
register/.shared/.local declarations, slices basic blocks and computes
immediate post-dominators (via :mod:`pyptx.sim.cfg`), and lays out the
byte-addressed ``.param`` region for entries.
"""

from __future__ import annotations

from pyptx.ir.nodes import (
    Block,
    Function,
    IntrinsicScope,
    Instruction,
    Label,
    Module,
    Param,
    RegDecl,
    Statement,
    VarDecl,
)
from pyptx.ir.types import StateSpace, ScalarType
from pyptx.sim.cfg import BlockInfo, build_blocks, compute_ipdoms
from pyptx.sim.errors import SimError

# Natural size/alignment per scalar type (bytes).
TYPE_SIZES: dict[str, int] = {
    "b8": 1, "u8": 1, "s8": 1, "e4m3": 1, "e5m2": 1, "pred": 1,
    "b16": 2, "u16": 2, "s16": 2, "f16": 2, "bf16": 2, "f16x2": 4, "bf16x2": 4,
    "b32": 4, "u32": 4, "s32": 4, "f32": 4, "tf32": 4,
    "b64": 8, "u64": 8, "s64": 8, "f64": 8,
    "b128": 16,
}


def type_size(ty: ScalarType) -> int:
    return TYPE_SIZES.get(ty.value, 4)


class FunctionInfo:
    """A flattened, analysis-ready function."""

    def __init__(self, fn: Function) -> None:
        self.name = fn.name
        self.is_entry = fn.is_entry
        self.params: tuple[Param, ...] = fn.params
        self.return_params: tuple[Param, ...] = fn.return_params or ()
        self.instrs: list[Instruction] = []
        self.labels: dict[str, int] = {}
        self.reg_decls: list[RegDecl] = []
        self.var_decls: list[VarDecl] = []
        # name → (size, alignment) for function-scoped .shared / .local vars
        self.shared_vars: dict[str, tuple[int, int]] = {}
        self.local_vars: dict[str, tuple[int, int]] = {}
        self.blocks: list[BlockInfo] = []
        self.ipdom: list[int | None] = []
        # entry .param region layout: name → (offset, size)
        self.param_offsets: dict[str, tuple[int, int]] = {}

        self._flatten(fn.body, getattr(fn, "name", ""))
        self.blocks = build_blocks(self.instrs, self.labels)
        self.ipdom = compute_ipdoms(self.blocks)
        self._layout_params()

    def _flatten(self, body: tuple[Statement, ...], fn_name: str = "") -> None:
        for stmt in body:
            if isinstance(stmt, Instruction):
                self.instrs.append(stmt)
            elif isinstance(stmt, Label):
                self.labels[stmt.name] = len(self.instrs)
            elif isinstance(stmt, RegDecl):
                self.reg_decls.append(stmt)
            elif isinstance(stmt, VarDecl):
                self.var_decls.append(stmt)
                self._collect_var(stmt)
            elif isinstance(stmt, (Block, IntrinsicScope)):
                self._flatten(stmt.body, fn_name)
            elif type(stmt).__name__ == "RawLine":
                # The parser's fault tolerance turned a statement it could
                # not parse into a RawLine.  Simulating a lossy kernel would
                # silently skip real work — refuse instead.
                raise SimError(
                    f"function {fn_name or '<entry>'!r} contains a statement "
                    f"the parser could not parse and skipped: "
                    f"{stmt.text.strip()!r} — refusing to simulate a "
                    f"lossy kernel (fix the PTX or the parser)"
                )
            # PragmaDirective / Comment / BlankLine: skip

    def _collect_var(self, decl: VarDecl) -> None:
        size = type_size(decl.type) * (decl.array_size or 1)
        align = decl.alignment or type_size(decl.type)
        if decl.state_space in (StateSpace.SHARED, StateSpace.SHARED_CTA):
            self.shared_vars[decl.name] = (size, align)
        elif decl.state_space == StateSpace.LOCAL:
            self.local_vars[decl.name] = (size, align)
        # const/global *function-level* decls are rare; module-level ones are
        # handled by Program.

    def _layout_params(self) -> None:
        if not self.is_entry:
            return
        offset = 0
        for p in self.params:
            size = 8 if p.ptr_state_space is not None else type_size(p.type)
            align = p.alignment or min(size, 8)
            offset = (offset + align - 1) & ~(align - 1)
            self.param_offsets[p.name] = (offset, size)
            offset += size

    def block_of_pc(self, pc: int) -> int:
        lo, hi = 0, len(self.blocks) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            b = self.blocks[mid]
            if pc < b.start:
                hi = mid - 1
            elif pc >= b.end:
                lo = mid + 1
            else:
                return mid
        raise IndexError(f"pc {pc} outside any block of {self.name}")


class Program:
    """All functions of a module plus module-level data declarations."""

    def __init__(self, module: Module) -> None:
        self.functions: dict[str, FunctionInfo] = {}
        self.entries: list[str] = []
        self.global_vars: dict[str, tuple[int, int]] = {}  # name → (size, align)
        self.global_inits: dict[str, tuple[str, ...]] = {}
        self.extern_shared: set[str] = set()  # unsized module .shared → dyn arena
        self.module_shared_vars: dict[str, tuple[int, int]] = {}
        for d in module.directives:
            if isinstance(d, Function):
                info = FunctionInfo(d)
                self.functions[d.name] = info
                if d.is_entry:
                    self.entries.append(d.name)
            elif isinstance(d, VarDecl) and d.state_space in (
                StateSpace.GLOBAL, StateSpace.CONST
            ):
                size = type_size(d.type) * (d.array_size or 1)
                self.global_vars[d.name] = (size, d.alignment or type_size(d.type))
                if d.initializer:
                    self.global_inits[d.name] = d.initializer
            elif isinstance(d, VarDecl) and d.state_space in (
                StateSpace.SHARED, StateSpace.SHARED_CTA
            ):
                if d.array_size is None:
                    # `.extern .shared .b8 name[];` — dynamic shared memory
                    self.extern_shared.add(d.name.removesuffix("[]"))
                else:
                    size = type_size(d.type) * d.array_size
                    self.module_shared_vars[d.name] = (
                        size, d.alignment or type_size(d.type))

    def entry(self, name: str | None = None) -> FunctionInfo:
        if name is not None:
            fn = self.functions.get(name)
            if fn is None:
                raise KeyError(f"no function named {name!r} in module")
            if not fn.is_entry:
                raise KeyError(f"{name!r} is a device function, not an .entry")
            return fn
        if not self.entries:
            raise KeyError("module has no .entry function")
        return self.functions[self.entries[0]]

    def device_func(self, name: str) -> FunctionInfo:
        fn = self.functions.get(name)
        if fn is None:
            raise KeyError(f"call to unknown function {name!r}")
        return fn
