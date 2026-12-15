"""Device functions: Python-defined PTX ``.func`` definitions.

Define a PTX function once in Python and call it from a pyptx kernel or
from CUDA C++.

```python
from pyptx import device_function, reg, ptx
from pyptx.types import u32


@device_function(args=(u32,), return_type=u32)
def add_one(x):
    r = reg.scalar(u32)
    ptx.add(u32, r, x, 1)
    return r
```

A :func:`device_function`-decorated Python function is traced once into an
``ir.nodes.Function`` with ``is_entry=False`` — a ``.visible .func`` in PTX.
The traced object is used in two ways:

- **Internal — called from pyptx kernels.** Call the object
  inside a ``@kernel`` body. The call emits an ABI-conformant PTX call site
  (``call.uni`` inside a callseq block); the kernel's module declares the
  callee ``.extern .func`` and never embeds its definition. Provide the
  definition at link time: either another pyptx module (JIT-link caller and
  definitions with :mod:`pyptx.linker`), or a cubin compiled from CUDA C++
  (``nvcc --device-c`` / ``-dlink``).

- **External — called from CUDA C++.** Export the function
  as a standalone PTX module plus an ``extern "C"`` declaration header, then
  compile with ``nvcc --device-c`` and device-link with the caller's
  ``.cu`` translation unit.

The emitted PTX conventions match what NVCC produces:

- Device-function parameters are declared as untyped ``.param .bN`` slots
  (the six supported scalar types: u32/s32/u64/s64/f32/f64); the access
  width in ``ld.param`` /``st.param`` carries the interpretation.
- The return value goes through a leading ``(.param .bN <fn>_retval0)``
  group, written with ``st.param`` before ``ret``; void functions carry no
  return group.
- A call site is a ``{ ... }`` block of local ``.param`` declarations with
  ``st.param`` marshalling, ``call.uni (retval0), name, (param0, ...);`` and
  ``ld.param`` for the result. Block-local names may repeat across callseq
  blocks (NVCC does the same).
- A call requires a prototype: references to functions defined elsewhere
  are declared ``.extern .func`` (NVCC rdc spelling, ``;`` after the
  parameter list, retval named ``func_retval0``). ptxas rejects calls
  without a prototype ("requires call prototype").

"""

from __future__ import annotations

import functools
import inspect
import os
import re
from typing import Any, Callable, Iterable

from pyptx._trace import get_ctx, trace_scope
from pyptx.ir.nodes import (
    AddressOperand,
    AddressSize,
    Block,
    FormattingInfo,
    Function,
    Instruction,
    LabelOperand,
    Module,
    Param,
    ParenthesizedOperand,
    RegisterOperand,
    Target,
    VarDecl,
    Version,
)
from pyptx.ir.types import LinkingDirective, ScalarType, StateSpace
from pyptx.types import PtxType

# Untyped scalar used for .param slot declarations, keyed by bit width.
# The supported parameter types are exactly the six scalar
# ABIs below (an `unsigned int` param is `.param .b32`); any other
# PtxType — pred, packed halves, untyped b32/b64, 8/16-bit, 128-bit — is
# rejected at decoration time by _untyped_param_type.
_PARAM_WIDTH_TO_UNTYPED = {32: ".b32", 64: ".b64"}

# C++ scalar spellings for generated extern "C" declarations.
_CPP_TYPE_MAP = {
    "u32": "unsigned int",
    "s32": "int",
    "u64": "unsigned long long",
    "s64": "long long",
    "f32": "float",
    "f64": "double",
}


def _untyped_param_type(dtype: PtxType) -> ScalarType:
    """Map a PtxType to the untyped ``.bN`` ScalarType used for param slots.

    Gated on the six scalar ABIs — not on bit width alone.
    A width check would let 32-bit packed types through (``f16x2``), and
    their ``ld.param``/``st.param`` access types do not exist: ptxas
    rejects the module at assembly time, far from the declaration.
    """
    if dtype.name == "pred":
        raise TypeError(
            "pyptx: pred device-function parameters/returns are not supported; "
            "predicates cannot cross the .param interface directly"
        )
    if dtype.name not in _CPP_TYPE_MAP:
        raise TypeError(
            f"pyptx: device-function type {dtype.name!r} is not a supported "
            f"parameter type (supported: u32, s32, u64, s64, f32, f64)"
        )
    return ScalarType.from_ptx(_PARAM_WIDTH_TO_UNTYPED[dtype.bits])


# PTX identifiers: letters, digits, underscore and dollar; cannot start with
# a digit. Python function names always match (they cannot contain '$' but
# that is a superset check), explicit specialize(name=...) values are
# validated against this.
_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*\Z")


def _mangle_value(v: Any) -> str:
    """Render one template value as a PTX-identifier-safe token.

    Integers and bools render exactly; anything else is str() with
    non-identifier characters replaced by '_' (a collision there is a
    cosmetic problem — pass an explicit ``name=`` to control the symbol).
    """
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, int):
        return str(v)
    return re.sub(r"\W", "_", str(v)) or "_"


def _mangle_suffix(values: dict[str, Any]) -> str:
    """Render template values as a symbol-name suffix, e.g. ``SCALE4``."""
    return "_".join(
        f"{k}{_mangle_value(v)}" for k, v in sorted(values.items())
    )


class DeviceFunction:
    """A traced PTX device function. Create with :func:`device_function`.

    Keyword-only parameters in the body's signature are *template
    parameters*: they are baked into the trace as plain Python values.
    :meth:`specialize` returns variants with the values pinned, one PTX
    symbol per variant; the unspecialized base traces with the signature
    defaults.
    """

    def __init__(
        self,
        fn: Callable,
        args: tuple[PtxType, ...],
        return_type: PtxType | None,
        arch: str | None = None,
        version: tuple[int, int] | None = None,
    ) -> None:
        self._fn = fn
        self._name = fn.__name__
        self._base_name = fn.__name__
        self._args = tuple(args)
        self._return_type = return_type
        self._arch = arch
        self._version = version
        self._signature = inspect.signature(fn)
        self._positional_names: tuple[str, ...] = tuple(
            name
            for name, p in self._signature.parameters.items()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        )

        if len(self._positional_names) != len(self._args):
            raise TypeError(
                f"pyptx: device function {self._name!r} declares {len(self._args)} "
                f"arg type(s) but its Python signature has "
                f"{len(self._positional_names)} positional parameter(s)"
            )
        for a in self._args:
            if not isinstance(a, PtxType):
                raise TypeError(
                    f"pyptx: device_function args must be pyptx.types scalar "
                    f"types, got {a!r}"
                )
            _untyped_param_type(a)  # fail fast on unsupported widths / pred
        if return_type is not None:
            if not isinstance(return_type, PtxType):
                raise TypeError(
                    f"pyptx: device_function return_type must be a pyptx.types "
                    f"scalar type or None, got {return_type!r}"
                )
            _untyped_param_type(return_type)
        # Keyword-only parameters are template parameters (like @kernel):
        # baked into the trace as plain Python values, never registers. The
        # unspecialized base traces with the signature defaults;
        # specialize(**kw) returns variants with the values pinned.
        self._template_values: dict[str, Any] = {}
        self._template_names: frozenset[str] = frozenset(
            p.name
            for p in self._signature.parameters.values()
            if p.kind is inspect.Parameter.KEYWORD_ONLY
        )

        self._cached: Function | None = None
        # Device functions referenced by this one (populated by __call__
        # while the body is traced); they are declared .extern in this
        # function's exported module, never embedded.
        self._extern_refs: list[DeviceFunction] = []
        # Variant bookkeeping (used by specialize()). The root object of a
        # specialization chain memoizes every variant, so one body has at
        # most one DeviceFunction per set of template values — and name
        # collisions are caught at bind time, not at link time.
        self._root: DeviceFunction = self
        self._variants: dict[tuple, DeviceFunction] = {}
        functools.update_wrapper(self, fn)

    def __repr__(self) -> str:
        args = ", ".join(a.name for a in self._args)
        ret = self._return_type.name if self._return_type is not None else "void"
        text = f"DeviceFunction({self._name}({args}) -> {ret}"
        if self._template_values:
            kv = ", ".join(
                f"{k}={v!r}" for k, v in sorted(self._template_values.items())
            )
            text = f"{text}; {kv}"
        return f"{text})"

    # -- Template parameters -------------------------------------------------

    def _resolve_template(self) -> dict[str, Any]:
        """Return this variant's pinned template values, validating they are
        complete.

        A keyword-only parameter with no signature default must be pinned by
        :meth:`specialize` before the body can be traced or a call site
        emitted — otherwise the symbol would reference a definition that can
        never be built.
        """
        missing = sorted(
            name
            for name in self._template_names
            if name not in self._template_values
            and self._signature.parameters[name].default is inspect.Parameter.empty
        )
        if missing:
            raise TypeError(
                f"pyptx: device function {self._base_name!r} template "
                f"parameter(s) {missing} have no default and are not pinned; "
                f"call .specialize({', '.join(f'{n}=...' for n in missing)}) "
                f"first"
            )
        return self._template_values

    def specialize(
        self,
        /,
        *,
        name: str | None = None,
        **template: Any,
    ) -> "DeviceFunction":
        """Return a variant of this device function with template parameters
        pinned to concrete values.

        Each variant is a distinct PTX symbol: the default name is the root
        name suffixed with the sorted template values (``scale_add_SCALE4``);
        pass ``name=`` to override it. Variants are memoized per root, so
        repeated binds of the same values return the same object — and
        therefore the same traced ``.func``. Specializing a specialization
        merges the values and re-mangles from the root name.

        Template values are trace-time Python values — array counts,
        immediates, ``if``-elision — never registers. The ``.param`` ABI
        (``args``/``return_type``) is fixed at decoration and shared by all
        variants.
        """
        unknown = sorted(set(template) - self._template_names)
        if unknown:
            raise TypeError(
                f"pyptx: device function {self._base_name!r} has no template "
                f"parameter(s) {unknown}; specializable: "
                f"{sorted(self._template_names) or '(none)'}"
            )
        merged = {**self._template_values, **template}
        if merged == self._template_values and name is None:
            return self

        # Memo key: hashable values when possible, repr fallback otherwise
        # (same policy as Kernel._cache_key).
        key: tuple
        try:
            key = tuple(sorted(merged.items()))
            hash(key)
        except TypeError:
            key = tuple((k, repr(v)) for k, v in sorted(merged.items()))

        root = self._root
        if name is None:
            suffix = _mangle_suffix(merged)
            name = f"{self._base_name}_{suffix}" if suffix else self._base_name
        if not _IDENTIFIER_RE.match(name):
            raise ValueError(
                f"pyptx: resolved device-function name {name!r} is not a valid "
                f"PTX identifier; pass name=... explicitly"
            )
        if name == self._base_name and merged != root._template_values:
            raise ValueError(
                f"pyptx: device function {self._base_name!r} cannot be "
                f"specialized under its own symbol name {name!r}; the values "
                f"{merged!r} would shadow the unspecialized definition"
            )
        for variant in root._variants.values():
            if variant._name == name and variant._template_values != merged:
                raise ValueError(
                    f"pyptx: device function {self._base_name!r} already has "
                    f"a variant named {name!r} with template values "
                    f"{variant._template_values!r}; pick another name= or "
                    f"drop the override"
                )

        existing = root._variants.get(key)
        if existing is not None:
            if name is None or name == existing._name:
                return existing
            raise ValueError(
                f"pyptx: device function {self._base_name!r} is already "
                f"specialized with {merged!r} as {existing._name!r}; reuse "
                f"that object or choose different template values"
            )

        variant = DeviceFunction.__new__(DeviceFunction)
        variant.__dict__.update(self.__dict__)
        variant._name = name
        variant._base_name = self._base_name
        variant._template_values = merged
        variant._root = root
        variant._cached = None  # fresh trace slot
        variant._extern_refs = []  # fresh callee list
        variant._variants = {}  # unused on clones; memoization lives on root
        functools.update_wrapper(variant, self._fn)
        root._variants[key] = variant
        return variant

    # -- Internal calls: call-site emission ---------------------------------

    def __call__(self, *args: Any) -> Reg | None:
        """Call this device function from a ``@kernel`` body or from another
        device function's body.

        Emits a callseq block and returns the result register (``None`` for
        void functions). Arguments must be ``Reg`` objects whose widths match
        the declared parameter types. The definition is *not* embedded in the
        enclosing module: the module declares it ``.extern .func`` and the
        definition must be provided at link time (another pyptx module
        JIT-linked via :mod:`pyptx.linker`, or a C++ cubin).
        """
        from pyptx.reg import scalar as reg_scalar

        ctx = get_ctx()
        kind = getattr(ctx, "trace_kind", "kernel")

        if len(args) != len(self._args):
            raise TypeError(
                f"pyptx: device function {self._name!r} takes {len(self._args)} "
                f"argument(s), got {len(args)}"
            )
        self._resolve_template()

        # Record the reference so the enclosing module can emit an
        # ``.extern .func`` declaration: kernels collect into
        # ctx.device_functions; a device-function body records the reference
        # on the function being traced.
        if kind == "device_function":
            caller = getattr(ctx, "tracing_device_function", None)
            if caller is None:
                raise RuntimeError(
                    f"pyptx: device function {self._name!r} called while "
                    f"tracing a device function, but no caller is active"
                )
            if self not in caller._extern_refs:
                caller._extern_refs.append(self)
        else:
            recorded = getattr(ctx, "device_functions", None)
            if recorded is None:
                recorded = []
                ctx.device_functions = recorded  # type: ignore[attr-defined]
            if self not in recorded:
                recorded.append(self)

        inner = FormattingInfo(indent="\t\t")
        statements: list[Any] = []
        call_param_names: list[str] = []
        for i, (arg, dtype) in enumerate(zip(args, self._args)):
            if not isinstance(arg, Reg):
                raise TypeError(
                    f"pyptx: device function {self._name!r} argument {i} must "
                    f"be a register (Reg), got {arg!r}. Device functions take "
                    f"registers, not Python values."
                )
            if arg.dtype.bits != dtype.bits:
                raise TypeError(
                    f"pyptx: device function {self._name!r} argument {i} expects "
                    f"a {dtype.bits}-bit value ({dtype.name}), got {arg.dtype.bits}"
                    f"-bit register {arg.name} ({arg.dtype.name})"
                )
            pname = f"param{i}"
            call_param_names.append(pname)
            statements.append(VarDecl(
                state_space=StateSpace.PARAM,
                type=_untyped_param_type(dtype),
                name=pname,
                formatting=inner,
            ))
            statements.append(Instruction(
                opcode="st",
                modifiers=(".param", dtype.ptx),
                operands=(AddressOperand(base=pname), RegisterOperand(arg.name)),
                formatting=inner,
            ))

        if self._return_type is not None:
            statements.append(VarDecl(
                state_space=StateSpace.PARAM,
                type=_untyped_param_type(self._return_type),
                name="retval0",
                formatting=inner,
            ))

        call_operands: list[Any] = [
            LabelOperand(self._name),
            ParenthesizedOperand(tuple(
                RegisterOperand(n) for n in call_param_names
            )),
        ]
        if self._return_type is not None:
            # Void callees carry no return group:
            # `call.uni nop, (param0);`.
            call_operands.insert(0, ParenthesizedOperand((RegisterOperand("retval0"),)))
        statements.append(Instruction(
            opcode="call",
            modifiers=(".uni",),
            operands=tuple(call_operands),
            formatting=inner,
        ))

        result: Reg | None = None
        if self._return_type is not None:
            result = reg_scalar(self._return_type)
            statements.append(Instruction(
                opcode="ld",
                modifiers=(".param", self._return_type.ptx),
                operands=(RegisterOperand(result.name), AddressOperand(base="retval0")),
                formatting=inner,
            ))

        ctx.emit(Block(body=tuple(statements), formatting=FormattingInfo(indent="\t")))
        return result

    # -- Tracing -------------------------------------------------------------

    def function(self) -> Function:
        """Trace (once) and return the ``ir.nodes.Function``.

        The node has ``is_entry=False`` and external (``.visible``) linkage.
        The frozen result is cached and safe to share across modules.
        """
        if self._cached is not None:
            return self._cached

        from pyptx import reg

        with trace_scope() as ctx:
            ctx.trace_kind = "device_function"  # type: ignore[attr-defined]
            # Callees record their reference on this function via __call__.
            ctx.tracing_device_function = self  # type: ignore[attr-defined]
            self._extern_refs = []

            params: list[Param] = []
            bound: list[Reg] = []
            for i, dtype in enumerate(self._args):
                param_ir_name = f"{self._name}_param_{i}"
                params.append(Param(
                    state_space=StateSpace.PARAM,
                    type=_untyped_param_type(dtype),
                    name=param_ir_name,
                ))
                r = reg.scalar(dtype)
                ctx.emit(Instruction(
                    opcode="ld",
                    modifiers=(".param", dtype.ptx),
                    operands=(RegisterOperand(r.name), AddressOperand(base=param_ir_name)),
                ))
                bound.append(r)

            result = self._fn(*bound, **self._resolve_template())

            # A body may end in its own ptx.ret(). Drop a trailing
            # unconditional ret so the return marshalling below is emitted
            # before the terminator (not after it, unreachable) and void
            # bodies do not get a doubled ret. Predicated or nested rets
            # are left alone; the unconditional ret appended below still
            # terminates the function.
            if ctx.statements:
                last = ctx.statements[-1]
                if (
                    isinstance(last, Instruction)
                    and last.opcode == "ret"
                    and last.predicate is None
                ):
                    ctx.statements.pop()

            return_params: tuple[Param, ...] | None = None
            if self._return_type is not None:
                if not isinstance(result, Reg):
                    raise TypeError(
                        f"pyptx: device function {self._name!r} declares "
                        f"return_type={self._return_type.name} but its body "
                        f"returned {result!r}; return the Reg holding the result"
                    )
                if result.dtype.bits != self._return_type.bits:
                    raise TypeError(
                        f"pyptx: device function {self._name!r} declares "
                        f"return_type={self._return_type.name} "
                        f"({self._return_type.bits}-bit) but returned a "
                        f"{result.dtype.bits}-bit register {result.name} "
                        f"({result.dtype.name})"
                    )
                retval_name = f"{self._name}_retval0"
                return_params = (Param(
                    state_space=StateSpace.PARAM,
                    type=_untyped_param_type(self._return_type),
                    name=retval_name,
                ),)
                ctx.emit(Instruction(
                    opcode="st",
                    modifiers=(".param", self._return_type.ptx),
                    operands=(AddressOperand(base=retval_name), RegisterOperand(result.name)),
                ))
            elif result is not None:
                raise TypeError(
                    f"pyptx: device function {self._name!r} declares no "
                    f"return_type but its body returned {result!r}; return "
                    f"nothing for void device functions"
                )

            ctx.emit(Instruction(opcode="ret"))
            body = ctx.body()

        self._cached = Function(
            is_entry=False,
            name=self._name,
            params=tuple(params),
            return_params=return_params,
            body=body,
            linking=LinkingDirective.VISIBLE,
        )
        return self._cached

    # -- References -----------------------------------------------------------

    def extern_declaration(self) -> Function:
        """Return the ``.extern .func`` declaration for this function.

        Built from the declared signature alone — the body is not traced.
        Callers embed it in modules that reference, but do not define, this
        function; ptxas rejects calls without such a prototype. NVCC rdc
        spelling: parameter slots ``{name}_param_{i}``, the return slot is
        literally ``func_retval0``, and the directive ends with ``;``.
        """
        params = tuple(
            Param(
                state_space=StateSpace.PARAM,
                type=_untyped_param_type(dtype),
                name=f"{self._name}_param_{i}",
            )
            for i, dtype in enumerate(self._args)
        )
        return_params: tuple[Param, ...] | None = None
        if self._return_type is not None:
            return_params = (
                Param(
                    state_space=StateSpace.PARAM,
                    type=_untyped_param_type(self._return_type),
                    name="func_retval0",
                ),
            )
        return Function(
            is_entry=False,
            name=self._name,
            params=params,
            return_params=return_params,
            body=(),
            linking=LinkingDirective.EXTERN,
        )

    # -- External use: export ------------------------------------------------

    def module(
        self,
        *,
        arch: str | None = None,
        version: tuple[int, int] | None = None,
    ) -> Module:
        """Build a standalone PTX module defining this device function.

        Device functions this one calls are referenced, not embedded: the
        module declares them ``.extern .func`` and their definitions must be
        supplied at link time (each callee exports its own module via its
        own ``module()``/``ptx()``, or is provided as a C++ cubin).
        """
        from pyptx.kernel import _default_version_for_arch

        arch = arch or self._arch
        if arch is None:
            raise ValueError(
                f"pyptx: device function {self._name!r} has no target arch — "
                f"pass arch=... to @device_function or to module()"
            )
        ver = version or self._version or _default_version_for_arch(arch)
        definition = self.function()  # trace (cached); populates _extern_refs
        _assert_distinct_signatures(self._extern_refs)
        directives: list[Any] = [
            ref.extern_declaration() for ref in self._extern_refs
        ]
        directives.append(definition)
        return Module(
            version=Version(ver[0], ver[1]),
            target=Target((arch,)),
            address_size=AddressSize(64),
            directives=tuple(directives),
        )

    def ptx(
        self,
        *,
        arch: str | None = None,
        version: tuple[int, int] | None = None,
    ) -> str:
        """Emit the device function as standalone PTX text."""
        from pyptx.emitter import emit

        return emit(self.module(arch=arch, version=version))

    def cuda_declaration(self) -> str:
        """Generate the ``extern "C" __device__`` declaration for this function.

        The declaration binds to the *unmangled* symbol — NVCC keeps
        ``extern "C" __device__`` functions unmangled in SASS while kernels
        are C++-mangled — so it must stay ``extern "C"``.
        """
        def cpp_type(dtype: PtxType) -> str:
            # Membership is guaranteed: _untyped_param_type validated every
            # arg/return type against _CPP_TYPE_MAP at decoration time.
            return _CPP_TYPE_MAP[dtype.name]

        ret_cpp = cpp_type(self._return_type) if self._return_type is not None else "void"
        param_list = ", ".join(
            f"{cpp_type(dtype)} {name}"
            for name, dtype in zip(self._positional_names, self._args)
        )
        return (
            f"// Generated by pyptx from device function {self._name!r}.\n"
            f"// Do not edit: must match the PTX ABI of {self._name}.ptx.\n"
            f"#pragma once\n"
            f"\n"
            f'extern "C" __device__\n'
            f"{ret_cpp} {self._name}({param_list});\n"
        )

    def export(
        self,
        *,
        path: str | None = None,
        header: str | None = None,
        arch: str | None = None,
        version: tuple[int, int] | None = None,
    ) -> None:
        """Export the device function as a PTX file and/or a CUDA header.

        Args:
            path: destination for the standalone ``.ptx`` module.
            header: destination for the ``extern "C"`` ``.cuh`` declaration.
            arch: target arch, e.g. ``"sm_120"`` (falls back to the
                decorator's ``arch=``).
            version: PTX ISA version override for external-use export.
        """
        if path is not None:
            text = self.ptx(arch=arch, version=version)
            _ensure_parent_dir(path)
            with open(path, "w") as f:
                f.write(text)
        if header is not None:
            _ensure_parent_dir(header)
            with open(header, "w") as f:
                f.write(self.cuda_declaration())


def _assert_distinct_signatures(refs: Iterable[DeviceFunction]) -> None:
    """Reject references that share a name but disagree on the signature.

    The module would then carry two contradictory ``.extern .func``
    declarations for one symbol, and the failure would surface much later —
    inside ptxas, with no pointer back to the Python code. Same-name
    same-signature duplicates are legal PTX and allowed.
    """
    seen: dict[str, tuple[tuple[Any, ...], Any]] = {}
    for ref in refs:
        sig = (tuple(ref._args), ref._return_type)
        if ref._name in seen and seen[ref._name] != sig:
            first_args, first_ret = seen[ref._name]
            raise ValueError(
                f"pyptx: two different device functions named {ref._name!r} "
                f"are referenced with conflicting signatures: "
                f"({', '.join(repr(a) for a in first_args)}) -> "
                f"{first_ret!r} and "
                f"({', '.join(repr(a) for a in sig[0])}) -> {sig[1]!r}. "
                f"Rename one of them so the .extern declarations agree."
            )
        seen[ref._name] = sig


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def device_function(
    args: tuple[PtxType, ...],
    return_type: PtxType | None = None,
    *,
    arch: str | None = None,
    version: tuple[int, int] | None = None,
) -> Callable[[Callable], DeviceFunction]:
    """Decorate a Python function as a reusable PTX device function.

    The body is written with the same explicit PTX DSL as kernels
    (``ptx.*``, ``reg.*``). Parameters bind to registers loaded from the
    declared scalar ``.param`` slots; the body returns the ``Reg`` holding
    the result (or nothing for ``return_type=None``).

    Args:
        args: one supported scalar PtxType per positional parameter, in
            order — ``u32``, ``s32``, ``u64``, ``s64``, ``f32`` or ``f64``
            (any other type, including ``pred`` and packed halves, is
            rejected at decoration time).
        return_type: scalar PtxType of the return value, or None for void.
        arch: optional default target for external-use export (e.g. "sm_120").
        version: optional PTX ISA version override for external-use export.

    Keyword-only parameters in the decorated function's signature are
    template parameters, pinned with :meth:`DeviceFunction.specialize`.

    Example:

        @device_function(args=(u32,), return_type=u32)
        def add_one(x):
            r = reg.scalar(u32)
            ptx.add(u32, r, x, 1)
            return r
    """
    def decorator(fn: Callable) -> DeviceFunction:
        return DeviceFunction(fn, args, return_type, arch=arch, version=version)
    return decorator


# Imported late to keep the type annotation above readable.
from pyptx.reg import Reg  # noqa: E402
