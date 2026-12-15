# `pyptx.device_function`

> This page is generated from source docstrings and public symbols.

Device functions: Python-defined PTX ``.func`` definitions.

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
  width in ``ld.param`` / ``st.param`` carries the interpretation.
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



- [`DeviceFunction`](#devicefunction)
- [`device_function`](#device-function)

<a id="devicefunction"></a>

## `DeviceFunction`

- Kind: `class`

```python
class DeviceFunction(fn: 'Callable', args: 'tuple[PtxType, ...]', return_type: 'PtxType | None', arch: 'str | None' = None, version: 'tuple[int, int] | None' = None) -> 'None'
```

A traced PTX device function. Create with :func:`device_function`.

Keyword-only parameters in the body's signature are *template
parameters*: they are baked into the trace as plain Python values.
:meth:`specialize` returns variants with the values pinned, one PTX
symbol per variant; the unspecialized base traces with the signature
defaults.

### Members

#### `specialize(*, name: 'str | None' = None, **template: 'Any') -> "'DeviceFunction'"`

- Kind: `method`

Return a variant of this device function with template parameters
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

#### `function() -> 'Function'`

- Kind: `method`

Trace (once) and return the ``ir.nodes.Function``.

The node has ``is_entry=False`` and external (``.visible``) linkage.
The frozen result is cached and safe to share across modules.

#### `extern_declaration() -> 'Function'`

- Kind: `method`

Return the ``.extern .func`` declaration for this function.

Built from the declared signature alone — the body is not traced.
Callers embed it in modules that reference, but do not define, this
function; ptxas rejects calls without such a prototype. NVCC rdc
spelling: parameter slots ``{name}_param_{i}``, the return slot is
literally ``func_retval0``, and the directive ends with ``;``.

#### `module(*, arch: 'str | None' = None, version: 'tuple[int, int] | None' = None) -> 'Module'`

- Kind: `method`

Build a standalone PTX module defining this device function.

Device functions this one calls are referenced, not embedded: the
module declares them ``.extern .func`` and their definitions must be
supplied at link time (each callee exports its own module via its
own ``module()``/``ptx()``, or is provided as a C++ cubin).

#### `ptx(*, arch: 'str | None' = None, version: 'tuple[int, int] | None' = None) -> 'str'`

- Kind: `method`

Emit the device function as standalone PTX text.

#### `cuda_declaration() -> 'str'`

- Kind: `method`

Generate the ``extern "C" __device__`` declaration for this function.

The declaration binds to the *unmangled* symbol — NVCC keeps
``extern "C" __device__`` functions unmangled in SASS while kernels
are C++-mangled — so it must stay ``extern "C"``.

#### `export(*, path: 'str | None' = None, header: 'str | None' = None, arch: 'str | None' = None, version: 'tuple[int, int] | None' = None) -> 'None'`

- Kind: `method`

Export the device function as a PTX file and/or a CUDA header.

Args:
    path: destination for the standalone ``.ptx`` module.
    header: destination for the ``extern "C"`` ``.cuh`` declaration.
    arch: target arch, e.g. ``"sm_120"`` (falls back to the
        decorator's ``arch=``).
    version: PTX ISA version override for external-use export.

<a id="device-function"></a>

## `device_function`

- Kind: `function`

```python
device_function(args: 'tuple[PtxType, ...]', return_type: 'PtxType | None' = None, *, arch: 'str | None' = None, version: 'tuple[int, int] | None' = None) -> 'Callable[[Callable], DeviceFunction]'
```

Decorate a Python function as a reusable PTX device function.

The body is written with the same explicit PTX DSL as kernels
(``ptx.*``, ``reg.*``). Parameters bind to registers loaded from the
declared scalar ``.param`` slots; the body returns the ``Reg`` holding
the result (or nothing for ``return_type=None``).

Args:
    args: one 32/64-bit scalar PtxType per positional parameter, in
        order (8/16-bit widths and pred are rejected).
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
