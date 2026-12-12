# `pyptx.linker`

> This page is generated from source docstrings and public symbols.

JIT linking of pyptx modules and cubins (NVIDIA nvJitLink).

Kernels that call device functions reference them as external symbols: the
caller module declares ``.extern .func`` and the definitions live in their
own modules. Such a module cannot be loaded directly (the driver rejects
unresolved symbols), so link the caller with its definition inputs first:

```python
from pyptx.linker import link

cubin = link([
    emit(k.module()),            # caller: references only
    add_one.ptx(arch="sm_120"),  # definition: another pyptx module
], arch="sm_120")
```

Inputs are PTX sources (``str``) or device images (``bytes`` — cubins).
Anything else — a relocatable ``nvcc -dc`` object, a fatbin, an LTO-IR
blob, a library archive — is passed as a ``(data, kind)`` pair with
``kind`` in ``{"ptx", "cubin", "object", "fatbin", "ltoir", "library"}``.
The result is a cubin image ready for ``cuModuleLoadData``.

The same flow accepts definitions compiled from CUDA C++ — write the
definition using the generated ``extern "C"`` header, compile it with
``nvcc -dc -cubin`` (bytes input) or ``nvcc -dc`` (``"object"`` input),
and link it alongside the caller. Both kinds of inputs mix freely.

Linking goes through ``libnvJitLink`` (CUDA toolkit 12+, or the
``nvidia-nvjitlink`` pip wheel). Unlike the driver's ``cuLink`` API it
needs **no GPU and no CUDA context**: pass ``arch=`` and link on any
machine — a build box, CI — then load and launch the cubin wherever the
GPU is. When ``arch`` is omitted and a CUDA device *is* visible, its
compute capability is used; on a machine without a visible device,
``arch`` is required.

Missing definitions are reported by name, e.g.::

    pyptx.linker: nvJitLinkComplete failed: error : Undefined reference to 'add_one' ...

The same mechanism surfaces duplicate definitions (two inputs defining one
symbol) and architecture mismatches.

## Public API

- [`nvjitlink_available`](#nvjitlink-available)
- [`link`](#link)

<a id="nvjitlink-available"></a>

## `nvjitlink_available`

- Kind: `function`

```python
nvjitlink_available() -> 'bool'
```

Whether ``libnvJitLink`` can be loaded on this machine.

<a id="link"></a>

## `link`

- Kind: `function`

```python
link(inputs, *, arch: 'str | None' = None) -> 'bytes'
```

JIT-link PTX sources and/or device images into one cubin image.

Args:
    inputs: PTX sources (``str``) and/or raw images (``bytes``,
        assumed cubins). Other input kinds — ``nvcc -dc`` objects,
        fatbins, LTO-IR, libraries — are passed as ``(data, kind)``
        pairs. At least one input must define every symbol referenced
        by the others.
    arch: Target architecture, e.g. ``"sm_120"``. Detected from CUDA
        device 0 when omitted; required on machines without a visible
        device.

Returns:
    The linked cubin as bytes — pass it to ``cuModuleLoadData``.

Raises:
    ValueError: on bad input kinds or a missing ``arch`` with no
        device to detect it from.
    OSError: when ``libnvJitLink`` cannot be loaded.
    RuntimeError: on link failure; the message carries the nvJitLink
        error log, e.g. ``Undefined reference to 'f'`` for a missing
        definition, or a multiple-definition diagnostic for duplicate
        ones.
