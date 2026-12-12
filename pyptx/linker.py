"""JIT linking of pyptx modules and cubins (NVIDIA nvJitLink).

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
"""

from __future__ import annotations

import ctypes
import ctypes.util
import glob
import os
import sysconfig

# nvJitLinkInputType (values from nvJitLink.h, CUDA 12/13).
_INPUT_TYPES = {
    "cubin": 1,
    "ptx": 2,
    "ltoir": 3,
    "fatbin": 4,
    "object": 5,
    "library": 6,
}

_SONAMES = (
    "libnvJitLink.so.1",
    "libnvJitLink.so",
    "libnvJitLink.so.13",
    "libnvJitLink.so.12",
    "nvJitLink.dll",
)

_LOG_SIZE = 16384


def _candidate_paths() -> list[str]:
    """Places libnvJitLink is looked for, best first."""
    candidates: list[str] = []
    found = ctypes.util.find_library("nvJitLink")
    if found:
        candidates.append(found)
    candidates.extend(_SONAMES)
    # pip wheels: nvidia-nvjitlink-cu12 (nvidia/nvjitlink/lib) and the
    # CUDA-13 unified layout (nvidia/cu13/lib).
    purelib = sysconfig.get_path("purelib")
    if purelib:
        # Matches nvidia/nvjitlink/lib (cu12 wheel) and nvidia/cu13/lib
        # (CUDA 13 unified layout).
        candidates.extend(sorted(
            glob.glob(os.path.join(purelib, "nvidia", "*", "lib*", "libnvJitLink*"))
        ))
    # CUDA toolkit layouts: $CUDA_ROOT/lib64 and the target-dir layout the
    # unified installer uses ($CUDA_ROOT/targets/<triple>/lib).
    roots = [
        os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH"),
        "/usr/local/cuda",
        "/usr/local/cuda-*",
    ]
    for root in roots:
        if not root:
            continue
        for pattern in (
            os.path.join(root, "lib64", "libnvJitLink.so*"),
            os.path.join(root, "targets", "*", "lib", "libnvJitLink.so*"),
            os.path.join(root, "lib", "nvJitLink.dll"),
        ):
            candidates.extend(sorted(glob.glob(pattern)))
    # Prefer shared objects over linker scripts / static stubs.
    return [c for c in candidates if not c.endswith((".a", ".so.tgz"))]


def _load_libnvjitlink() -> ctypes.CDLL:
    tried: list[str] = []
    for path in _candidate_paths():
        try:
            return ctypes.CDLL(path)
        except OSError as e:
            tried.append(f"{path}: {e}")
    raise OSError(
        "pyptx.linker: libnvJitLink not found. It ships with the CUDA "
        "toolkit (12+) and the nvidia-nvjitlink pip wheel. Searched:\n  "
        + "\n  ".join(tried or ["(no candidates)"])
    )


def nvjitlink_available() -> bool:
    """Whether ``libnvJitLink`` can be loaded on this machine."""
    try:
        _load_libnvjitlink()
        return True
    except OSError:
        return False


def _detect_arch() -> str | None:
    """Compute capability of CUDA device 0 through the driver, or None.

    Used only when ``arch`` is omitted; needs a visible device but — like
    the rest of the module — no CUDA context.
    """
    try:
        lib = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    try:
        if lib.cuInit(0) != 0:
            return None
        dev = ctypes.c_int()
        if lib.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            return None
        major, minor = ctypes.c_int(), ctypes.c_int()
        # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, _MINOR = 76
        if lib.cuDeviceGetAttribute(ctypes.byref(major), 75, dev) != 0:
            return None
        if lib.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev) != 0:
            return None
        return f"sm_{major.value}{minor.value}"
    except AttributeError:
        return None


def _error_log(lib: ctypes.CDLL, handle: ctypes.c_void_p) -> str:
    size = ctypes.c_size_t()
    if lib.nvJitLinkGetErrorLogSize(handle, ctypes.byref(size)) != 0:
        return ""
    if not size.value:
        return ""
    buf = ctypes.create_string_buffer(size.value + 1)
    if lib.nvJitLinkGetErrorLog(handle, buf) != 0:
        return ""
    return buf.value.decode(errors="replace").strip()


def _fail(lib: ctypes.CDLL, handle: ctypes.c_void_p, what: str) -> str:
    log = _error_log(lib, handle)
    return f"pyptx.linker: {what} failed" + (f": {log}" if log else "")


def _bind(lib: ctypes.CDLL) -> None:
    """Declare the signatures of the nvJitLink entry points."""
    lib.nvJitLinkCreate.argtypes = (
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint,
        ctypes.POINTER(ctypes.c_char_p),
    )
    lib.nvJitLinkAddData.argtypes = (
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
    )
    lib.nvJitLinkComplete.argtypes = (ctypes.c_void_p,)
    lib.nvJitLinkGetLinkedCubinSize.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
    )
    lib.nvJitLinkGetLinkedCubin.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
    lib.nvJitLinkGetErrorLogSize.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
    )
    lib.nvJitLinkGetErrorLog.argtypes = (ctypes.c_void_p, ctypes.c_char_p)
    lib.nvJitLinkDestroy.argtypes = (ctypes.POINTER(ctypes.c_void_p),)


def _normalize_input(item) -> tuple[bytes, str]:
    if isinstance(item, str):
        return item.encode(), "ptx"
    if isinstance(item, bytes):
        return item, "cubin"
    if isinstance(item, (tuple, list)) and len(item) == 2:
        data, kind = item
        if kind not in _INPUT_TYPES:
            raise ValueError(
                f"pyptx.linker: unknown input kind {kind!r} — expected one "
                f"of {sorted(_INPUT_TYPES)}"
            )
        if isinstance(data, str):
            data = data.encode()
        return bytes(data), kind
    raise TypeError(
        f"pyptx.linker: input must be str (PTX), bytes (cubin) or a "
        f"(data, kind) pair, got {type(item).__name__}"
    )


def link(inputs, *, arch: str | None = None) -> bytes:
    """JIT-link PTX sources and/or device images into one cubin image.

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
        TypeError: when ``inputs`` is a bare ``str``/``bytes`` instead of a
            sequence of them, or an input item has an unusable type.
        ValueError: on bad input kinds or a missing ``arch`` with no
            device to detect it from.
        OSError: when ``libnvJitLink`` cannot be loaded.
        RuntimeError: on link failure; the message carries the nvJitLink
            error log, e.g. ``Undefined reference to 'f'`` for a missing
            definition, or a multiple-definition diagnostic for duplicate
            ones.
    """
    if not inputs:
        raise ValueError("pyptx.linker.link: needs at least one input")

    if isinstance(inputs, (str, bytes)):
        raise TypeError(
            "pyptx.linker.link: inputs must be a list of PTX sources and/or "
            "device images — e.g. link([caller_ptx, definition_ptx], "
            "arch=...). A bare str/bytes would be iterated one character/"
            "byte at a time."
        )

    if arch is None:
        arch = _detect_arch()
        if arch is None:
            raise ValueError(
                "pyptx.linker.link(): no CUDA device visible to detect the "
                "target architecture from — pass arch=... (e.g. arch='sm_120')"
            )

    lib = _load_libnvjitlink()
    _bind(lib)

    options = (ctypes.c_char_p * 1)(f"-arch={arch}".encode())
    handle = ctypes.c_void_p()
    r = lib.nvJitLinkCreate(ctypes.byref(handle), 1, options)
    if r != 0:
        raise RuntimeError(f"pyptx.linker: nvJitLinkCreate failed ({r})")
    try:
        for i, item in enumerate(inputs):
            data, kind = _normalize_input(item)
            # Terminate the copy: the PTX path reads the buffer as a C
            # string (observed with the driver's cuLink); the explicit
            # size below stays authoritative, so the extra NUL is inert
            # for binary inputs.
            buf = ctypes.create_string_buffer(data + b"\x00")
            r = lib.nvJitLinkAddData(
                handle,
                _INPUT_TYPES[kind],
                buf,
                ctypes.c_size_t(len(data)),
                f"input{i}".encode(),
            )
            if r != 0:
                raise RuntimeError(
                    _fail(lib, handle, f"nvJitLinkAddData(input {i}, {kind})")
                )
        if lib.nvJitLinkComplete(handle) != 0:
            raise RuntimeError(_fail(lib, handle, "nvJitLinkComplete"))
        size = ctypes.c_size_t()
        if lib.nvJitLinkGetLinkedCubinSize(handle, ctypes.byref(size)) != 0:
            raise RuntimeError(
                _fail(lib, handle, "nvJitLinkGetLinkedCubinSize")
            )
        out = ctypes.create_string_buffer(size.value + 1)
        if lib.nvJitLinkGetLinkedCubin(handle, out) != 0:
            raise RuntimeError(_fail(lib, handle, "nvJitLinkGetLinkedCubin"))
        return ctypes.string_at(out, size.value)
    finally:
        lib.nvJitLinkDestroy(ctypes.byref(handle))
