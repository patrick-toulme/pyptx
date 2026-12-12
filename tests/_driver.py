"""Raw CUDA driver harness shared by the GPU tests.

The dependency-free launch path used by the dispatch and device-function
GPU tests: ctypes straight onto libcuda — cuInit → primary context →
cuModuleLoadData → cuLaunchKernel. Only a visible device and its driver
are required: no CUDA toolkit (no ptxas), no torch, no jax.
"""

import ctypes


def _check(err, what: str) -> None:
    assert err == 0, f"{what}: CUDA error {err}"


def device_cc() -> tuple[int, int] | None:
    """(major, minor) of CUDA device 0, or None when none is visible."""
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    try:
        if libcuda.cuInit(0) != 0:
            return None
        dev = ctypes.c_int()
        if libcuda.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            return None
        major, minor = ctypes.c_int(), ctypes.c_int()
        # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, _MINOR = 76
        if libcuda.cuDeviceGetAttribute(ctypes.byref(major), 75, dev) != 0:
            return None
        if libcuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev) != 0:
            return None
        return major.value, minor.value
    except Exception:
        return None


def gpu_available() -> bool:
    return device_cc() is not None


class Device:
    """Minimal raw-driver harness: load an image, launch, copy back."""

    def __init__(self) -> None:
        self.lib = ctypes.CDLL("libcuda.so.1")
        _check(self.lib.cuInit(0), "cuInit")
        self.dev = ctypes.c_int()
        _check(self.lib.cuDeviceGet(ctypes.byref(self.dev), 0), "cuDeviceGet")
        self.ctx = ctypes.c_void_p()
        _check(
            self.lib.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), self.dev),
            "cuDevicePrimaryCtxRetain",
        )
        _check(self.lib.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")

    def cc(self) -> tuple[int, int]:
        major, minor = ctypes.c_int(), ctypes.c_int()
        _check(
            self.lib.cuDeviceGetAttribute(
                ctypes.byref(major),
                75,  # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
                self.dev,
            ),
            "cuDeviceGetAttribute(MAJOR)",
        )
        _check(
            self.lib.cuDeviceGetAttribute(
                ctypes.byref(minor),
                76,  # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
                self.dev,
            ),
            "cuDeviceGetAttribute(MINOR)",
        )
        return major.value, minor.value

    def load(self, image: str | bytes) -> ctypes.c_void_p:
        """Load a PTX text or a cubin / linked image."""
        data = image.encode() if isinstance(image, str) else image
        mod = ctypes.c_void_p()
        _check(
            self.lib.cuModuleLoadData(ctypes.byref(mod), data),
            f"cuModuleLoadData ({len(data)} bytes)",
        )
        return mod

    def function(self, mod: ctypes.c_void_p, name: str) -> ctypes.c_void_p:
        fn = ctypes.c_void_p()
        _check(
            self.lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode()),
            f"cuModuleGetFunction({name})",
        )
        return fn

    def alloc(self, nbytes: int) -> int:
        ptr = ctypes.c_void_p()
        _check(self.lib.cuMemAlloc_v2(ctypes.byref(ptr), nbytes), "cuMemAlloc")
        return ptr.value

    def copy_h2d(self, dev_ptr: int, buf: ctypes.Array) -> None:
        _check(
            self.lib.cuMemcpyHtoD_v2(
                ctypes.c_void_p(dev_ptr),
                ctypes.cast(buf, ctypes.c_void_p),
                ctypes.c_size_t(ctypes.sizeof(buf)),
            ),
            "cuMemcpyHtoD",
        )

    def copy_d2h(self, dev_ptr: int, nbytes: int) -> bytes:
        buf = (ctypes.c_char * nbytes)()
        _check(
            self.lib.cuMemcpyDtoH_v2(
                ctypes.byref(buf),
                ctypes.c_void_p(dev_ptr),
                ctypes.c_size_t(nbytes),
            ),
            "cuMemcpyDtoH",
        )
        return bytes(buf)

    def launch(
        self, fn: ctypes.c_void_p, params: list[int], *,
        block: tuple[int, int, int],
    ) -> None:
        """Launch a single CTA of ``block`` threads; ``params`` are the
        kernel's u64 (pointer / integer) argument values."""
        argvals = (ctypes.c_uint64 * len(params))(*params)
        args = (ctypes.c_void_p * len(params))(
            *(
                ctypes.c_void_p(ctypes.addressof(argvals) + 8 * i)
                for i in range(len(params))
            )
        )
        _check(
            self.lib.cuLaunchKernel(
                fn, 1, 1, 1, *block, 0, None, args, None,
            ),
            "cuLaunchKernel",
        )
        _check(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")
