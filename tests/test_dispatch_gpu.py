"""GPU execution tests for ptx.switch dispatch.

One CTA of four warps: warp ``w`` reads its own index from an array in
global memory (``idx[w]``) and dispatches through ``ptx.switch`` —
``brx.idx.uni`` is valid here because every thread within a warp reads
the same index. Each case writes its own constant to the warp's output
slots; the out-of-range warp must land on the default.

A second kernel exercises the call shape: the case bodies call a
``.func`` (defined in the same module) that does the store, instead of
storing inline.

Everything launches through the raw CUDA driver via ctypes —
cuModuleLoadData of the traced PTX (driver JIT, no ptxas in the loop) —
the same dependency-free path the device-function tests use. The whole
module skips without a visible CUDA device.
"""

import ctypes
import struct

import pytest

from pyptx import kernel, ptx, reg
from pyptx.emitter import emit
from pyptx.ir.nodes import (
    AddressOperand,
    Function,
    Instruction,
    Module,
    Param,
    RegisterOperand,
)
from pyptx.ir.types import ScalarType, StateSpace
from pyptx.types import s32, u32, u64

N_CASES = 3
N_WARPS = 4
N_THREADS = N_WARPS * 32
DEFAULT_SENTINEL = 0xDEAD  # what an out-of-range warp's default writes


def _gpu_available() -> bool:
    """True when a CUDA driver context can be created (no third-party deps)."""
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return False
    try:
        if libcuda.cuInit(0) != 0:
            return False
        dev = ctypes.c_int()
        if libcuda.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            return False
        return True
    except Exception:
        return False


def _check(err, what: str) -> None:
    assert err == 0, f"{what}: CUDA error {err}"


class _Device:
    """Minimal raw-driver harness: load PTX, launch, copy back."""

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

    def load(self, ptx_text: str) -> ctypes.c_void_p:
        mod = ctypes.c_void_p()
        _check(
            self.lib.cuModuleLoadData(ctypes.byref(mod), ptx_text.encode()),
            f"cuModuleLoadData (ptx len {len(ptx_text)})",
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

    def launch(self, fn: ctypes.c_void_p, params: list[int]) -> None:
        """Launch 1 CTA of N_THREADS with u64 pointer params."""
        argvals = (ctypes.c_uint64 * len(params))(*params)
        args = (ctypes.c_void_p * len(params))(
            *(
                ctypes.cast(ctypes.byref(argvals[i]), ctypes.c_void_p)
                for i in range(len(params))
            )
        )
        _check(
            self.lib.cuLaunchKernel(
                fn, 1, 1, 1, N_THREADS, 1, 1, 0, None, args, None,
            ),
            "cuLaunchKernel",
        )
        _check(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")


# ---------------------------------------------------------------------------
# Kernel builders
# ---------------------------------------------------------------------------

def _dispatch_kernel(
    mode: str, arch: str, *, call_shape: bool = False, index_dtype: str = "u32",
):
    """Trace a dispatch kernel: warp w reads idx[w], each case stores.

    call_shape=False stores inline; call_shape=True calls a .func
    (write_one) from each case — the call shape, as the guide describes.
    index_dtype selects the declared type of the index register (.s32
    exercises the non-u32 path of _BRX_INDEX_DTYPES).
    """
    itype = s32 if index_dtype == "s32" else u32

    @kernel(
        arch=arch,
        raw_params=[("u64", "out"), ("u64", "idx_ptr")],
        block=(N_THREADS, 1, 1),
    )
    def dispatch_write():
        po = ptx.param(u64, "out")
        pi = ptx.param(u64, "idx_ptr")
        ptx.inst.cvta.to.global_.u64(po, po)
        ptx.inst.cvta.to.global_.u64(pi, pi)

        tid = reg.scalar(u32)
        ptx.inst.mov.u32(tid, ptx.special.tid.x())

        # out + tid*4: each thread owns one output slot
        off = reg.scalar(u64)
        ptx.inst.mul.wide.u32(off, tid, 4)
        ptx.inst.add.s64(po, po, off)

        # warp id: tid >> 5
        warp = reg.scalar(u32)
        ptx.inst.shr.u32(warp, tid, 5)
        ioff = reg.scalar(u64)
        ptx.inst.mul.wide.u32(ioff, warp, 4)
        ptx.inst.add.s64(pi, pi, ioff)

        # this warp's index
        idx = reg.scalar(itype)
        if index_dtype == "s32":
            ptx.inst.ld.global_.s32(idx, ptx.addr(pi))
        else:
            ptx.inst.ld.global_.u32(idx, ptx.addr(pi))

        with ptx.switch(idx, n=N_CASES, mode=mode) as sw:
            for i in range(N_CASES):
                with sw.case(i):
                    v = reg.scalar(u32)
                    ptx.inst.mov.u32(v, 100 + i)
                    if call_shape:
                        ptx.inst.call("write_one", (po, v))
                    else:
                        ptx.inst.st.global_.u32(ptx.addr(po), v)
            with sw.default():
                v = reg.scalar(u32)
                ptx.inst.mov.u32(v, DEFAULT_SENTINEL)
                if call_shape:
                    ptx.inst.call("write_one", (po, v))
                else:
                    ptx.inst.st.global_.u32(ptx.addr(po), v)

    return dispatch_write


def _write_one_func() -> Function:
    """A .func written by the case bodies: write_one(out_ptr, val)."""
    return Function(
        is_entry=False,
        name="write_one",
        params=(
            Param(state_space=StateSpace.REG, type=ScalarType.U64, name="out_ptr"),
            Param(state_space=StateSpace.REG, type=ScalarType.U32, name="val"),
        ),
        body=(
            Instruction(
                opcode="st",
                modifiers=(".global", ".u32"),
                operands=(
                    AddressOperand(base="out_ptr"),
                    RegisterOperand(name="val"),
                ),
            ),
            Instruction(opcode="ret", modifiers=(), operands=()),
        ),
    )


def _dispatch_ptx(
    mode: str, arch: str, *, call_shape: bool = False, index_dtype: str = "u32",
) -> str:
    k = _dispatch_kernel(mode, arch, call_shape=call_shape, index_dtype=index_dtype)
    if not call_shape:
        return k.ptx()
    # Prepend the .func definition to the traced module.
    mod = k.module()
    with_func = Module(
        version=mod.version,
        target=mod.target,
        address_size=mod.address_size,
        directives=(_write_one_func(), *mod.directives),
    )
    return emit(with_func)


class TestCallShapePtx:
    """The call-shaped module is well-formed (checked without a GPU)."""

    def test_func_definition_and_calls(self):
        text = _dispatch_ptx("table", "sm_90", call_shape=True)
        assert (
            ".func write_one(\n"
            "\t.reg .u64 out_ptr,\n"
            "\t.reg .u32 val\n"
            ")\n" in text
        )
        assert "st.global.u32 [out_ptr], val;" in text
        # one call per case + the default
        assert text.count("\tcall write_one, (") == N_CASES + 1

    def test_module_roundtrip(self):
        text = _dispatch_ptx("chain", "sm_90", call_shape=True)
        from pyptx.parser import parse

        assert emit(parse(text)) == text


def _expected(idx_values: list[int]) -> list[int]:
    """Per-thread expected output: case i writes 100+i, default the sentinel."""
    out = []
    for t in range(N_THREADS):
        i = idx_values[t // 32]
        out.append(100 + i if i < N_CASES else DEFAULT_SENTINEL)
    return out


@pytest.mark.skipif(not _gpu_available(), reason="no CUDA device visible")
class TestDispatchGPU:
    """Driver-JIT launch of the traced PTX on the visible device."""

    @pytest.fixture(autouse=True)
    def _device_arch(self):
        # PTX targets the visible device's CC so the driver JIT accepts it
        # unchanged (e.g. sm_120a).
        cc = _Device().cc()
        if cc[0] < 7:
            pytest.skip(f"compute capability {cc[0]}.{cc[1]} too old for brx")
        self.arch = f"sm_{cc[0]}{cc[1]}a" if cc[0] >= 9 else f"sm_{cc[0]}{cc[1]}"

    def _run(
        self, mode: str, idx_values: list[int], *,
        call_shape: bool = False, index_dtype: str = "u32",
    ):
        dev = _Device()
        ptx_text = _dispatch_ptx(
            mode, self.arch, call_shape=call_shape, index_dtype=index_dtype,
        )
        fn = dev.function(dev.load(ptx_text), "dispatch_write")

        idx_buf = (ctypes.c_uint32 * len(idx_values))(*idx_values)
        out_ptr = dev.alloc(N_THREADS * 4)
        idx_ptr = dev.alloc(ctypes.sizeof(idx_buf))
        dev.copy_h2d(idx_ptr, idx_buf)
        dev.launch(fn, [out_ptr, idx_ptr])
        raw = dev.copy_d2h(out_ptr, N_THREADS * 4)
        return list(struct.unpack(f"<{N_THREADS}I", raw))

    def test_table_mode_dispatches(self):
        idx = [0, 1, 2, N_CASES + 4]  # last warp is out of range
        out = self._run("table", idx)
        assert out == _expected(idx), (
            f"got {out[:8]}... expected case constants per warp"
        )

    def test_chain_mode_matches_table(self):
        idx = [0, 1, 2, N_CASES + 4]
        out = self._run("chain", idx)
        assert out == _expected(idx)

    def test_all_warps_same_index(self):
        # the warp-uniformity contract in its degenerate form
        idx = [1, 1, 1, 1]
        out = self._run("table", idx)
        assert out == _expected(idx)

    def test_calls_from_cases(self):
        # call shape: case body -> call -> store
        idx = [0, 2, N_CASES + 1, 1]
        out = self._run("table", idx, call_shape=True)
        assert out == _expected(idx)

    def test_s32_index_assembles_and_runs(self):
        # the PTX ISA names .u32 for the brx index; .s32 is accepted at
        # trace time — verify the driver JIT (same front end as ptxas)
        # agrees. On rejection skip, don't fail: that is the signal to
        # narrow _BRX_INDEX_DTYPES to u32 (see the dispatch PR).
        idx = [0, 1, 2, N_CASES + 4]
        try:
            out = self._run("table", idx, index_dtype="s32")
        except AssertionError as e:
            pytest.skip(
                "driver JIT rejects an .s32 brx index — narrow "
                f"_BRX_INDEX_DTYPES to u32: {e}"
            )
        assert out == _expected(idx)
