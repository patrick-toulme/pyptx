"""Tests for @pyptx.device_function.

Covers the feature layer by layer:

- tracing: definition structure, return plumbing, validation
- internal calls: intra-module call-site emission inside @kernel modules
- external use: standalone PTX export + extern "C" header generation

GPU tests (relocatable-compile gates, JIT linking and driver launch) skip
automatically when the toolchain / device is unavailable.
"""

import ctypes
import functools
import glob
import os
import re
import shutil
import struct
import subprocess
import sysconfig
import tempfile
from pathlib import Path

import pytest

from pyptx import device_function, kernel, ptx, reg
from pyptx._trace import trace_scope
from pyptx.device_function import DeviceFunction
from pyptx.emitter import emit
from pyptx.ir.nodes import Block, Function, Instruction
from pyptx.ir.types import LinkingDirective
from pyptx.linker import link, nvjitlink_available
from pyptx.parser import parse
from pyptx.types import (
    PtxType,
    b32,
    b64,
    bf16,
    bf16x2,
    f16,
    f16x2,
    f32,
    f64,
    s16,
    s32,
    s64,
    u32,
    u64,
    u8,
)

# The GPU tests in this file trace at the oldest architecture the CUDA 13
# toolchain still supports (Turing, sm_75). PTX is forward-compatible, so
# any device at or above _TARGET consumes the traced inputs: the execution
# tests link through the device's detected arch and run on whatever GPU
# the machine has. The execution gates skip only when no device is visible
# or the device is older than _TARGET_CC.
_TARGET = "sm_75"
_TARGET_CC = (7, 5)


@device_function(args=(u32,), return_type=u32)
def add_one(x):
    r = reg.scalar(u32)
    ptx.add(u32, r, x, 1)
    return r


@device_function(args=(u32, u32), return_type=None)
def add_two_void(a, b):
    r = reg.scalar(u32)
    ptx.add(u32, r, a, b)
    return None


# ---------------------------------------------------------------------------
# P1: definition tracing
# ---------------------------------------------------------------------------


class TestDefinition:
    def test_function_node_structure(self):
        func = add_one.function()
        assert isinstance(func, Function)
        assert not func.is_entry
        assert func.name == "add_one"
        assert func.linking is LinkingDirective.VISIBLE
        assert [p.name for p in func.params] == ["add_one_param_0"]
        assert func.return_params is not None
        assert [p.name for p in func.return_params] == ["add_one_retval0"]
        opcodes = [s.opcode for s in func.body if isinstance(s, Instruction)]
        assert opcodes == ["ld", "add", "st", "ret"]

    def test_void_function_has_no_return_params(self):
        func = add_two_void.function()
        assert func.return_params is None
        opcodes = [s.opcode for s in func.body if isinstance(s, Instruction)]
        assert opcodes == ["ld", "ld", "add", "ret"]

    def test_explicit_body_ret_not_duplicated(self):
        # a body may end in its own ptx.ret(): the auto-appended terminator
        # must not produce a second, unreachable ret
        @device_function(args=(u32,), return_type=None)
        def explicit_ret(x):
            ptx.ret()

        opcodes = [
            s.opcode for s in explicit_ret.function().body
            if isinstance(s, Instruction)
        ]
        assert opcodes == ["ld", "ret"]  # prologue + a single terminator

    def test_trailing_ret_ordered_before_return_marshal(self):
        # with an explicit trailing ret, the st.param write must be emitted
        # BEFORE the terminator — previously it landed after the body's
        # ret, unreachable, so the caller read an uninitialized retval
        @device_function(args=(u32,), return_type=u32)
        def ret_then_return(x):
            r = reg.scalar(u32)
            ptx.add(u32, r, x, 1)
            ptx.ret()
            return r

        text = ret_then_return.ptx(arch=_TARGET)
        assert (
            text.index("st.param.u32 [ret_then_return_retval0]")
            < text.rindex("ret;")
        )

    def test_function_cached(self):
        assert add_one.function() is add_one.function()

    def test_standalone_module_golden(self):
        text = add_one.ptx(arch=_TARGET)
        assert text == (
            ".version 8.5\n"
            ".target sm_75\n"
            ".address_size 64\n"
            "\n"
            ".visible .func (.param .b32 add_one_retval0) add_one(\n"
            "\t.param .b32 add_one_param_0\n"
            ")\n"
            "{\n"
            "\t.reg .u32 %r0;\n"
            "\t.reg .u32 %r1;\n"
            "\tld.param.u32 %r0, [add_one_param_0];\n"
            "\tadd.u32 %r1, %r0, 1;\n"
            "\tst.param.u32 [add_one_retval0], %r1;\n"
            "\tret;\n"
            "}\n"
        )

    def test_module_roundtrip(self):
        text = add_one.ptx(arch=_TARGET)
        assert emit(parse(text)) == text

    def test_arch_required_for_module(self):
        @device_function(args=(u32,), return_type=u32)
        def needs_arch(x):
            r = reg.scalar(u32)
            ptx.add(u32, r, x, 1)
            return r

        with pytest.raises(ValueError, match="no target arch"):
            needs_arch.module()
        assert needs_arch.ptx(arch="sm_120").startswith(".version")


# ---------------------------------------------------------------------------
# P2 (internal calls): call-site emission in kernel modules
# ---------------------------------------------------------------------------


@kernel(
    raw_params=(("u64.ptr.global.palign1", "out"),),
    block=(256, 1, 1),
    arch=_TARGET,
)
def call_add_one(out):
    rd = reg.scalar(u64)
    ptx.inst.ld.param.u64(rd, ptx.addr("out"))
    g = reg.scalar(u64)
    ptx.inst.cvta.to.global_.u64(g, rd)
    tid = reg.from_(ptx.special.tid.x(), u32)
    y = add_one(tid)
    z = add_one(y)
    off = reg.scalar(u64)
    ptx.inst.mul.wide.u32(off, tid, 4)
    addr = reg.scalar(u64)
    ptx.add(u64, addr, g, off)
    ptx.inst.st.global_.u32(ptx.addr(addr), z)
    ptx.ret()


class TestCallSite:
    def test_module_declares_not_defines(self):
        mod = call_add_one.module()
        funcs = [d for d in mod.directives if isinstance(d, Function)]
        assert len(funcs) == 2
        # The callee is an .extern declaration (no body), .entry last.
        assert funcs[0].name == "add_one"
        assert funcs[0].linking is LinkingDirective.EXTERN
        assert funcs[0].body == ()
        assert funcs[1].name == "call_add_one" and funcs[1].is_entry

    def test_extern_decl_golden(self):
        # NVCC rdc spelling: retval slot is literally func_retval0, the
        # directive ends with ';' on its own line.
        text = emit(call_add_one.module())
        assert (
            ".extern .func (.param .b32 func_retval0) add_one\n"
            "(\n"
            "\t.param .b32 add_one_param_0\n"
            ")\n"
            ";"
        ) in text
        assert ".visible .func" not in text

    def test_extern_decl_no_args_golden(self):
        # NVCC ground truth for a void no-arg callee: '.extern .func noop'
        # header, bare '()' parameter list, ';' (nvcc -rdc=true -ptx of
        # `extern "C" __device__ void noop();` + call).
        @device_function(args=(), return_type=None)
        def noop():
            ptx.ret()

        @kernel(raw_params=(("u64.ptr.global.palign1", "out"),), block=(64, 1, 1), arch=_TARGET)
        def call_noop(out):
            noop()
            ptx.ret()

        text = emit(call_noop.module())
        assert ".extern .func noop\n()\n;" in text
        # Roundtrip: the declaration survives parse -> emit unchanged.
        assert ".extern .func noop\n()\n;" in emit(parse(text))

    def test_optimizer_leaves_declarations_untouched(self):
        # The optimizer walks bodies; a declaration has none and must pass
        # through unchanged (plan §3.4: passes skip declarations).
        from pyptx.ir.optimize import optimize_module

        text = emit(call_add_one.module())
        assert emit(optimize_module(parse(text))) == text

    def test_callseq_golden(self):
        text = emit(call_add_one.module())
        first_callseq = (
            "\t{\n"
            "\t\t.param .b32 param0;\n"
            "\t\tst.param.u32 [param0], %r0;\n"
            "\t\t.param .b32 retval0;\n"
            "\t\tcall.uni (retval0), add_one, (param0);\n"
            "\t\tld.param.u32 %r1, [retval0];\n"
            "\t}\n"
        )
        assert first_callseq in text
        # Two calls; block-local param names are reused across callseq
        # blocks (matching NVCC), with the second call fed by the first
        # call's result register.
        assert text.count("call.uni (retval0), add_one, (param0);") == 2
        assert "\t\tst.param.u32 [param0], %r1;" in text

    def test_module_roundtrip(self):
        text = emit(call_add_one.module())
        assert emit(parse(text)) == text

    def test_device_function_reused_across_kernels(self):
        # Tracing a second kernel must not duplicate or mutate the cached
        # .func definition.
        func_before = add_one.function()

        @kernel(
            raw_params=(("u64.ptr.global.palign1", "out"),),
            block=(64, 1, 1),
            arch=_TARGET,
        )
        def another(out):
            tid = reg.from_(ptx.special.tid.x(), u32)
            y = add_one(tid)
            ptx.ret()

        mod = another.module()
        funcs = [d for d in mod.directives if isinstance(d, Function)]
        assert len(funcs) == 2
        assert add_one.function() is func_before
        # The reference is recorded once per module; the traced .func node
        # itself is untouched by later kernels.
        assert funcs[0].linking is LinkingDirective.EXTERN


# ---------------------------------------------------------------------------
# Device -> device calls (references, link-time binding)
# ---------------------------------------------------------------------------


@device_function(args=(u32,), return_type=u32)
def d2d_inner(x):
    r = reg.scalar(u32)
    ptx.add(u32, r, x, 1)
    return r


@device_function(args=(u32,), return_type=u32)
def d2d_outer(x):
    y = d2d_inner(x)
    r = reg.scalar(u32)
    ptx.add(u32, r, y, 2)
    return r


@kernel(
    raw_params=(("u64.ptr.global.palign1", "out"),),
    block=(256, 1, 1),
    arch=_TARGET,
)
def call_d2d_outer(out):
    rd = reg.scalar(u64)
    ptx.inst.ld.param.u64(rd, ptx.addr("out"))
    g = reg.scalar(u64)
    ptx.inst.cvta.to.global_.u64(g, rd)
    tid = reg.from_(ptx.special.tid.x(), u32)
    y = d2d_outer(tid)
    off = reg.scalar(u64)
    ptx.inst.mul.wide.u32(off, tid, 4)
    addr = reg.scalar(u64)
    ptx.add(u64, addr, g, off)
    ptx.inst.st.global_.u32(ptx.addr(addr), y)
    ptx.ret()


class TestDeviceToDevice:
    def test_callee_declared_extern(self):
        text = d2d_outer.ptx(arch=_TARGET)
        # inner is declared .extern (NVCC rdc spelling), not defined; the
        # callseq references it by name.
        assert (
            ".extern .func (.param .b32 func_retval0) d2d_inner\n"
            "(\n"
            "\t.param .b32 d2d_inner_param_0\n"
            ")\n"
            ";"
        ) in text
        assert ".visible .func" in text  # outer's own definition only
        assert ".visible .func d2d_inner" not in text
        assert text.index("d2d_inner") < text.index("d2d_outer")
        callseq = (
            "\t{\n"
            "\t\t.param .b32 param0;\n"
            "\t\tst.param.u32 [param0], %r0;\n"
            "\t\t.param .b32 retval0;\n"
            "\t\tcall.uni (retval0), d2d_inner, (param0);\n"
            "\t\tld.param.u32 %r1, [retval0];\n"
            "\t}\n"
        )
        assert callseq in text

    def test_kernel_module_declares_not_defines(self):
        text = emit(call_d2d_outer.module())
        # The kernel only references d2d_outer -> one declaration, no
        # definitions anywhere in the module.
        decls = re.findall(r"\.extern \.func (?:\([^)]*\) )?(\w+)", text)
        assert decls == ["d2d_outer"]
        assert ".visible .func" not in text

    def test_cached_definition_stable(self):
        assert d2d_outer.function() is d2d_outer.function()
        assert d2d_inner.function() is d2d_inner.function()

    def test_module_roundtrip(self):
        text = d2d_outer.ptx(arch=_TARGET)
        assert emit(parse(text)) == text

    def test_kernel_module_roundtrip(self):
        text = emit(call_d2d_outer.module())
        assert emit(parse(text)) == text

    def test_bad_call_args_still_rejected(self):
        with pytest.raises(TypeError, match="must.*be a register"):
            with trace_scope():
                d2d_outer(42)


# ---------------------------------------------------------------------------
# P4: wider scalars (u64/s64/f64/f32) and void callees
# ---------------------------------------------------------------------------


@device_function(args=(u64, u64), return_type=u64)
def p4_add64(a, b):
    r = reg.scalar(u64)
    ptx.add(u64, r, a, b)
    return r


@device_function(args=(s64,), return_type=s64)
def p4_neg64(x):
    zero = reg.scalar(s64)
    ptx.mov(s64, zero, 0)
    r = reg.scalar(s64)
    ptx.sub(s64, r, zero, x)
    return r


@device_function(args=(f64, f64), return_type=f64)
def p4_dmul(x, y):
    r = reg.scalar(f64)
    ptx.mul(f64, r, x, y)
    return r


@device_function(args=(f32, f32), return_type=f32)
def p4_fmul(x, y):
    r = reg.scalar(f32)
    ptx.mul(f32, r, x, y)
    return r


@kernel(
    raw_params=(("u64.ptr.global.palign1", "out"),),
    block=(256, 1, 1),
    arch=_TARGET,
)
def call_p4_add64(out):
    g = _global_out()
    tid = reg.from_(ptx.special.tid.x(), u32)
    tid64 = reg.scalar(u64)
    ptx.inst.cvt.u64.u32(tid64, tid)
    three = reg.scalar(u64)
    ptx.mov(u64, three, 3)
    res = p4_add64(tid64, three)
    off = reg.scalar(u64)
    ptx.inst.mul.wide.u32(off, tid, 8)
    addr = reg.scalar(u64)
    ptx.add(u64, addr, g, off)
    ptx.inst.st.global_.u64(ptx.addr(addr), res)
    ptx.ret()


def _global_out():
    """Load the 'out' kernel param and cvta it to a global generic address."""
    rd = reg.scalar(u64)
    ptx.inst.ld.param.u64(rd, ptx.addr("out"))
    g = reg.scalar(u64)
    ptx.inst.cvta.to.global_.u64(g, rd)
    return g


@kernel(
    raw_params=(("u64.ptr.global.palign1", "out"),),
    block=(256, 1, 1),
    arch=_TARGET,
)
def call_add_two_void(out):
    g = _global_out()
    tid = reg.from_(ptx.special.tid.x(), u32)
    one = reg.scalar(u32)
    ptx.mov(u32, one, 1)
    add_two_void(tid, one)
    off = reg.scalar(u64)
    ptx.inst.mul.wide.u32(off, tid, 4)
    addr = reg.scalar(u64)
    ptx.add(u64, addr, g, off)
    ptx.inst.st.global_.u32(ptx.addr(addr), tid)
    ptx.ret()


@kernel(
    raw_params=(("u64.ptr.global.palign1", "out"),),
    block=(256, 1, 1),
    arch=_TARGET,
)
def call_p4_neg64(out):
    g = _global_out()
    tid = reg.from_(ptx.special.tid.x(), u32)
    tid64 = reg.scalar(s64)
    ptx.inst.cvt.s64.u32(tid64, tid)
    res = p4_neg64(tid64)
    off = reg.scalar(u64)
    ptx.inst.mul.wide.u32(off, tid, 8)
    addr = reg.scalar(u64)
    ptx.add(u64, addr, g, off)
    ptx.inst.st.global_.s64(ptx.addr(addr), res)
    ptx.ret()


@kernel(
    raw_params=(("u64.ptr.global.palign1", "out"),),
    block=(256, 1, 1),
    arch=_TARGET,
)
def call_p4_dmul(out):
    g = _global_out()
    tid = reg.from_(ptx.special.tid.x(), u32)
    x = reg.scalar(f64)
    ptx.inst.cvt.rn.f64.u32(x, tid)
    two = reg.scalar(f64)
    ptx.mov(f64, two, 2.0)
    res = p4_dmul(x, two)
    off = reg.scalar(u64)
    ptx.inst.mul.wide.u32(off, tid, 8)
    addr = reg.scalar(u64)
    ptx.add(u64, addr, g, off)
    ptx.inst.st.global_.f64(ptx.addr(addr), res)
    ptx.ret()


@kernel(
    raw_params=(("u64.ptr.global.palign1", "out"),),
    block=(256, 1, 1),
    arch=_TARGET,
)
def call_p4_fmul(out):
    g = _global_out()
    tid = reg.from_(ptx.special.tid.x(), u32)
    x = reg.scalar(f32)
    ptx.inst.cvt.rn.f32.u32(x, tid)
    two = reg.scalar(f32)
    ptx.mov(f32, two, 2.0)
    res = p4_fmul(x, two)
    off = reg.scalar(u64)
    ptx.inst.mul.wide.u32(off, tid, 4)
    addr = reg.scalar(u64)
    ptx.add(u64, addr, g, off)
    ptx.inst.st.global_.f32(ptx.addr(addr), res)
    ptx.ret()


class TestBroadTypes:
    def test_wide_scalar_slots(self):
        text = p4_add64.ptx(arch=_TARGET)
        assert "(.param .b64 p4_add64_retval0)" in text
        assert "ld.param.u64" in text
        assert "st.param.u64 [p4_add64_retval0]" in text

    def test_s64_uses_typed_access(self):
        text = p4_neg64.ptx(arch=_TARGET)
        assert ".param .b64 p4_neg64_param_0" in text
        assert "ld.param.s64" in text
        assert "st.param.s64 [p4_neg64_retval0]" in text

    def test_void_kernel_callseq_has_no_retval(self):
        text = emit(call_add_two_void.module())
        assert "call.uni add_two_void, (param0, param1);" in text
        assert "retval0" not in text

    def test_generic_ptr_param_roundtrip(self):
        # NVCC emits '.ptr .align 1' with no state space for generic
        # pointers; the parser must accept and re-emit it byte-identically.
        nvcc_text = (
            ".version 8.5\n"
            ".target sm_90\n"
            ".address_size 64\n"
            "\n"
            ".visible .entry _Z1kPj(\n"
            "\t.param .u64 .ptr .align 1 _Z1kPj_param_0\n"
            ")\n"
            "{\n"
            "\t.reg .b64 \t%rd1;\n"
            "\tld.param.b64 \t%rd1, [_Z1kPj_param_0];\n"
            "\tret;\n"
            "}\n"
        )
        assert emit(parse(nvcc_text)) == nvcc_text

    def test_unsupported_width_rejected(self):
        # 128-bit scalars have no param ABI yet.
        fake = type("T", (PtxType,), {})("b128", 128)
        with pytest.raises(TypeError, match="not a supported parameter type"):
            DeviceFunction(lambda x: None, (fake,), None)

    @pytest.mark.parametrize(
        "t",
        [u8, s16, f16, bf16, f16x2, bf16x2, b32, b64],
        ids=lambda t: t.name,
    )
    def test_unsupported_param_types_rejected(self, t):
        # Only the six scalar ABIs are accepted. A width
        # check alone would admit the 32-bit packed halves (f16x2), whose
        # ld.param/st.param access types do not exist — ptxas rejects the
        # module at assembly time, far from the declaration. b32/b64 are
        # legal PTX but have no extern "C" mapping, so they are excluded
        # for the same reason.
        with pytest.raises(TypeError, match="not a supported parameter type"):
            DeviceFunction(lambda x: None, (t,), None)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_arg_count_mismatch_decorator(self):
        with pytest.raises(TypeError, match="arg type"):
            @device_function(args=(u32, u32), return_type=u32)
            def bad(x):
                return x

    def test_arg_count_mismatch_call(self):
        @device_function(args=(u32,), return_type=u32)
        def one(x):
            r = reg.scalar(u32)
            ptx.add(u32, r, x, 1)
            return r

        with pytest.raises(TypeError, match="takes 1 argument"):
            with trace_scope():
                one()

    def test_non_reg_argument(self):
        @device_function(args=(u32,), return_type=u32)
        def one(x):
            r = reg.scalar(u32)
            ptx.add(u32, r, x, 1)
            return r

        with pytest.raises(TypeError, match="must.*be a register"):
            with trace_scope():
                one(42)

    def test_width_mismatch(self):
        @device_function(args=(u32,), return_type=u32)
        def one(x):
            r = reg.scalar(u32)
            ptx.add(u32, r, x, 1)
            return r

        with pytest.raises(TypeError, match="64-bit register"):
            with trace_scope():
                wrong = reg.scalar(u64)
                one(wrong)

    def test_bad_return_value(self):
        @device_function(args=(u32,), return_type=u32)
        def bad(x):
            r = reg.scalar(u32)
            ptx.add(u32, r, x, 1)
            return 7

        with pytest.raises(TypeError, match="return_type=u32.*returned"):
            bad.function()

    def test_pred_param_rejected(self):
        from pyptx.types import pred

        with pytest.raises(TypeError, match="pred"):
            DeviceFunction(lambda p: None, (pred,), None)

    def test_keyword_only_template_params_accepted(self):
        # Keyword-only parameters are template parameters (like @kernel):
        # accepted at decoration and baked into the trace as Python values.
        # The unspecialized base traces with the signature defaults.
        @device_function(args=(u32,), return_type=u32)
        def scale_add(x, *, SCALE=2):
            r = reg.scalar(u32)
            ptx.add(u32, r, x, SCALE)
            return r

        text = scale_add.ptx(arch=_TARGET)
        assert (
            ".visible .func (.param .b32 scale_add_retval0) scale_add(" in text
        )
        assert "add.u32 %r1, %r0, 2;" in text

    def test_unpinned_template_param_rejected(self):
        # A keyword-only parameter without a default must be specialized
        # before the body can be traced or a call site emitted — otherwise
        # the symbol would reference a definition that can never be built.
        @device_function(args=(u32,), return_type=u32)
        def scale_add(x, *, SCALE):
            r = reg.scalar(u32)
            ptx.add(u32, r, x, SCALE)
            return r

        with pytest.raises(TypeError, match="SCALE.*not pinned"):
            scale_add.function()
        with pytest.raises(TypeError, match="SCALE.*not pinned"):
            with trace_scope():
                scale_add(reg.scalar(u32))

    def test_device_to_device_call(self):
        @device_function(args=(u32,), return_type=u32)
        def inner_fn(x):
            r = reg.scalar(u32)
            ptx.add(u32, r, x, 1)
            return r

        @device_function(args=(u32,), return_type=u32)
        def outer_fn(x):
            return inner_fn(x)

        func = outer_fn.function()
        opcodes = [s.opcode for s in func.body if isinstance(s, Instruction)]
        assert opcodes == ["ld", "st", "ret"]  # callseq is a Block, not an Instruction
        assert any(isinstance(s, Block) for s in func.body)


# ---------------------------------------------------------------------------
# Template parameters: specialize()
# ---------------------------------------------------------------------------


def _make_scale_add():
    """A fresh scale_add per test: variants are memoized on the object, so
    name/value binds must not leak between tests."""

    @device_function(args=(u32,), return_type=u32)
    def scale_add(x, *, SCALE=2):
        r = reg.scalar(u32)
        ptx.add(u32, r, x, SCALE)
        return r

    return scale_add


class TestSpecialize:
    def test_variant_golden(self):
        fast = _make_scale_add().specialize(SCALE=4)
        text = fast.ptx(arch=_TARGET)
        assert (
            ".visible .func (.param .b32 scale_add_SCALE4_retval0) "
            "scale_add_SCALE4(" in text
        )
        # SCALE pinned to 4, folded into the add immediate.
        assert "add.u32 %r1, %r0, 4;" in text

    def test_base_uses_signature_defaults(self):
        # The unspecialized base keeps its own symbol and default value.
        base = _make_scale_add()
        text = base.ptx(arch=_TARGET)
        assert ".visible .func (.param .b32 scale_add_retval0) scale_add(" in text
        assert "add.u32 %r1, %r0, 2;" in text

    def test_two_variants_define_distinct_symbols(self):
        base = _make_scale_add()
        small = base.specialize(SCALE=2)
        big = base.specialize(SCALE=8)
        assert "scale_add_SCALE2(" in small.ptx(arch=_TARGET)
        assert "scale_add_SCALE8(" in big.ptx(arch=_TARGET)
        assert small.ptx(arch=_TARGET) != big.ptx(arch=_TARGET)

    def test_variants_memoized_per_base(self):
        base = _make_scale_add()
        fast = base.specialize(SCALE=4)
        assert base.specialize(SCALE=4) is fast
        assert fast.function() is fast.function()
        # The base's cached node is untouched by variant traces.
        assert base.function().name == "scale_add"
        # Rebinding the base's own values returns the base itself.
        assert base.specialize() is base

    def test_variant_of_variant_merges_and_renames_from_root(self):
        fast = _make_scale_add().specialize(SCALE=4)
        faster = fast.specialize(SCALE=8)
        assert faster._name == "scale_add_SCALE8"
        assert "add.u32 %r1, %r0, 8;" in faster.ptx(arch=_TARGET)
        # A no-op rebind of a variant returns that variant.
        assert fast.specialize() is fast

    def test_unknown_template_kwarg_rejected(self):
        with pytest.raises(TypeError, match="no template parameter.*'N'"):
            _make_scale_add().specialize(N=8)

    def test_specialize_without_template_params_rejected(self):
        with pytest.raises(TypeError, match=r"\(none\)"):
            add_one.specialize(N=8)

    def test_explicit_name(self):
        fast = _make_scale_add().specialize(SCALE=4, name="fast_path")
        assert "fast_path(" in fast.ptx(arch=_TARGET)
        assert "unsigned int fast_path(unsigned int x);" in fast.cuda_declaration()

    def test_invalid_name_rejected(self):
        with pytest.raises(ValueError, match="not a valid PTX identifier"):
            _make_scale_add().specialize(SCALE=4, name="fast.path")

    def test_explicit_name_shadowing_base_rejected(self):
        with pytest.raises(ValueError, match="shadow"):
            _make_scale_add().specialize(SCALE=4, name="scale_add")

    def test_name_collision_with_different_values_rejected(self):
        base = _make_scale_add()
        base.specialize(SCALE=4, name="fast_path")
        with pytest.raises(ValueError, match="already has.*variant"):
            base.specialize(SCALE=8, name="fast_path")

    def test_same_values_different_name_rejected(self):
        base = _make_scale_add()
        base.specialize(SCALE=4, name="fast_path")
        with pytest.raises(ValueError, match="already specialized"):
            base.specialize(SCALE=4, name="faster_path")

    def test_repr_shows_pinned_values(self):
        assert "SCALE=4" in repr(_make_scale_add().specialize(SCALE=4))
        assert "SCALE" not in repr(_make_scale_add())

    def test_module_roundtrip(self):
        text = _make_scale_add().specialize(SCALE=4).ptx(arch=_TARGET)
        assert emit(parse(text)) == text

    def test_variant_callseq_uses_mangled_symbol(self):
        fast = _make_scale_add().specialize(SCALE=4)

        @kernel(
            raw_params=(("u64.ptr.global.palign1", "out"),),
            block=(64, 1, 1),
            arch=_TARGET,
        )
        def call_variant(out):
            g = _global_out()
            tid = reg.from_(ptx.special.tid.x(), u32)
            y = fast(tid)
            ptx.inst.st.global_.u32(ptx.addr(g), y)
            ptx.ret()

        text = emit(call_variant.module())
        assert "call.uni (retval0), scale_add_SCALE4, (param0);" in text
        assert (
            ".extern .func (.param .b32 func_retval0) scale_add_SCALE4" in text
        )
        assert ".visible .func" not in text


# ---------------------------------------------------------------------------
# Specialize integration: variants in kernels and device->device calls
# ---------------------------------------------------------------------------


@device_function(args=(u32,), return_type=u32)
def spec_scale(x, *, SCALE=2):
    r = reg.scalar(u32)
    ptx.add(u32, r, x, SCALE)
    return r


spec_scale_x2 = spec_scale.specialize(SCALE=2)
spec_scale_x4 = spec_scale.specialize(SCALE=4)


@kernel(
    raw_params=(("u64.ptr.global.palign1", "out"),),
    block=(256, 1, 1),
    arch=_TARGET,
)
def call_two_variants(out):
    g = _global_out()
    tid = reg.from_(ptx.special.tid.x(), u32)
    y = spec_scale_x4(tid)
    z = spec_scale_x2(y)
    off = reg.scalar(u64)
    ptx.inst.mul.wide.u32(off, tid, 4)
    addr = reg.scalar(u64)
    ptx.add(u64, addr, g, off)
    ptx.inst.st.global_.u32(ptx.addr(addr), z)
    ptx.ret()


@device_function(args=(u32,), return_type=u32)
def spec_inner(x, *, K=1):
    r = reg.scalar(u32)
    ptx.add(u32, r, x, K)
    return r


spec_inner_x5 = spec_inner.specialize(K=5)


@device_function(args=(u32,), return_type=u32)
def spec_outer(x):
    y = spec_inner_x5(x)
    r = reg.scalar(u32)
    ptx.add(u32, r, y, 2)
    return r


@kernel(
    raw_params=(("u64.ptr.global.palign1", "out"),),
    block=(256, 1, 1),
    arch=_TARGET,
)
def call_spec_outer(out):
    g = _global_out()
    tid = reg.from_(ptx.special.tid.x(), u32)
    y = spec_outer(tid)
    off = reg.scalar(u64)
    ptx.inst.mul.wide.u32(off, tid, 4)
    addr = reg.scalar(u64)
    ptx.add(u64, addr, g, off)
    ptx.inst.st.global_.u32(ptx.addr(addr), y)
    ptx.ret()


class TestSpecializeIntegration:
    def test_kernel_declares_both_variants_extern(self):
        text = emit(call_two_variants.module())
        decls = re.findall(r"\.extern \.func (?:\([^)]*\) )?(\w+)", text)
        assert sorted(decls) == ["spec_scale_SCALE2", "spec_scale_SCALE4"]
        assert ".visible .func" not in text

    def test_callseqs_reference_both_symbols(self):
        text = emit(call_two_variants.module())
        assert "call.uni (retval0), spec_scale_SCALE4, (param0);" in text
        assert "call.uni (retval0), spec_scale_SCALE2, (param0);" in text

    def test_kernel_module_roundtrip(self):
        text = emit(call_two_variants.module())
        assert emit(parse(text)) == text

    def test_d2d_outer_declares_specialized_inner(self):
        text = spec_outer.ptx(arch=_TARGET)
        assert (
            ".extern .func (.param .b32 func_retval0) spec_inner_K5\n"
            "(\n"
            "\t.param .b32 spec_inner_K5_param_0\n"
            ")\n"
            ";"
        ) in text
        assert "call.uni (retval0), spec_inner_K5, (param0);" in text
        assert ".visible .func spec_inner" not in text
        # The outer's own definition keeps its un-mangled name.
        assert ".visible .func (.param .b32 spec_outer_retval0) spec_outer(" in text

    def test_variant_definitions_resolve_their_externs(self):
        from pyptx.kernel import _unresolved_externs

        assert sorted(_unresolved_externs(call_two_variants.module())) == [
            "spec_scale_SCALE2",
            "spec_scale_SCALE4",
        ]
        assert _unresolved_externs(call_spec_outer.module()) == ("spec_outer",)
        # Each variant definition module resolves everything it references.
        assert _unresolved_externs(spec_scale_x4.module(arch=_TARGET)) == ()
        assert _unresolved_externs(spec_inner_x5.module(arch=_TARGET)) == ()


# ---------------------------------------------------------------------------
# P3 (external use): export
# ---------------------------------------------------------------------------


class TestAssemblyErrors:
    """Friendly failures for contradictory references (plan §3.5)."""

    @staticmethod
    def _named(name: str, args, ret) -> DeviceFunction:
        # A DeviceFunction with an overridden PTX name: the body is never
        # traced for declarations, so a stub is enough.
        df = DeviceFunction(lambda p: None, args, ret)
        df._name = name
        return df

    def test_kernel_rejects_conflicting_signatures(self):
        a = self._named("dup", (u32,), u32)
        b = self._named("dup", (u32,), None)

        @kernel(raw_params=(("u64.ptr.global.palign1", "out"),), block=(64, 1, 1), arch=_TARGET)
        def calls_both(out):
            tid = reg.from_(ptx.special.tid.x(), u32)
            y = a(tid)
            b(y)
            ptx.ret()

        with pytest.raises(ValueError, match="conflicting signatures"):
            calls_both.module()

    def test_device_function_rejects_conflicting_signatures(self):
        a = self._named("dup", (u32,), u32)
        b = self._named("dup", (u32,), None)

        @device_function(args=(u32,), return_type=u32, arch=_TARGET)
        def outer(x):
            y = a(x)
            b(y)
            r = reg.scalar(u32)
            ptx.add(u32, r, y, 1)
            return r

        with pytest.raises(ValueError, match="conflicting signatures"):
            outer.module()

    def test_same_name_same_signature_is_legal(self):
        a = self._named("dup", (u32,), u32)
        b = self._named("dup", (u32,), u32)

        @kernel(raw_params=(("u64.ptr.global.palign1", "out"),), block=(64, 1, 1), arch=_TARGET)
        def calls_both(out):
            tid = reg.from_(ptx.special.tid.x(), u32)
            a(tid)
            b(tid)
            ptx.ret()

        text = emit(calls_both.module())
        assert text.count(".extern .func") == 2

    def test_unresolved_externs_helper(self):
        from pyptx.kernel import _unresolved_externs

        assert _unresolved_externs(call_add_one.module()) == ("add_one",)
        # Transitive: the kernel references only its direct callee; the
        # callee's own references live in the callee's module.
        assert _unresolved_externs(call_d2d_outer.module()) == ("d2d_outer",)
        # A definition-only module resolves everything.
        assert _unresolved_externs(add_one.module(arch=_TARGET)) == ()


class TestExport:
    def test_export_writes_files(self, tmp_path):
        ptx_path = tmp_path / "build" / "add_one.ptx"
        header_path = tmp_path / "build" / "add_one.cuh"
        add_one.export(path=str(ptx_path), header=str(header_path), arch="sm_120")

        ptx_text = ptx_path.read_text()
        assert ptx_text.startswith(".version 8.7\n.target sm_120")
        assert ".visible .func (.param .b32 add_one_retval0) add_one(" in ptx_text

        header = header_path.read_text()
        assert '#pragma once' in header
        assert 'extern "C" __device__' in header
        assert "unsigned int add_one(unsigned int x);" in header

    @pytest.mark.parametrize(
        "t,cpp",
        [
            (u32, "unsigned int"),
            (s32, "int"),
            (u64, "unsigned long long"),
            (s64, "long long"),
            (f32, "float"),
            (f64, "double"),
        ],
        ids=lambda v: getattr(v, "name", v),
    )
    def test_cpp_declaration_spelling(self, t, cpp):
        # every accepted parameter type has exactly one C++ spelling,
        # shared by the generated header and the .param ABI
        df = DeviceFunction(lambda x: None, (t,), None)
        assert f"({cpp} x);" in df.cuda_declaration()


# ---------------------------------------------------------------------------
# Toolchain-gated tests
# ---------------------------------------------------------------------------

_ptxas = shutil.which("ptxas")
_nvcc = shutil.which("nvcc")


def _device_compile(ptx_text: str, out, arch: str = _TARGET):
    """Relocatable compile via ``nvcc --device-c`` — the correct assemble
    gate for modules whose device-function calls are external references
    (whole-program ptxas rejects unresolved symbols by design)."""
    src = Path(str(out)).with_suffix(".ptx")
    src.write_text(ptx_text)
    return subprocess.run(
        [_nvcc, f"-arch={arch}", "--device-c", "-o", str(out), str(src)],
        capture_output=True,
        text=True,
    )


@pytest.mark.skipif(_ptxas is None, reason="ptxas not in PATH")
class TestPtxas:
    def test_device_function_module_assembles(self, tmp_path):
        import subprocess

        path = tmp_path / "df.ptx"
        add_one.export(path=str(path), arch=_TARGET)
        out = tmp_path / "df.cubin"
        result = subprocess.run(
            [_ptxas, f"-arch={_TARGET}", "-o", str(out), str(path)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr

    @pytest.mark.skipif(_nvcc is None, reason="nvcc not in PATH")
    def test_kernel_module_with_calls_reloc_compiles(self, tmp_path):
        # The kernel module only *references* add_one (extern decl), so
        # whole-program ptxas cannot resolve it; relocatable compilation
        # is the assemble gate (matches the nvcc -dc flow).
        result = _device_compile(emit(call_add_one.module()), tmp_path / "k.o")
        assert result.returncode == 0, result.stderr

    @pytest.mark.skipif(_nvcc is None, reason="nvcc not in PATH")
    def test_device_to_device_module_reloc_compiles(self, tmp_path):
        # d2d_outer's module declares d2d_inner extern: relocatable gate.
        result = _device_compile(
            d2d_outer.ptx(arch=_TARGET), tmp_path / "d2d.o"
        )
        assert result.returncode == 0, result.stderr

    @pytest.mark.parametrize(
        "df",
        [p4_add64, p4_neg64, p4_dmul, p4_fmul],
        ids=lambda df: df._name,
    )
    def test_broad_type_modules_assemble(self, df, tmp_path):
        import subprocess

        path = tmp_path / f"{df._name}.ptx"
        df.export(path=str(path), arch=_TARGET)
        out = tmp_path / f"{df._name}.cubin"
        result = subprocess.run(
            [_ptxas, f"-arch={_TARGET}", "-o", str(out), str(path)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr

    @pytest.mark.parametrize(
        "k",
        [call_p4_add64, call_p4_neg64, call_p4_dmul, call_p4_fmul,
         call_add_two_void],
        ids=lambda k: k.__name__,
    )
    @pytest.mark.skipif(_nvcc is None, reason="nvcc not in PATH")
    def test_broad_type_kernel_modules_reloc_compile(self, k, tmp_path):
        result = _device_compile(
            emit(k.module()), tmp_path / f"{k.__name__}.o"
        )
        assert result.returncode == 0, result.stderr


    @pytest.mark.skipif(_nvcc is None, reason="nvcc not in PATH")
    def test_kernel_with_variant_calls_reloc_compiles(self, tmp_path):
        # The kernel references both specialized variants (extern decls);
        # relocatable compilation is the assemble gate.
        result = _device_compile(
            emit(call_two_variants.module()), tmp_path / "spec_k.o"
        )
        assert result.returncode == 0, result.stderr

    @pytest.mark.skipif(_nvcc is None, reason="nvcc not in PATH")
    def test_d2d_with_specialized_inner_reloc_compiles(self, tmp_path):
        result = _device_compile(spec_outer.ptx(arch=_TARGET), tmp_path / "spec_d2d.o")
        assert result.returncode == 0, result.stderr

    @pytest.mark.parametrize(
        "v", [spec_scale_x2, spec_scale_x4, spec_inner_x5], ids=lambda v: v._name
    )
    def test_variant_definition_modules_assemble(self, v, tmp_path):
        import subprocess

        path = tmp_path / f"{v._name}.ptx"
        v.export(path=str(path), arch=_TARGET)
        out = tmp_path / f"{v._name}.cubin"
        result = subprocess.run(
            [_ptxas, f"-arch={_TARGET}", "-o", str(out), str(path)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr


def _device_cc() -> tuple[int, int] | None:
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


def _gpu_available() -> bool:
    return _device_cc() is not None


_CC = _device_cc()


def _launch_linked(inputs: list, name: str, nbytes: int) -> bytes:
    """JIT-link the inputs (caller PTX + definition PTX/cubins), load the
    result, launch kernel ``name`` with one pointer arg; return the output
    buffer contents (256 lanes launched, single block)."""
    libcuda = ctypes.CDLL("libcuda.so.1")
    assert libcuda.cuInit(0) == 0
    dev = ctypes.c_int()
    assert libcuda.cuDeviceGet(ctypes.byref(dev), 0) == 0
    ctx = ctypes.c_void_p()
    assert libcuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) == 0
    assert libcuda.cuCtxSetCurrent(ctx) == 0

    cubin = link(inputs)
    mod = ctypes.c_void_p()
    assert libcuda.cuModuleLoadData(ctypes.byref(mod), cubin) == 0, (
        "driver rejected the linked image"
    )
    fn = ctypes.c_void_p()
    assert libcuda.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode()) == 0

    dmem = ctypes.c_void_p()
    assert libcuda.cuMemAlloc_v2(ctypes.byref(dmem), nbytes) == 0
    argptr = ctypes.c_void_p(dmem.value or 0)
    args = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.byref(argptr), ctypes.c_void_p))
    assert libcuda.cuLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, None, args, None) == 0
    assert libcuda.cuCtxSynchronize() == 0
    buf = (ctypes.c_char * nbytes)()
    assert libcuda.cuMemcpyDtoH_v2(ctypes.byref(buf), dmem, nbytes) == 0
    return bytes(buf)


def _device_arch() -> str:
    """PTX arch of device 0 via raw ctypes (no torch/jax dependency).

    Needed for compiling native cubins: unlike PTX inputs, a cubin is
    arch-locked, so the compile must match the linking context's device.
    """
    libcuda = ctypes.CDLL("libcuda.so.1")
    assert libcuda.cuInit(0) == 0
    dev = ctypes.c_int()
    assert libcuda.cuDeviceGet(ctypes.byref(dev), 0) == 0
    major, minor = ctypes.c_int(), ctypes.c_int()
    # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, _MINOR = 76
    assert libcuda.cuDeviceGetAttribute(ctypes.byref(major), 75, dev) == 0
    assert libcuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev) == 0
    return f"sm_{major.value}{minor.value}"


# nvcc preincludes <cuda_runtime.h> even for pure __device__ input, and the
# generated headers rely on __device__ — which the real cuda_runtime.h maps
# to __attribute__((device)). Minimal toolkits and pip-only CUDA installs
# may not ship runtime headers, so this stub reproduces that one definition
# on the include path.
_CUDA_RUNTIME_STUB = (
    "#pragma once\n"
    "#ifndef __device__\n"
    "#define __device__ __attribute__((device))\n"
    "#endif\n"
)

_DEF_CU = (
    '#include "add_one.cuh"\n'
    'extern "C" __device__ unsigned int add_one(unsigned int x) {\n'
    "    return x + 1u;\n"
    "}\n"
)


def _cuda_header_dirs() -> list[str]:
    """Extra ``-I`` dirs for nvcc, completing sparse toolkit installs.

    The host stub nvcc generates for object output (``-dc``) includes
    ``builtin_types.h`` (via ``crt/host_runtime.h``). Some minimal CUDA
    installs ship the ``crt/`` stubs but not the runtime headers; the pip
    wheels (``nvidia/*/include``) carry the full set. No-op when nvcc's
    own tree already has the header. ``PYPTX_CUDA_INCLUDE`` (colon
    separated) overrides the discovery.
    """
    env = os.environ.get("PYPTX_CUDA_INCLUDE")
    if env is not None:
        return [p for p in env.split(":") if p]

    # nvcc's own include tree: <toolkit>/targets/<triple>/include or
    # <toolkit>/include.
    if _nvcc:
        root = os.path.dirname(os.path.dirname(os.path.realpath(_nvcc)))
        toolkit_dirs = [
            os.path.join(root, "targets", "*", "include"),
            os.path.join(root, "include"),
        ]
        if any(
            glob.glob(os.path.join(d, "builtin_types.h")) for d in toolkit_dirs
        ):
            return []

    dirs: list[str] = []
    purelib = sysconfig.get_path("purelib")
    if purelib:
        dirs.extend(sorted(glob.glob(os.path.join(purelib, "nvidia", "*", "include"))))
    return [d for d in dirs if os.path.isfile(os.path.join(d, "builtin_types.h"))]


def _compile_cpp_definition(tmp_path, extra_flags: list) -> bytes:
    """Compile the C++ definition of add_one against the generated header.

    Returns the bytes of the result (a cubin, or a relocatable object with
    ``extra_flags=["-dc"]``-style flags handled by the caller's flags).
    Callers guarantee nvcc exists (skipif) and a visible device (arch).
    """
    (tmp_path / "cuda_runtime.h").write_text(_CUDA_RUNTIME_STUB)
    (tmp_path / "add_one.cuh").write_text(add_one.cuda_declaration())
    (tmp_path / "def.cu").write_text(_DEF_CU)
    out = tmp_path / ("def.cubin" if "-cubin" in extra_flags else "def.o")
    cmd = [_nvcc, f"-arch={_device_arch()}", "-rdc=true",
           "-allow-unsupported-compiler"]
    for d in _cuda_header_dirs():
        cmd += ["-I", d]
    cmd += [*extra_flags, "-I", str(tmp_path), str(tmp_path / "def.cu"),
            "-o", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return out.read_bytes()


@functools.lru_cache(maxsize=1)
def _nvcc_host_pass_ok() -> bool:
    """True when nvcc can compile a trivial translation unit with a
    host pass. A host compiler newer than the toolkit supports breaks
    it (gcc 16.2.1 + CUDA 13.5: '::exit' has not been declared) — an
    environment problem, not a pyptx one, so callers skip.

    nvcc preincludes <cuda_runtime.h> even for pure host input (see the
    _CUDA_RUNTIME_STUB note below), so the probe exercises the same
    header chain as the real compile; the stub keeps minimal installs
    working.
    """
    if _nvcc is None:
        return False
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "cuda_runtime.h").write_text(_CUDA_RUNTIME_STUB)
        (Path(d) / "probe.cu").write_text(
            '#include "cuda_runtime.h"\nint probe_host(void) { return 1; }\n'
        )
        r = subprocess.run(
            [_nvcc, "-allow-unsupported-compiler", "-c",
             str(Path(d) / "probe.cu"),
             "-I", d, "-o", str(Path(d) / "probe.o")],
            capture_output=True, text=True,
        )
        return r.returncode == 0


@pytest.mark.skipif(not nvjitlink_available(), reason="libnvJitLink not available")
class TestLink:
    """Offline linking through libnvJitLink — no GPU, no CUDA context.

    These run anywhere the library is present (toolkit or the
    nvidia-nvjitlink pip wheel); the linked cubin's correctness on real
    hardware is pinned by the TestDriverExecution launches above.
    """

    def test_ptx_plus_ptx_produces_elf_cubin(self):
        cubin = link(
            [emit(call_add_one.module()), add_one.ptx(arch=_TARGET)],
            arch=_TARGET,
        )
        assert cubin.startswith(b"\x7fELF")

    def test_missing_definition_named_in_error(self):
        with pytest.raises(RuntimeError, match="add_one"):
            link([emit(call_add_one.module())], arch=_TARGET)

    def test_arch_required_without_device_detection(self):
        # Force the no-device path regardless of the test machine: the
        # driver cannot be loaded when it does not exist.
        import unittest.mock as mock

        with mock.patch("pyptx.linker._detect_arch", return_value=None):
            with pytest.raises(ValueError, match="pass arch="):
                link([add_one.ptx(arch=_TARGET)])

    def test_bad_input_kind_rejected(self):
        with pytest.raises(ValueError, match="unknown input kind"):
            link([add_one.ptx(arch=_TARGET), (b"\x7fELF", "bogus")], arch=_TARGET)

    @pytest.mark.parametrize("bare", ["// ptx", b"\x7fELF"], ids=["str", "bytes"])
    def test_bare_string_input_rejected(self, bare):
        # a bare str/bytes is the easiest mistake to make (link(ptx_text));
        # without this guard it is iterated character-by-character into
        # garbage single-character "inputs" with a cryptic nvJitLink error
        with pytest.raises(TypeError, match="must be a list"):
            link(bare, arch=_TARGET)

    def test_variants_link_with_their_definitions(self):
        cubin = link(
            [
                emit(call_two_variants.module()),
                spec_scale_x2.ptx(arch=_TARGET),
                spec_scale_x4.ptx(arch=_TARGET),
            ],
            arch=_TARGET,
        )
        assert cubin.startswith(b"\x7fELF")

    def test_missing_variant_definitions_named_in_error(self):
        with pytest.raises(RuntimeError, match="spec_scale_SCALE"):
            link([emit(call_two_variants.module())], arch=_TARGET)


@pytest.mark.skipif(_CC is None, reason="no CUDA device visible")
@pytest.mark.skipif(_CC is not None and _CC < _TARGET_CC,
                    reason=f"device compute capability below the {_TARGET} target")
class TestDriverExecution:
    """Link-time-bound calls end-to-end: JIT-link the caller with its
    definition inputs and launch on real hardware.

    Uses only the CUDA driver API via ctypes — the same path pyptx's
    runtime uses (cuModuleLoadData of a linked image), without
    jax/cuda-python dependencies.
    """

    def test_kernel_calling_device_function(self):
        # call_add_one chains two calls: out[i] = add_one(add_one(i)) = i + 2.
        data = _launch_linked(
            [emit(call_add_one.module()), add_one.ptx(arch=_TARGET)],
            "call_add_one",
            256 * 4,
        )
        for i in range(256):
            (v,) = struct.unpack_from("<I", data, i * 4)
            assert v == i + 2, f"lane {i}: {v}"

    def test_kernel_calling_device_function_chain(self):
        """Kernel -> outer -> inner: transitive references, three linked
        inputs."""
        data = _launch_linked(
            [
                emit(call_d2d_outer.module()),
                d2d_outer.ptx(arch=_TARGET),
                d2d_inner.ptx(arch=_TARGET),
            ],
            "call_d2d_outer",
            256 * 4,
        )
        # inner adds 1, outer adds 2: out[i] = i + 3.
        for i in range(256):
            (v,) = struct.unpack_from("<I", data, i * 4)
            assert v == i + 3, f"lane {i}: {v}"

    def test_kernel_calling_two_variants(self):
        # out[i] = (i + 4) + 2 = i + 6: both variants linked and used.
        data = _launch_linked(
            [
                emit(call_two_variants.module()),
                spec_scale_x2.ptx(arch=_TARGET),
                spec_scale_x4.ptx(arch=_TARGET),
            ],
            "call_two_variants",
            256 * 4,
        )
        for i in range(256):
            (v,) = struct.unpack_from("<I", data, i * 4)
            assert v == i + 6, f"lane {i}: {v}"

    def test_d2d_with_specialized_inner(self):
        # out[i] = (i + 5) + 2 = i + 7 (the specialized inner adds 5, the
        # outer adds 2).
        data = _launch_linked(
            [
                emit(call_spec_outer.module()),
                spec_outer.ptx(arch=_TARGET),
                spec_inner_x5.ptx(arch=_TARGET),
            ],
            "call_spec_outer",
            256 * 4,
        )
        for i in range(256):
            (v,) = struct.unpack_from("<I", data, i * 4)
            assert v == i + 7, f"lane {i}: {v}"

    @pytest.mark.skipif(_nvcc is None, reason="nvcc not in PATH")
    def test_link_with_cpp_compiled_definition(self, tmp_path):
        """The 'C++ cubin' provision path: a definition written against the
        generated header, compiled by nvcc, JIT-linked with the pyptx
        kernel that references it."""
        def_cubin = _compile_cpp_definition(tmp_path, ["-cubin"])
        data = _launch_linked(
            [emit(call_add_one.module()), def_cubin],
            "call_add_one",
            256 * 4,
        )
        for i in range(256):
            (v,) = struct.unpack_from("<I", data, i * 4)
            assert v == i + 2, f"lane {i}: {v}"  # two chained calls

    @pytest.mark.skipif(_nvcc is None, reason="nvcc not in PATH")
    def test_link_with_relocatable_object_input(self, tmp_path):
        """The same definition as an ``nvcc -dc`` object file — passed with
        an explicit ``"object"`` input kind (a relocatable object is ELF
        device code, not a cubin)."""
        if not _nvcc_host_pass_ok():
            pytest.skip(
                "nvcc cannot compile a host translation unit (host compiler "
                "newer than the toolkit supports)"
            )
        def_obj = _compile_cpp_definition(tmp_path, ["-dc"])
        data = _launch_linked(
            [emit(call_add_one.module()), (def_obj, "object")],
            "call_add_one",
            256 * 4,
        )
        for i in range(256):
            (v,) = struct.unpack_from("<I", data, i * 4)
            assert v == i + 2, f"lane {i}: {v}"


@pytest.mark.skipif(_CC is None, reason="no CUDA device visible")
@pytest.mark.skipif(_CC is not None and _CC < _TARGET_CC,
                    reason=f"device compute capability below the {_TARGET} target")
class TestBroadTypeExecution:
    """Runtime gates for the wider-scalar/void additions (compile + run)."""

    def test_u64_roundtrip(self):
        data = _launch_linked(
            [emit(call_p4_add64.module()), p4_add64.ptx(arch=_TARGET)],
            "call_p4_add64",
            256 * 8,
        )
        for i in range(256):
            (v,) = struct.unpack_from("<Q", data, i * 8)
            assert v == (i + 3) & 0xFFFFFFFFFFFFFFFF, f"lane {i}: {v}"

    def test_s64_roundtrip(self):
        data = _launch_linked(
            [emit(call_p4_neg64.module()), p4_neg64.ptx(arch=_TARGET)],
            "call_p4_neg64",
            256 * 8,
        )
        for i in range(256):
            (v,) = struct.unpack_from("<q", data, i * 8)
            assert v == -i, f"lane {i}: {v}"

    def test_f64_roundtrip(self):
        data = _launch_linked(
            [emit(call_p4_dmul.module()), p4_dmul.ptx(arch=_TARGET)],
            "call_p4_dmul",
            256 * 8,
        )
        for i in range(256):
            (v,) = struct.unpack_from("<d", data, i * 8)
            assert v == 2.0 * i, f"lane {i}: {v}"

    def test_f32_roundtrip(self):
        data = _launch_linked(
            [emit(call_p4_fmul.module()), p4_fmul.ptx(arch=_TARGET)],
            "call_p4_fmul",
            256 * 4,
        )
        for i in range(256):
            (v,) = struct.unpack_from("<f", data, i * 4)
            assert v == 2.0 * i, f"lane {i}: {v}"

    def test_void_call_roundtrip(self):
        # The kernel stores tid *before* calling the void function, so a
        # correct result proves the callseq was emitted and didn't clobber.
        data = _launch_linked(
            [emit(call_add_two_void.module()), add_two_void.ptx(arch=_TARGET)],
            "call_add_two_void",
            256 * 4,
        )
        for i in range(256):
            (v,) = struct.unpack_from("<I", data, i * 4)
            assert v == i, f"lane {i}: {v}"
