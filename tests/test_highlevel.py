"""Tests for the high-level API: @kernel, reg, smem, ptx."""

from __future__ import annotations

import shutil
import subprocess

import pytest

from pyptx import kernel, do_while, while_do, reg, smem, ptx
from pyptx.types import bf16, f32, b32, u32, u64, s32, pred
from pyptx.reg import Reg, NegPred, RegArray
from pyptx.smem import SharedAlloc, MbarrierArray
from pyptx._trace import trace_scope
from pyptx.emitter import emit


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

class TestTypes:
    def test_ptx_property(self):
        assert f32.ptx == ".f32"
        assert bf16.ptx == ".bf16"
        assert pred.ptx == ".pred"

    def test_repr(self):
        assert repr(f32) == "f32"

    def test_bits(self):
        assert f32.bits == 32
        assert bf16.bits == 16
        assert u64.bits == 64


# ---------------------------------------------------------------------------
# Registers
# ---------------------------------------------------------------------------

class TestReg:
    def test_array(self):
        with trace_scope():
            acc = reg.array(f32, 64)
            assert isinstance(acc, RegArray)
            assert len(acc) == 64
            assert acc[0].dtype == f32
            assert acc[63].dtype == f32

    def test_array_indexing(self):
        with trace_scope():
            r = reg.array(b32, 10)
            assert r[0].name.endswith("0")
            assert r[9].name.endswith("9")

    def test_array_out_of_bounds(self):
        with trace_scope():
            r = reg.array(b32, 5)
            with pytest.raises(IndexError):
                r[5]

    def test_scalar(self):
        with trace_scope():
            p = reg.scalar(pred)
            assert isinstance(p, Reg)
            assert p.dtype == pred

    def test_scalar_with_init(self):
        with trace_scope() as ctx:
            phase = reg.scalar(b32, init=0)
            assert isinstance(phase, Reg)
            # Should have emitted a mov instruction
            assert len(ctx.statements) == 1
            assert ctx.statements[0].opcode == "mov"

    def test_comparison_emits_setp(self):
        with trace_scope() as ctx:
            r = reg.array(u32, 5)
            result = r[0] < 32
            assert isinstance(result, Reg)
            assert result.dtype == pred
            assert len(ctx.statements) == 1
            assert ctx.statements[0].opcode == "setp"
            assert ".lt" in ctx.statements[0].modifiers

    def test_negate(self):
        with trace_scope():
            p = reg.scalar(pred)
            neg = ~p
            assert isinstance(neg, NegPred)
            assert neg.reg is p

    def test_outside_trace_raises(self):
        with pytest.raises(RuntimeError, match="No active kernel trace"):
            reg.array(f32, 10)

    def test_inplace_integer_ops_emit_to_same_register(self):
        with trace_scope() as ctx:
            r = reg.scalar(u32, init=0)
            r += 1
            r ^= 3
            r <<= 2
            assert ctx.statements[1].opcode == "add"
            assert ctx.statements[1].operands[0].name == r.name
            assert ctx.statements[2].opcode == "xor"
            assert ctx.statements[2].operands[0].name == r.name
            assert ctx.statements[3].opcode == "shl"
            assert ctx.statements[3].operands[0].name == r.name


# ---------------------------------------------------------------------------
# Shared memory
# ---------------------------------------------------------------------------

class TestSmem:
    def test_alloc(self):
        with trace_scope() as ctx:
            sA = smem.alloc(bf16, (3, 128, 64))
            assert isinstance(sA, SharedAlloc)
            assert sA.dtype == bf16
            assert sA.shape == (3, 128, 64)
            assert len(ctx.var_decls) == 1
            # bf16 is 2 bytes, 3*128*64 = 24576 elements, 49152 bytes
            assert ctx.var_decls[0].array_size == 49152

    def test_alloc_indexing(self):
        with trace_scope():
            sA = smem.alloc(bf16, (3, 128, 64))
            s = sA[0]
            assert s.stage == 0
            assert s.name == sA.name

    def test_mbarrier(self):
        with trace_scope() as ctx:
            bar = smem.mbarrier(3)
            assert isinstance(bar, MbarrierArray)
            assert bar.count == 3
            assert len(ctx.var_decls) == 1

    def test_mbarrier_indexing(self):
        with trace_scope():
            bar = smem.mbarrier(3)
            ref = bar[0]
            assert ref.idx == 0
            with pytest.raises(IndexError):
                bar[3]


# ---------------------------------------------------------------------------
# PTX instructions
# ---------------------------------------------------------------------------

class TestPtxInstructions:
    def test_special_tid(self):
        tid = ptx.special.tid.x()
        assert isinstance(tid, Reg)
        assert tid.name == "%tid.x"

    def test_special_ctaid(self):
        ctaid = ptx.special.ctaid.y()
        assert ctaid.name == "%ctaid.y"

    def test_wgmma_mma_async(self):
        with trace_scope() as ctx:
            acc = reg.array(f32, 16)
            rd = reg.array(u64, 5)
            ptx.wgmma.mma_async(
                shape=(64, 256, 16),
                dtype_d=f32, dtype_a=bf16, dtype_b=bf16,
                d=acc, a=rd[0], b=rd[1],
                scale_d=1, scale_a=1, scale_b=1,
            )
            # Passing scale_d as a Python int emits a tiny 2-instr
            # prologue (mov + setp) to build the .pred operand the
            # wgmma instruction expects. The actual wgmma is the last
            # statement in the trace.
            wgmma_insts = [s for s in ctx.statements if s.opcode == "wgmma"]
            assert len(wgmma_insts) == 1
            inst = wgmma_insts[0]
            assert ".mma_async" in inst.modifiers
            assert ".m64n256k16" in inst.modifiers
            assert ".f32" in inst.modifiers
            assert ".bf16" in inst.modifiers
            # Check the operand list: d-vec, a, b, scale-d pred,
            # scale_a=1, scale_b=1, trans_a=0, trans_b=0 → 8 ops total.
            assert len(inst.operands) == 8

    def test_wgmma_fence(self):
        with trace_scope() as ctx:
            ptx.wgmma.fence()
            assert ctx.statements[0].opcode == "wgmma"
            assert ".fence" in ctx.statements[0].modifiers

    def test_wgmma_commit_group(self):
        with trace_scope() as ctx:
            ptx.wgmma.commit_group()
            assert ".commit_group" in ctx.statements[0].modifiers

    def test_wgmma_wait_group(self):
        with trace_scope() as ctx:
            ptx.wgmma.wait_group(0)
            assert ".wait_group" in ctx.statements[0].modifiers

    def test_bar_sync(self):
        with trace_scope() as ctx:
            ptx.bar.sync(0)
            assert ctx.statements[0].opcode == "bar"
            assert ".sync" in ctx.statements[0].modifiers

    def test_raw(self):
        with trace_scope() as ctx:
            ptx.raw("fence.proxy.async;")
            assert len(ctx.statements) == 1
            assert ctx.statements[0].opcode == "fence"

    def test_mov(self):
        with trace_scope() as ctx:
            r = reg.array(b32, 5)
            ptx.mov(b32, r[0], 42)
            assert ctx.statements[0].opcode == "mov"
            assert ".b32" in ctx.statements[0].modifiers

    def test_ret(self):
        with trace_scope() as ctx:
            ptx.ret()
            assert ctx.statements[0].opcode == "ret"

    def test_generic_inst(self):
        with trace_scope() as ctx:
            r = reg.array(u64, 5)
            ptx.inst.shl.b64(r[0], r[1], 2)
            assert ctx.statements[0].opcode == "shl"
            assert ".b64" in ctx.statements[0].modifiers

    def test_loop_carried_inplace_sugar(self):
        def k():
            i = reg.scalar(u32, init=0)
            keep_going = reg.scalar(pred)
            with ptx.loop("L", pred=keep_going):
                i += 1
                ptx.inst.setp.lt.u32(keep_going, i, 4)
            ptx.ret()

        text = kernel(arch="sm_90a")(k).ptx()
        assert "add.u32 %r0, %r0, 1;" in text
        assert "setp.lt.u32 %p0, %r0, 4;" in text


# ---------------------------------------------------------------------------
# Control flow
# ---------------------------------------------------------------------------

class TestControlFlow:
    def test_if(self):
        with trace_scope() as ctx:
            p = reg.scalar(pred)
            with ptx.if_(p):
                ptx.ret()
            # @!p bra $else, ret, bra $endif, $else:, $endif:
            # (the tentative $endif: is needed so an if_() without a
            #  following else_() is well-formed — else_() pops it.)
            assert len(ctx.statements) == 5
            assert ctx.statements[0].opcode == "bra"
            assert ctx.statements[0].predicate.negated is True
            assert ctx.statements[1].opcode == "ret"
            # Last two statements are the $else: and $endif: labels.
            from pyptx.ir.nodes import Label
            assert isinstance(ctx.statements[-1], Label)
            assert isinstance(ctx.statements[-2], Label)

    def test_if_else(self):
        with trace_scope() as ctx:
            p = reg.scalar(pred)
            r = reg.array(b32, 5)
            with ptx.if_(p):
                ptx.mov(b32, r[0], 1)
            with ptx.else_():
                ptx.mov(b32, r[0], 0)
            # @!p bra $else, mov 1, bra $end, $else:, mov 0, $end:
            assert len(ctx.statements) == 6


    def test_nested_if_without_else_then_outer_else(self):
        """Regression: an inner if_() without else_() must not steal the
        outer else_(). It used to: the stale inner (else, endif) entry
        stayed on ctx._if_stack, so the outer else_() popped it instead
        and emitted the else body *after* the outer $endif: label —
        executing unconditionally — plus a second definition of the
        inner $endif: label (invalid PTX).
        """
        from pyptx.ir.nodes import Label

        with trace_scope() as ctx:
            p1 = reg.scalar(pred)
            p2 = reg.scalar(pred)
            r = reg.array(b32, 4)
            with ptx.if_(p1):
                with ptx.if_(p2):
                    ptx.mov(b32, r[0], 1)
            with ptx.else_():
                ptx.mov(b32, r[0], 2)
            ptx.ret()

        stmts = ctx.statements
        labels = [s.name for s in stmts if isinstance(s, Label)]
        assert len(labels) == len(set(labels)), f"duplicate labels: {labels}"
        movs = [i for i, s in enumerate(stmts)
                if getattr(s, "opcode", None) == "mov"]
        assert len(movs) == 2

        def label_idx(name: str) -> int:
            return next(i for i, s in enumerate(stmts)
                        if isinstance(s, Label) and s.name == name)

        # then-branch mov before the outer $else: label; else-branch
        # mov (2) between the outer $else: and $endif: labels — not
        # after $endif:.
        assert movs[0] < label_idx("$_else_0")
        assert label_idx("$_else_0") < movs[1] < label_idx("$_endif_1")

    def test_nested_if_else_inside_if_else(self):
        """Control: inner if_()/else_() pair inside an outer if_/else_
        keeps binding correctly (LIFO with the pruning in if_())."""
        from pyptx.ir.nodes import Label

        with trace_scope() as ctx:
            p1 = reg.scalar(pred)
            p2 = reg.scalar(pred)
            r = reg.array(b32, 4)
            with ptx.if_(p1):
                with ptx.if_(p2):
                    ptx.mov(b32, r[0], 1)
                with ptx.else_():
                    ptx.mov(b32, r[0], 3)
            with ptx.else_():
                ptx.mov(b32, r[0], 2)
            ptx.ret()

        labels = [s.name for s in ctx.statements if isinstance(s, Label)]
        assert len(labels) == len(set(labels))
        movs = [i for i, s in enumerate(ctx.statements)
                if getattr(s, "opcode", None) == "mov"]
        assert len(movs) == 3

        def label_idx(name: str) -> int:
            return next(i for i, s in enumerate(ctx.statements)
                        if isinstance(s, Label) and s.name == name)

        # then-then mov, inner else mov, outer else mov — each inside
        # its own branch's label span.
        assert movs[0] < label_idx("$_else_2")
        assert label_idx("$_else_2") < movs[1] < label_idx("$_endif_3")
        assert label_idx("$_else_0") < movs[2] < label_idx("$_endif_1")

    def test_else_after_intervening_statement_raises(self):
        """else_() must immediately follow its if_() block; anything
        emitted in between means mis-placed PTX, so raise instead of
        silently emitting it."""
        with trace_scope():
            p = reg.scalar(pred)
            r = reg.array(b32, 4)
            with ptx.if_(p):
                ptx.mov(b32, r[0], 1)
            ptx.mov(b32, r[1], 7)
            with pytest.raises(RuntimeError, match="immediately follow"):
                with ptx.else_():
                    ptx.mov(b32, r[2], 2)

    def test_else_without_if_raises(self):
        with trace_scope():
            with pytest.raises(RuntimeError, match="must follow an if_"):
                with ptx.else_():
                    pass

    def test_failed_else_leaves_trace_state_untouched(self):
        """A failed else_() must not pop its if_()'s stack entry:
        catching the error and continuing must not corrupt the state
        the enclosing if_() blocks rely on (their exit-time pruning
        would otherwise drain the live enclosing entry)."""
        from pyptx.ir.nodes import Label

        with trace_scope() as ctx:
            p0 = reg.scalar(pred)
            p1 = reg.scalar(pred)
            r = reg.array(b32, 4)
            with ptx.if_(p0):
                with ptx.if_(p1):
                    # malformed: else_() inside the if_() body
                    with pytest.raises(RuntimeError,
                                       match="immediately follow"):
                        with ptx.else_():
                            pass
                    assert len(ctx._if_stack) == 2  # nothing was popped
            with ptx.else_():  # must bind to the outer if_(p0)
                ptx.mov(b32, r[0], 2)
            ptx.ret()

        stmts = ctx.statements
        labels = [s.name for s in stmts if isinstance(s, Label)]
        assert len(labels) == len(set(labels))

        def label_idx(name: str) -> int:
            return next(i for i, s in enumerate(stmts)
                        if isinstance(s, Label) and s.name == name)

        movs = [i for i, s in enumerate(stmts)
                if getattr(s, "opcode", None) == "mov"]
        assert len(movs) == 1
        assert label_idx("$_else_0") < movs[0] < label_idx("$_endif_1")

    def test_loop_break(self):
        """A break emits its bra at the site and the end label after the
        loop's back edge."""
        from pyptx.ir.nodes import Label

        with trace_scope() as ctx:
            done = reg.scalar(pred)
            r = reg.array(b32, 2)
            with ptx.loop("L") as tiles:
                ptx.mov(b32, r[0], 1)
                tiles.break_(pred=done)
                ptx.mov(b32, r[1], 2)
            # L:, mov 1, bra L_end (pred done), mov 2, bra.uni L, L_end:
            insts = [s for s in ctx.statements if hasattr(s, "opcode")]
            assert [s.opcode for s in insts] == ["mov", "bra", "mov", "bra"]
            assert insts[1].operands[0].name == "L_end"
            assert insts[3].operands[0].name == "L"
            assert insts[3].modifiers == (".uni",)
            labels = [s.name for s in ctx.statements if isinstance(s, Label)]
            assert labels == ["L", "L_end"]

    def test_loop_without_a_name_takes_a_fresh_label(self):
        """The synthesized form: $_do_0 on entry and $_do_0_end for a break."""
        from pyptx.ir.nodes import Label

        with trace_scope() as ctx:
            done = reg.scalar(pred)
            r = reg.array(b32, 1)
            with ptx.loop() as tiles:
                ptx.mov(b32, r[0], 1)
                tiles.break_(pred=done)
            insts = [s for s in ctx.statements if hasattr(s, "opcode")]
            assert insts[1].operands[0].name == "$_do_0_end"
            labels = [s.name for s in ctx.statements if isinstance(s, Label)]
            assert labels == ["$_do_0", "$_do_0_end"]

    def test_loop_without_break_keeps_its_ptx(self):
        """No break, no end label: the loop emits only its own label."""
        from pyptx.ir.nodes import Label

        with trace_scope() as ctx:
            keep = reg.scalar(pred)
            r = reg.array(b32, 1)
            with ptx.loop("L", pred=keep):
                ptx.mov(b32, r[0], 1)
            # L:, mov 1, @keep bra L:
            insts = [s for s in ctx.statements if hasattr(s, "opcode")]
            assert [s.opcode for s in insts] == ["mov", "bra"]
            labels = [s.name for s in ctx.statements if isinstance(s, Label)]
            assert labels == ["L"]

    def test_break_after_the_loop_exited_raises(self):
        """break_() after the with block would branch to an end label
        that no longer exists, so raise instead."""
        with trace_scope():
            done = reg.scalar(pred)
            r = reg.array(b32, 1)
            with ptx.loop("L") as tiles:
                ptx.mov(b32, r[0], 1)
            with pytest.raises(RuntimeError, match="already exited"):
                tiles.break_(pred=done)

    def test_range(self):
        with trace_scope() as ctx:
            for k in ptx.range_(0, 256, 64):
                assert isinstance(k, Reg)
                ptx.bar.sync(0)
            # mov, label, setp, @p bra endloop, bar.sync, add, bra loop, endloop:
            assert len(ctx.statements) == 8


    def test_do_while_runs_its_body_before_the_check(self):
        """The emitted shape: the label, the body, the predicated back-edge — the body leads."""
        with trace_scope() as ctx:
            more = reg.scalar(pred)
            r = reg.array(b32, 1)
            with do_while("dw", pred=more):
                ptx.mov(b32, r[0], 1)
            insts = [s for s in ctx.statements if hasattr(s, "opcode")]
            assert [s.opcode for s in insts] == ["mov", "bra"]
            assert insts[1].operands[0].name == "dw"
            assert insts[1].modifiers == ()

    def test_while_do_checks_before_its_body(self):
        """The emitted shape: the entry guard, the label, the body, the back-edge, the end label."""
        from pyptx.ir.nodes import Label

        with trace_scope() as ctx:
            more = reg.scalar(pred)
            r = reg.array(b32, 1)
            with while_do("wd", pred=more):
                ptx.mov(b32, r[0], 1)
            insts = [s for s in ctx.statements if hasattr(s, "opcode")]
            assert [s.opcode for s in insts] == ["bra", "mov", "bra"]
            assert insts[0].predicate.negated is True
            assert insts[0].operands[0].name == "wd_end"
            assert insts[2].operands[0].name == "wd"
            labels = [s.name for s in ctx.statements if isinstance(s, Label)]
            assert labels == ["wd", "wd_end"]

        # The guard renders: its target is a LabelOperand, not a bare Label node.
        @kernel
        def guard_renders():
            more = reg.scalar(pred)
            r = reg.array(b32, 1)
            with while_do("wd", pred=more):
                ptx.mov(b32, r[0], 1)

        text = guard_renders.ptx()
        guard = next(line for line in text.splitlines() if "bra wd_end;" in line)
        assert guard.lstrip().startswith("@!")
        assert "bra wd;" in text
        assert "wd_end:" in text


# ---------------------------------------------------------------------------
# @kernel decorator
# ---------------------------------------------------------------------------

class TestKernel:
    def test_basic(self):
        @kernel(arch="sm_90a")
        def simple():
            r = reg.array(b32, 5)
            ptx.mov(b32, r[0], 42)
            ptx.ret()

        text = simple.ptx()
        assert ".version 8.5" in text
        assert ".target sm_90a" in text
        assert ".visible .entry simple()" in text
        assert "mov.b32" in text
        assert "ret;" in text

    def test_with_template_kwargs(self):
        @kernel(arch="sm_90a")
        def tiled(*, BM=128, BN=256):
            acc = reg.array(f32, BM * BN // 128)
            ptx.ret()

        text = tiled.ptx(BM=128, BN=256)
        assert ".reg .f32" in text
        assert "ret;" in text

    def test_inspection_is_parseable(self):
        """PTX emitted by @kernel should round-trip through the parser."""
        from pyptx.parser import parse
        from pyptx.emitter import emit

        @kernel
        def roundtrip_test():
            r = reg.array(b32, 10)
            p = reg.scalar(pred)
            ptx.mov(b32, r[0], 42)
            result = r[0] < 100
            with ptx.if_(result):
                ptx.mov(b32, r[1], 1)
            with ptx.else_():
                ptx.mov(b32, r[1], 0)
            ptx.ret()

        text = roundtrip_test.ptx()
        module = parse(text)
        assert emit(module) == text

    def test_call_raises_without_in_specs(self):
        @kernel
        def not_yet():
            ptx.ret()

        with pytest.raises(NotImplementedError, match="in_specs"):
            not_yet()

    def test_wgmma_kernel(self):
        """Build a realistic wgmma kernel and verify PTX output."""
        @kernel(arch="sm_90a")
        def wgmma_test():
            acc = reg.array(f32, 16)
            rd = reg.array(u64, 5)
            phase = reg.scalar(b32, init=0)

            tid = ptx.special.tid.x()
            is_producer = tid < 32

            ptx.wgmma.fence()
            ptx.wgmma.mma_async(
                shape=(64, 256, 16),
                dtype_d=f32, dtype_a=bf16, dtype_b=bf16,
                d=acc, a=rd[0], b=rd[1],
                scale_d=1, scale_a=1, scale_b=1,
            )
            ptx.wgmma.commit_group()
            ptx.wgmma.wait_group(0)
            ptx.ret()

        text = wgmma_test.ptx()
        assert "wgmma.fence.sync.aligned;" in text
        assert "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16" in text
        assert "wgmma.commit_group.sync.aligned;" in text
        assert "wgmma.wait_group.sync.aligned 0;" in text

    def test_repr(self):
        @kernel
        def my_fn():
            ptx.ret()
        assert "my_fn" in repr(my_fn)


# ---------------------------------------------------------------------------
# Special registers: typed accessors and sreg widths
# ---------------------------------------------------------------------------

class TestSpecialRegisters:
    def test_accessor_names_and_types(self):
        expected = {
            "globaltimer": ("%globaltimer", u64),
            "globaltimer_lo": ("%globaltimer_lo", u32),
            "globaltimer_hi": ("%globaltimer_hi", u32),
            "clock64": ("%clock64", u64),
            "smid": ("%smid", u32),
            "nsmid": ("%nsmid", u32),
            "gridid": ("%gridid", u64),
            "dynamic_smem_size": ("%dynamic_smem_size", u32),
            "total_smem_size": ("%total_smem_size", u32),
        }
        for attr, (name, dtype) in expected.items():
            r = getattr(ptx.special, attr)()
            assert isinstance(r, Reg)
            assert r.name == name, attr
            assert r.dtype is dtype, attr

    def test_sreg_table_types(self):
        # The table covers the accessors' registers plus the lanemask,
        # cluster, envreg and pm families.
        assert ptx.sreg("%globaltimer").dtype is u64
        assert ptx.sreg("%globaltimer_lo").dtype is u32
        assert ptx.sreg("%clock64").dtype is u64
        assert ptx.sreg("%gridid").dtype is u64
        assert ptx.sreg("%smid").dtype is u32
        assert ptx.sreg("%nsmid").dtype is u32
        assert ptx.sreg("%dynamic_smem_size").dtype is u32
        assert ptx.sreg("%total_smem_size").dtype is u32
        assert ptx.sreg("%lanemask_eq").dtype is u32
        assert ptx.sreg("%cluster_ctarank").dtype is u32
        assert ptx.sreg("%cluster_ctaid.x").dtype is u32
        assert ptx.sreg("%envreg0").dtype is b32
        assert ptx.sreg("%envreg31").dtype is b32
        assert ptx.sreg("%pm3").dtype is u32
        assert ptx.sreg("%pm3_64").dtype is u64

    def test_sreg_explicit_dtype_overrides_table(self):
        assert ptx.sreg("%globaltimer", u32).dtype is u32
        assert ptx.sreg("%smid", u64).dtype is u64

    def test_sreg_unknown_name_keeps_u32(self):
        assert ptx.sreg("%nwarpid").dtype is u32
        assert ptx.sreg("%not_a_register").dtype is u32
        # Out-of-range / malformed family members are unknown too.
        assert ptx.sreg("%pm8").dtype is u32
        assert ptx.sreg("%pm9_64").dtype is u32
        assert ptx.sreg("%envreg").dtype is u32

    def test_mov_u64_from_globaltimer_validates_in_strict_mode(self):
        # Strict validation runs during the trace and raises on any
        # error-severity issue; a u64 read of the u64-typed timer must
        # emit clean mov.u64 PTX.
        @kernel(arch="sm_90", grid=(1, 1, 1), block=(32, 1, 1))
        def k():
            t = reg.scalar(u64)
            s = reg.scalar(u32)
            ptx.mov(u64, t, ptx.special.globaltimer())
            ptx.mov(u32, s, ptx.special.smid())
            ptx.ret()

        text = emit(k._trace())
        assert "\tmov.u64 %rd0, %globaltimer;" in text
        assert "\tmov.u32 %r0, %smid;" in text

    def test_roundtrip_uses_accessors(self):
        from pyptx.codegen import ptx_to_python

        src = """
.version 8.0
.target sm_90
.address_size 64
.visible .entry k() {
    .reg .u64 %rd<2>;
    .reg .u32 %r<2>;
    mov.u64 %rd1, %globaltimer;
    mov.u32 %r1, %smid;
    ret;
}
"""
        code = ptx_to_python(src, kernel_name="k")
        assert "ptx.special.globaltimer()" in code
        assert "ptx.special.smid()" in code


def _run_ptxas(text: str, arch: str):
    return subprocess.run(
        ["ptxas", f"-arch={arch}", "-o", "/dev/null", "-"],
        input=text.encode(), capture_output=True,
    )


@pytest.mark.skipif(
    shutil.which("ptxas") is None,
    reason="ptxas not available",
)
class TestSpecialRegistersPtxas:
    @pytest.mark.parametrize("arch", ["sm_90", "sm_120a"])
    def test_every_accessor_assembles(self, arch):
        @kernel(arch=arch, grid=(1, 1, 1), block=(32, 1, 1))
        def k():
            t64 = reg.scalar(u64)
            t32 = reg.scalar(u32)
            ptx.mov(u64, t64, ptx.special.globaltimer())
            ptx.mov(u64, t64, ptx.special.clock64())
            ptx.mov(u64, t64, ptx.special.gridid())
            ptx.mov(u32, t32, ptx.special.globaltimer_lo())
            ptx.mov(u32, t32, ptx.special.globaltimer_hi())
            ptx.mov(u32, t32, ptx.special.smid())
            ptx.mov(u32, t32, ptx.special.nsmid())
            ptx.mov(u32, t32, ptx.special.dynamic_smem_size())
            ptx.mov(u32, t32, ptx.special.total_smem_size())
            ptx.mov(u32, t32, ptx.special.clock())
            ptx.ret()

        p = _run_ptxas(emit(k._trace()), arch)
        assert p.returncode == 0, p.stderr.decode()

    @pytest.mark.parametrize("arch", ["sm_90", "sm_120a"])
    def test_sreg_families_assemble(self, arch):
        @kernel(arch=arch, grid=(1, 1, 1), block=(32, 1, 1))
        def k():
            t32 = reg.scalar(u32)
            t64 = reg.scalar(u64)
            tb32 = reg.scalar(b32)
            pflag = reg.scalar(pred)
            ptx.mov(u32, t32, ptx.sreg("%lanemask_eq"))
            ptx.mov(u32, t32, ptx.sreg("%cluster_ctarank"))
            ptx.mov(u32, t32, ptx.sreg("%cluster_ctaid.x"))
            ptx.mov(b32, tb32, ptx.sreg("%envreg0"))
            ptx.mov(u32, t32, ptx.sreg("%pm0"))
            ptx.mov(u64, t64, ptx.sreg("%pm3_64"))
            ptx.mov(pred, pflag, ptx.sreg("%is_explicit_cluster"))
            ptx.ret()

        p = _run_ptxas(emit(k._trace()), arch)
        assert p.returncode == 0, p.stderr.decode()
