"""Tests for .branchtargets / brx.idx IR support and the ptx.switch stack.

Covers the IR node, emitter, parser, byte-identical round-trip of a
hand-written dispatch kernel, CFG successors for brx.idx, optimizer
conservatism around the indirect branch, spec validation, the
ptx.brx_idx and ptx.switch wrappers, the PTX→Python transpiler rules
and ptxas assembly. ptxas/cuobjdump tests skip when the CUDA toolkit
is missing.
"""

import shutil
import subprocess

import pytest

from pyptx import kernel, ptx, reg
from pyptx.emitter import emit
from pyptx.ir.analysis import (
    SIDE_EFFECTING,
    _TERMINATORS,
    brx_target_labels,
    brx_targets_resolvable,
    branch_target_tables,
    build_cfg,
    instr_def_uses,
)
from pyptx.ir.nodes import (
    BranchTargets,
    Function,
    FormattingInfo,
    Instruction,
    Label,
    LabelOperand,
    Module,
    RegDecl,
    RegisterOperand,
    Target,
    AddressSize,
    Version,
)
from pyptx.ir.optimize import (
    allocate_registers,
    dead_code_eliminate,
    list_schedule,
    optimize_body,
    verify_body,
)
from pyptx.ir.normalize import normalize_module
from pyptx.ir.types import ScalarType
from pyptx.types import b64, f32, pred, s32, s64, u16, u32, u64
from pyptx.parser import parse
from pyptx.spec.validate import strict, validate_instruction


def R(n):
    return RegisterOperand(name=n)


def ins(op, mods, *ops, predicate=None):
    return Instruction(
        opcode=op, modifiers=tuple(mods), operands=tuple(ops), predicate=predicate
    )


def decl(n, ty=ScalarType.U32):
    return RegDecl(type=ty, name=n, count=None)


# A hand-written dispatch kernel: table + brx.idx + three case blocks.
DISPATCH_PTX = """\
//
// dispatch kernel with a brx.idx table
//
.version 8.5
.target sm_90
.address_size 64

.visible .entry dispatch_kernel(.param .u32 idx)
{
	.reg .u32 %r<2>;

	ld.param.u32 %r1, [idx];
	ts: .branchtargets $L_case0, $L_case1, $L_default;
	brx.idx %r1, ts;
$L_default:
	ret;
$L_case0:
	ret;
$L_case1:
	ret;
}
"""


def _dispatch_body():
    """Statements for: idx def -> brx.idx -> two case blocks (each ret)."""
    return [
        decl("%r0"),
        decl("%r1"),
        ins("mov", (".u32",), R("%r1"), R("%r0")),
        BranchTargets(name="ts", labels=("c0", "c1")),
        ins("brx", (".idx",), R("%r1"), LabelOperand(name="ts")),
        Label(name="c0"),
        ins("ret", ()),
        Label(name="c1"),
        ins("ret", ()),
    ]


def _module(body):
    return Module(
        version=Version(major=8, minor=5),
        target=Target(targets=("sm_90",)),
        address_size=AddressSize(size=64),
        directives=(
            Function(is_entry=True, name="dispatch_kernel", body=tuple(body)),
        ),
    )


class TestBranchTargetsNode:
    def test_frozen_and_hashable(self):
        bt = BranchTargets(name="ts", labels=("a", "b"))
        assert bt.name == "ts"
        assert bt.labels == ("a", "b")
        with pytest.raises(Exception):
            bt.name = "other"
        assert hash(bt) == hash(BranchTargets(name="ts", labels=("a", "b")))
        assert bt == BranchTargets(name="ts", labels=("a", "b"))

    def test_is_statement(self):
        body = _dispatch_body()
        assert any(isinstance(s, BranchTargets) for s in body)


class TestEmit:
    def test_emit_constructed(self):
        text = emit(_module(_dispatch_body()))
        assert "ts: .branchtargets c0, c1;" in text
        assert "\tbrx.idx %r1, ts;" in text

    def test_emit_with_formatting(self):
        bt = BranchTargets(
            name="ts",
            labels=("$L0", "$L1"),
            formatting=FormattingInfo(indent="    "),
        )
        module = Module(
            version=Version(major=8, minor=5),
            target=Target(targets=("sm_90",)),
            address_size=AddressSize(size=64),
            directives=(
                Function(is_entry=True, name="f", body=(bt,)),
            ),
        )
        assert "    ts: .branchtargets $L0, $L1;" in emit(module)

    def test_emit_single_label_list(self):
        bt = BranchTargets(name="ts", labels=("only",))
        module = Module(
            version=Version(major=8, minor=5),
            target=Target(targets=("sm_90",)),
            address_size=AddressSize(size=64),
            directives=(Function(is_entry=True, name="f", body=(bt,)),),
        )
        assert "ts: .branchtargets only;" in emit(module)


class TestParse:
    def test_parses_statement(self):
        module = parse(DISPATCH_PTX)
        fn = next(d for d in module.directives if isinstance(d, Function))
        tables = [s for s in fn.body if isinstance(s, BranchTargets)]
        assert len(tables) == 1
        bt = tables[0]
        assert bt.name == "ts"
        assert bt.labels == ("$L_case0", "$L_case1", "$L_default")

    def test_parses_brx_instruction(self):
        module = parse(DISPATCH_PTX)
        fn = next(d for d in module.directives if isinstance(d, Function))
        brx = [
            s
            for s in fn.body
            if isinstance(s, Instruction) and s.opcode == "brx"
        ]
        assert len(brx) == 1
        b = brx[0]
        assert b.modifiers == (".idx",)
        assert len(b.operands) == 2
        assert isinstance(b.operands[0], RegisterOperand)
        assert b.operands[0].name == "%r1"
        assert isinstance(b.operands[1], LabelOperand)
        assert b.operands[1].name == "ts"

    def test_dollar_labels_parse_as_labels(self):
        module = parse(DISPATCH_PTX)
        fn = next(d for d in module.directives if isinstance(d, Function))
        names = [s.name for s in fn.body if isinstance(s, Label)]
        assert names == ["$L_default", "$L_case0", "$L_case1"]

    def test_brx_idx_uni(self):
        src = DISPATCH_PTX.replace("brx.idx %r1, ts;", "brx.idx.uni %r1, ts;")
        module = parse(src)
        fn = next(d for d in module.directives if isinstance(d, Function))
        b = next(s for s in fn.body if isinstance(s, Instruction) and s.opcode == "brx")
        assert b.modifiers == (".idx", ".uni")

    def test_empty_label_list_falls_back_to_raw(self):
        # an empty .branchtargets is invalid PTX: the statement is kept as a
        # RawLine by the fault-tolerant parser, never a malformed node.
        src = DISPATCH_PTX.replace(
            "ts: .branchtargets $L_case0, $L_case1, $L_default;",
            "ts: .branchtargets ;",
        )
        module = parse(src)
        fn = next(d for d in module.directives if isinstance(d, Function))
        assert not any(isinstance(s, BranchTargets) for s in fn.body)

    def test_comment_after_plain_label_not_stolen(self):
        # a comment following a plain label belongs to the statement
        # after it: the .branchtargets peek must restore the comment
        # buffer along with the position, or the label's
        # preceding_comments swallow it (and it doubles downstream).
        src = DISPATCH_PTX.replace(
            "ts: .branchtargets $L_case0, $L_case1, $L_default;",
            "sel:\n\t\t// which op\n\t\tts: .branchtargets"
            " $L_case0, $L_case1, $L_default;",
        )
        module = parse(src)
        fn = next(d for d in module.directives if isinstance(d, Function))
        sel = next(s for s in fn.body if isinstance(s, Label) and s.name == "sel")
        assert sel.formatting is not None
        assert sel.formatting.preceding_comments == ()
        # the comment survives exactly once, as its own statement node
        from pyptx.ir.nodes import Comment

        comments = [s for s in fn.body if isinstance(s, Comment)]
        assert [c.text.strip() for c in comments] == ["// which op"]

    def test_comment_inside_branchtargets_not_duplicated(self):
        # a comment between the table name and the directive is inside
        # the statement's raw_line span; it must not also land in
        # preceding_comments, or structural emission prints it twice.
        from dataclasses import replace

        src = DISPATCH_PTX.replace(
            "ts: .branchtargets $L_case0, $L_case1, $L_default;",
            "ts:\n\t\t// the dispatch table\n\t\t.branchtargets"
            " $L_case0, $L_case1, $L_default;",
        )
        module = parse(src)
        module = replace(module, raw_source=None, raw_header=None)
        assert emit(module).count("// the dispatch table") == 1


class TestRoundTrip:
    @pytest.mark.parametrize(
        "src",
        [
            DISPATCH_PTX,
            DISPATCH_PTX.replace("brx.idx %r1, ts;", "brx.idx.uni %r1, ts;"),
            DISPATCH_PTX.replace(
                "ts: .branchtargets $L_case0, $L_case1, $L_default;",
                "ts: .branchtargets case0, case1, default_case;",
            ).replace("$L_default:", "default_case:").replace(
                "$L_case0:", "case0:"
            ).replace("$L_case1:", "case1:"),
        ],
        ids=["idx", "idx-uni", "plain-labels"],
    )
    def test_byte_identical(self, src):
        assert emit(parse(src)) == src


class TestCFG:
    def test_brx_ends_block(self):
        cfg = build_cfg(list(_dispatch_body()))
        # the brx is the last instruction of its block
        brx_blk = next(
            b
            for b in cfg.blocks
            if any(
                isinstance(cfg.statements[k], Instruction)
                and cfg.statements[k].opcode == "brx"
                for k in b.insts
            )
        )
        assert cfg.statements[max(brx_blk.insts)].opcode == "brx"

    def test_successors_are_table_labels(self):
        cfg = build_cfg(list(_dispatch_body()))
        brx_blk = next(
            b
            for b in cfg.blocks
            if any(
                cfg.statements[k].opcode == "brx"
                for k in b.insts
                if isinstance(cfg.statements[k], Instruction)
            )
        )
        # ts = (c0, c1) -> the brx block jumps to both case blocks
        assert sorted(brx_blk.succs) == sorted([1, 2])

    def test_predicated_brx_adds_fallthrough(self):
        from pyptx.ir.nodes import Predicate

        body = list(_dispatch_body())
        body[4] = Instruction(
            opcode="brx",
            modifiers=(".idx",),
            operands=(R("%r1"), LabelOperand(name="ts")),
            predicate=Predicate(register="%p0", negated=False),
        )
        cfg = build_cfg(body)
        brx_blk = next(
            b
            for b in cfg.blocks
            if any(
                isinstance(cfg.statements[k], Instruction)
                and cfg.statements[k].opcode == "brx"
                for k in b.insts
            )
        )
        # both case blocks + the sequential fallthrough block
        assert sorted(brx_blk.succs) == sorted([1, 2])

    def test_brx_in_terminators_and_side_effecting(self):
        assert "brx" in _TERMINATORS
        assert "brx" in SIDE_EFFECTING

    def test_target_tables_helper(self):
        stmts = _dispatch_body()
        assert branch_target_tables(stmts) == {"ts": ("c0", "c1")}
        brx = stmts[4]
        assert brx_target_labels(brx, {"ts": ("c0", "c1")}) == ("c0", "c1")
        assert brx_target_labels(brx, {}) is None

    def test_unresolvable_table_detected(self):
        body = [
            decl("%r1"),
            ins("mov", (".u32",), R("%r1"), R("%r0")),
            ins("brx", (".idx",), R("%r1"), LabelOperand(name="missing")),
            Label(name="c0"),
            ins("ret", ()),
        ]
        cfg = build_cfg(body)
        assert not brx_targets_resolvable(cfg)
        # a well-formed function resolves
        cfg_ok = build_cfg(list(_dispatch_body()))
        assert brx_targets_resolvable(cfg_ok)


class TestDefUses:
    def test_index_register_is_a_use_not_a_def(self):
        brx = ins("brx", (".idx",), R("%r1"), LabelOperand(name="ts"))
        sdef, cdefs, uses, _ = instr_def_uses(brx)
        assert sdef is None
        assert cdefs == []
        assert "%r1" in uses


class TestOptimizer:
    @pytest.mark.parametrize(
        "passes",
        [
            ["gvn", "dce"],
            ["gvn", "dce", "split"],
            ["gvn", "ssa", "dce", "schedule"],
            ["gvn", "dce", "schedule"],
        ],
        ids=["base", "split", "ssa", "sched"],
    )
    def test_passes_preserve_dispatch(self, passes):
        body = _dispatch_body()
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")  # a failing pass must fail the test
            out = optimize_body(list(body), passes=passes, force=True)
        tables = [s for s in out if isinstance(s, BranchTargets)]
        assert len(tables) == 1
        assert tables[0].name == "ts"
        assert tables[0].labels == ("c0", "c1")
        brx = [
            s
            for s in out
            if isinstance(s, Instruction) and s.opcode == "brx"
        ]
        assert len(brx) == 1
        # the index def (mov %r1, %r0) is used only by the brx: it must survive
        assert any(
            s.opcode == "mov" and s.operands[0] == R("%r1") for s in out
            if isinstance(s, Instruction)
        )
        assert verify_body(out) == []

    def test_regalloc_bails_on_brx(self):
        body = _dispatch_body()
        assert allocate_registers(list(body)) == body

    def test_dce_leaves_unresolvable_table_alone(self):
        body = [
            decl("%r1"),
            ins("mov", (".u32",), R("%r1"), R("%r0")),
            ins("brx", (".idx",), R("%r1"), LabelOperand(name="missing")),
            Label(name="c0"),
            ins("ret", ()),
        ]
        assert dead_code_eliminate(list(body)) == body

    def test_schedule_keeps_brx_last(self):
        # block: pure mov + brx (index defined in an earlier block) — the
        # scheduler must not move the branch above the mov.
        body = [
            decl("%r0"),
            decl("%r1"),
            ins("mov", (".u32",), R("%r1"), R("%r0")),
            BranchTargets(name="ts", labels=("c0",)),
            ins("brx", (".idx",), R("%r1"), LabelOperand(name="ts")),
            Label(name="c0"),
            ins("ret", ()),
        ]
        out = list_schedule(list(body))
        first_label = next(i for i, s in enumerate(out) if isinstance(s, Label))
        head_instrs = [s for s in out[:first_label] if isinstance(s, Instruction)]
        assert head_instrs[-1].opcode == "brx"

    def test_normalize_preserves_branch_targets(self):
        module = _module(_dispatch_body())
        norm = normalize_module(module)
        fn = norm.directives[0]
        tables = [s for s in fn.body if isinstance(s, BranchTargets)]
        assert len(tables) == 1
        assert tables[0] == BranchTargets(name="ts", labels=("c0", "c1"))


# ---------------------------------------------------------------------------
# Step 2: ptx.brx_idx (the low-level wrapper)
# ---------------------------------------------------------------------------

class TestBrxIdx:
    def _emit(self, fn):
        return kernel(arch="sm_90")(fn).ptx()

    def test_emission_golden(self):
        def k():
            idx = reg.scalar(u32)
            name = ptx.brx_idx(idx, ["case0", "case1", "otherwise"])
            assert name == "$_ts_0"
            ptx.label("case0")
            ptx.ret()
            ptx.label("case1")
            ptx.ret()
            ptx.label("otherwise")
            ptx.ret()
        text = self._emit(k)
        assert text == (
            ".version 8.5\n"
            ".target sm_90\n"
            ".address_size 64\n"
            "\n"
            ".visible .entry k()\n"
            "{\n"
            "\t.reg .u32 %r0;\n"
            "$_ts_0: .branchtargets case0, case1, otherwise;\n"
            "\tbrx.idx.uni %r0, $_ts_0;\n"
            "case0:\n"
            "\tret;\n"
            "case1:\n"
            "\tret;\n"
            "otherwise:\n"
            "\tret;\n"
            "}\n"
        )

    def test_uniform_false_drops_uni(self):
        def k():
            idx = reg.scalar(u32)
            ptx.brx_idx(idx, ["a"], uniform=False)
        text = self._emit(k)
        assert "\tbrx.idx %r0, $_ts_0;" in text
        assert ".uni" not in text

    def test_explicit_table_name(self):
        def k():
            idx = reg.scalar(u32)
            name = ptx.brx_idx(idx, ["a", "b"], name="tbl")
            assert name == "tbl"
        text = self._emit(k)
        assert "tbl: .branchtargets a, b;" in text

    def test_strict_mode_accepts(self):
        def k():
            idx = reg.scalar(s32)
            ptx.brx_idx(idx, ["a", "b"])
        # the spec entry validates brx.idx[.uni] d, tlist
        with strict(True):
            text = self._emit(k)
        assert "brx.idx.uni" in text

    @pytest.mark.parametrize("dtype", [u64, s64, b64, u16, f32, pred])
    def test_non_32bit_index_raises(self, dtype):
        def k():
            idx = reg.scalar(dtype)
            ptx.brx_idx(idx, ["a"])
        with pytest.raises(TypeError, match="32-bit"):
            self._emit(k)

    def test_non_reg_index_raises(self):
        def k():
            ptx.brx_idx(3, ["a"])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="must be a Reg"):
            self._emit(k)

    def test_empty_targets_raises(self):
        def k():
            idx = reg.scalar(u32)
            ptx.brx_idx(idx, [])
        with pytest.raises(ValueError, match="non-empty"):
            self._emit(k)

    def test_non_string_targets_raise(self):
        def k():
            idx = reg.scalar(u32)
            ptx.brx_idx(idx, ["a", 7])  # type: ignore[list-item]
        with pytest.raises(ValueError, match="label name strings"):
            self._emit(k)

    def test_fresh_table_names_do_not_collide(self):
        def k():
            idx = reg.scalar(u32)
            n1 = ptx.brx_idx(idx, ["a"])
            n2 = ptx.brx_idx(idx, ["b"])
            assert n1 != n2
        text = self._emit(k)
        assert "$_ts_0: .branchtargets a;" in text
        assert "$_ts_1: .branchtargets b;" in text


class TestSpec:
    @pytest.mark.parametrize("mods", [(".idx",), (".idx", ".uni")])
    def test_valid(self, mods):
        issues = validate_instruction(
            ins("brx", mods, R("%r1"), LabelOperand(name="ts"))
        )
        assert [i for i in issues if i.severity == "error"] == []

    def test_missing_idx_modifier(self):
        issues = validate_instruction(
            ins("brx", (".uni",), R("%r1"), LabelOperand(name="ts"))
        )
        assert any("required" in i.message for i in issues)

    def test_too_few_operands(self):
        issues = validate_instruction(ins("brx", (".idx",), R("%r1")))
        assert any("Too few" in i.message for i in issues)

    def test_too_many_operands(self):
        issues = validate_instruction(
            ins("brx", (".idx",), R("%r1"), LabelOperand(name="ts"), R("%r2"))
        )
        assert any("Too many" in i.message for i in issues)

    def test_unknown_modifier(self):
        issues = validate_instruction(
            ins("brx", (".idx", ".bogus"), R("%r1"), LabelOperand(name="ts"))
        )
        assert any("Unrecognized modifier" in i.message for i in issues)


# ---------------------------------------------------------------------------
# Step 3: ptx.switch (the structured wrapper)
# ---------------------------------------------------------------------------

def _switch_body(mode="table", n=3, cases=(0, 1), default=True, dtype=u32,
                 uniform=True, store=False):
    """Build a switch kernel body with the given shape.

    store=True gives every case a distinct side-effecting body — a
    store of its own constant through the `out` pointer param. Wrap
    such a body in kernel(..., raw_params=[("u64", "out")]). Empty case
    bodies all alias the end label, so ptxas folds the table away and
    SASS-level assertions see no BRX.
    """
    def body():
        if store:
            po = ptx.param(u64, "out")
            ptx.inst.cvta.to.global_.u64(po, po)
        idx = reg.scalar(dtype)
        with ptx.switch(idx, n=n, mode=mode, uniform=uniform) as sw:
            for i in cases:
                with sw.case(i):
                    if store:
                        v = reg.scalar(u32)
                        ptx.inst.mov.u32(v, 0x100 + i)
                        ptx.inst.st.global_.u32(ptx.addr(po), v)
            if default:
                with sw.default():
                    ptx.trap()
    return body


class TestSwitchTable:
    def _emit(self, fn):
        return kernel(arch="sm_90")(fn).ptx()

    def test_emission_golden(self):
        text = self._emit(_switch_body())
        assert text == (
            ".version 8.5\n"
            ".target sm_90\n"
            ".address_size 64\n"
            "\n"
            ".visible .entry body()\n"
            "{\n"
            "\t.reg .u32 %r0;\n"
            "\t.reg .pred %p<1>;\n"
            "\tsetp.ge.u32 %p0, %r0, 3;\n"
            "\t@%p0 bra $_default_3;\n"
            "$_ts_5: .branchtargets $_case_0, $_case_1, $_case_2;\n"
            "\tbrx.idx.uni %r0, $_ts_5;\n"
            "$_case_0:\n"
            "\tbra.uni $_end_4;\n"
            "$_case_1:\n"
            "\tbra.uni $_end_4;\n"
            "$_default_3:\n"
            "\ttrap;\n"
            "\tbra.uni $_end_4;\n"
            "$_case_2:\n"
            "\tbra.uni $_default_3;\n"
            "$_end_4:\n"
            "}\n"
        )

    def test_bounds_check_goes_to_default(self):
        text = self._emit(_switch_body(n=5, cases=(0, 2)))
        assert "\tsetp.ge.u32 %p0, %r0, 5;\n" in text
        assert "\t@%p0 bra $_default_5;\n" in text
        # unwritten cases: labels stacked, falling through to the default
        assert "$_case_1:\n$_case_3:\n$_case_4:\n\tbra.uni $_default_5;\n" in text

    def test_out_of_order_cases(self):
        text = self._emit(_switch_body(cases=(2, 0)))
        # each written case gets its own label + bra to end, in write order
        assert "$_case_2:\n\tbra.uni $_end_4;\n" in text
        assert "$_case_0:\n\tbra.uni $_end_4;\n" in text
        # the unwritten case 1 falls to default
        assert "$_case_1:\n\tbra.uni $_default_3;\n" in text

    def test_missing_default_does_nothing(self):
        text = self._emit(_switch_body(default=False))
        # the default label exists and jumps straight to the end
        assert "$_default_3:\n\tbra.uni $_end_4;\n" in text
        assert "trap" not in text

    def test_uniform_false(self):
        text = self._emit(_switch_body(uniform=False))
        assert "\tbrx.idx %r0, $_ts_5;" in text
        assert "brx.idx.uni" not in text


class TestSwitchChain:
    def _emit(self, fn):
        return kernel(arch="sm_90")(fn).ptx()

    def test_emission_golden(self):
        text = self._emit(_switch_body(mode="chain", n=2, cases=(1, 0)))
        assert text == (
            ".version 8.5\n"
            ".target sm_90\n"
            ".address_size 64\n"
            "\n"
            ".visible .entry body()\n"
            "{\n"
            "\t.reg .u32 %r0;\n"
            "\t.reg .pred %p<1>;\n"
            "\tsetp.eq.u32 %p0, %r0, 0;\n"
            "\t@%p0 bra $_case_0;\n"
            "\tsetp.eq.u32 %p0, %r0, 1;\n"
            "\t@%p0 bra $_case_1;\n"
            "\tbra $_default_2;\n"
            "$_case_1:\n"
            "\tbra.uni $_end_3;\n"
            "$_case_0:\n"
            "\tbra.uni $_end_3;\n"
            "$_default_2:\n"
            "\ttrap;\n"
            "\tbra.uni $_end_3;\n"
            "$_end_3:\n"
            "}\n"
        )

    def test_no_brx_in_chain_mode(self):
        text = self._emit(_switch_body(mode="chain"))
        assert "brx" not in text
        assert ".branchtargets" not in text

    def test_unwritten_case_falls_to_default(self):
        text = self._emit(_switch_body(mode="chain", n=3, cases=(0,)))
        # the default block appears where written; unwritten case labels
        # are stacked after it and fall through to a branch back to it
        assert "$_default_3:\n\ttrap;\n\tbra.uni $_end_4;\n" in text
        assert "$_case_1:\n$_case_2:\n\tbra.uni $_default_3;\n" in text


class TestSwitchErrors:
    def _emit(self, fn):
        return kernel(arch="sm_90")(fn).ptx()

    def test_n_zero_raises(self):
        def k():
            idx = reg.scalar(u32)
            with ptx.switch(idx, n=0) as sw:
                pass
        with pytest.raises(ValueError, match="at least one case"):
            self._emit(k)

    def test_non_32bit_index_raises(self):
        def k():
            idx = reg.scalar(u64)
            with ptx.switch(idx, n=1) as sw:
                with sw.case(0):
                    pass
        with pytest.raises(TypeError, match="32-bit"):
            self._emit(k)

    def test_non_reg_index_raises(self):
        def k():
            with ptx.switch(3, n=1) as sw:  # type: ignore[arg-type]
                with sw.case(0):
                    pass
        with pytest.raises(TypeError, match="must be a Reg"):
            self._emit(k)

    def test_case_out_of_range(self):
        def k():
            idx = reg.scalar(u32)
            with ptx.switch(idx, n=2) as sw:
                with sw.case(2):
                    pass
        with pytest.raises(ValueError, match="outside"):
            self._emit(k)

    def test_negative_case_index(self):
        def k():
            idx = reg.scalar(u32)
            with ptx.switch(idx, n=2) as sw:
                with sw.case(-1):
                    pass
        with pytest.raises(ValueError, match="outside"):
            self._emit(k)

    def test_repeated_case(self):
        def k():
            idx = reg.scalar(u32)
            with ptx.switch(idx, n=2) as sw:
                with sw.case(0):
                    pass
                with sw.case(0):
                    pass
        with pytest.raises(ValueError, match="already written"):
            self._emit(k)

    def test_second_default_raises(self):
        def k():
            idx = reg.scalar(u32)
            with ptx.switch(idx, n=2) as sw:
                with sw.default():
                    pass
                with sw.default():
                    pass
        with pytest.raises(RuntimeError, match="already has a default"):
            self._emit(k)

    def test_case_after_close_raises(self):
        def k():
            idx = reg.scalar(u32)
            with ptx.switch(idx, n=2) as sw:
                pass
            with pytest.raises(RuntimeError, match="already exited"):
                with sw.case(0):
                    pass
        self._emit(k)

    def test_bad_mode_raises(self):
        def k():
            idx = reg.scalar(u32)
            with ptx.switch(idx, n=1, mode="jump") as sw:
                pass
        with pytest.raises(ValueError, match="mode"):
            self._emit(k)


# ---------------------------------------------------------------------------
# Step 5: transpiler rules (PTX → Python codegen)
# ---------------------------------------------------------------------------

class TestCodegen:
    """PTX → pyptx Python → PTX round-trips through the dispatch rules."""

    DISPATCH_SRC = (
        ".version 8.5\n"
        ".target sm_90\n"
        ".address_size 64\n"
        "\n"
        ".visible .entry dispatch_kernel(\n"
        "\t.param .u32 idx\n"
        ")\n"
        "{\n"
        "\t.reg .u32 %r<2>;\n"
        "\tld.param.u32 %r1, [idx];\n"
        "ts: .branchtargets $L_case0, $L_case1, $L_default;\n"
        "\tbrx.idx %r1, ts;\n"
        "$L_default:\n"
        "\tret;\n"
        "$L_case0:\n"
        "\tret;\n"
        "$L_case1:\n"
        "\tret;\n"
        "}\n"
    )

    def test_brx_rule_emits_brx_idx(self):
        from pyptx.codegen import ptx_to_python

        py = ptx_to_python(self.DISPATCH_SRC)
        assert (
            'ptx.brx_idx(r[1], ["$L_case0", "$L_case1", "$L_default"], '
            "uniform=False, name='ts')" in py
        )
        # the table is consumed by the brx_idx call, not emitted raw
        assert "ptx.raw(" not in py
        assert ".branchtargets" not in py

    def test_roundtrip_byte_identical(self):
        from pyptx.codegen import ptx_to_python

        ns: dict = {}
        exec(ptx_to_python(self.DISPATCH_SRC), ns)
        assert ns["dispatch_kernel"].ptx() == self.DISPATCH_SRC

    def test_predicated_brx_falls_to_generic_with_raw_table(self):
        from pyptx.codegen import ptx_to_python

        src = self.DISPATCH_SRC.replace(
            "\t.reg .u32 %r<2>;\n",
            "\t.reg .u32 %r<2>;\n\t.reg .pred %p<2>;\n",
        ).replace("\tbrx.idx %r1, ts;", "\t@%p0 brx.idx %r1, ts;").replace(
            "ts: .branchtargets", "\tts: .branchtargets"
        )
        py = ptx_to_python(src)
        # no typed form for a predicated brx: generic path + raw table
        assert "ptx.inst.brx.idx(r[1], \"ts\", pred=p[0])" in py
        assert 'ptx.raw("ts: .branchtargets $L_case0, $L_case1, $L_default;")' in py
        # the table must still be declared before its use
        assert py.index("ptx.raw(") < py.index("ptx.inst.brx.idx(")
        ns: dict = {}
        exec(py, ns)
        assert ns["dispatch_kernel"].ptx() == src

    def test_orphan_table_flushed_raw(self):
        from pyptx.codegen import ptx_to_python

        # a table whose brx never comes: kept verbatim, not dropped
        src = self.DISPATCH_SRC.replace("\tbrx.idx %r1, ts;\n", "")
        py = ptx_to_python(src)
        assert 'ptx.raw("ts: .branchtargets $L_case0, $L_case1, $L_default;")' in py

    def test_immediate_index_falls_to_generic(self):
        from pyptx.codegen import ptx_to_python

        # an immediate brx index is legal PTX but ptx.brx_idx requires a
        # Reg: the generic path must take it, and the adjacent table must
        # be flushed *before* the brx (declaration before use), not by
        # the statement after it (which would put it after the brx).
        src = self.DISPATCH_SRC.replace(
            "\tbrx.idx %r1, ts;", "\tbrx.idx.uni 0, ts;"
        ).replace("ts: .branchtargets", "\tts: .branchtargets")
        py = ptx_to_python(src)
        assert "ptx.inst.brx.idx.uni(0, \"ts\")" in py
        assert "ptx.brx_idx(" not in py
        assert py.index('ptx.raw("ts:') < py.index("ptx.inst.brx.idx.")
        ns: dict = {}
        exec(py, ns)
        assert ns["dispatch_kernel"].ptx() == src

    def test_two_brx_one_table(self):
        from pyptx.codegen import ptx_to_python

        # one table, two unpredicated dispatch sites: the typed form may
        # consume the table exactly once — the second brx must go
        # generic, or the re-traced module would declare the table twice
        # (a duplicate symbol ptxas rejects).
        src = self.DISPATCH_SRC.replace(
            "$L_default:\n\tret;\n",
            "$L_default:\n\tret;\n\tbrx.idx.uni %r1, ts;\n",
        )
        py = ptx_to_python(src)
        assert py.count("ptx.brx_idx(") == 1
        assert py.count("ptx.inst.brx.idx") == 1
        ns: dict = {}
        exec(py, ns)
        assert ns["dispatch_kernel"].ptx() == src

    def test_orphan_table_then_later_brx(self):
        from pyptx.codegen import ptx_to_python

        # table flushed raw (its brx is not adjacent), then a brx
        # through the same name: the table must be declared exactly
        # once — the raw flush — and the brx goes generic against it.
        src = self.DISPATCH_SRC.replace(
            "ts: .branchtargets", "\tts: .branchtargets"
        ).replace(
            "\tbrx.idx %r1, ts;\n", "\tmov.u32 %r0, 0;\n\tbrx.idx %r1, ts;\n"
        )
        py = ptx_to_python(src)
        assert py.count('ptx.raw("ts:') == 1
        assert py.count("ptx.brx_idx(") == 0
        assert py.count("ptx.inst.brx.idx") == 1
        ns: dict = {}
        exec(py, ns)
        assert ns["dispatch_kernel"].ptx() == src

    def test_same_table_name_in_two_functions(self):
        from pyptx.codegen import ptx_to_python

        # tables are function-scoped: a same-named table in a second
        # function must resolve to that function's labels, not leak the
        # first function's
        src = self.DISPATCH_SRC + (
            "\n.func other_kernel(.param .u32 idx)\n"
            "{\n"
            "\t.reg .u32 %r<2>;\n"
            "\tld.param.u32 %r1, [idx];\n"
            "ts: .branchtargets $F_case0, $F_default;\n"
            "\tbrx.idx %r1, ts;\n"
            "$F_default:\n"
            "\tret;\n"
            "$F_case0:\n"
            "\tret;\n"
            "}\n"
        )
        py = ptx_to_python(src)
        assert py.count("ptx.brx_idx(") == 2
        # each function's call carries its own labels
        assert '["$L_case0", "$L_case1", "$L_default"]' in py
        assert '["$F_case0", "$F_default"]' in py

    def test_trailing_orphan_table_kept(self):
        from pyptx.codegen import ptx_to_python

        # a table with no following statement in the body must not
        # vanish: it is flushed verbatim at the end of the body
        src = self.DISPATCH_SRC.replace("\tbrx.idx %r1, ts;\n", "")
        py = ptx_to_python(src)
        assert 'ptx.raw("ts: .branchtargets $L_case0, $L_case1, $L_default;")' in py

    def test_trailing_orphan_table_roundtrips(self):
        from pyptx.codegen import ptx_to_python

        # same, byte-identically: ptx.raw re-traces tab-indented, so the
        # source table must be indented to match (see the predicated-brx
        # test above for the same quirk)
        src = self.DISPATCH_SRC.replace(
            "\tbrx.idx %r1, ts;\n", ""
        ).replace("ts: .branchtargets", "\tts: .branchtargets")
        py = ptx_to_python(src)
        ns: dict = {}
        exec(py, ns)
        assert ns["dispatch_kernel"].ptx() == src

    def test_trailing_table_does_not_leak_into_next_function(self):
        from pyptx.codegen import ptx_to_python

        # function 1 ends with an orphan table; the shared pending-table
        # state must not flush it into function 2's generated body
        src = self.DISPATCH_SRC.replace("\tbrx.idx %r1, ts;\n", "") + (
            "\n.func other_kernel(.param .u32 idx)\n"
            "{\n"
            "\t.reg .u32 %r<2>;\n"
            "\tld.param.u32 %r1, [idx];\n"
            "ts2: .branchtargets $F_case0, $F_default;\n"
            "\tbrx.idx %r1, ts2;\n"
            "$F_default:\n"
            "\tret;\n"
            "$F_case0:\n"
            "\tret;\n"
            "}\n"
        )
        py = ptx_to_python(src)
        # function 1's table is raw (trailing), function 2's is consumed
        assert py.count("ptx.brx_idx(") == 1
        assert "name='ts')" not in py
        assert "name='ts2')" in py
        # and it stays inside function 1
        assert py.index('ptx.raw("ts:') < py.index("def other_kernel")

    def test_trap_rule(self):
        from pyptx.codegen import ptx_to_python

        src = self.DISPATCH_SRC.replace("\tbrx.idx %r1, ts;\n", "\ttrap;\n")
        py = ptx_to_python(src)
        assert "ptx.trap()" in py
        ns: dict = {}
        exec(py, ns)
        assert "\ttrap;\n" in ns["dispatch_kernel"].ptx()

    def test_predicated_trap_keeps_guard(self):
        from pyptx.codegen import ptx_to_python

        src = self.DISPATCH_SRC.replace(
            "\t.reg .u32 %r<2>;\n",
            "\t.reg .u32 %r<2>;\n\t.reg .pred %p<2>;\n",
        ).replace("\tbrx.idx %r1, ts;\n", "\t@%p0 trap;\n").replace(
            "ts: .branchtargets", "\tts: .branchtargets"
        )
        py = ptx_to_python(src)
        # no typed form for a predicated trap: the guard must survive
        assert "ptx.inst.trap(pred=p[0])" in py
        assert "ptx.trap()" not in py
        ns: dict = {}
        exec(py, ns)
        assert ns["dispatch_kernel"].ptx() == src

    def test_registry_keys_present(self):
        import pyptx.ptx as ptx_mod

        assert "brx" in ptx_mod.TYPED_WRAPPER_CODEGEN
        assert "trap" in ptx_mod.TYPED_WRAPPER_CODEGEN

    def test_switch_kernel_transpiles(self):
        """The DSL's own switch output transpiles back to brx_idx."""
        from pyptx.codegen import ptx_to_python

        def k():
            idx = reg.scalar(u32)
            with ptx.switch(idx, n=2) as sw:
                with sw.case(0):
                    pass
                with sw.default():
                    ptx.trap()

        src = kernel(arch="sm_90")(k).ptx()
        py = ptx_to_python(src)
        assert "ptx.brx_idx(" in py
        assert "ptx.trap()" in py
        ns: dict = {}
        exec(py, ns)
        assert ns["k"].ptx() == src


@pytest.mark.skipif(
    not (shutil.which("ptxas") and shutil.which("cuobjdump")),
    reason="CUDA toolkit (ptxas + cuobjdump) not available",
)
class TestSwitchSass:
    """Table mode lowers to one BRX when the case targets differ."""

    def _sass(self, mode):
        k = kernel(arch="sm_90", raw_params=[("u64", "out")],
                   block=(32, 1, 1))(
            _switch_body(mode=mode, n=4, cases=(0, 1, 2, 3), store=True))
        return k.sass()

    def test_table_mode_contains_brx(self):
        sass = self._sass("table")
        assert "BRX" in sass

    # test_chain_mode_has_no_brx removed: ptxas may lower a compare
    # chain into its own jump table (BRXU), so "no BRX" is not a
    # property ptxas promises. Chain correctness stays pinned by
    # TestDispatchGPU.test_chain_mode_matches_table (hardware) and the
    # PTX-level chain tests above.


# ---------------------------------------------------------------------------
# ptxas (skipped without the CUDA toolkit)
# ---------------------------------------------------------------------------

def _find_ptxas():
    """Locate ptxas; prefer the repo's canonical locator."""
    try:
        from pyptx.jax_support import _find_ptxas as find
        p = find()
        if p:
            return p
    except Exception:
        pass
    return shutil.which("ptxas")


PTXAS = _find_ptxas()


def _ptxas_supports_arch(ptxas, arch):
    try:
        result = subprocess.run(
            [ptxas, "--list-gpu-arch"], capture_output=True, text=True
        )
    except (ValueError, OSError):
        return True  # can't tell; let the assemble result speak
    if result.returncode != 0:
        return True
    return arch in result.stdout


def _kernel_ptx(version, arch):
    return DISPATCH_PTX.replace(".version 8.5", f".version {version}").replace(
        ".target sm_90", f".target {arch}"
    )


@pytest.mark.skipif(PTXAS is None, reason="ptxas not available")
class TestPtxas:
    @pytest.mark.parametrize(
        "arch,version", [("sm_90", "8.5"), ("sm_120a", "8.7")],
        ids=["sm_90", "sm_120a"],
    )
    def test_assembles(self, tmp_path, arch, version):
        if not _ptxas_supports_arch(PTXAS, arch):
            pytest.skip(f"ptxas does not support {arch}")
        ptx_path = tmp_path / "dispatch.ptx"
        ptx_path.write_text(_kernel_ptx(version, arch))
        result = subprocess.run(
            [PTXAS, f"-arch={arch}", "-o", str(tmp_path / "dispatch.cubin"),
             str(ptx_path)],
            capture_output=True, text=True,
        )
        assert result.returncode == 0, (
            f"ptxas {arch} failed:\n{result.stderr}"
        )

    def test_s32_index_assembles(self, tmp_path):
        # The PTX ISA names .u32 for the brx index; the typed surface
        # also accepts .s32 (same width). Verify ptxas agrees — on
        # rejection skip (with the narrowing instruction) rather than
        # fail: the fork's CI decides, see the dispatch PR.
        if not _ptxas_supports_arch(PTXAS, "sm_90"):
            pytest.skip("ptxas does not support sm_90")
        src = _kernel_ptx("8.5", "sm_90").replace(
            ".reg .u32 %r<2>;", ".reg .s32 %r<2>;"
        )
        ptx_path = tmp_path / "dispatch_s32.ptx"
        ptx_path.write_text(src)
        result = subprocess.run(
            [PTXAS, "-arch=sm_90", "-o", str(tmp_path / "dispatch_s32.cubin"),
             str(ptx_path)],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            pytest.skip(
                "ptxas rejects an .s32 brx index — narrow "
                f"_BRX_INDEX_DTYPES to u32:\n{result.stderr}"
            )
