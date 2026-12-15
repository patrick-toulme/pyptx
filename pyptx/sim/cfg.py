"""Control-flow blocks and immediate post-dominators for the simulator.

The warp-token engine needs one piece of CFG analysis: for the block that
ends in a divergent branch, the *immediate post-dominator* — the first
instruction every outgoing path is guaranteed to reach — is where the forked
tokens reconverge.  This is computed as dominators on the reversed graph
with a virtual EXIT node, using the classic iterative set algorithm.  Block
counts in kernel PTX are small, so clarity beats asymptotics here.
"""

from __future__ import annotations

from dataclasses import dataclass

from pyptx.ir.nodes import Instruction, LabelOperand

# Opcodes that end a basic block.  `brx` (indirect branch) has no static
# target: treat it as an exit edge so block boundaries are still correct.
_BLOCK_ENDERS = {"bra", "ret", "exit", "brx"}


@dataclass(frozen=True)
class BlockInfo:
    start: int  # first instruction index, inclusive
    end: int  # one past the last instruction index
    succs: tuple[int, ...]  # successor block indices


def build_blocks(instrs: list[Instruction], labels: dict[str, int]) -> list[BlockInfo]:
    """Slice a flat instruction list into basic blocks with successor edges.

    A branch to a label at the very end of the function (no ``ret`` after
    it) is an edge to the virtual EXIT node, matching implicit-return
    semantics.
    """
    n = len(instrs)
    if n == 0:
        return []

    leaders = {0}
    for i, ins in enumerate(instrs):
        if ins.opcode in _BLOCK_ENDERS and i + 1 < n:
            leaders.add(i + 1)
        if ins.opcode == "bra":
            for op in ins.operands:
                if isinstance(op, LabelOperand):
                    if op.name not in labels:
                        raise ValueError(f"branch to unknown label {op.name!r}")
                    leaders.add(labels[op.name])
    starts = sorted(l for l in leaders if l < n)

    block_of: dict[int, int] = {s: j for j, s in enumerate(starts)}

    def succ_pcs(ins: Instruction, i: int) -> list[int]:
        if ins.opcode == "ret" or ins.opcode == "exit" or ins.opcode == "brx":
            return []  # EXIT
        if ins.opcode == "bra":
            pcs = []
            for op in ins.operands:
                if isinstance(op, LabelOperand):
                    pcs.append(labels.get(op.name, n))
            if ins.predicate is not None and i + 1 < n:
                pcs.append(i + 1)  # predicate-false lanes fall through
            elif ins.predicate is None and not pcs:
                raise ValueError(f"bra without target at pc {i}")
            return pcs
        # any other instruction that happens to end a block falls through
        return [i + 1] if i + 1 < n else []

    blocks: list[BlockInfo] = []
    for j, start in enumerate(starts):
        end = starts[j + 1] if j + 1 < len(starts) else n
        last = instrs[end - 1]
        if last.opcode in _BLOCK_ENDERS:
            pcs = succ_pcs(last, end - 1)
        else:
            pcs = [end] if end < n else []
        succs = tuple(sorted({block_of.get(p, len(starts)) for p in pcs}))
        blocks.append(BlockInfo(start=start, end=end, succs=succs))
    return blocks


def compute_ipdoms(blocks: list[BlockInfo]) -> list[int | None]:
    """Immediate post-dominator per block, or None when no path to EXIT.

    Returns the *start pc* of the ipdom block, or None for blocks with no
    post-dominator (infinite loop) — the engine refuses to fork there.
    """
    n = len(blocks)
    EXIT = n

    def normalize(s: int) -> int:
        return s if s < n else EXIT

    dom: list[set[int]] = [set(range(n + 1)) for _ in range(n + 1)]
    dom[EXIT] = {EXIT}

    changed = True
    while changed:
        changed = False
        for b in range(n - 1, -1, -1):
            succs = [normalize(s) for s in blocks[b].succs] or [EXIT]
            inter: set[int] | None = None
            for s in succs:
                inter = set(dom[s]) if inter is None else (inter & dom[s])
            new = {b} | (inter or {EXIT})
            if new != dom[b]:
                dom[b] = new
                changed = True

    result: list[int | None] = []
    for b in range(n):
        strict = dom[b] - {b}
        pick: int | None = None
        for c in strict:
            # c is the immediate post-dominator iff every other strict
            # post-dominator dominates c.
            if all(c2 == c or c2 in dom[c] for c2 in strict):
                pick = c
                break
        result.append(None if pick is None
                      else n if pick == EXIT
                      else blocks[pick].start)
    return result
