"""The warp-token execution engine.

One Engine runs one kernel launch: it iterates CTAs (x-fastest, matching
CUDA linearization), and inside each CTA round-robins over warps.  Each warp
holds a LIFO stack of Token objects; the top token executes one instruction
at a time, so warps interleave deterministically.

Control flow:

* a divergent ``bra`` pops the token, creates a ForkEntry at the block's
  immediate post-dominator, and pushes child tokens (one per side).  A child
  that *starts* at the rendezvous is absorbed immediately.
* any token whose pc reaches its innermost fork's rendezvous is absorbed
  into that fork; when the last expected lane arrives, a fresh token with
  the full pre-branch mask resumes there.
* ``call`` pushes per-lane Frames and a return record on the token;
  ``ret`` pops them and writes the caller's return registers.

Barriers block whole warps; released warps resume on the next scheduler
pass.  If no warp can make progress while one is blocked, the launch
deadlocked and we say so loudly.
"""

from __future__ import annotations

import itertools
import random
import re
from dataclasses import dataclass, field

from pyptx.ir.nodes import (
    AddressOperand,
    ImmediateOperand,
    LabelOperand,
    ParenthesizedOperand,
    RegisterOperand,
)
from pyptx.sim.errors import (
    DivergentBarrierError,
    DivergentReturnError,
    ReadBeforeWriteError,
    SimDeadlockError,
    SimError,
    UnsupportedPTXError,
)
from pyptx.sim.ops import HANDLERS, LATER_TIERS
from pyptx.sim.program import Program, type_size
from pyptx.sim.state import (
    PARAM_BASE,
    BarrierState,
    CTAState,
    Frame,
    Mbarrier,
    Memory,
    MemoryError_,
    TmaDescriptor,
    Token,
    Warp,
)

_SPECIAL_SUBSTR = ("tid", "ctaid", "ntid", "nctaid", "laneid", "clock",
                   "smid", "warpid", "lanemask", "gridid", "envreg")
_CONTROL_OPS = {"bra", "call"}
_U64_MASK = (1 << 64) - 1


def _lanes(mask: int):
    for lane in range(32):
        if (mask >> lane) & 1:
            yield lane


@dataclass
class SimResult:
    """Post-run state: final buffer contents (bytes) and their addresses."""

    buffers: dict[str, bytes] = field(default_factory=dict)
    buffer_addrs: dict[str, int] = field(default_factory=dict)
    steps: int = 0

    @property
    def outputs(self) -> dict[str, bytes]:
        return self.buffers


class Engine:
    def __init__(
        self,
        program: Program,
        entry: str | None = None,
        grid: tuple[int, int, int] = (1, 1, 1),
        block: tuple[int, int, int] = (1, 1, 1),
        *,
        params: dict | None = None,
        buffers: dict | None = None,
        dyn_smem: int = 0,
        max_steps: int | None = None,
        chaos: int | None = None,
        strict_async: bool = True,
        tma_descriptors: dict | None = None,
    ) -> None:
        self.program = program
        self.entry_fn = program.entry(entry)
        self.grid = tuple(int(g) for g in grid)
        self.block = tuple(int(b) for b in block)
        self.dyn_smem = int(dyn_smem)
        self.max_steps = max_steps
        # chaos mode: seeded-random warp/CTA scheduling to expose missing
        # synchronisation (same input + same seed => same run; varying the
        # seed must not vary the result of a correct kernel)
        self.chaos = chaos
        self.strict_async = strict_async
        self._chaos_rng = random.Random(chaos) if chaos is not None else None
        # TMA descriptors keyed by the pointer value the kernel sees in its
        # <name>_tma_desc param (host glue registers these before run()).
        self.tma_descriptors: dict[int, TmaDescriptor] = dict(tma_descriptors or {})
        self.mem = Memory()
        self.buffer_addrs: dict[str, int] = {}
        self.global_addrs: dict[str, int] = {}
        self.shared_addrs: dict[str, int] = {}
        self.dyn_smem_base = 0
        self._buffers_in: dict[str, bytes] = {}
        self._params_in: dict[str, object] = {}
        self._clock = 0
        self._steps = 0
        self.cta_id = (0, 0, 0)
        self.cta = None  # type: ignore[assignment]
        self._normalize_io(params or {}, buffers or {})

    # -- launch setup -------------------------------------------------------

    def _normalize_io(self, params: dict, buffers: dict) -> None:
        fn = self.entry_fn

        def resolve(k, kind: str) -> str:
            if isinstance(k, int):
                if not 0 <= k < len(fn.params):
                    raise SimError(
                        f"param index {k} out of range "
                        f"({len(fn.params)} params on {fn.name!r})"
                    )
                return fn.params[k].name
            if k not in fn.param_offsets:
                raise SimError(f"no kernel parameter {k!r} for a {kind}")
            return k

        for k, v in buffers.items():
            self._buffers_in[resolve(k, "buffer")] = bytes(v)
        for k, v in params.items():
            self._params_in[resolve(k, "scalar param")] = v

    def _setup(self) -> None:
        """Allocate global/param space once for the whole launch."""
        fn = self.entry_fn
        total = max((off + size for off, size in fn.param_offsets.values()), default=0)
        pbase = self.mem.allocate("param", total, 8) if total else PARAM_BASE
        for pname, (off, size) in fn.param_offsets.items():
            addr = pbase + off
            if pname in self._buffers_in:
                if size != 8:
                    raise SimError(
                        f"buffer passed for param {pname!r} but it is not a "
                        f"64-bit pointer parameter"
                    )
                data = self._buffers_in[pname]
                buf_addr = self.mem.allocate("global", len(data), 256)
                self.mem.write_bytes(buf_addr, data, "global")
                self.buffer_addrs[pname] = buf_addr
                self.mem.write(addr, 8, buf_addr, "param")
            elif pname in self._params_in:
                v = self._params_in[pname]
                if isinstance(v, (bytes, bytearray)):
                    if len(v) != size:
                        raise SimError(
                            f"param {pname!r}: {len(v)} bytes but its type "
                            f"is {size} bytes wide"
                        )
                    self.mem.write_bytes(addr, bytes(v), "param")
                else:
                    self.mem.write_bytes(addr, self._pack_param(pname, v), "param")
            # else: zero-filled (uninitialized parameter)
        for name, (size, align) in self.program.global_vars.items():
            self.global_addrs[name] = self.mem.allocate("global", size, align)
        # TMA descriptors whose tensor lives in a buffer param: patch the
        # base now that the buffers have arena addresses.
        for desc in self.tma_descriptors.values():
            if desc.base_buffer is not None:
                if desc.base_buffer not in self.buffer_addrs:
                    raise SimError(
                        f"TMA descriptor base buffer {desc.base_buffer!r} "
                        f"is not a pointer parameter of the entry"
                    )
                desc.base = self.buffer_addrs[desc.base_buffer]

    def _pack_param(self, name: str, value) -> bytes:
        fn = self.entry_fn
        p = next((p for p in fn.params if p.name == name), None)
        if p is None:
            raise SimError(f"no parameter {name!r}")
        size = 8 if p.ptr_state_space is not None else type_size(p.type)
        tname = p.type.value
        import struct as _s
        if tname.startswith("f"):
            return _s.pack("<d" if size == 8 else "<e" if size == 2 else "<f", float(value))
        signed = tname.startswith("s")
        return int(value).to_bytes(size, "little", signed=signed)

    # -- main loop ----------------------------------------------------------

    def run(self) -> SimResult:
        self._setup()
        gx, gy, gz = self.grid
        ctas = [(x, y, z) for z in range(gz) for y in range(gy)
                for x in range(gx)]
        if self._chaos_rng is not None:
            # CTAs are independent; visit them in seeded-random order too
            self._chaos_rng.shuffle(ctas)
        for ctaid in ctas:
            self._run_cta(ctaid)
        buffers = {
            name: self.mem.read_bytes(addr, len(self._buffers_in[name]), "global")
            for name, addr in self.buffer_addrs.items()
        }
        return SimResult(buffers=buffers, buffer_addrs=dict(self.buffer_addrs),
                         steps=self._steps)

    def _run_cta(self, ctaid: tuple[int, int, int]) -> None:
        self.cta_id = ctaid
        self.mem.reset("shared")
        self.mem.reset("local")
        self.shared_addrs = {}
        for name, (size, align) in self.program.module_shared_vars.items():
            self.shared_addrs[name] = self.mem.allocate("shared", size, align)
        for fn in self.program.functions.values():
            for name, (size, align) in fn.shared_vars.items():
                self.shared_addrs[name] = self.mem.allocate("shared", size, align)
        if self.dyn_smem:
            # 1024B base alignment so dynamic GMMA tiles (which sub-allocate
            # swizzle-atom-aligned offsets) are atom-aligned in absolute
            # shared-window terms too.
            self.dyn_smem_base = self.mem.allocate("shared", self.dyn_smem,
                                                   1024)
        nthreads = self.block[0] * self.block[1] * self.block[2]
        nwarps = (nthreads + 31) // 32
        warps = [Warp(w) for w in range(nwarps)]
        for w in warps:
            # A partial last warp (block size not a multiple of 32) has no
            # lanes beyond nthreads: hardware never launches them, so the
            # initial token must not either.
            width = min(32, nthreads - 32 * w.wid)
            w.tokens.append(Token(func=self.entry_fn.name, pc=0,
                                  mask=0xFFFFFFFF if width >= 32
                                  else (1 << width) - 1))
        self.cta = CTAState(warps=warps, nthreads=nthreads)
        cta_rng = (random.Random((self.chaos or 0) * 2654435761
                                 + ctaid[0] * 40503 + ctaid[1] * 613
                                 + ctaid[2] * 7919)
                   if self._chaos_rng is not None else None)
        while True:
            # Async-proxy slot: if any parked waiter's barrier has a
            # deferred commit arrive, land the oldest one — the waiter's
            # parity equals the current phase, so this very arrive
            # satisfies it.  Nothing lands while polls race ahead of the
            # stream (the probes' idiom): hardware's async proxy is slower
            # than the poll, and the sim preserves that race.
            self._land_deferred_for_waiters()
            progress = False
            order = list(range(nwarps))
            if cta_rng is not None:
                cta_rng.shuffle(order)
            for wid in order:
                warp = warps[wid]
                if warp.blocked_on is not None:
                    continue
                while warp.tokens:
                    self._step(warp)
                    progress = True
                    if warp.blocked_on is not None or not warp.tokens:
                        break
            if not progress:
                # Lazy release: a token parked on an mbarrier can no longer
                # reach its post-dominator rendezvous, so sibling lanes
                # absorbed there would never run (and never produce the
                # arrival the parked token waits for).  Spawn them now,
                # once, only on an actual stall — when re-merge is possible
                # the fork stays intact and fires normally on wake.
                released = False
                for m in self.cta.mbarriers.values():
                    for wid, ptok, *_ in list(m.waiters):
                        if ptok.owed:
                            self._flush_owed_forks(self.cta.warps[wid], ptok)
                            released = True
                for b in self.cta.barriers.values():
                    for wid, ptok in list(b.waiting_tokens):
                        if ptok.owed:
                            self._flush_owed_forks(self.cta.warps[wid], ptok)
                            released = True
                if released:
                    continue
                # Last chance for the async proxy: a deferred tcgen05.commit
                # arrive may be all that stands between a parked token and
                # its phase completing.  If the landing released any waiter,
                # there is progress again — keep scheduling (the woken
                # tokens may be exactly what an outstanding bar.sync needs).
                parked_before = sum(len(m.waiters)
                                    for m in self.cta.mbarriers.values())
                self._land_deferred_for_waiters()
                if (sum(len(m.waiters)
                        for m in self.cta.mbarriers.values()) < parked_before):
                    continue
                waiting = [w.wid for w in warps if w.blocked_on is not None]
                parked = sum(len(m.waiters)
                             for m in self.cta.mbarriers.values())
                parked += sum(len(b.waiting_tokens)
                              for b in self.cta.barriers.values())
                if waiting or parked:
                    parts = []
                    if waiting:
                        parts.append(
                            f"warps {waiting} blocked on a barrier that can "
                            f"no longer complete")
                    if parked:
                        parts.append(
                            f"{parked} token(s) parked on mbarrier phase(s) "
                            f"that can no longer complete")
                    raise SimDeadlockError(f"CTA {ctaid}: " + "; ".join(parts))
                return

    # -- single instruction -------------------------------------------------

    def _step(self, warp: Warp) -> None:
        if self.max_steps is not None and self._steps >= self.max_steps:
            raise SimError(f"step limit ({self.max_steps}) exceeded")
        tok = warp.tokens[-1]
        fn = self.program.functions[tok.func]
        self._steps += 1
        self._clock += 1
        if tok.pc >= len(fn.instrs):
            self._do_ret(warp, tok)  # fell off the end: implicit ret
            return
        ins = fn.instrs[tok.pc]
        active = tok.mask
        if ins.predicate is not None:
            active = self._pred_mask(warp, tok, ins.predicate)
        if ins.opcode == "ret":
            self._do_ret(warp, tok)
            return
        if ins.opcode == "bra":
            self._op_bra(warp, tok, ins)
        elif ins.opcode == "call":
            self._op_call(warp, tok, ins)
        elif ins.opcode == "bar" or ins.opcode == "barrier":
            if ins.opcode == "barrier" and any(
                    "cluster" in m for m in ins.modifiers):
                raise UnsupportedPTXError(
                    ins.opcode, ins.modifiers, function=fn.name, pc=tok.pc,
                    tier="M5",
                )
            self._barrier(warp, tok, ins, active)
        else:
            handler = HANDLERS.get(ins.opcode)
            if handler is None:
                raise UnsupportedPTXError(
                    ins.opcode, ins.modifiers, function=fn.name, pc=tok.pc,
                    tier=LATER_TIERS.get(ins.opcode, ""),
                )
            handler(self, warp, tok, ins, active)
        if any(t is tok for t in warp.tokens):
            # a parked token (mbarrier try_wait) removed itself from the
            # stack; pc/settle bookkeeping resumes when it is woken.  (A
            # wake during this handler may have appended other tokens, so
            # membership — not tokens[-1] — is the test.)
            if ins.opcode not in _CONTROL_OPS:
                tok.pc += 1
            self._settle(warp, tok)

    def _pop_token(self, warp: Warp, tok: Token) -> bool:
        """Remove `tok` from the warp's stack by identity.

        Handlers may append woken tokens mid-step, so the dispatching token
        is not necessarily tokens[-1] anymore.
        """
        for i, t in enumerate(warp.tokens):
            if t is tok:
                del warp.tokens[i]
                return True
        return False

    def _settle(self, warp: Warp, tok: Token) -> None:
        """Absorb `tok` into pending forks / fire completed ones (in place)."""
        while tok.owed:
            fid = tok.owed[-1]
            F = warp.forks.get(fid)
            if F is None:  # fired elsewhere; defensive
                tok.owed = tok.owed[:-1]
                continue
            if F.func == tok.func and F.pc == tok.pc:
                F.arrived |= tok.mask
                self._pop_token(warp, tok)
                if F.arrived == F.expected:
                    warp.forks.pop(fid, None)
                    new = Token(func=F.func, pc=F.pc, mask=F.expected,
                                owed=F.parent_owed, call_mask=F.call_mask,
                                return_stack=F.return_stack)
                    warp.tokens.append(new)
                    tok = new
                else:
                    return
            else:
                return

    def _fire_completed(self, warp: Warp) -> None:
        """Fire any fork whose expected lanes have all arrived (post-retire)."""
        changed = True
        while changed:
            changed = False
            for fid, F in list(warp.forks.items()):
                if F.expected and F.arrived == F.expected:
                    warp.forks.pop(fid, None)
                    warp.tokens.append(Token(func=F.func, pc=F.pc, mask=F.expected,
                                             owed=F.parent_owed, call_mask=F.call_mask,
                                             return_stack=F.return_stack))
                    changed = True

    # -- control flow -------------------------------------------------------

    def _op_bra(self, warp: Warp, tok: Token, ins) -> None:
        fn = self.program.functions[tok.func]
        target = None
        for op in ins.operands:
            if isinstance(op, LabelOperand):
                target = op.name
        if target is None or target not in fn.labels:
            raise SimError(f"{fn.name} pc {tok.pc}: bra to unknown label {target!r}")
        tpc = fn.labels[target]
        taken = tok.mask  # unconditional
        if ins.predicate is not None:
            taken = self._pred_mask(warp, tok, ins.predicate) & tok.mask
        stayed = tok.mask & ~taken
        if stayed == 0:
            tok.pc = tpc
            return
        if taken == 0:
            tok.pc += 1
            return
        # divergent: fork at the immediate post-dominator
        blk = fn.block_of_pc(tok.pc)
        ipd = fn.ipdom[blk]
        if ipd is None:
            raise SimError(
                f"{fn.name} pc {tok.pc}: divergent branch has no "
                f"post-dominator (infinite loop?)"
            )
        fid = warp.new_fork(func=tok.func, pc=ipd, expected=tok.mask,
                            creator=tok.func, parent_owed=tok.owed,
                            call_mask=tok.call_mask, return_stack=tok.return_stack)
        self._pop_token(warp, tok)
        for pc, m in ((tpc, taken), (tok.pc + 1, stayed)):
            if m == 0:
                continue
            if pc == ipd:
                warp.forks[fid].arrived |= m  # starts at the rendezvous
            else:
                warp.tokens.append(Token(func=tok.func, pc=pc, mask=m,
                                         owed=tok.owed + (fid,),
                                         call_mask=tok.call_mask,
                                         return_stack=tok.return_stack))
        F = warp.forks[fid]
        if F.arrived == F.expected:  # every child starts at the rendezvous
            warp.forks.pop(fid, None)
            new = Token(func=F.func, pc=F.pc, mask=F.expected, owed=F.parent_owed,
                        call_mask=F.call_mask, return_stack=F.return_stack)
            warp.tokens.append(new)
            self._settle(warp, new)

    def _op_call(self, warp: Warp, tok: Token, ins) -> None:
        rest = list(ins.operands)
        rets: list[str] = []
        if rest and isinstance(rest[0], ParenthesizedOperand):
            rets = [self._dest_reg(x) for x in rest[0].elements]
            rest = rest[1:]
        fname = None
        if rest and isinstance(rest[0], LabelOperand):
            fname = rest[0].name
            rest = rest[1:]
        args: list = []
        if rest and isinstance(rest[0], ParenthesizedOperand):
            args = list(rest[0].elements)
            rest = rest[1:]
        if fname is None or rest:
            raise SimError(f"malformed call: {ins.opcode} {ins.operands!r}")
        callee = self.program.device_func(fname)
        if len(args) != len(callee.params):
            raise SimError(
                f"call {fname}: {len(args)} argument(s) but the function "
                f"takes {len(callee.params)}"
            )
        tok.return_stack = tok.return_stack + (
            (tok.func, tok.pc + 1, tok.call_mask, tok.owed, tuple(rets)),)
        tok.call_mask = tok.mask
        tok.func = fname
        tok.pc = 0
        for lane in _lanes(tok.mask):
            frame = Frame(fname)
            for p, arg in zip(callee.params, args):
                frame.slots[p.name] = self._arg_value(warp, tok, lane, arg)
            warp.lanes[lane].call_stack.append(frame)

    @staticmethod
    def _dest_reg(op) -> str:
        if isinstance(op, (RegisterOperand, LabelOperand)):
            return op.name
        raise SimError(f"call return destination must be a register, got {op!r}")

    def _arg_value(self, warp: Warp, tok: Token, lane: int, op) -> int:
        if isinstance(op, RegisterOperand):
            return self.read_reg(warp, tok, lane, op.name)
        if isinstance(op, ImmediateOperand):
            try:
                return int(op.text, 0) & _U64_MASK
            except ValueError:
                raise SimError(f"unsupported call argument {op.text!r}") from None
        if isinstance(op, LabelOperand):
            return self.sym_value(warp, tok, lane, op.name)
        raise SimError(f"unsupported call argument {op!r}")

    def _do_ret(self, warp: Warp, tok: Token) -> None:
        fn = self.program.functions[tok.func]
        if tok.return_stack:
            if tok.mask != tok.call_mask:
                raise DivergentReturnError(
                    f"{fn.name}: returning with lane mask {tok.mask:#x} but "
                    f"was called with {tok.call_mask:#x} — divergent early "
                    f"return is not supported (M0 limitation)"
                )
            caller_func, ret_pc, call_mask, owed_at_call, ret_dests = tok.return_stack[-1]
            owed = tuple(
                f for f in tok.owed
                if (warp.forks.get(f) is None or warp.forks[f].creator != tok.func)
            )
            for lane in _lanes(tok.mask):
                lane_st = warp.lanes[lane]
                frame = lane_st.call_stack.pop()
                if frame is None or frame.func_name != tok.func:
                    raise SimError(f"call stack corruption returning from {fn.name}")
                for i, rp in enumerate(fn.return_params):
                    if ret_dests and i < len(ret_dests):
                        self.write_reg(warp, tok, lane, ret_dests[i],
                                       frame.slots.get(rp.name, 0),
                                       type_size(rp.type) * 8)
            warp.tokens.pop()
            warp.tokens.append(Token(func=caller_func, pc=ret_pc, mask=tok.mask,
                                     owed=owed, call_mask=call_mask,
                                     return_stack=tok.return_stack[:-1]))
            self._settle(warp, warp.tokens[-1])
            return
        # entry return
        self._pop_token(warp, tok)
        # Land any outstanding cp.async copies of this token's lanes: a
        # retiring thread's pending writes must still reach shared memory
        # (silently dropping them would hide producer bugs).  Other tokens'
        # lanes keep their copies pending until they retire or wait.
        for lane in _lanes(tok.mask):
            lane_st = warp.lanes[lane]
            if not (lane_st.cp_pending or lane_st.cp_groups):
                continue
            pending = list(lane_st.cp_pending)
            lane_st.cp_pending = []
            while lane_st.cp_groups:
                pending.extend(lane_st.cp_groups.pop(0))
            self._land_copies(warp, tok, lane, pending)
        # Same for outstanding wgmma results: the values are final, so a
        # retiring warp's accumulators must land (wgmma state is
        # warp-level — the op is warpgroup-wide, so the whole stash goes;
        # a later token's retire is harmless because a full-mask token
        # owns every entry).
        self._flush_wgmma(warp, tok)
        # every retiring lane leaves the CTA's thread population, whether
        # or not its whole warp went with it (bar.sync's default expectation
        # is nthreads - retired)
        self.cta.retired += bin(tok.mask).count("1")
        if tok.mask != self._warp_full_mask(warp):
            # retiring lanes never reconverge: shrink pending expectations
            for F in warp.forks.values():
                if F.func == tok.func:
                    F.expected &= ~tok.mask
            self._fire_completed(warp)

    def _warp_full_mask(self, warp: Warp) -> int:
        """Mask of every thread that exists in `warp` (32, less for the
        partial last warp of a block whose size is not a multiple of 32)."""
        width = min(32, self.cta.nthreads - 32 * warp.wid)
        return 0xFFFFFFFF if width >= 32 else (1 << max(width, 0)) - 1

    def _barrier(self, warp: Warp, tok: Token, ins, active: int) -> None:
        if ".warp" in ins.modifiers:
            # bar.warp.sync: warp-scope barrier, valid under divergence.  In
            # the token model all lanes of a token execute one instruction
            # simultaneously, so the sync is already satisfied.  (We do not
            # model per-lane membermask waits; a token never spans a partial
            # warp-side rendezvous.)
            return
        full = self._warp_full_mask(warp)
        ops_ = list(ins.operands)
        bid = self._const_operand(warp, tok, ops_[0]) if ops_ else 0
        count = self._const_operand(warp, tok, ops_[1]) if len(ops_) > 1 else None
        # A partial-warp arrival is well-defined only when the kernel says
        # exactly how many threads participate (PTX bar.sync's count
        # operand).  The default-count form with a partial mask is the
        # classic divergent-barrier hazard and stays an error.
        if active != full and count is None:
            raise DivergentBarrierError(
                f"bar.sync with partial warp mask {active:#x} (warp holds "
                f"{bin(full).count('1')} threads) and no count operand — "
                f"divergent barriers are not supported"
            )
        # bar.arrive is a non-blocking arrival (PTX §9.7.13.2): the thread
        # announces its participation and *keeps running* — only bar.sync
        # parks.  FA's softmax/corr handoff is arrive+sync pairs.
        is_arrive = "arrive" in [m.lstrip(".") for m in ins.modifiers]
        b = self.cta.barriers.get(bid)
        if b is None:
            b = self.cta.barriers[bid] = BarrierState(expected=0)
        b.expected = count if count is not None else self.cta.nthreads - self.cta.retired
        b.arrived += bin(active).count("1")
        if b.arrived >= b.expected:
            for wid in b.waiting:
                self.cta.warps[wid].blocked_on = None
            # Token-level waiters resume after the bar (their pc was never
            # advanced: the pop hid the token from _step's bookkeeping).
            # bar.sync is a convergence point — split sibling tokens of a
            # warp merge back into one full-mask token so the uniform code
            # after the bar (e.g. a single tcgen05.dealloc) runs once, the
            # way hardware threads reconverge at the barrier.
            groups: dict[int, list] = {}
            if active != full and not is_arrive:
                groups.setdefault(warp.wid, []).append(tok)
                self._pop_token(warp, tok)
            for wid, ptok in b.waiting_tokens:
                groups.setdefault(wid, []).append(ptok)
            for wid, toks in groups.items():
                w = self.cta.warps[wid]
                if len(toks) == 1:
                    toks[0].pc += 1
                    w.tokens.append(toks[0])
                    continue
                mask = 0
                for t in toks:
                    mask |= t.mask
                mask &= full
                merged = Token(func=toks[0].func, pc=toks[0].pc + 1,
                               mask=mask, owed=toks[0].owed,
                               call_mask=toks[0].call_mask,
                               return_stack=toks[0].return_stack)
                w.tokens.append(merged)
                self._settle(w, merged)
            del self.cta.barriers[bid]
        elif not is_arrive:
            if active == full:
                b.waiting.append(warp.wid)
                warp.blocked_on = bid
            else:
                # Part of the warp is elsewhere (a sibling token parked on
                # an mbarrier); park only the arriving lanes.  The rest of
                # the warp keeps running — hardware named barriers count
                # thread arrivals, not warp slots.
                self._pop_token(warp, tok)
                b.waiting_tokens.append((warp.wid, tok))

    def _const_operand(self, warp: Warp, tok: Token, op) -> int:
        if isinstance(op, ImmediateOperand):
            return int(op.text, 0)
        if isinstance(op, RegisterOperand):
            lane = (tok.mask & -tok.mask).bit_length() - 1
            return self.read_reg(warp, tok, lane, op.name) & 0xFFFFFFFF
        raise SimError(f"expected constant, got {op!r}")

    # -- cp.async landing (M3) -----------------------------------------------

    def _land_copies(self, warp: Warp, tok: Token, lane: int,
                     copies: list) -> None:
        """Write deferred cp.async copies into shared memory.

        Each copy is ``(dst_window_offset, data_bytes)`` with the source
        bytes already snapshotted at issue time; landing is what makes the
        data visible, so smem reads before wait_group/mbarrier see stale
        values — the strict mode from pyptx-sim.md §5.
        """
        for dst_win, data in copies:
            try:
                self.mem.write_bytes(dst_win, data, "shared")
            except MemoryError_ as e:
                fn = self.program.functions[tok.func]
                raise SimError(
                    f"{fn.name} pc {tok.pc}: cp.async landing failed "
                    f"(lane {lane}): {e}"
                ) from None

    # -- wgmma landing (M4) ---------------------------------------------------

    def _land_wgmma_group(self, warp: Warp, tok: Token, group: dict) -> None:
        """Write one committed wgmma group's accumulator results.

        A group maps lane -> [(reg, value, bits), ...] with the values
        already computed at issue time; landing is what makes them
        visible, so accumulator reads before wait_group raise
        ReadBeforeWriteError (strict mode) instead of silently passing.
        """
        for lane, writes in group.items():
            for reg, val, bits in writes:
                self.write_reg(warp, tok, lane, reg, val, bits)

    def _flush_wgmma(self, warp: Warp, tok: Token) -> None:
        """Land every outstanding wgmma result of `warp` (retire path)."""
        if not (warp.wg_open or warp.wg_groups):
            return
        stash = list(warp.wg_groups)
        warp.wg_groups = []
        if warp.wg_open:
            stash.append(warp.wg_open)
            warp.wg_open = {}
        for group in stash:
            self._land_wgmma_group(warp, tok, group)

    # -- mbarrier model (M3) ---------------------------------------------------

    def mbarrier_at(self, warp: Warp, tok: Token, addr: int) -> Mbarrier:
        """The Mbarrier object at a shared address (window-normalized)."""
        key = self.mem.to_window("shared", addr)
        mbar = self.cta.mbarriers.get(key)
        if mbar is None or mbar.dead:
            fn = self.program.functions[tok.func]
            raise SimError(
                f"{fn.name} pc {tok.pc}: no live mbarrier object at shared "
                f"address {addr:#x} (mbarrier.init first)"
            )
        return mbar

    def _mbar_arrive(self, warp: Warp, tok: Token, mbar: Mbarrier,
                     count: int, allow_complete: bool = True) -> None:
        """Arrive-on with the given count; may complete the phase."""
        if count <= 0:
            raise SimError(f"mbarrier arrive count must be positive, got {count}")
        mbar.pending -= count
        if mbar.pending < 0:
            raise SimError(
                "mbarrier pending arrivals went negative — more arrivals "
                "than mbarrier.init expected (undefined per the PTX spec)"
            )
        if allow_complete:
            self._mbar_maybe_complete(mbar)
        elif mbar.pending == 0 and mbar.tx_pending == 0:
            raise SimError(
                "mbarrier.arrive.noComplete would complete the phase — "
                "undefined per the PTX spec"
            )

    def _mbar_complete_tx(self, mbar: Mbarrier, nbytes: int) -> None:
        """TMA-style completion: subtract `nbytes` from the tx-count and
        complete the phase when arrivals and tx both reach zero."""
        if nbytes > mbar.tx_pending:
            raise SimError(
                f"mbarrier tx-count went negative — completion of {nbytes} "
                f"bytes exceeds the expected tx-count {mbar.tx_pending} "
                f"(did the kernel mbarrier.arrive.expect_tx this many bytes?)"
            )
        mbar.tx_pending -= nbytes
        self._mbar_maybe_complete(mbar)

    def _mbar_maybe_complete(self, mbar: Mbarrier) -> None:
        """Complete the phase if pending arrivals and tx-count are zero.

        Copies signalled on this barrier land here — data becomes visible
        exactly when the phase its completion-mechanism feeds becomes
        visible, so a reader that skipped the wait sees stale shared memory.
        """
        if mbar.pending != 0 or mbar.tx_pending != 0:
            return
        if mbar.inflight:
            inflight, mbar.inflight = mbar.inflight, []
            for dst_win, data in inflight:
                self.mem.write_bytes(dst_win, data, "shared")
        completed = mbar.phase
        mbar.phase ^= 1
        mbar.pending = mbar.expected
        mbar.completed += 1
        self._wake_mbar_waiters(mbar, completed)

    def _flush_deferred_arrives(self, target: int | None = None) -> None:
        """Land deferred tcgen05.commit arrives.

        tcgen05.commit's mbarrier arrive is performed by the async proxy —
        hardware observes it at some later point (the probes deliberately
        poll a phase parity *ahead* of the arrive and keep running).  The
        sim therefore lands an arrive only when a waiter needs it:

        - a parking `try_wait` lands **one** deferred arrive for the
          barrier it parks on (every parked waiter's parity equals the
          current phase, so one flip satisfies them all — and landing the
          whole stream would let later pollers be lapped into a
          parity-the-phase-never-leaves park);
        - the scheduling pass lands one for any barrier with waiters;
        - `mbarrier.init` flushes everything (quiescence for re-init);
        - the pre-deadlock check lands for every barrier with waiters.

        A poll ahead of the stream (the probes' idiom) never parks, so it
        never forces a land and always wins the race, exactly as on
        hardware.  Arrives for an invalidated object evaporate.
        """
        pending = self.cta.deferred_arrives
        if target is None:
            while pending:
                key, count = pending.pop(0)
                mbar = self.cta.mbarriers.get(key)
                if mbar is None or mbar.dead:
                    continue
                self._mbar_arrive(None, None, mbar, count)
            return
        for i, (key, count) in enumerate(pending):
            if key != target:
                continue
            mbar = self.cta.mbarriers.get(key)
            if mbar is None or mbar.dead:
                continue
            pending.pop(i)
            self._mbar_arrive(None, None, mbar, count)
            return

    def _land_deferred_for_waiters(self) -> None:
        """Land deferred arrives while any target has parked waiters."""
        pending = self.cta.deferred_arrives
        while True:
            for i, (key, count) in enumerate(pending):
                mbar = self.cta.mbarriers.get(key)
                if mbar is None or mbar.dead or not mbar.waiters:
                    continue
                pending.pop(i)
                self._mbar_arrive(None, None, mbar, count)
                break
            else:
                return

    def _wake_mbar_waiters(self, mbar: Mbarrier, completed: int) -> None:
        """Satisfy parked try_wait tokens whose parity matches `completed`.

        A waiter record is (warp_id, token, pred_name, lane_mask, parities)
        with parities: lane -> phase parity that lane waits on.  Lanes whose
        parity did not match stay parked (re-parked with the reduced mask);
        a fully satisfied token is pushed back onto its warp's stack.
        """
        if not mbar.waiters:
            return
        waiters, mbar.waiters = mbar.waiters, []
        for wid, tok, pred, mask, parities in waiters:
            warp = self.cta.warps[wid]
            done_mask = 0
            for lane in _lanes(mask):
                if parities[lane] == completed:
                    self.write_reg(warp, tok, lane, pred, 1, 1)
                    done_mask |= 1 << lane
            still = mask & ~done_mask
            if still:
                mbar.waiters.append(
                    (wid, tok, pred, still,
                     {ln: parities[ln] for ln in _lanes(still)}))
            else:
                # The wait is resolved by this completion: resume AFTER the
                # try_wait with the predicate already written.  Re-executing
                # the instruction would re-poll current state and can lose
                # the wake (parity ABA: a second completion flips the phase
                # bit back before this token gets its turn).
                tok.pc += 1
                warp.tokens.append(tok)

    def _park_mbar_waiter(self, warp: Warp, tok: Token, mbar: Mbarrier,
                          pred: str, mask: int, parities: dict) -> None:
        """Park this token until the mbarrier phase(s) complete.

        Token-level parking (not warp-level, unlike bar.sync): the token is
        removed from the warp's stack so the warp's other tokens keep
        running — hardware threads wait on mbarriers independently, and a
        warp may have one set of lanes producing while another set waits.
        The wake pushes the token back with its predicate set.
        """
        self._pop_token(warp, tok)
        for lane in _lanes(mask):
            self.write_reg(warp, tok, lane, pred, 0, 1)
        mbar.waiters.append((warp.wid, tok, pred, mask, parities))

    def _flush_owed_forks(self, warp: Warp, tok: Token) -> None:
        """Release lanes waiting at this token's rendezvous points.

        A token about to park on an mbarrier can no longer reach its
        post-dominator rendezvous, so sibling lanes already absorbed into
        those forks are spawned as runnable tokens now (the fork itself is
        closed: when the woken token finally reaches the rendezvous there
        is nothing to re-merge, matching hardware where threads do not
        re-converge across an mbarrier wait).
        """
        for fid in list(tok.owed):
            F = warp.forks.pop(fid, None)
            tok.owed = tuple(o for o in tok.owed if o != fid)
            if F is not None and F.arrived:
                warp.tokens.append(Token(func=F.func, pc=F.pc, mask=F.arrived,
                                         owed=F.parent_owed,
                                         call_mask=F.call_mask,
                                         return_stack=F.return_stack))

    def _expect_mbar_count(self, warp: Warp, tok: Token, op, what: str) -> int:
        if isinstance(op, ImmediateOperand):
            v = int(op.text, 0)
        elif isinstance(op, RegisterOperand):
            lane = (tok.mask & -tok.mask).bit_length() - 1
            v = self.read_reg(warp, tok, lane, op.name) & 0xFFFFFFFF
        else:
            raise SimError(f"mbarrier {what} must be an immediate or register")
        if v < 0:
            raise SimError(f"mbarrier {what} must be non-negative")
        return v

    # -- operand access -----------------------------------------------------

    def _pred_mask(self, warp: Warp, tok: Token, pred) -> int:
        out = 0
        for lane in _lanes(tok.mask):
            v = self.read_reg(warp, tok, lane, pred.register)
            bit = (v & 1) != 0
            if pred.negated:
                bit = not bit
            if bit:
                out |= 1 << lane
        return out

    @staticmethod
    def is_special(name: str) -> bool:
        return name.startswith("%") and any(s in name for s in _SPECIAL_SUBSTR)

    def read_reg(self, warp: Warp, tok: Token, lane: int, name: str,
                 bits: int = 0) -> int:
        if self.is_special(name):
            return self._special(name, warp, lane)
        if self.strict_async and (warp.wg_open or warp.wg_groups):
            # A wgmma result is in flight for this register: the value is
            # final but not visible until its group lands (wgmma.wait_group).
            # Back-to-back wgmma accumulation reads go through the stash
            # (_wgmma_old_d), so only plain instruction reads get here.
            if any(reg == name for reg, _v, _b in warp.wg_open.get(lane, ())):
                raise ReadBeforeWriteError(
                    name, function=self.program.functions[tok.func].name,
                    pc=tok.pc,
                    detail="accumulator has an unlanded wgmma result "
                           "(wgmma.wait_group has not released its group)")
            for group in warp.wg_groups:
                if any(reg == name for reg, _v, _b in group.get(lane, ())):
                    raise ReadBeforeWriteError(
                        name,
                        function=self.program.functions[tok.func].name,
                        pc=tok.pc,
                        detail="accumulator has an unlanded wgmma result "
                               "(wgmma.wait_group has not released its "
                               "group)")
        v = warp.lanes[lane].regs.get(name)
        if v is None:
            fn = self.program.functions[tok.func]
            raise ReadBeforeWriteError(name, function=fn.name, pc=tok.pc)
        return v

    def write_reg(self, warp: Warp, tok: Token, lane: int, name: str,
                  value: int, bits: int) -> None:
        if self.is_special(name):
            raise SimError(f"cannot write special register {name}")
        warp.lanes[lane].regs[name] = value & ((1 << bits) - 1 if bits else _U64_MASK)

    def _special(self, name: str, warp: Warp, lane: int) -> int:
        w, lid = warp.wid, lane
        linear = w * 32 + lid
        nx, ny, nz = (max(n, 1) for n in self.block)
        gx, gy, gz = self.grid
        if name == "%tid.x":
            return linear % nx
        if name == "%tid.y":
            return (linear // nx) % ny
        if name == "%tid.z":
            return linear // (nx * ny)
        if name == "%ntid.x":
            return self.block[0]
        if name == "%ntid.y":
            return self.block[1]
        if name == "%ntid.z":
            return self.block[2]
        if name == "%ctaid.x":
            return self.cta_id[0]
        if name == "%ctaid.y":
            return self.cta_id[1]
        if name == "%ctaid.z":
            return self.cta_id[2]
        if name == "%nctaid.x":
            return gx
        if name == "%nctaid.y":
            return gy
        if name == "%nctaid.z":
            return gz
        if name == "%laneid":
            return lid
        if name == "%warpid":
            return w
        if name == "%smid" or name == "%gridid":
            return 0
        if name == "%clock" or name == "%clock_hi":
            return self._clock & 0xFFFFFFFF
        if name == "%globaltimer" or name == "%globaltimer_lo":
            return self._clock & _U64_MASK
        if name == "%lanemask_eq":
            return 1 << lid
        if name == "%lanemask_lt":
            return (1 << lid) - 1
        if name == "%lanemask_le":
            return (1 << (lid + 1)) - 1
        if name == "%lanemask_gt":
            return ((0xFFFFFFFF) << (lid + 1)) & 0xFFFFFFFF
        raise UnsupportedPTXError(name, function="", pc=-1,
                                  tier="M3" if "cluster" in name or "envreg" in name else "")

    def sym_value(self, warp: Warp, tok: Token, lane: int, name: str) -> int:
        """Bare-identifier operand: frame slot, bare reg, param/global address."""
        lane_st = warp.lanes[lane]
        if lane_st.call_stack:
            frame = lane_st.call_stack[-1]
            if name in frame.slots:
                return frame.slots[name]
            if not name.startswith("%") and name in lane_st.regs:
                return lane_st.regs[name]  # bare .reg declaration
        else:
            if not name.startswith("%") and name in lane_st.regs:
                return lane_st.regs[name]
        fn = self.program.functions[tok.func]
        if name in fn.param_offsets:
            off, _size = fn.param_offsets[name]
            return PARAM_BASE + off  # address-of for entry params
        if name in self.program.extern_shared:
            if not self.dyn_smem_base:
                raise SimError(
                    f"extern shared variable {name!r} used but the launch "
                    f"passed dyn_smem=0"
                )
            return self.dyn_smem_base
        if name in self.shared_addrs:
            return self.shared_addrs[name]
        if name in self.global_addrs:
            return self.global_addrs[name]
        raise SimError(f"unknown symbol {name!r} referenced in {fn.name}")

    def current_frame(self, warp: Warp, tok: Token, lane: int,
                      required: bool = True):
        st = warp.lanes[lane]
        if st.call_stack:
            return st.call_stack[-1]
        if required:
            raise SimError(
                f"{tok.func}: no active frame (slot access outside a call)"
            )
        return None

    def effective_addr(self, warp: Warp, tok: Token, lane: int,
                       addr: AddressOperand) -> int:
        total = 0
        base = addr.base
        if base in self.shared_addrs:
            # declared .shared variable (may be % -prefixed; check first)
            total += self.shared_addrs[base]
        elif base in self.program.extern_shared:
            if not self.dyn_smem_base:
                raise SimError(
                    f"extern shared variable {base!r} used but the launch "
                    f"passed dyn_smem=0"
                )
            total += self.dyn_smem_base
        elif base.startswith("%"):
            total += self.read_reg(warp, tok, lane, base) & _U64_MASK
        else:
            lane_st = warp.lanes[lane]
            fn = self.program.functions[tok.func]
            if lane_st.call_stack and base in lane_st.call_stack[-1].local_addrs:
                total += lane_st.call_stack[-1].local_addrs[base]
            elif lane_st.call_stack and base in lane_st.call_stack[-1].slots:
                total += lane_st.call_stack[-1].slots[base]
            elif base in fn.param_offsets:
                off, _size = fn.param_offsets[base]
                total += PARAM_BASE + off
            elif base in self.shared_addrs:
                total += self.shared_addrs[base]
            elif base in self.global_addrs:
                total += self.global_addrs[base]
            else:
                raise SimError(f"unknown address symbol {base!r} in {fn.name}")
        if addr.offset:
            total += self._eval_offset(warp, tok, lane, addr.offset)
        return total & _U64_MASK

    def _eval_offset(self, warp: Warp, tok: Token, lane: int, text: str) -> int:
        total = 0
        for part in re.findall(r"[+-]?[^+-]+", text.replace(" ", "")):
            sign = -1 if part[0] == "-" else 1
            term = part.lstrip("+-")
            if not term:
                raise SimError(f"malformed address offset {text!r}")
            if "*" in term:
                a, b = term.split("*", 1)
                total += sign * self._offset_term(warp, tok, lane, a) * \
                    self._offset_term(warp, tok, lane, b)
            else:
                total += sign * self._offset_term(warp, tok, lane, term)
        return total

    def _offset_term(self, warp: Warp, tok: Token, lane: int, term: str) -> int:
        if term.startswith("%"):
            return self.read_reg(warp, tok, lane, term) & _U64_MASK
        try:
            return int(term, 0)
        except ValueError:
            raise SimError(f"bad offset term {term!r}") from None

    # -- memory -------------------------------------------------------------

    def mem_read(self, warp: Warp, tok: Token, addr: int, size: int,
                 space: str | None) -> int:
        try:
            return self.mem.read(addr, size, space)
        except MemoryError_ as e:
            fn = self.program.functions[tok.func]
            raise SimError(f"{fn.name} pc {tok.pc}: load failed: {e}") from None

    def mem_write(self, warp: Warp, tok: Token, addr: int, size: int,
                  value: int, space: str | None) -> None:
        try:
            self.mem.write(addr, size, value, space)
        except MemoryError_ as e:
            fn = self.program.functions[tok.func]
            raise SimError(f"{fn.name} pc {tok.pc}: store failed: {e}") from None
