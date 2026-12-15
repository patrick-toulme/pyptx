"""Runtime state for the pyptx CPU simulator.

Memory model: one unified 64-bit virtual address space with fixed regions
(see pyptx-sim.md §4).  Addresses handed to kernels are *absolute* (region
base + offset), so pointer arithmetic works across regions and ``cvta`` is
the identity.  ``ld``/``st`` validate that the address falls inside the
region named by the space modifier — a global pointer used with
``ld.shared`` is caught loudly instead of silently corrupting memory.

Register model: per-lane dicts of raw bit patterns (unsigned canonical
ints).  The *opcode's* type modifier decides signedness at read time; the
register itself stores the pattern from the last write.  Reading a register
that was never written raises (strict mode) — that is a use-before-def bug
we want to catch, not emulate.

SIMT model: a warp owns a LIFO stack of Token objects.  Each token executes
a single-instruction thread of control for the lanes in its mask.  Divergent
branches fork tokens; the lanes reconverge at the immediate post-dominator
via ForkEntry bookkeeping (pyptx-sim.md §5).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pyptx.sim.errors import SimError

GLOBAL_BASE = 0x0000_0001_0000_0000
SHARED_BASE = 0x0000_1000_0000_0000
LOCAL_BASE = 0x0000_2000_0000_0000
PARAM_BASE = 0x0000_3000_0000_0000

_REGIONS = ("global", "shared", "local", "param")
_BASES = {
    "global": GLOBAL_BASE,
    "shared": SHARED_BASE,
    "local": LOCAL_BASE,
    "param": PARAM_BASE,
}
# spaces addressed with region-relative "window" offsets (see Memory._locate)
_WINDOW_SPACES = ("shared", "local")


class MemoryError_(Exception):
    """Internal: bad address (re-raised with PTX context by the engine)."""


class Memory:
    """Flat per-region byte arrays with a bump allocator."""

    def __init__(self) -> None:
        self._bufs: dict[str, bytearray] = {s: bytearray() for s in _REGIONS}
        self._top: dict[str, int] = dict.fromkeys(_REGIONS, 0)

    def reset(self, space: str) -> None:
        """Zero a region and rewind its bump pointer (per-CTA reuse)."""
        self._bufs[space] = bytearray()
        self._top[space] = 0

    def allocate(self, space: str, size: int, align: int = 1) -> int:
        """Reserve `size` bytes; returns the absolute base address."""
        if size < 0:
            raise MemoryError_(f"negative allocation in {space}")
        align = max(1, align)
        top = (self._top[space] + align - 1) & ~(align - 1)
        self._top[space] = top + size
        buf = self._bufs[space]
        need = top + size - len(buf)
        if need > 0:
            buf.extend(bytes(need))
        return _BASES[space] + top

    def _locate(self, addr: int, size: int, space: str | None) -> tuple[bytearray, int]:
        if space is not None:
            if space in _WINDOW_SPACES:
                # shared/local addresses are region-relative window offsets
                # (e.g. `mov.b32 %r, smem_0` yields a 32-bit window address);
                # accept full generic addresses too (cvta results) by
                # subtracting the region base when the value is above it.
                off = addr - _BASES[space] if addr >= _BASES[space] else addr
                if off < 0 or off + size > self._top[space]:
                    raise MemoryError_(
                        f"{space} window address {addr:#x} (+{size} bytes) "
                        f"outside allocated {space} region "
                        f"[0, {self._top[space]:#x})"
                    )
                return self._bufs[space], off
            base = _BASES[space]
            off = addr - base
            if off < 0 or off + size > self._top[space]:
                raise MemoryError_(
                    f"{space} address {addr:#x} (+{size} bytes) outside "
                    f"allocated {space} region [{base:#x}, {base + self._top[space]:#x})"
                )
            return self._bufs[space], off
        # generic: find the region containing the range
        for sp in _REGIONS:
            base = _BASES[sp]
            off = addr - base
            if 0 <= off and off + size <= self._top[sp]:
                return self._bufs[sp], off
        raise MemoryError_(f"generic address {addr:#x} not in any region")

    def region_of(self, addr: int) -> str | None:
        for sp in _REGIONS:
            base = _BASES[sp]
            if base <= addr < base + self._top[sp]:
                return sp
        return None

    def to_window(self, space: str, addr: int) -> int:
        """generic -> window address (shared/local); idempotent for window
        inputs, since real window offsets sit far below the region base."""
        base = _BASES[space]
        return addr - base if addr >= base else addr

    def to_generic(self, space: str, addr: int) -> int:
        """window -> generic address; idempotent for generic inputs."""
        base = _BASES[space]
        return addr + base if addr < base else addr

    def read(self, addr: int, size: int, space: str | None = None) -> int:
        buf, off = self._locate(addr, size, space)
        return int.from_bytes(buf[off:off + size], "little")

    def write(self, addr: int, size: int, value: int, space: str | None = None) -> None:
        buf, off = self._locate(addr, size, space)
        buf[off:off + size] = (value & ((1 << (8 * size)) - 1)).to_bytes(size, "little")

    def read_bytes(self, addr: int, size: int, space: str | None = None) -> bytes:
        buf, off = self._locate(addr, size, space)
        return bytes(buf[off:off + size])

    def write_bytes(self, addr: int, data: bytes, space: str | None = None) -> None:
        buf, off = self._locate(addr, len(data), space)
        buf[off:off + len(data)] = data

    def check(self, addr: int, size: int, space: str | None = None) -> None:
        """Validate an access without touching memory (raises MemoryError_)."""
        self._locate(addr, size, space)


class Frame:
    """One activation of a device function on one lane.

    `slots` binds parameter names (and any bare-identifier locals) to raw
    register values; `.func` params in PTX are register-mapped, so both
    ``add.s32 rv, x, 1`` and ``ld.param.u32 [n]`` resolve through here.
    `local_addrs` holds per-activation .local allocations (recursion-safe).
    """

    __slots__ = ("func_name", "slots", "local_addrs")

    def __init__(self, func_name: str) -> None:
        self.func_name = func_name
        self.slots: dict[str, int] = {}
        self.local_addrs: dict[str, int] = {}


class LaneState:
    """Per-lane registers plus the device-function call stack.

    ``cp_pending``/``cp_groups`` back the cp.async model: copies issued but
    not yet committed, and committed groups that have not landed (been
    written to shared memory) yet.  See :meth:`Engine._land_copies`.
    """

    __slots__ = ("regs", "call_stack", "cp_pending", "cp_groups")

    def __init__(self) -> None:
        self.regs: dict[str, int] = {}
        self.call_stack: list[Frame] = []
        self.cp_pending: list = []
        self.cp_groups: list = []


@dataclass
class ForkEntry:
    """A pending reconvergence point (pyptx-sim.md §5).

    Created when a warp's branch diverges.  `expected` is the pre-branch
    lane mask; every child token arriving at `(func, pc)` ORs its mask into
    `arrived`; when the two match, a token with the full mask resumes there.
    `parent_owed`/`call_mask`/`return_stack` snapshot the forking token so
    the fired token continues exactly where its parents left off.
    """

    func: str
    pc: int
    expected: int
    arrived: int = 0
    creator: str = ""
    parent_owed: tuple = ()
    call_mask: int = 0xFFFFFFFF
    return_stack: tuple = ()


class Token:
    """One SIMT token: a (function, pc) thread of control for `mask` lanes.

    `owed` is a tuple of fork ids (per-warp) whose rendezvous this token
    must still absorb at.  Invariant: all lanes in a token share the same
    owed stack.  `return_stack` carries one record per outstanding call:
    (caller_func, return_pc, call_mask, owed_at_call, return_dests).
    """

    __slots__ = ("func", "pc", "mask", "owed", "call_mask", "return_stack")

    def __init__(self, func: str, pc: int, mask: int, owed: tuple = (),
                 call_mask: int = 0xFFFFFFFF, return_stack: tuple = ()):
        self.func = func
        self.pc = pc
        self.mask = mask
        self.owed = owed
        self.call_mask = call_mask
        self.return_stack = return_stack


@dataclass
class BarrierState:
    expected: int
    arrived: int = 0
    waiting: list[int] = field(default_factory=list)
    # Partial-warp tokens parked mid-bar.sync (warp id, token): the warp's
    # other tokens keep running while these lanes wait for the count.
    waiting_tokens: list = field(default_factory=list)


@dataclass
class Mbarrier:
    """One mbarrier object (PTX ISA §9.7.15.16), keyed by shared address.

    Phase completion (v0 semantics): when the pending arrival count reaches
    zero *and* the tx-count reaches zero, the phase flips, the pending count
    is reloaded from ``expected``, and every parked ``try_wait`` token whose
    phase parity matches the completed phase is woken with its predicate
    set.  ``waiters`` holds ``(warp_id, pred_name, lane_mask, parities)``
    records for tokens parked mid-``try_wait``; parities maps lane -> the
    phase parity that lane is waiting on.
    """

    expected: int
    pending: int = 0
    tx_pending: int = 0
    phase: int = 0
    dead: bool = False
    # Phases completed since the last init — a quiescent barrier (all
    # arrivals for the current phase consumed, no tx in flight) may be
    # re-initialized in place only after at least one completion; the
    # kernel-wide init race (two warps init the same object) is rejected.
    completed: int = 0
    waiters: list = field(default_factory=list)
    # TMA copies signalled on this barrier (complete_tx::bytes): (dst window
    # offset, bytes) — landed when the phase their tx-count completes.
    inflight: list = field(default_factory=list)


class TmemState:
    """One CTA's Tensor Memory (PTX ISA §9.7.18.1).

    128 lanes x 512 columns of 32-bit cells (256 KiB), allocated in
    column units of 32 with power-of-two sizes.  ``tcgen05.alloc`` writes
    the base address of the allocation — a 32-bit tensor-memory address
    whose low 16 bits hold the column and whose bits 16-22 hold the lane
    — into a shared-memory slot; the arena here is indexed directly by
    (lane, column).

    ``mma_pending`` backs the strict async contract: results issued but
    not yet committed via ``tcgen05.commit`` are recorded as
    ``(d_lane, d_col, m, n)`` rectangles so a later ``tcgen05.ld`` that
    would read them raises instead of seeing stale cells.
    """

    LANES = 128
    COLS = 512
    UNIT = 32  # allocation unit (columns); sizes must be powers of two

    def __init__(self) -> None:
        self.cells = bytearray(self.LANES * self.COLS * 4)
        self.permit = True
        self.alloc_warp: int | None = None
        # live allocations: list of (base_col, ncols)
        self.live: list[tuple[int, int]] = []
        self.mma_pending: list = []

    # -- arena access -----------------------------------------------
    def word(self, lane: int, col: int) -> int:
        if not (0 <= lane < self.LANES and 0 <= col < self.COLS):
            raise SimError(
                f"tensor memory access out of range: lane {lane}, "
                f"column {col} (TMEM is {self.LANES}x{self.COLS})")
        off = (lane * self.COLS + col) * 4
        return int.from_bytes(self.cells[off:off + 4], "little")

    def write_word(self, lane: int, col: int, val: int) -> None:
        if not (0 <= lane < self.LANES and 0 <= col < self.COLS):
            raise SimError(
                f"tensor memory access out of range: lane {lane}, "
                f"column {col} (TMEM is {self.LANES}x{self.COLS})")
        off = (lane * self.COLS + col) * 4
        self.cells[off:off + 4] = (val & 0xFFFFFFFF).to_bytes(4, "little")

    # -- allocation -------------------------------------------------
    def alloc(self, ncols: int, warp_id: int) -> int:
        """Allocate ``ncols`` columns; return the TMEM base address."""
        if not self.permit:
            raise SimError(
                "tcgen05.alloc after relinquish_alloc_permit — the CTA "
                "gave up its allocation permit (undefined per the spec)")
        if self.alloc_warp is None:
            self.alloc_warp = warp_id
        elif self.alloc_warp != warp_id:
            raise SimError(
                f"tcgen05.alloc issued by warp {warp_id} but warp "
                f"{self.alloc_warp} holds the allocation permit — a single "
                f"warp must perform all TMEM allocations")
        if ncols < self.UNIT or ncols > self.COLS or (ncols & (ncols - 1)):
            raise SimError(
                f"tcgen05.alloc ncols must be a power-of-two multiple of "
                f"{self.UNIT} up to {self.COLS}, got {ncols}")
        taken = sorted(self.live)
        pos = 0
        for base, size in taken:
            if pos + ncols <= base:
                break
            pos = base + size
        else:
            pos = max((b + s for b, s in taken), default=0)
            if pos + ncols > self.COLS:
                raise SimError(
                    f"tcgen05.alloc {ncols} columns exceeds the TMEM "
                    f"arena ({self.COLS} columns, {len(taken)} live "
                    f"allocations)")
        self.live.append((pos, ncols))
        return pos  # base address: column in the low bits, lane 0

    def dealloc(self, taddr: int, ncols: int) -> None:
        base = taddr & 0xFFFF
        for i, (b, size) in enumerate(self.live):
            if b == base and size == ncols:
                self.live.pop(i)
                return
        raise SimError(
            f"tcgen05.dealloc of a range that is not live: column base "
            f"{base}, {ncols} columns (live: {self.live})")


@dataclass
class TmaDescriptor:
    """Simulator-side stand-in for a 128-byte CUtensorMap.

    The hardware descriptor is an opaque blob the TMA unit interprets; the
    simulator instead registers a pure-data descriptor keyed by the address
    the kernel receives in its ``<name>_tma_desc`` param.  Coordinates are
    element indices; ``strides`` are in elements (row-major innermost).

    ``base_buffer`` names the kernel parameter whose arena address is the
    tensor's element (0, .., 0); the engine patches ``base`` once buffers
    are placed in ``_setup``.
    """

    shape: tuple[int, ...]
    strides: tuple[int, ...]      # elements, len == rank
    elem_size: int                # bytes per element
    box: tuple[int, ...]          # per-load box shape (len == rank)
    base: int                     # global arena address of element (0,..,0)
    layout: str = "row"           # only "row" is supported in M3
    swizzle: str | None = None    # "128B"/"64B"/"32B" for GMMA-feed tiles
    base_buffer: str | None = None


class Warp:
    """32 lanes, a token stack, and per-warp fork bookkeeping.

    ``wg_open``/``wg_groups`` back the wgmma group model (M4): results
    issued but not yet committed, and committed groups that have not
    landed (been written to the accumulator registers) yet.  Open is a
    dict lane -> [(reg, value, bits), ...]; a committed group is the
    same shape.  See :mod:`pyptx.sim.ops` ``_op_wgmma``.
    """

    __slots__ = ("wid", "lanes", "tokens", "blocked_on", "forks", "_next_fid",
                 "wg_open", "wg_groups")

    FULL_MASK = 0xFFFFFFFF

    def __init__(self, wid: int) -> None:
        self.wid = wid
        self.lanes = [LaneState() for _ in range(32)]
        self.tokens: list[Token] = []
        self.blocked_on: int | None = None
        self.forks: dict[int, ForkEntry] = {}
        self._next_fid = 0
        self.wg_open: dict = {}
        self.wg_groups: list = []

    def new_fork(self, func: str, pc: int, expected: int, creator: str,
                 parent_owed: tuple = (), call_mask: int = 0xFFFFFFFF,
                 return_stack: tuple = ()) -> int:
        fid = self._next_fid
        self._next_fid += 1
        self.forks[fid] = ForkEntry(func=func, pc=pc, expected=expected,
                                    creator=creator, parent_owed=parent_owed,
                                    call_mask=call_mask, return_stack=return_stack)
        return fid

    @staticmethod
    def popcount(mask: int) -> int:
        return bin(mask).count("1")


@dataclass
class CTAState:
    """One cooperative thread array: its warps, barriers, retirement count."""

    warps: list[Warp]
    nthreads: int
    barriers: dict[int, BarrierState] = field(default_factory=dict)
    mbarriers: dict[int, Mbarrier] = field(default_factory=dict)
    # Blackwell tensor memory (M5) — lazily created on first tcgen05 use
    # so non-Blackwell kernels pay nothing.
    tmem: TmemState | None = None
    # Deferred tcgen05.commit arrives: (mbarrier window key, count) pairs
    # performed by the async proxy — flushed at the next sync point (M5).
    deferred_arrives: list = field(default_factory=list)
    retired: int = 0
