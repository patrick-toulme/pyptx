"""wgmma shared-memory descriptors: decoding, swizzles, fragment maps.

Pure math behind the M4 wgmma model (pyptx-sim.md §5, §12.4).

A GMMA descriptor is a 64-bit value (PTX ISA §9.7.17.5.1.2.2):

    bits 13-0   matrix-descriptor-encode(start address)   (=(x & 0x3FFFF) >> 4)
    bits 29-16  matrix-descriptor-encode(leading byte offset)
    bits 45-32  matrix-descriptor-encode(stride byte offset)
    bits 51-49  matrix base offset
    bits 63-62  swizzling mode (0 none, 1 128B, 2 64B, 3 32B)

The canonical layout is *major-agnostic*: it describes a 2-D element grid
whose rows sit ``SBO/8`` bytes apart with columns contiguous, permuted by a
fixed swizzle over absolute shared-window addresses.  Which logical
dimension is the descriptor's "row" is decided by the instruction's
``imm-trans-a`` / ``imm-trans-b`` flags (0 → K-major: the non-K dimension
is the row; 1 → M/N-major: k is the row).  TMA lands swizzled boxes with
the same absolute-address permutation (see :func:`swizzle_box_image`), so
a TMA write followed by a wgmma read composes to the identity.

The DSL side of this contract lives in :mod:`pyptx.wgmma_layout`
(``GmmaLayout.leading_byte_offset`` / ``stride_byte_offset`` /
``swizzle_code`` feed :meth:`ptx.wgmma.make_descriptor`).
"""

from __future__ import annotations

from dataclasses import dataclass

from pyptx.sim.errors import SimError

# Swizzle mode field (bits 63-62) -> uint128_t units per swizzle-atom row.
_LAYOUT_W = {0: 1, 1: 8, 2: 4, 3: 2}
# Swizzle mode -> swizzle-atom size in bytes (8 rows × W uint128_t).
_ATOM_BYTES = {0: 128, 1: 1024, 2: 512, 3: 256}

# TMA swizzle names (Tile Layout.TMA_*B / TmaDescriptor.swizzle) -> mode.
SWIZZLE_CODES: dict[str | None, int] = {
    None: 0, "NONE": 0, "32B": 3, "64B": 2, "128B": 1,
}


@dataclass(frozen=True)
class SmemDesc:
    """A decoded wgmma shared-memory descriptor."""

    start: int        # shared-window byte offset of element (row 0, col 0)
    lbo: int          # leading dimension byte offset
    sbo: int          # stride dimension byte offset
    base_offset: int  # matrix base offset (u128 units)
    layout: int       # swizzling mode 0..3


def decode_descriptor(desc: int) -> SmemDesc:
    """Decode a 64-bit descriptor register value."""
    return SmemDesc(
        start=(desc & 0x3FFF) << 4,
        lbo=((desc >> 16) & 0x3FFF) << 4,
        sbo=((desc >> 32) & 0x3FFF) << 4,
        base_offset=(desc >> 49) & 0x7,
        layout=(desc >> 62) & 0x3,
    )


# UMMA (Blackwell tcgen05) swizzling-mode codes, PTX ISA §9.7.18.4 — a
# different field encoding than wgmma's 2-bit mode: 0 NONE, 1 128B with
# 32B atomicity, 2 128B, 4 64B, 6 32B.  The canonical element grid is the
# same as wgmma's, so each code maps onto the wgmma layout number.
_UMMA_LAYOUT = {0: 0, 2: 1, 4: 2, 6: 3}
_UMMA_LAYOUT_NAME = {0: "NONE", 1: "128B_BASE32B", 2: "128B", 4: "64B",
                     6: "32B"}


def decode_umma_desc(desc: int) -> SmemDesc:
    """Decode a 64-bit UMMA shared-memory descriptor (tcgen05).

    Same field layout as the wgmma descriptor except the swizzle mode
    occupies bits 63-61 with the UMMA encoding above.  Layout NONE has no
    validated canonical form in the test set and is rejected loudly.
    """
    code = (desc >> 61) & 0x7
    if code not in _UMMA_LAYOUT:
        raise SimError(
            f"UMMA descriptor swizzling mode {code} "
            f"({_UMMA_LAYOUT_NAME.get(code, '?')}) is not modeled — only "
            f"NONE-free 128B/64B/32B swizzled tiles are implemented")
    if code == 0:
        raise SimError(
            "UMMA descriptor swizzling mode NONE is not modeled")
    return SmemDesc(
        start=(desc & 0x3FFF) << 4,
        lbo=((desc >> 16) & 0x3FFF) << 4,
        sbo=((desc >> 32) & 0x3FFF) << 4,
        base_offset=(desc >> 49) & 0x7,
        layout=_UMMA_LAYOUT[code],
    )


def apply_swizzle(addr: int, layout: int) -> int:
    """The swizzle-atom permutation, as a function of the absolute
    shared-window address.

    Swizzle<B,4,3> XORs the 16-byte-chunk bits with the row bits within
    the atom: phys = addr ^ (((addr >> S) & mask) << 4).  It is its own
    inverse, so one function serves both the TMA write and the wgmma
    read.
    """
    if layout == 1:    # 128B: 8 rows x 128B, chunk bits 4-6 ^ row bits 7-9
        return addr ^ (((addr >> 7) & 0x7) << 4)
    if layout == 2:    # 64B
        return addr ^ (((addr >> 6) & 0x3) << 4)
    if layout == 3:    # 32B
        return addr ^ (((addr >> 5) & 0x1) << 4)
    return addr


def canonical_offset(row: int, col: int, *, elem_size: int, desc: SmemDesc,
                     mn: bool) -> int:
    """Byte offset (relative to ``desc.start``) of logical element
    ``(row, col)`` in the canonical layout.

    K-major (``mn=False``): the non-K dimension is the row (M for A with
    ``trans_a=0``, N for B with ``trans_b=0``) and k is contiguous.
    MN-major (``mn=True``): k is the row and the MN dimension is
    contiguous (``trans_a=1`` / ``trans_b=1``).
    """
    W = _LAYOUT_W[desc.layout]
    T = 16 // elem_size
    if not mn:
        return ((row % 8) * (W * 16) + (row // 8) * desc.sbo
                + (col % T) * elem_size + (col // T) * desc.lbo)
    if W == 1:
        # INTERLEAVE degenerate: LBO/SBO roles swap (m=1 canonical form).
        return ((col % T) * elem_size + (col // T) * desc.sbo
                + (row % 8) * 16 + (row // 8) * desc.lbo)
    return ((col % T) * elem_size + ((col // T) % W) * 16
            + (col // (T * W)) * desc.lbo
            + (row % 8) * (W * 16) + (row // 8) * desc.sbo)


def swizzle_box_image(data: bytes | bytearray, row_bytes: int,
                      layout: int, anchor: int) -> bytes:
    """Permute a row-major box image into (or out of) the swizzled shared
    memory image TMA writes / wgmma reads.

    ``anchor`` is the absolute shared-window offset the image lands at;
    the permutation is only an image-internal bijection when the anchor
    is swizzle-atom aligned, which is enforced (the GMMA allocations the
    DSL emits are, and a misaligned TMA destination is a real bug).
    """
    atom = _ATOM_BYTES[layout]
    if layout == 0:
        return bytes(data)
    if anchor % atom:
        raise SimError(
            f"swizzled TMA box at shared offset {anchor:#x} is not aligned "
            f"to its {atom}-byte swizzle atom — the allocation holding the "
            f"tile must be atom-aligned"
        )
    if row_bytes % 16 or row_bytes != _LAYOUT_W[layout] * 16:
        raise SimError(
            f"swizzled TMA box row width {row_bytes} bytes does not match "
            f"the swizzle mode's {_LAYOUT_W[layout] * 16}-byte atom row"
        )
    out = bytearray(len(data))
    for off in range(0, len(data), 16):
        pos = apply_swizzle(anchor + off, layout) - anchor
        out[pos:pos + 16] = data[off:off + 16]
    return bytes(out)


# ---------------------------------------------------------------------------
# Fragment maps (PTX ISA §9.7.17.5.1.1)
#
# A warpgroup is 4 warps; warp w of the group owns D rows [16*(w%4),
# +16) and, for register A, the same rows of A.  Within a warp,
# groupID = lane >> 2 and threadID_in_group = lane & 3.
# ---------------------------------------------------------------------------


def d_coords_f32(n: int, lane: int):
    """(reg_index, row_in_block, col) for one lane's .f32 accumulator.

    Register i: row = groupID + 8*((i>>1)&1), col = 8*(i>>2) + 2*t + (i&1)
    — the last four registers are the final column tile's second row
    band (X = N/2-4 .. W = N/2-1 in the spec).
    """
    g, t = lane >> 2, lane & 3
    for i in range(n // 2):
        yield i, g + 8 * ((i >> 1) & 1), 8 * (i >> 2) + 2 * t + (i & 1)


def d_coords_f16(n: int, lane: int):
    """(reg_index, row_in_block, col_even) for one lane's .f16
    accumulator: N/4 registers, register i packs the two adjacent
    columns 8*(i>>1) + 2*t and +1 of row g + 8*(i&1)."""
    g, t = lane >> 2, lane & 3
    for i in range(n // 4):
        yield i, g + 8 * (i & 1), 8 * (i >> 1) + 2 * t


def a_coords(elem_size: int, k: int, lane: int):
    """(reg_index, element_index, row_in_block, col) for one lane's
    A-in-registers fragment (the mma.sync-style layout: rows g/g+8,
    column pairs interleaved with t, k-halves per register pair)."""
    g, t = lane >> 2, lane & 3
    if elem_size == 2 and k == 16:
        regs, epb = 4, 2
    elif elem_size == 4 and k == 8:
        regs, epb = 4, 1
    elif elem_size == 1 and k == 32:
        regs, epb = 4, 4
    else:
        raise SimError(
            f"no A-in-registers fragment layout for elem_size={elem_size}, "
            f"k={k}"
        )
    for r in range(regs):
        row = g + 8 * (r & 1)
        for e in range(epb):
            yield r, e, row, t * epb + e + (k // 2) * (r >> 1)
