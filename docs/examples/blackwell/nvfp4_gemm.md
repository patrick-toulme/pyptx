# Blackwell / Nvfp4 Gemm

[:material-github: View on GitHub](https://github.com/patrick-toulme/pyptx/blob/dev/examples/blackwell/nvfp4_gemm.py){ .md-button } 
[:material-file-code: `examples/blackwell/nvfp4_gemm.py`](https://github.com/patrick-toulme/pyptx/blob/dev/examples/blackwell/nvfp4_gemm.py){ .md-button }

## Overview

Blackwell (sm_120a) NVFP4 tile GEMM via block-scaled ``mma.sync``.

Single-warp design — one CTA computes one 16x8 output tile from one
16x64 slice of A and one 8x64 slice of B, using
``mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X``
with e2m1 operands and ue4m3 scale factors. Direct global-memory loads,
no SMEM staging: packed FP4 fragments, per-row/per-block scale metadata,
and the fp32 accumulator. Chain CTAs over K (or stage via cp.async) for
a real GEMM.

Inputs (all torch/jax arrays on device):
  A:    (16, 64) e2m1 values, packed row-major -> (16, 32) uint8.
        Byte j of row m holds k=2j in the low nibble, k=2j+1 in the high
        nibble (little-endian FP4, as produced by
        ``cvt.rn.satfinite.e2m1x2.f32``).
  B_T:  (8, 64) e2m1 values of B^T, packed row-major -> (8, 32) uint8.
        Row n, byte j: k=2j low, k=2j+1 high. (mma.sync wants B with K
        contiguous; the packed (N, K) layout gives us that.)
  SFA:  (16, 4) uint8 — ue4m3 scale codes, scale_A[row][block] for the
        four 16-wide k-blocks of each A row.
  SFB_T: (8, 4) uint8 — ue4m3 scale codes, scale_B[n][block] (the
        logical (4, 8) scale_B transposed so each column's four scales
        are one aligned word).
  C:    (16, 8) float32 accumulator input.
  D:    (16, 8) float32 output.  D = (A * SFA) @ (B * SFB)^T + C.

Grid:  (1, 1, 1)
Block: (32, 1, 1) — one warp

Lane geometry (PTX ISA 9.7.16.5.11): group_id = lane >> 2,
t_in_group = lane & 3. With ``thread-id-a = 0``, ``byte-id-a = 0`` and
``thread-id-b = 3``:

  A fragment (4 b32 regs, eight packed e2m1 each; element i of reg
  a[i//8] at bits [4*(i%8), +4)):
    row = group_id            for i in [0,8) and [16,24)
        = group_id + 8        otherwise
    col = t_in_group*8 + (i & 7)   for i < 16
        = t_in_group*8 + (i & 7) + 32   for i >= 16
  Because eight consecutive e2m1 are four consecutive packed bytes,
  each register is ONE aligned u32 load from A:
    a0 = A[group_id,   t_in_group*4 .. +4)   bytes
    a1 = A[group_id+8, t_in_group*4 .. +4)
    a2 = A[group_id,   t_in_group*4 + 16 .. +4)
    a3 = A[group_id+8, t_in_group*4 + 16 .. +4)

  B fragment (2 b32 regs):
    k = t_in_group*8 + (i & 7) for i < 8, + 32 for i >= 8;  n = group_id
    b0 = B_T[group_id, t_in_group*4 .. +4)
    b1 = B_T[group_id, t_in_group*4 + 16 .. +4)

  Scale metadata (PTX ISA 9.7.16.4, Figures 46-48): the .b32 metadata
  register is [SF0, SF1, SF2, SF3] little-endian, byte c = k-block c.
  With thread-id-a = 0, lanes 4q+0 and 4q+1 carry rows q and q+8; with
  thread-id-b = 3, lane 4q+3 carries column q. The mma only reads the
  metadata of those lanes, so every other lane keeps a zeroed register
  and skips the load (predicated).

  D fragment (4 f32 regs):
    d[i]: row = group_id (i < 2) / group_id + 8, col = t_in_group*2 + (i & 1)

## Source

??? example "Full source"

    ```python
    """Blackwell (sm_120a) NVFP4 tile GEMM via block-scaled ``mma.sync``.

    Single-warp design — one CTA computes one 16x8 output tile from one
    16x64 slice of A and one 8x64 slice of B, using
    ``mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X``
    with e2m1 operands and ue4m3 scale factors. Direct global-memory loads,
    no SMEM staging: packed FP4 fragments, per-row/per-block scale metadata,
    and the fp32 accumulator. Chain CTAs over K (or stage via cp.async) for
    a real GEMM.

    Inputs (all torch/jax arrays on device):
      A:    (16, 64) e2m1 values, packed row-major -> (16, 32) uint8.
            Byte j of row m holds k=2j in the low nibble, k=2j+1 in the high
            nibble (little-endian FP4, as produced by
            ``cvt.rn.satfinite.e2m1x2.f32``).
      B_T:  (8, 64) e2m1 values of B^T, packed row-major -> (8, 32) uint8.
            Row n, byte j: k=2j low, k=2j+1 high. (mma.sync wants B with K
            contiguous; the packed (N, K) layout gives us that.)
      SFA:  (16, 4) uint8 — ue4m3 scale codes, scale_A[row][block] for the
            four 16-wide k-blocks of each A row.
      SFB_T: (8, 4) uint8 — ue4m3 scale codes, scale_B[n][block] (the
            logical (4, 8) scale_B transposed so each column's four scales
            are one aligned word).
      C:    (16, 8) float32 accumulator input.
      D:    (16, 8) float32 output.  D = (A * SFA) @ (B * SFB)^T + C.

    Grid:  (1, 1, 1)
    Block: (32, 1, 1) — one warp

    Lane geometry (PTX ISA 9.7.16.5.11): group_id = lane >> 2,
    t_in_group = lane & 3. With ``thread-id-a = 0``, ``byte-id-a = 0`` and
    ``thread-id-b = 3``:

      A fragment (4 b32 regs, eight packed e2m1 each; element i of reg
      a[i//8] at bits [4*(i%8), +4)):
        row = group_id            for i in [0,8) and [16,24)
            = group_id + 8        otherwise
        col = t_in_group*8 + (i & 7)   for i < 16
            = t_in_group*8 + (i & 7) + 32   for i >= 16
      Because eight consecutive e2m1 are four consecutive packed bytes,
      each register is ONE aligned u32 load from A:
        a0 = A[group_id,   t_in_group*4 .. +4)   bytes
        a1 = A[group_id+8, t_in_group*4 .. +4)
        a2 = A[group_id,   t_in_group*4 + 16 .. +4)
        a3 = A[group_id+8, t_in_group*4 + 16 .. +4)

      B fragment (2 b32 regs):
        k = t_in_group*8 + (i & 7) for i < 8, + 32 for i >= 8;  n = group_id
        b0 = B_T[group_id, t_in_group*4 .. +4)
        b1 = B_T[group_id, t_in_group*4 + 16 .. +4)

      Scale metadata (PTX ISA 9.7.16.4, Figures 46-48): the .b32 metadata
      register is [SF0, SF1, SF2, SF3] little-endian, byte c = k-block c.
      With thread-id-a = 0, lanes 4q+0 and 4q+1 carry rows q and q+8; with
      thread-id-b = 3, lane 4q+3 carries column q. The mma only reads the
      metadata of those lanes, so every other lane keeps a zeroed register
      and skips the load (predicated).

      D fragment (4 f32 regs):
        d[i]: row = group_id (i < 2) / group_id + 8, col = t_in_group*2 + (i & 1)
    """
    from __future__ import annotations

    import numpy as np

    from pyptx import codecs, Tile, kernel, ptx, reg
    from pyptx.types import b32, f32, pred, u8, ue4m3, u32

    BM, BN, BK = 16, 8, 64  # one m16n8k64 mma; K = 4 blocks x 16


    # ---------------------------------------------------------------------------
    # e2m1 / ue4m3 codec — the shared implementation lives in pyptx.codecs
    # ---------------------------------------------------------------------------

    E2M1 = np.asarray(codecs.E2M1_VALUES)   # code point -> value, for decode
    UE4M3 = np.asarray(codecs.UE4M3_VALUES)
    enc_e2m1 = codecs.encode_e2m1
    enc_ue4m3 = codecs.encode_ue4m3


    def pack_e2m1_rows(vals: np.ndarray) -> np.ndarray:
        """(R, 64) e2m1 values -> (R, 32) uint8, byte j = k 2j low | 2j+1 high."""
        R, K = vals.shape
        assert K == 64
        codes = np.vectorize(enc_e2m1)(vals).astype(np.uint8)
        return codes[:, 0::2] | (codes[:, 1::2] << 4)


    def decode_e2m1_rows(packed: np.ndarray) -> np.ndarray:
        """(R, 32) uint8 -> (R, 64) float64, inverse of pack_e2m1_rows."""
        lo = packed & 0xF
        hi = packed >> 4
        out = np.empty((packed.shape[0], 64), np.float64)
        out[:, 0::2] = E2M1[lo]
        out[:, 1::2] = E2M1[hi]
        return out


    # ---------------------------------------------------------------------------
    # Kernel
    # ---------------------------------------------------------------------------

    def build_nvfp4_tile_gemm(*, arch: str = "sm_120a"):
        """Build the single-warp 16x8x64 NVFP4 tile GEMM kernel."""

        @kernel(
            in_specs=(
                Tile(BM, BK // 2, u8),   # A packed   (16, 32)
                Tile(BN, BK // 2, u8),   # B_T packed (8, 32)
                Tile(BM, 4, u8),         # SFA        (16, 4)
                Tile(BN, 4, u8),         # SFB_T      (8, 4)
                Tile(BM, BN, f32),       # C
            ),
            out_specs=(Tile(BM, BN, f32),),
            grid=(1, 1, 1),
            block=(32, 1, 1),
            arch=arch,
        )
        def nvfp4_tile_gemm(A, B_T, SFA, SFB_T, C, D):
            pa, pb, psa, psb, pc, pd = ptx.global_ptrs(A, B_T, SFA, SFB_T, C, D)

            lane = reg.scalar(u32)
            ptx.inst.mov.u32(lane, ptx.special.laneid())
            gid = lane >> 2          # group_id   in [0, 8)
            tig = lane & 3           # t_in_group in [0, 4)

            # Byte offsets into the packed tiles. The u8 tiles make byte
            # offset == element offset, and every fragment register is an
            # aligned 4-byte run, so all loads are plain u32.
            q32 = gid << 5           # gid * 32 (one packed row)
            tig4 = tig << 2          # tig * 4 (one fragment register)
            a_lo = q32 + tig4        # A[row q,   k-half 0]
            a_hi = a_lo + 256        # A[row q+8, k-half 0]   (8 rows * 32 B)
            a_lo16 = a_lo + 16       # A[row q,   k-half 1]
            a_hi16 = a_hi + 16       # A[row q+8, k-half 1]
            sa_off = (gid << 2) + (tig << 5)   # SFA row (gid + 8*tig), 4 B each
            c_lo = q32 + (tig << 3)  # C[row q,   col 2*tig] * 4 bytes

            # ---- A fragment: four aligned u32 loads ----
            a_fr = reg.array(b32, 4)
            ptx.inst.ld.global_.u32(a_fr[0], ptx.addr(pa + a_lo))
            ptx.inst.ld.global_.u32(a_fr[1], ptx.addr(pa + a_hi))
            ptx.inst.ld.global_.u32(a_fr[2], ptx.addr(pa + a_lo16))
            ptx.inst.ld.global_.u32(a_fr[3], ptx.addr(pa + a_hi16))

            # ---- B fragment: two aligned u32 loads from B_T's row gid ----
            b_fr = reg.array(b32, 2)
            ptx.inst.ld.global_.u32(b_fr[0], ptx.addr(pb + a_lo))
            ptx.inst.ld.global_.u32(b_fr[1], ptx.addr(pb + a_lo16))

            # ---- Scale metadata: predicated, zeroed otherwise ----
            # thread-id-a = 0: lanes 4q+0/4q+1 carry SFA rows q / q+8.
            has_sfa = reg.scalar(pred)
            ptx.inst.setp.lt.u32(has_sfa, tig, 2)
            sa = reg.scalar(b32)
            ptx.inst.mov.b32(sa, 0)
            ptx.inst.ld.global_.u32(sa, ptx.addr(psa + sa_off), pred=has_sfa)
            # thread-id-b = 3: lane 4q+3 carries SFB_T's row q.
            has_sfb = reg.scalar(pred)
            ptx.inst.setp.eq.u32(has_sfb, tig, 3)
            sb = reg.scalar(b32)
            ptx.inst.mov.b32(sb, 0)
            ptx.inst.ld.global_.u32(sb, ptx.addr(psb + (gid << 2)), pred=has_sfb)

            # ---- C fragment ----
            c_fr = reg.array(f32, 4)
            ptx.inst.ld.global_.f32(c_fr[0], ptx.addr(pc + c_lo))
            ptx.inst.ld.global_.f32(c_fr[1], ptx.addr(pc + c_lo + 4))
            ptx.inst.ld.global_.f32(c_fr[2], ptx.addr(pc + c_lo + 256))
            ptx.inst.ld.global_.f32(c_fr[3], ptx.addr(pc + c_lo + 260))

            # ---- mma.sync.aligned.m16n8k64...block_scale.scale_vec::4X ----
            d_fr = reg.array(f32, 4)
            ptx.mma.sync_block_scale(
                kind="mxf4nvf4", scale_vec=4, dtype_scale=ue4m3,
                d=list(d_fr), a=list(a_fr), b=list(b_fr), c=list(c_fr),
                scale_a=sa, byte_id_a=0, thread_id_a=0,
                scale_b=sb, byte_id_b=0, thread_id_b=3,
            )

            # ---- Store D fragment ----
            ptx.inst.st.global_.f32(ptx.addr(pd + c_lo), d_fr[0])
            ptx.inst.st.global_.f32(ptx.addr(pd + c_lo + 4), d_fr[1])
            ptx.inst.st.global_.f32(ptx.addr(pd + c_lo + 256), d_fr[2])
            ptx.inst.st.global_.f32(ptx.addr(pd + c_lo + 260), d_fr[3])

            ptx.ret()

        return nvfp4_tile_gemm


    # ---------------------------------------------------------------------------
    # Reference + test harness
    # ---------------------------------------------------------------------------

    def gemm_ref(A_packed, B_T_packed, SFA, SFB_T, C) -> np.ndarray:
        """Numpy fp64 reference: D = (A * SFA) @ (B * SFB)^T + C.

        All inputs are the packed host arrays the kernel takes; everything
        here is dyadic (e2m1 values, power-of-two scales), so the fp64
        result matches the hardware's fp32 result exactly.
        """
        A = decode_e2m1_rows(np.asarray(A_packed, np.uint8))            # (16, 64)
        B = decode_e2m1_rows(np.asarray(B_T_packed, np.uint8))          # (8, 64) = B^T
        SFA = UE4M3[np.asarray(SFA, np.uint8)]               # (16, 4) decoded
        SFB_T = UE4M3[np.asarray(SFB_T, np.uint8)]           # (8, 4) decoded
        D = np.asarray(C, np.float64).copy()
        for c in range(4):  # K = 64 -> four 16-wide blocks
            a = A[:, 16 * c:16 * c + 16] * SFA[:, c:c + 1]
            b = B[:, 16 * c:16 * c + 16] * SFB_T[:, c:c + 1]
            D += a @ b.T
        return D


    def make_case(seed: int = 0):
        """Random packed host case: e2m1 A/B_T, per-row/per-block scales."""
        rng = np.random.default_rng(seed)
        A_vals = E2M1[rng.integers(0, 16, size=(BM, BK))]
        B_vals = E2M1[rng.integers(0, 16, size=(BN, BK))]
        scale_pool = [0.25, 0.5, 1.0, 2.0, 4.0]
        A_packed = pack_e2m1_rows(A_vals)
        B_T_packed = pack_e2m1_rows(B_vals)
        SFA = np.vectorize(enc_ue4m3)(
            np.array(rng.choice(scale_pool, size=(BM, 4)))).astype(np.uint8)
        SFB_T = np.vectorize(enc_ue4m3)(
            np.array(rng.choice(scale_pool, size=(BN, 4)))).astype(np.uint8)
        C = rng.integers(-8, 8, size=(BM, BN)).astype(np.float32)
        return A_packed, B_T_packed, SFA, SFB_T, C


    def _run_jax_case(seed: int) -> None:
        import jax
        import jax.numpy as jnp

        k = build_nvfp4_tile_gemm()
        A_packed, B_T_packed, SFA, SFB_T, C = make_case(seed)

        @jax.jit
        def fn(a, bt, sfa, sfb, c):
            return k(a, bt, sfa, sfb, c)

        out = np.asarray(fn(
            jnp.asarray(A_packed), jnp.asarray(B_T_packed),
            jnp.asarray(SFA), jnp.asarray(SFB_T), jnp.asarray(C),
        ).block_until_ready())
        ref = gemm_ref(A_packed, B_T_packed, SFA, SFB_T, C)
        diff = float(np.abs(out - ref).max())
        ok = bool(np.allclose(out, ref, rtol=1e-5, atol=1e-5))
        status = "OK  " if ok else "FAIL"
        print(f"[JAX  {status}] seed={seed}  max_abs={diff:.3e}")


    def _run_torch_case(seed: int) -> None:
        import torch

        k = build_nvfp4_tile_gemm()
        A_packed, B_T_packed, SFA, SFB_T, C = make_case(seed)
        out = k(
            torch.tensor(A_packed, dtype=torch.uint8, device="cuda"),
            torch.tensor(B_T_packed, dtype=torch.uint8, device="cuda"),
            torch.tensor(SFA, dtype=torch.uint8, device="cuda"),
            torch.tensor(SFB_T, dtype=torch.uint8, device="cuda"),
            torch.tensor(C, dtype=torch.float32, device="cuda"),
        )
        torch.cuda.synchronize()
        ref = gemm_ref(A_packed, B_T_packed, SFA, SFB_T, C)
        out_np = out.cpu().numpy()
        diff = float(np.abs(out_np - ref).max())
        ok = bool(np.allclose(out_np, ref, rtol=1e-5, atol=1e-5))
        status = "OK  " if ok else "FAIL"
        print(f"[Torch{status}] seed={seed}  max_abs={diff:.3e}")


    def main() -> None:
        for seed in (0, 1, 2):
            _run_jax_case(seed)
            _run_torch_case(seed)


    if __name__ == "__main__":
        main()
    ```
