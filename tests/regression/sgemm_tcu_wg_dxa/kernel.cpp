#include "common.h"
#include <vx_spawn2.h>
#include <vx_tensor.h>
#include <vx_intrinsics.h>
#include <vx_dxa.h>
#include <vx_barrier.h>

namespace vt = vortex::tensor;
using ctx = vt::wgmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, false, WGMMA_NRC, vt::ldst_matrix_enabled>;

// DXA descriptor slots (programmed by host in main.cpp).
[[maybe_unused]] constexpr uint32_t kDescA = 0;
[[maybe_unused]] constexpr uint32_t kDescB = 1;

// B_KMAJOR: the host stores B^T ([N][K], K contiguous), DXA copies a
// [xtileN][tileK] tile row-major, and the B descriptor's row stride selects
// the B buffer's K-major fetch.
#if defined(B_KMAJOR) && defined(SW_LOAD_B)
#error "B_KMAJOR stages B by DXA; SW_LOAD_B writes the block-major layout"
#endif
#if !defined(B_KMAJOR) && (B_LDM_PAD != 0)
#error "B_LDM_PAD pads the K-major B rows; it needs B_KMAJOR"
#endif
#if SWIZZLE
#ifndef VX_CFG_TCU_SWIZZLE_ENABLE
#error "SWIZZLE needs VX_CFG_TCU_SWIZZLE_ENABLE"
#endif
#if ((SWIZZLE & 1) && (defined(SW_LOAD_A) || (defined(WGMMA_RS) && (WGMMA_NRC <= 16)))) || ((SWIZZLE & 2) && !defined(B_KMAJOR))
#error "SWIZZLE swizzles DXA-staged shared-memory A and K-major B"
#endif
#endif
[[maybe_unused]] constexpr bool kSwizzleA = (SWIZZLE & 1) != 0;
constexpr bool kSwizzleB = (SWIZZLE & 2) != 0;
#ifdef B_KMAJOR
constexpr uint32_t kBLdm      = ctx::tileK + B_LDM_PAD;
constexpr uint32_t kBLdmBytes = kBLdm * sizeof(ctx::input_t);
#else
[[maybe_unused]] constexpr uint32_t kBLdm = ctx::tileK;
constexpr uint32_t kBLdmBytes = 0;
#endif

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto pC = reinterpret_cast<ctx::output_t *>(arg->C_addr);
#ifdef SW_LOAD_B
  auto pB = reinterpret_cast<const ctx::input_t *>(arg->B_addr);
#endif
#ifdef SW_LOAD_A
  auto pA = reinterpret_cast<const ctx::input_t *>(arg->A_addr);
#endif

  uint32_t N = arg->N;
  uint32_t K = arg->K;

  uint32_t tid = threadIdx.x;
  uint32_t num_threads = blockDim.x;
  uint32_t warp_rank = tid / VX_CFG_NUM_THREADS;
  uint32_t num_warps = num_threads / VX_CFG_NUM_THREADS;

  // CTA tile dimensions
  uint32_t cta_M = num_warps * ctx::xtileM;
  uint32_t tile_row = blockIdx.y * cta_M;
  uint32_t tile_col = blockIdx.x * ctx::xtileN;

  // Shared-memory tile buffers. Under DXA_DOUBLE_BUFFER two {A, B} pairs are
  // carved out and the loop ping-pongs between them by XOR-TOGGLING the
  // buffer pointers and the barrier id in place. Two earlier attempts failed
  // for register-residency reasons on the SIMT stack (per-lane stacks live in
  // global memory at an 8KB stride, so ONE spilled word costs 16 uncoalesced
  // same-bank DRAM misses):
  //   * `A_buf[2]` / `bars[2]` arrays indexed by a runtime `p` could not be
  //     scalarized — barrier objects reloaded from the stack around every
  //     vx_bar in the hot loop (8.3x slowdown);
  //   * a 2x-unrolled loop with named buffers kept the loop clean but its
  //     larger live set added ~5 callee-saved registers, whose prologue and
  //     epilogue save/restore bursts per CTA wave stalled the dcache bank
  //     ~100k cycles (2.5x slowdown).
  // The XOR toggle needs only two extra loop-invariant constants (the A and
  // B pointer toggles) and mutates state in registers, so the live set stays
  // within caller-saved registers and the stack is never touched.
  //   buffer: A [cta_M x tileK] then B [tileK x xtileN] (K-major: [xtileN x kBLdm])
  uint32_t a_elems   = cta_M * ctx::tileK;
  auto smem = reinterpret_cast<ctx::input_t *>(reinterpret_cast<uint8_t *>(__local_mem()) + LMEM_PAD);
  ctx::input_t* A_cur = smem;
  ctx::input_t* B_cur = smem + a_elems;

  // Barrier id: slot 0/1 selected by bit 8, CTA slot in the low byte (same
  // packing as vortex::barrier). Raw intrinsics are used instead of barrier
  // objects so the id lives in one register.
  uint32_t bar_cur = get_local_group_id();
  const uint32_t num_bar_warps = get_num_sub_groups();
#ifdef DXA_DOUBLE_BUFFER
  uint32_t buf_elems = a_elems + kBLdm * ctx::xtileN;
  const uintptr_t a_tog = reinterpret_cast<uintptr_t>(smem) ^
                          reinterpret_cast<uintptr_t>(smem + buf_elems);
  const uintptr_t b_tog = reinterpret_cast<uintptr_t>(smem + a_elems) ^
                          reinterpret_cast<uintptr_t>(smem + buf_elems + a_elems);
  constexpr uint32_t kBarTog = 1u << 8;
#endif

  // Initialize accumulator tile to zero.
  ctx::fragment_acc fragC;
  ctx::fill_fragment(fragC, 0);

  // Only the first warp in the CTA issues DXA commands.
  [[maybe_unused]] const bool is_dxa_warp = (get_sub_group_id() == 0);

  // Stage the tile at K-offset k into the {A_smem, B_smem} buffer guarded
  // by barrier id `bar`. All state is passed by value in registers.
  // SW_LOAD_B replaces B's DXA with a cooperative SW load (K-major);
  // SW_LOAD_A replaces A's DXA with a cooperative SW load (row-major).
  // B tile coordinates: (col, k) block-major, (k, col) K-major.
  [[maybe_unused]] auto b_c0 = [&](uint32_t k) { return kBLdmBytes ? k : tile_col; };
  [[maybe_unused]] auto b_c1 = [&](uint32_t k) { return kBLdmBytes ? tile_col : k; };
  auto load_tile = [&](ctx::input_t* A_smem, ctx::input_t* B_smem,
                       uint32_t bar, uint32_t k) {
    #if defined(SW_LOAD_A) && defined(SW_LOAD_B)
      // both via SW — no DXA needed
    #elif defined(SW_LOAD_A)
      if (is_dxa_warp) { vx_barrier_expect_tx(bar, 1); vx_dxa_issue_2d_wg(kDescB, bar, B_smem, b_c0(k), b_c1(k)); }
    #elif defined(SW_LOAD_B)
      if (is_dxa_warp) { vx_barrier_expect_tx(bar, 1); vx_dxa_issue_2d_wg(kDescA, bar, A_smem, k, tile_row); }
    #else
      if (is_dxa_warp) {
      #if LATE
        // The buffer is released: poison it before the reload.
        auto words = reinterpret_cast<volatile uint32_t *>(A_smem);
        const uint32_t count = (a_elems + kBLdm * ctx::xtileN) * sizeof(ctx::input_t) / sizeof(uint32_t);
        for (uint32_t i = vx_thread_id(); i < count; i += VX_CFG_NUM_THREADS) {
          words[i] = 0x5a5a5a5a;
        }
        vx_fence();
      #endif
        vx_barrier_expect_tx(bar, 2);  // Two pending transactions: A + B
        vx_dxa_issue_2d_wg(kDescA, bar, A_smem, k, tile_row);
        vx_dxa_issue_2d_wg(kDescB, bar, B_smem, b_c0(k), b_c1(k));
      }
    #endif
    #ifdef SW_LOAD_A
      // Cooperative load A row-major (matches DXA row-major layout).
      uint32_t a_size = cta_M * ctx::tileK;
      for (size_t i = 0; i < a_size; i += num_threads) {
        size_t idx = i + tid;
        size_t r = idx / ctx::tileK;
        size_t c = idx % ctx::tileK;
        A_smem[r * ctx::tileK + c] = pA[(tile_row + r) * K + (k + c)];
      }
    #endif
    #ifdef SW_LOAD_B
      // Cooperative load B block-major (matches DXA BlockMajor LAYOUT / bbuf).
      uint32_t b_size = ctx::tileK * ctx::xtileN;
      for (size_t i = 0; i < b_size; i += num_threads) {
        size_t idx = i + tid;
        size_t r = idx / ctx::xtileN;
        size_t c = idx % ctx::xtileN;
        B_smem[ctx::b_blockmajor_idx(r, c)] = pB[(k + r) * N + (tile_col + c)];
      }
    #endif
    (void)A_smem; (void)B_smem; (void)bar; (void)k;
  };

#if defined(WGMMA_RS) && (WGMMA_NRC <= 16)
  size_t a_lane_off = ctx::lane_offset<ctx::fragment_a>(ctx::tileK);
#endif

  // One WGMMA group per K tile, on barrier 2 (the staging barriers use 0 and 1).
  ctx::commit_groups<1> cg(2, get_local_group_id(), num_bar_warps, num_bar_warps);

#if LATE
  uint32_t late_step = 0;
#endif

  // One WGMMA accumulation step out of the given buffer pair.
  auto compute_tile = [&](ctx::input_t* A_smem, ctx::input_t* B_smem) {
  #if LATE
    if ((late_step++ % num_warps) == warp_rank) {
      const uint32_t t0 = csr_read(VX_CSR_MCYCLE);
      while (uint32_t(csr_read(VX_CSR_MCYCLE)) - t0 < LATE) {
      }
    }
  #endif
    auto A_warp = A_smem + warp_rank * ctx::xtileM * ctx::tileK;
    // B layout in SMEM: block-major (stride 0), or K-major under B_KMAJOR.
    auto desc_b = vt::vx_make_smem_desc(B_smem, kBLdmBytes, kSwizzleB);
#if defined(WGMMA_RS) && (WGMMA_NRC <= 16)
    // RS: A from registers, B from smem (NRC <= 16 only)
    ctx::fragment_a fragA;
    ctx::load_matrix_sync(fragA, A_warp, ctx::tileK, a_lane_off);
    ctx::mma_async(fragC, fragA, desc_b, fragC);
  #else
    // SS: both from smem
    auto desc_a = vt::vx_make_smem_desc(A_warp, ctx::tileK * sizeof(ctx::input_t), kSwizzleA);
    ctx::mma_async(fragC, desc_a, desc_b, fragC);
  #endif
    cg.commit_group();
  };

  uint32_t num_k_tiles = K / ctx::tileK;

#ifdef DXA_DOUBLE_BUFFER
  // Software pipeline over the two buffers: stage tile i+1 into the OTHER
  // buffer, wait for tile i, compute it, toggle. A buffer's barrier completes
  // once per staging (expect_tx events + all warps); its readers are released
  // by the commit-group wait before it is re-staged. Loop-carried state is
  // {A_cur, B_cur, bar_cur} mutated by XOR — no arrays, no unrolling, no
  // object reloads.
  load_tile(A_cur, B_cur, bar_cur, 0);
#if KUNROLL > 1
#pragma unroll KUNROLL
#endif
  for (uint32_t i = 0; i < num_k_tiles; ++i) {
    if (i + 1 < num_k_tiles) {
      // Prefetch tile i+1 into the other buffer, tile i-1's, while tile i
      // waits and is computed: tile i-1's group has read its operands.
      cg.wait_group<0>();
      load_tile(reinterpret_cast<ctx::input_t*>(
                    reinterpret_cast<uintptr_t>(A_cur) ^ a_tog),
                reinterpret_cast<ctx::input_t*>(
                    reinterpret_cast<uintptr_t>(B_cur) ^ b_tog),
                bar_cur ^ kBarTog, (i + 1) * ctx::tileK);
    }
    vx_barrier(bar_cur, num_bar_warps);   // tile i staged
    compute_tile(A_cur, B_cur);
    A_cur = reinterpret_cast<ctx::input_t*>(
                reinterpret_cast<uintptr_t>(A_cur) ^ a_tog);
    B_cur = reinterpret_cast<ctx::input_t*>(
                reinterpret_cast<uintptr_t>(B_cur) ^ b_tog);
    bar_cur ^= kBarTog;
  }
#else
  // Serial single-buffer schedule: stage and compute alternately in buf0.
  load_tile(A_cur, B_cur, bar_cur, 0);
#if KUNROLL > 1
#pragma unroll KUNROLL
#endif
  for (uint32_t i = 0; i < num_k_tiles; ++i) {
    if (i != 0) {
      // Only the loader waits for tile i-1's operands to be read before it
      // restages buf0; the others pass the staging barrier after its wait.
      if (is_dxa_warp) {
        cg.wait_group<0>();
      }
      load_tile(A_cur, B_cur, bar_cur, i * ctx::tileK);
    }
    vx_barrier(bar_cur, num_bar_warps);   // tile i staged
    compute_tile(A_cur, B_cur);
  }
#endif

  // Store the computed C tile to global memory.
  auto pTileC = pC + (tile_row + warp_rank * ctx::xtileM) * N + tile_col;
  ctx::store_matrix_sync(pTileC, fragC, N);
}
