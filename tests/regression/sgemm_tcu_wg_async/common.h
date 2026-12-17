#ifndef _SGEMM_TCU_WG_ASYNC_COMMON_H_
#define _SGEMM_TCU_WG_ASYNC_COMMON_H_

#include <stdint.h>

#ifndef WGMMA_NRC
#define WGMMA_NRC 8
#endif

#ifndef ITYPE
#define ITYPE fp16
#endif

#ifndef OTYPE
#define OTYPE fp32
#endif

// Each CTA has one producer warp, which stages A and B with DXA, and consumer
// warps, which run the WGMMAs. Two barriers hand each stage over: `full` and
// `empty`.
// 0: wgmma_sync and the barriers' own arrive and wait, which drain the warp.
// 1: wgmma_async with the same barriers: the issue slot alone is decoupled.
// 2: wgmma_async with wg_commit and wg_wait, so a stage is released once the
//    WGMMAs that read it have read their operands, not when they complete.
#ifndef ASYNC
#define ASYNC 2
#endif

// Shared-memory ring depth: stages of A and B staged or in use. 1 gives no
// overlap between staging and computing.
#ifndef STAGES
#define STAGES 2
#endif

// WGMMAs per stage; ASYNC=2 ends each stage with one wg_commit.
#ifndef KSUB
#define KSUB 2
#endif

// Warpgroups per CTA. They compute different rows from one shared B stage.
#ifndef WGS
#define WGS 1
#endif

// B staged K-major (xtileN rows of one stage's K) instead of block-major.
#ifndef B_KMAJOR
#define B_KMAJOR 0
#endif

// One consumer of each CTA, a different one per stage, starts its WGMMAs this
// many cycles late, and the producer overwrites a released stage before it
// reloads it. A stage released before every warp has read it gives a wrong
// result; a lost release hangs.
#ifndef LATE
#define LATE 0
#endif

typedef struct {
  uint32_t M, N, K;
  uint64_t A_addr;
  uint64_t B_addr;
  uint64_t C_addr;
} kernel_arg_t;

#endif
