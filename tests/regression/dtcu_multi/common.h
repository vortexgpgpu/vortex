#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>
#include <dtcu_cfg.h>   // DTCU_ENGINE_{SOCKET,CLUSTER}

#ifndef ITYPE
#define ITYPE fp16
#endif

#ifndef OTYPE
#define OTYPE fp32
#endif

// dtcu_multi: several CTAs submit many GEMM descriptors to both engines at the
// same time and keep their own memory traffic going while they wait.

#define MULTI_MAX_JOBS 64
#define MULTI_MAX_CTAS 64

// Warp mode (-w): one CTA whose threads all execute the same start instruction.
#define MULTI_WARP_JOBS    4
#define MULTI_WARP_THREADS 32

// Scratch memory of one CTA: SCRATCH_LINES cache lines, one word used in each.
// A round loads, changes and stores every one of them.
#define SCRATCH_LINES 24
#define SCRATCH_BYTES (SCRATCH_LINES * 64)

// Rounds a CTA waits for one descriptor before it gives up. A descriptor of this
// test finishes within a few thousand cycles; the bound turns a lost completion
// flag into a reported error instead of an endless run.
#define MULTI_WAIT_LIMIT 20000u

// The value a scratch word takes in a round: the kernel and the host use this
// one definition.
static inline uint32_t scratch_next(uint32_t v, uint32_t i, uint32_t round) {
  return v * 1664525u + 1013904223u + i + round;
}

typedef struct {
  uint32_t engine;     // DTCU_ENGINE_SOCKET or DTCU_ENGINE_CLUSTER: which start instruction
  uint32_t pad;
  uint64_t desc_addr;
} job_t;

// Control block. The two counters are shared by all CTAs and touched with
// atomics only. Every other word is written by exactly one CTA and read by
// the host after the launch.
typedef struct {
  uint32_t arrive;                       // CTA numbers
  uint32_t next_job;                     // job dispenser
  uint32_t pad[14];                      // the counters have a line of their own
  uint32_t ticket[MULTI_MAX_JOBS];       // ticket of the accepted start
  uint32_t retries[MULTI_MAX_JOBS];      // starts answered with ticket 0 before it
  uint32_t done_val[MULTI_MAX_JOBS];     // the done word; 0 = gave up waiting
  uint32_t taker[MULTI_MAX_JOBS];        // 1 + core id of the CTA that submitted the job
  uint32_t rounds[MULTI_MAX_CTAS];       // scratch rounds of each CTA
  uint32_t core_of_cta[MULTI_MAX_CTAS];  // 1 + core id
  // warp mode: what every thread of the warp received
  uint32_t warp_ticket[MULTI_WARP_JOBS][MULTI_WARP_THREADS];
  uint32_t warp_done[MULTI_WARP_JOBS][MULTI_WARP_THREADS];
} ctl_t;

typedef struct {
  uint32_t num_jobs;
  uint32_t warp_mode;     // 1: every thread of the CTA submits (see kernel.cpp)
  uint64_t jobs_addr;     // job_t[num_jobs]
  uint64_t ctl_addr;      // ctl_t
  uint64_t scratch_addr;  // SCRATCH_BYTES per CTA
} kernel_arg_t;

#endif
