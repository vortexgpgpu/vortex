#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// The cp.async test and probe (VX_CFG_EXT_CPA_ENABLE). "data" checks the copy
// semantics on any configuration; "check" adds the A100 timing properties on a
// 32-thread warp; the other tests are the A100 probe's
// (tc_probe/a100_cpa/cpa_probe.cu). One CTA on one core; times are core cycles
// (mcycle).
enum {
  T_DATA = 0,  // copy semantics (all forms, ordering, groups, faults)
  T_LAT,       // dependent-chase latency, one warp
  T_BW,        // copy bandwidth vs warps
  T_ISSUE,     // back-to-back copies (no wait) vs loads
  T_MIX,       // shared-memory readers alone and with copy warps
  T_BANK,      // fill bank conflicts (destination word stride)
  T_BLOCK,     // an independent access right after K outstanding copies
  T_SYNC,      // commit / wait / barrier cost
  T_STAGE,     // producer pipeline over S stages
  T_FE,        // front end: independent ALU / FMA instructions per cycle vs warps
  T_BWU,       // U copies .cg 16 B per commit, S groups in flight
  T_BURST,     // N copies back to back, then wait for all
};

#define RING_MAX   (64 * 1024)   // shared-memory ring (bytes), or the whole local memory if smaller
#define DATA_WORDS 20            // data: result words per thread
#define DATA_MARK  0xeeeeeeeeu   // data: a slot no copy wrote
#define DATA_RAW   0xa5a50000u   // data: the value a thread stores before copying it
#define DATA_FAULT_SRC 0x1       // a wait's fault bits (vx_cpa.h): a bad source,
#define DATA_FAULT_DST 0x2       // a bad destination
#define LINE       128           // chase element stride (bytes)
#define LCG_A      1664525u
#define LCG_C      1013904223u

typedef struct {
  uint32_t test;
  uint32_t mode;     // test-specific variant
  uint32_t size;     // copy bytes per lane
  uint32_t iters;
  uint32_t warm;
  uint32_t nr;       // mix: reader warps
  uint32_t K;        // block: copies per lane; stage: S; bank: stride
  uint32_t riters;   // mix: reader iterations
  uint32_t elements; // cold chase: elements (power of two)
  uint32_t ring;     // shared-memory ring (bytes, a power of two)
  uint64_t chase;    // warm chain (indices, LINE apart) or cold region base
  uint64_t src;      // copy source
  uint64_t span;     // copy source span (bytes; the modulo is a runtime one, as in the A100 probe)
  uint64_t l1line;   // block: an L1-resident line
  uint64_t out;      // per-warp results, 2 x uint64 per warp
} kernel_arg_t;

#endif
