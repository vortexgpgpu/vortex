#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

#ifndef ITYPE
#define ITYPE fp16
#endif
#ifndef OTYPE
#define OTYPE fp32
#endif

#include <dtcu_cfg.h>   // DTCU_ENGINE_{SOCKET,CLUSTER}

#define SYNC_MODE_ORDER 0 // another core reads D as soon as it sees the flag, while L2 is under store pressure
#define SYNC_MODE_STORM 1 // every thread of every CTA polls the flag without a pause
#define SYNC_MODE_MIX   2 // all threads load and store cold lines while the engines run back to back

#define SYNC_WITNESS  16  // rows of D the observer reads per round: the last ones, the engine stores them last
#define SYNC_MAX_CTAS 64  // bounds the rounds too

typedef struct {
  uint32_t mode;
  uint32_t engine;      // DTCU_ENGINE_SOCKET or DTCU_ENGINE_CLUSTER
  uint32_t both;        // MIX: odd rounds go to the other engine
  uint32_t rounds;      // one descriptor per round
  uint32_t M, N;        // of every descriptor (one D per round, N words per row)
  uint32_t submit_core; // ORDER: the core that submits (core 0 observes, the others make the store pressure)
  uint32_t noise;       // ORDER: warps per pressure core
  uint32_t own_noise;   // ORDER: warps of the submitting core that also make store pressure
  uint32_t spin_limit;  // polls before a thread gives up (a lost flag must end the test, not hang it)
  uint32_t num_cores;
  uint32_t noise_lines; // cold lines per thread and warp
  uint64_t desc_addr;   // rounds descriptors
  uint64_t D_addr;      // rounds * M * N words
  uint64_t ctl_addr;    // sync_ctl_t
  uint64_t wit_addr;    // [round][SYNC_WITNESS] words, written by the observer
  uint64_t noise_addr;
} kernel_arg_t;

// every field is accessed with an AMO: it is shared between cores
typedef struct {
  uint32_t round_go;                 // rounds the observers have finished
  uint32_t stop;                     // ends the store pressure
  uint32_t arrive_core[SYNC_MAX_CTAS]; // per core: tickets
  uint32_t observers[SYNC_MAX_CTAS];   // per round: observers that are done
  uint32_t seen[SYNC_MAX_CTAS];        // per CTA: rounds seen (ORDER), threads that saw the flag (STORM)
  uint32_t gave_up;                  // threads that hit the spin limit
  uint32_t where[SYNC_MAX_CTAS];       // per CTA: 1 + core id
} sync_ctl_t;

#endif
