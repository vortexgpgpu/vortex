#include "common.h"
#include <vx_spawn2.h>
#include <vx_dtensor.h>
#include <vx_intrinsics.h>

// One round of this CTA's own memory traffic: a load and a store in each of
// its scratch lines. It keeps the core's dcache and the L2 busy while the
// engines work, so the engines' requests meet a core's requests at every
// arbiter on the way.
static inline void scratch_round(volatile uint32_t* scratch, uint32_t round) {
  for (uint32_t i = 0; i < SCRATCH_LINES; ++i) {
    scratch[i * 16] = scratch_next(scratch[i * 16], i, round);
  }
}

// Warp mode: every thread of the warp executes the same start instruction with
// the same descriptor. The instruction submits once for the whole warp and all
// threads receive the one ticket, so the loop on the ticket stays uniform. The
// jobs run one after the other; each thread records what it received.
static inline void warp_mode(kernel_arg_t* arg) {
  ctl_t* ctl = (ctl_t*)(uintptr_t)arg->ctl_addr;
  const job_t* jobs = (const job_t*)(uintptr_t)arg->jobs_addr;
  const uint32_t tid = (uint32_t)vx_thread_id();
  for (uint32_t j = 0; j < arg->num_jobs; ++j) {
    uint32_t ticket;
    do {
      if (jobs[j].engine == DTCU_ENGINE_CLUSTER) {
        ticket = dtensor_cluster_start(jobs[j].desc_addr);
      } else {
        ticket = dtensor_socket_start(jobs[j].desc_addr);
      }
    } while (ticket == 0);
    ctl->warp_ticket[j][tid] = ticket;
    uint32_t v;
    do {
      v = dtensor_check(jobs[j].desc_addr);
    } while (v == 0);
    ctl->warp_done[j][tid] = v;
  }
}

// dtcu_multi: launched as one single-thread CTA per core. Every CTA takes jobs
// from a shared dispenser and submits each to the engine the job names; a
// start answered with ticket 0 (queue full) is repeated. When the dispenser is
// empty the CTA waits for the completion flags of the jobs it submitted.
__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  if (arg->warp_mode) {
    warp_mode(arg);
    return;
  }
  if (vx_thread_id() != 0)
    return;

  ctl_t* ctl = (ctl_t*)(uintptr_t)arg->ctl_addr;
  const job_t* jobs = (const job_t*)(uintptr_t)arg->jobs_addr;

  const uint32_t me = __atomic_fetch_add(&ctl->arrive, 1u, __ATOMIC_ACQ_REL);
  if (me >= MULTI_MAX_CTAS)
    return;
  const uint32_t core = 1u + (uint32_t)vx_core_id();
  ctl->core_of_cta[me] = core;

  volatile uint32_t* scratch = (volatile uint32_t*)(uintptr_t)(arg->scratch_addr + (uint64_t)me * SCRATCH_BYTES);
  uint32_t rounds = 0;

  uint32_t mine[MULTI_MAX_JOBS];
  uint32_t num_mine = 0;

  for (;;) {
    const uint32_t j = __atomic_fetch_add(&ctl->next_job, 1u, __ATOMIC_ACQ_REL);
    if (j >= arg->num_jobs)
      break;
    uint32_t ticket;
    uint32_t retries = 0;
    for (;;) {
      if (jobs[j].engine == DTCU_ENGINE_CLUSTER) {
        ticket = dtensor_cluster_start(jobs[j].desc_addr);
      } else {
        ticket = dtensor_socket_start(jobs[j].desc_addr);
      }
      if (ticket != 0)
        break;
      ++retries;
      scratch_round(scratch, rounds++);
    }
    ctl->ticket[j]  = ticket;
    ctl->retries[j] = retries;
    ctl->taker[j]   = core;
    mine[num_mine++] = j;
    // a round after every submission: the engines are at work from here on
    scratch_round(scratch, rounds++);
  }

  for (uint32_t n = 0; n < num_mine; ++n) {
    const uint32_t j = mine[n];
    uint32_t v = 0;
    for (uint32_t w = 0; w < MULTI_WAIT_LIMIT; ++w) {
      v = dtensor_check(jobs[j].desc_addr);
      if (v != 0)
        break;
      scratch_round(scratch, rounds++);
    }
    ctl->done_val[j] = v;
  }

  ctl->rounds[me] = rounds;
}
