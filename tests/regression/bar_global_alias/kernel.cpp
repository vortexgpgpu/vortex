#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include <vx_barrier.h>
#include "common.h"

// A local barrier and a global barrier with the same id are distinct
// objects. Exactly one local generation completes between the two phase
// samples, so the phase must flip; the intervening global generation must
// not flip it back. If the two share one barrier-state entry (the global
// bit missing from the state index), the global completion flips the
// shared phase and the samples come out equal.
//
// Sampling with arrive() keeps the test non-blocking: aliasing shows up as
// a phase mismatch, not a hang.
__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  vortex::barrier  local(BAR_ALIAS_ID);
  vortex::gbarrier global(BAR_ALIAS_ID);

  auto p0_ptr = reinterpret_cast<uint32_t*>(arg->p0_addr);
  auto p1_ptr = reinterpret_cast<uint32_t*>(arg->p1_addr);

  auto cid = vx_core_id();
  auto wid = vx_warp_id();
  auto tid = vx_thread_id();

  // Every warp arrives, so this local generation completes and advances
  // the local phase exactly once.
  uint32_t p0 = local.arrive();

  // One full global generation on the same id.
  global.arrive_and_wait();

  uint32_t p1 = local.arrive();

  if (wid == 0 && tid == 0) {
    p0_ptr[cid] = p0;
    p1_ptr[cid] = p1;
  }
}
