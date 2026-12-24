// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "wctl_unit.h"
#include "constants.h"
#include "core.h"
#include "debug.h"
#include "scheduler.h"
#include "sfu_unit.h"
#include <iostream>

using namespace vortex;

static_assert(VX_CFG_NUM_THREADS <= 8 * sizeof(Word), "a thread mask must fit a register");

ThreadMask WctlUnit::next_tmask(const instr_trace_t* trace) const {
  auto wctl_type = std::get<WctlType>(trace->op_type);
  auto &warp = sched_.warp(trace->wid);
  uint32_t num_threads = VX_CFG_NUM_THREADS;
  int32_t thread_last = num_threads - 1;
  for (; thread_last >= 0; --thread_last) {
    if (warp.tmask.test(thread_last)) { break; }
  }
  auto& rs1_data = trace->src_data[0];
  auto& rs2_data = trace->src_data[1];
  if (wctl_type == WctlType::TMC) {
    ThreadMask tmask(num_threads);
    for (uint32_t t = 0; t < num_threads; ++t) {
      tmask.set(t, rs1_data.at(thread_last).u & (Word(1) << t));
    }
    return tmask;
  }
  auto wctlArgs = std::get<IntrWctlArgs>(trace->instr_ptr->get_args());
  auto not_pred = wctlArgs.is_cond_neg;
  ThreadMask pred(num_threads);
  for (uint32_t t = 0; t < num_threads; ++t) {
    auto cond = (rs1_data.at(t).i & 0x1) ^ not_pred;
    pred[t] = warp.tmask.test(t) && cond;
  }
  return pred.any() ? (warp.tmask & pred) : ThreadMask(num_threads, rs2_data.at(thread_last).u);
}

bool WctlUnit::is_shared(const instr_trace_t* trace) const {
  if (!trace->eop) {
    return false;
  }
  auto wctl_type = std::get<WctlType>(trace->op_type);
  if (wctl_type == WctlType::BAR || wctl_type == WctlType::WG_WAIT || wctl_type == WctlType::WSPAWN || wctl_type == WctlType::FRAG_WAIT || wctl_type == WctlType::FRAG_RELEASE) {
    return true;
  }
  if (wctl_type != WctlType::TMC && wctl_type != WctlType::PRED) {
    return false;
  }
  return this->next_tmask(trace).none();
}

bool WctlUnit::process(instr_trace_t *trace, WarpCtl *ctl, WctlShared *shared) {
  bool release_warp = trace->fetch_stall;
  *ctl = WarpCtl(trace->wid, WarpCtl::RELEASE);
  *shared = WctlShared();
  shared->wid = trace->wid;
  auto wctl_type    = std::get<WctlType>(trace->op_type);
  auto &warp = sched_.warp(trace->wid);
  auto instrArgs    = trace->instr_ptr->get_args();
  auto wctlArgs     = std::get<IntrWctlArgs>(instrArgs);
  uint32_t num_threads = VX_CFG_NUM_THREADS;
  auto& rs1_data    = trace->src_data[0];
  auto& rs2_data    = trace->src_data[1];

  uint32_t thread_start = 0;
  for (; thread_start < num_threads; ++thread_start) {
    if (warp.tmask.test(thread_start)) break;
  }
  int32_t thread_last = num_threads - 1;
  for (; thread_last >= 0; --thread_last) {
    if (warp.tmask.test(thread_last)) break;
  }

  // The warp's state changes as the scheduler applies `ctl`; a TMC, PRED,
  // SPLIT or JOIN releases the warp there, an exit retires it.
  switch (wctl_type) {
  case WctlType::TMC:
  case WctlType::PRED: {
    if (trace->eop) {
      ctl->tmask = this->next_tmask(trace);
      ctl->op = ctl->tmask.none() ? WarpCtl::EXIT : WarpCtl::TMC;
      release_warp = false;
    }
  } break;
  case WctlType::WSPAWN: {
    if (trace->eop) {
      // the scheduler releases the warp once the spawned warps launch
      ctl->op = WarpCtl::WSPAWN;
      ctl->num_warps = uint32_t(std::min<Word>(rs1_data.at(thread_last).u, VX_CFG_NUM_WARPS));
      ctl->pc = rs2_data.at(thread_last).u;
      release_warp = false;
    }
  } break;
  case WctlType::SPLIT: {
    ThreadMask then_tmask(num_threads);
    ThreadMask else_tmask(num_threads);
    auto not_pred = wctlArgs.is_cond_neg;
    for (uint32_t t = 0; t < num_threads; ++t) {
      auto cond = (rs1_data.at(t).i & 0x1) ^ not_pred;
      then_tmask[t] = warp.tmask.test(t) && cond;
      else_tmask[t] = warp.tmask.test(t) && !cond;
    }
    bool is_divergent = then_tmask.any() && else_tmask.any();
    auto stack_size = warp.ipdom_stack.size();
    // stack_size captured pre-push is what each pid writes to its
    // dst_data — it's the kernel-visible value at this PC.
    for (uint32_t t = thread_start; t < num_threads; ++t) {
      trace->dst_data[t].i = stack_size;
    }
    if (trace->eop) {
      ctl->op = WarpCtl::SPLIT;
      ctl->tmask = warp.tmask;
      if (is_divergent) {
        ctl->divergent = true;
        ctl->tmask = (then_tmask.count() <= else_tmask.count()) ? then_tmask : else_tmask;
        ctl->pc = trace->PC + 4;
        ++divergence_;
      }
      release_warp = false;
    }
  } break;
  case WctlType::JOIN: {
    if (trace->eop) {
      ctl->op = WarpCtl::JOIN;
      ctl->stack_ptr = rs1_data.at(thread_last).u;
      release_warp = false;
    }
  } break;
  case WctlType::BAR: {
    uint32_t arg1 = rs1_data[thread_last].u;
    uint32_t arg2 = rs2_data[thread_last].u;
    uint32_t bar_id = bar_decode_id(arg1, VX_CFG_NUM_BARRIERS);
    bool is_sync_bar = (bool)wctlArgs.is_sync_bar;
    // rs2[31] flags expect_tx semantics on the same opcode as barrier_arrive.
    // Lower bits carry the count of pending transactions to register.
    bool is_tx_expect = wctlArgs.is_bar_arrive && ((arg2 >> 31) & 0x1);
    if (wctlArgs.is_bar_arrive) {
      // BAR.ARRIVE writes back the current barrier phase (sampled before this op modifies it).
      uint32_t phase = sched_.barrier_unit().get_phase(bar_id) & 0x1u;
      for (uint32_t t = thread_start; t < num_threads; ++t) {
        if (!warp.tmask.test(t)) continue;
        trace->dst_data[t].i = phase;
      }
    }
    if (trace->eop) {
      const bool has_tx_arrive = is_tx_expect && ((arg2 >> 30) & 0x1);
#ifdef BAR_ARRIVE_TX_ENABLE
      const bool is_tx_arrive = has_tx_arrive;
#else
      VX_ASSERT(!has_tx_arrive, "barrier arrive.expect_tx (rs2[30]) needs VX_CFG_BAR_ARRIVE_TX_ENABLE and DXA");
      const bool is_tx_arrive = false;
#endif
      if (is_tx_arrive) {
        // arrive.expect_tx: rs2[15:0] transactions, then one arrival on a
        // local barrier of rs2[29:16] arrivals; transaction completions
        // release local barriers only
        uint32_t tx_count = arg2 & 0xffff;
        uint32_t arrivals = (arg2 >> 16) & 0x3fff;
        // the RTL decodes the count modulo its event counter
        VX_ASSERT(tx_count >= 1 && tx_count <= VX_CFG_MAX_BAR_EVENTS, "arrive.expect_tx count outside 1..VX_CFG_MAX_BAR_EVENTS");
        constexpr uint32_t max_arrivals = VX_CFG_NUM_WARPS + VX_CFG_TCU_UMMA_ENABLED;
        VX_ASSERT(arrivals >= 1 && arrivals <= max_arrivals, "arrive.expect_tx arrival count out of range");
        VX_ASSERT((arg1 >> 31) == 0, "arrive.expect_tx on a global barrier");
        shared->set_bar({BarReq::ARRIVE, bar_id, arrivals, trace->wid, false, tx_count});
      } else if (is_tx_expect) {
        // Pre-register pending transaction event(s); does not advance arrival count.
        uint32_t tx_count = arg2 & 0x7fffffff;
        // the RTL decodes the count modulo its event counter
        VX_ASSERT(tx_count >= 1 && tx_count <= VX_CFG_MAX_BAR_EVENTS, "expect_tx count outside 1..VX_CFG_MAX_BAR_EVENTS");
        shared->set_bar({BarReq::ATTACH, bar_id, tx_count, trace->wid, false});
      } else if (trace->wb || is_sync_bar) {
        // a local barrier's participants are the warps and, with UMMA, a tc.commit;
        // a global one's (rs1[31]) are the device's cores
        constexpr uint32_t max_arrivals = VX_CFG_NUM_WARPS + VX_CFG_TCU_UMMA_ENABLED;
        constexpr uint32_t max_cores = VX_CFG_NUM_CORES * VX_CFG_NUM_CLUSTERS;
        VX_ASSERT((arg1 >> 31) != 0 || (arg2 >= 1 && arg2 <= max_arrivals), "barrier arrival count out of range");
        VX_ASSERT((arg1 >> 31) == 0 || (arg2 >= 1 && arg2 <= max_cores), "global barrier arrival count out of range");
        shared->set_bar({BarReq::ARRIVE, bar_id, arg2, trace->wid, is_sync_bar});
        if (is_sync_bar) {
          release_warp = false;
        }
      } else {
        // the barrier unit releases the warp once its phase has passed
        shared->set_bar({BarReq::WAIT, bar_id, arg2, trace->wid, false});
        release_warp = false;
      }
    }
  } break;
  case WctlType::WG_WAIT:
    // a barrier wait that leaves the warp's earlier instructions in flight
    if (trace->eop) {
      uint32_t bar_id = bar_decode_id(rs1_data[thread_last].u, VX_CFG_NUM_BARRIERS);
      uint32_t phase = rs2_data[thread_last].u & 0x1u;
      shared->set_bar({BarReq::WAIT, bar_id, phase, trace->wid, false});
      release_warp = false;
    }
    break;
  case WctlType::WSYNC:
    release_warp = true;
    break;
#ifdef VX_CFG_EXT_RASTER_ENABLE
  case WctlType::FRAG_WAIT:
    // the primitive-order unit resumes the warp once it is admitted
    if (trace->eop) {
      shared->frag = WctlShared::FRAG_WAIT;
      release_warp = false;
    }
    break;
  case WctlType::FRAG_RELEASE:
    if (trace->eop) {
      shared->frag = WctlShared::FRAG_RELEASE;
    }
    break;
#endif
  default:
    std::abort();
  }
  return release_warp;
}

void WctlUnit::apply(const WctlShared &shared) {
  if (shared.bar_valid) {
    bar_req_out_.send(shared.bar_req, 1);
  }
#ifdef VX_CFG_EXT_RASTER_ENABLE
  if (shared.frag == WctlShared::FRAG_WAIT) {
    frag_order_->wait(shared.wid);
  } else if (shared.frag == WctlShared::FRAG_RELEASE) {
    frag_order_->post_release(shared.wid);
  }
#endif
}
