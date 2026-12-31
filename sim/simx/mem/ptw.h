// Copyright © 2019-2026
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0

#pragma once

#include <VX_types.h>
#include <VX_config.h>

#ifdef VX_CFG_VM_ENABLE

#include <cstdint>
#include <memory>
#include <vector>
#include <mem.h>
#include "../types.h"
#include "tlb_types.h"

namespace vortex {

// Shared per-cluster page-table walker complex: VX_CFG_PTW_NUM_WALKERS
// independent level-counted walkers behind the cluster TLB's MSHR, plus
// a small direct-mapped walk cache of non-leaf lookups. PTE fetches go
// through the cluster cache on a dedicated client channel; responses
// demux by walker index carried in the request tag. Faults (invalid or
// permission-failing PTEs) latch first-fault info and terminate the
// device with an error.
class Ptw : public SimObject<Ptw> {
public:
  using Ptr = std::shared_ptr<Ptw>;

  struct PerfStats {
    uint64_t walks = 0;
    uint64_t walk_latency = 0;
    uint64_t wc_hits = 0;
  };

  struct FaultInfo {
    bool     valid = false;
    uint64_t va = 0;
    uint8_t  access = 0;
    bool     amo = false;
  };

  // Miss/fill link to the cluster TLB.
  SimPortIn<TlbReq> ReqIn;
  SimPortOut<TlbRsp> RspOut;

  // PTE-fetch port into the cluster cache.
  SimPortOut<MemReq> MemReqOut;
  SimPortIn<MemRsp> MemRspIn;

  Ptw(const SimContext& ctx, const char* name);
  ~Ptw();

  void set_satp(uint64_t satp);

  // Clears the walk cache.
  void flush_walk_cache();

  // Drops the latched fault report once the host has read it.
  void clear_fault();

  bool busy() const;

  const PerfStats& perf_stats() const { return perf_; }
  const FaultInfo& fault_info() const { return fault_; }

protected:
  void on_reset();
  void on_tick();

private:
  enum WalkerState { W_IDLE, W_REQ, W_WAIT, W_FILL };

  struct Walker {
    WalkerState state = W_IDLE;
    uint64_t vpn = 0;
    TlbAccess access = TlbAccess::Read;
    bool     amo = false;
    uint32_t mshr_slot = 0;
    uint8_t  level = 0;
    uint64_t cur_ppn = 0;
    uint64_t pte_addr = 0;
    uint64_t final_ppn = 0;
    uint16_t flags = 0;
    uint8_t  leaf_level = 0;
    bool     fault = false;
    uint64_t start_cycle = 0;
    uint64_t act_at = 0;  // first cycle the walker's registered state acts
    uint64_t idle_at = 0; // first cycle an idle walker takes a dispatch
  };

  struct WcEntry {
    bool     valid = false;
    uint64_t tag = 0;
    uint64_t table_ppn = 0;
  };

  // A PTE response held in the PTE port's response register.
  struct PteStage {
    bool valid = false;
    uint32_t wid = 0;
    MemRsp rsp;
  };

  // A walk-cache write, landing at the end of the cycle that made it.
  struct WcWrite {
    bool valid = false;
    uint64_t tag = 0;
    uint64_t table_ppn = 0;
  };

  // With several walkers, the PTE port arbiter's response output and the
  // result arbiter's output are registered (the RTL's VX_mem_bus_arb
  // RSP_OUT_BUF and rsp_arb OUT_BUF of 2); with one walker both are wires.
  static constexpr uint32_t RSP_BUF = (VX_CFG_PTW_NUM_WALKERS > 1) ? 1 : 0;

  void on_pte_response(Walker& w, const MemRsp& rsp);
  void raise_fault(const Walker& w);

  std::unique_ptr<SATP_t> satp_;
  std::vector<Walker>     walkers_;
  std::vector<WcEntry>    walk_cache_;
  PteStage pte_stage_;
  WcWrite wc_write_;
  uint32_t mem_rr_ = 0;
  uint32_t rsp_rr_ = 0;
  FaultInfo               fault_;
  PerfStats               perf_;

  friend class SimObject<Ptw>;
};

// Folds the clusters' L2-TLB walker links into the one device-level Ptw:
// the input (cluster) index rides the high bits of `slot` on the way in and
// is stripped off the fill on the way out. Pure routing — the walker itself
// neither knows nor cares how many clusters feed it.
class PtwMux : public SimObject<PtwMux> {
public:
  using Ptr = std::shared_ptr<PtwMux>;

  // Cluster side.
  SimPortInArray<TlbReq> ReqIn;
  SimPortOutArray<TlbRsp> RspOut;

  // Walker side.
  SimPortOut<TlbReq> ReqOut;
  SimPortIn<TlbRsp> RspIn;

  PtwMux(const SimContext& ctx, const char* name, uint32_t num_inputs);
  ~PtwMux();

protected:
  void on_reset();
  void on_tick();

private:
  // High-bit position for the input index: above the L2 TLB's slot space.
  static constexpr uint32_t SLOT_BITS = log2ceil(VX_CFG_L2_TLB_MSHR_SIZE);

  uint32_t num_inputs_;
  uint32_t grant_rr_ = 0;

  friend class SimObject<PtwMux>;
};

} // namespace vortex

#endif // VX_CFG_VM_ENABLE
