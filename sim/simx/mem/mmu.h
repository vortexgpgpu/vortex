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

#include "../types.h"
#include "mmu_tlb.h"
#include "tlb_types.h"
#include <cstdint>
#include <deque>
#include <mem.h>
#include <memory>
#include <optional>
#include <queue>
#include <vector>

namespace vortex {

// L1 TLB stage. Sits on an L1 cache's request path between its clients (the
// socket's cores' coalescers or fetch, or the socket-resident units) and the
// cache ports, one port per client lane; the lanes share the TLB and the miss
// station. Hits translate in place; misses park in a small VPN-dedup miss
// station and are resolved by the shared cluster TLB/PTW over the
// TlbMissOut/TlbFillIn channels, so other requests keep flowing
// (hit-under-miss). Parked requests replay in arrival order per port; the
// one-a-cycle drain waits until the request's lane can take it, its output
// stage for a replay or its kill-response buffer for a kill.
//
// Architecture (per port p):
//   ReqIn[p]  --> [input stage] --> [bypass | TLB lookup | miss station] --> ReqOut[p]
//   RspOut[p] <-- (passthrough)                                         <-- RspIn[p]
class Mmu : public SimObject<Mmu> {
public:
  using Ptr = std::shared_ptr<Mmu>;

  // Upstream side (LSU/coalescer/fetch).
  SimPortInArray<MemReq> ReqIn;
  SimPortOutArray<MemRsp> RspOut;

  // Downstream side (cache cluster).
  SimPortOutArray<MemReq> ReqOut;
  SimPortInArray<MemRsp> RspIn;

  // Miss/fill link to the shared cluster TLB. The miss side is bound with its
  // registered stages (the miss station's issue register, then the TLB bus
  // arbiters'); the cluster TLB binds the fill side with the arbiters'
  // response stages.
  SimPortOut<TlbReq> TlbMissOut;
  SimPortIn<TlbRsp> TlbFillIn;

  // Per client, a level sent when it changes: none of the client's requests
  // is held here, from its arrival on the client's ports until the next stage
  // takes it, a miss-station entry it parked on or a fault it reported
  // included.
  SimPortOutArray<bool> ClientIdleOut;

  // num_clients: clients owning num_ports / num_clients consecutive ports
  // each, with an idle level on ClientIdleOut; 0 for none.
  Mmu(const SimContext& ctx,
      const char* name,
      uint32_t num_ports,
      uint32_t tlb_size,
      uint32_t client_id,
      bool exec_side,
      bool rsp_reg = false,
      bool write_enable = true,
      bool always_join = false,
      bool flush_order = true,
      uint32_t num_clients = 0);

  ~Mmu();

  // The device satp, from the MMU DCRs. Flushes the TLB on change
  // (sfence.vma semantics).
  void set_satp(uint64_t satp);

  // True when no request is parked, no miss is outstanding, and no fault
  // report is queued. Parked work holds no channel packet, so quiescence
  // is not visible to the platform without it.
  bool empty() const;

  // Perf counter accessors.
  uint64_t tlb_reads()    const { return tlb_.reads(); }
  uint64_t tlb_hits()     const { return tlb_.hits(); }
  uint64_t tlb_misses()   const { return tlb_.misses(); }
  uint64_t tlb_evictions()const { return tlb_.evictions(); }

protected:
  void on_reset();
  void on_tick();

private:
  // An entry holds its walk's result once filled and drains one parked
  // request a cycle; it stays live, and a same-page miss joins it, until the
  // drain selects it with an empty queue and nothing parks on it that cycle.
  struct MshrEntry {
    bool valid = false;
    bool issued = false;
    bool filled = false;
    bool fault = false;
    uint64_t vpn = 0;
    uint64_t ppn = 0;
    uint32_t flags = 0;
    uint32_t level = 0;
    std::deque<std::pair<uint32_t, MemReq>> parked; // (port, request)
    uint64_t clients = 0;                           // bit per client that parked on it
  };

  uint32_t client_of(uint32_t port) const { return port / ports_per_client_; }
  bool client_idle(uint32_t client) const;
  bool needs_translation(const MemReq& req) const;
  bool port_parked(uint32_t port) const;
  bool needs_kill_rsp(const MemReq& req) const;
  int  mshr_find(uint64_t vpn) const;
  int  mshr_alloc(uint64_t vpn);
  // How a drain left the selected entry's head request.
  enum class DrainOutcome {
    Held,
    Replayed,
    Killed,
  };
  DrainOutcome drain_parked(uint32_t port, const MemReq &req, const MshrEntry &e);
  TlbAccess access_of(const MemReq& req) const;
  void kill_request(uint32_t port, const MemReq& req);
  void report_fault(uint32_t port, const MemReq &req);

  uint32_t                 num_ports_;
  uint32_t                 ports_per_client_;
  uint32_t                 client_id_;
  bool                     exec_side_;
  // Each response leaves a cycle late through its own stage.
  bool                     rsp_reg_;
  // Clients may write: a parked request keeps its data.
  bool                     write_enable_;
  // Strict same-page order: a request to a page with a live miss-station
  // entry always joins it, not only while its port has requests parked.
  bool always_join_;
  // Writing clients forward flush tokens: one is ordered behind the port's parks.
  bool flush_order_;
  uint32_t                 next_park_port_ = 0;
  uint32_t reserved_port_;
  std::unique_ptr<SATP_t>  satp_;
  Tlb                      tlb_;

  std::vector<MshrEntry>          mshr_;
  uint32_t                        rr_miss_ = 0; // first MSHR entry the next miss issue tries
  uint32_t rr_drain_ = 0;                       // first MSHR entry the next drain selection tries
  int drain_sel_ = -1;                          // the entry this cycle drains, selected last cycle
  // Per-port input stage, fed from ReqIn, oldest first: a request and the
  // cycle it entered. Reserved to its depth, so it never allocates.
  struct StagedReq {
    MemReq req;
    uint64_t cycle;
  };
  std::vector<std::vector<StagedReq>> stage_;
  std::vector<uint8_t> stage_ready_;         // per-port stage ready as the cycle started
  // Per-port kill-response buffer, answering torn-down accesses ahead of the
  // cache's replies; at most KILL_BUF_SIZE deep.
  std::vector<std::queue<MemRsp>> fault_rsp_;
  std::vector<uint8_t> kill_room_; // per-port kill buffer ready as the cycle started
  // Per-port single slot answering a permission fault on a hit; a lane whose
  // slot is still full stalls its next such fault.
  std::vector<std::optional<MemRsp>> pf_slot_;
  std::deque<std::pair<uint32_t, TlbReq>> reports_; // (client, permission fault) awaiting the walker
  std::vector<bool> client_idle_sent_;              // the level last sent on ClientIdleOut

  // A lane's kill-response buffer holds two. Its ready is a register: the
  // drain kills into it while it held fewer as the cycle started.
  static constexpr uint32_t KILL_BUF_SIZE = 2;

  // Requests of one VPN that a single miss-station entry can absorb.
  static constexpr size_t MAX_PARKED_PER_ENTRY = 2;

  // The input stage: a request's TLB tag compare runs as it enters, its
  // lookup a cycle later.
  static constexpr uint64_t INPUT_STAGE_LATENCY = 1;

  // The input stage holds two entries. Its ready is a register: a slot its
  // lookup frees takes a new request from the next cycle.
  static constexpr uint32_t STAGE_SIZE = 2;

  // A port is its client's two-entry output buffer, ahead of the input stage.
  // Its ready is a register too, so a slot freed at the stage reaches the
  // client two cycles later.
  static constexpr uint32_t REQ_IN_SIZE = 2;

  friend class SimObject<Mmu>;
};

} // namespace vortex

#endif // VX_CFG_VM_ENABLE
