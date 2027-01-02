// Copyright © 2019-2026
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0

#pragma once

#include <VX_config.h>

#ifdef VX_CFG_VM_ENABLE

#include "../types.h"
#include "mmu_tlb.h"
#include "tlb_types.h"
#include <cstdint>
#include <deque>
#include <memory>
#include <queue>
#include <vector>

namespace vortex {

// Shared per-cluster TLB. Serves miss traffic from every L1 TLB in the
// cluster through VX_CFG_L2_TLB_NUM_PORTS pipelined lookup ports (each one
// per tick, latency-deep, fed by its share of the sockets), sharing
// a set-associative main array plus a small fully-associative megapage
// side array, and a VPN-dedup MSHR (one allocation per tick): concurrent misses on one VPN from
// any clients share a single walk. A filled entry answers its requesters one
// a cycle, through the response arbiter of each requester's port, and stays
// joinable until the last has drained, as the RTL's VX_tlb_mshr.
class L2Tlb : public SimObject<L2Tlb> {
public:
  using Ptr = std::shared_ptr<L2Tlb>;

  struct PerfStats {
    uint64_t reads = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t mshr_dedups = 0;
  };

  // Client side (one pair per L1 TLB instance, indexed by client_id).
  SimPortInArray<TlbReq> ReqIn;
  SimPortOutArray<TlbRsp> RspOut;

  // Walker side.
  SimPortOut<TlbReq> PtwReqOut;
  SimPortIn<TlbRsp> PtwRspIn;

  // client_ports[c]: the lookup port client c's socket feeds.
  L2Tlb(const SimContext &ctx, const char *name, const std::vector<uint32_t> &client_ports);
  ~L2Tlb();


  // True while any lookup, miss, or response is still in flight —
  // folded into the cluster's running() so completion cannot outrun
  // a pending walk.
  // True while any lookup, response, or walk is outstanding. Only the
  // channel traffic is visible to the platform, so this covers the rest.
  bool busy() const;

  // Invalidate every entry: a satp commit (Cluster::set_mmu_satp).
  void flush();

  // Distinct L1 miss stations one shared entry can serve.
  static constexpr size_t MAX_REQUESTERS_PER_ENTRY = 4;

  const PerfStats& perf_stats() const { return perf_; }

protected:
  void on_reset();
  void on_tick();

private:
  struct Entry {
    bool     valid = false;
    bool     mru = false;
    uint64_t vpn = 0;
    uint64_t ppn = 0;
    uint16_t flags = 0;
    uint8_t level = 0; // 1: a 2 MB entry, tagged by vpn >> TLB_VPN_LEVEL_BITS
  };

  // An entry holds its walk's result once filled and drains one requester a
  // cycle; it stays live, and a same-page miss joins it (a faulted one
  // included), until the drain selects it with an empty queue and nothing
  // joins it that cycle.
  struct MshrEntry {
    bool      valid = false;
    bool      issued = false;
    bool filled = false;
    bool fault = false;
    uint64_t  vpn = 0;
    TlbAccess access = TlbAccess::Read;  // allocating requester's intent,
    bool      amo = false;               // checked at walk time
    uint64_t ppn = 0;
    uint16_t flags = 0;
    uint8_t level = 0;
    std::deque<std::pair<uint32_t, uint32_t>> requesters; // (client, slot), arrival order
  };

  // A set-array hit's entry is returned in `bump`, for the MRU bump when its
  // response leaves; a megapage hit returns nullptr.
  bool lookup(uint64_t vpn, uint64_t *ppn, uint16_t *flags, uint8_t *level, Entry **bump);
  void fill(uint64_t vpn, uint64_t ppn, uint16_t flags, uint8_t level);
  void fill_set(uint64_t vpn, uint64_t ppn, uint16_t flags, uint8_t level);

  uint32_t num_clients_;
  uint32_t num_sets_;
  std::vector<uint32_t> client_port_;               // [client] lookup port
  std::vector<std::vector<uint32_t>> port_clients_; // [port] its clients, ascending
  std::vector<uint32_t> rr_client_;                 // [port] next client index to try
  uint32_t rr_miss_ = 0;                            // first port the next miss allocation tries
  uint32_t rr_walk_ = 0;    // first MSHR entry the next walk issue tries
  uint32_t rr_drain_ = 0;   // first MSHR entry the next drain selection tries
  int drain_sel_ = -1;      // the entry this cycle drains, selected last cycle

  std::vector<std::vector<Entry>> sets_;   // [set][way], 4KB (+ 2 MB with L2_TLB_MEGA_IN_SET) entries
  Tlb                             mega_;   // megapage side array
  std::vector<MshrEntry>          mshr_;
  // Lookup pipe per port: entries carry their ready-cycle so a lookup
  // completes VX_CFG_L2_TLB_LATENCY ticks after acceptance, one per tick.
  std::vector<std::queue<std::pair<uint64_t, TlbReq>>> pipe_;
  // Per port, the response arbiter's two-entry output buffer, taking a hit or
  // a drained fill response a cycle, round-robin; its ready is a register.
  std::vector<std::queue<TlbRsp>> rsp_q_;
  std::vector<uint8_t> rsp_room_; // per port: the buffer's ready as the cycle started
  std::vector<uint8_t> rsp_last_; // per port: the input granted last, 1 for a drain

  // The response arbiter's output buffer depth.
  static constexpr uint32_t RSP_BUF_SIZE = 2;

  PerfStats perf_;

  friend class SimObject<L2Tlb>;
};

} // namespace vortex

#endif // VX_CFG_VM_ENABLE
