// Copyright © 2019-2023
// Licensed under the Apache License, Version 2.0.

// The CP DMA cycle sweep, shared by the RTL testbench and the C++ models so
// both report the same rows.

#pragma once

#include "axi_mem_model.h"
#include <cstdint>
#include <string>
#include <vector>

namespace cpdma {

enum Op : uint8_t { OP_WRITE = 0x01, OP_READ = 0x02, OP_COPY = 0x03 };

inline const char* op_name(uint8_t op) {
  switch (op) {
  case OP_WRITE: return "write";
  case OP_READ:  return "read";
  default:       return "copy";
  }
}

struct Profile {
  const char* name;
  AxiMemSlave::Config host;
  AxiMemSlave::Config dev;
};

// Latencies in cycles at 300 MHz. "ideal" exposes the engine's own
// overhead; "u55c" approximates HBM behind the CP's xbar and slices for the
// device and PCIe for the host; "late" adds host writes visible 200 cycles
// after their response; "pattern" adds per-handshake delays on every
// channel; "bridge" is a device port that holds one read and one write burst
// and moves one read beat per memory round trip.
inline std::vector<Profile> perf_profiles() {
  AxiMemSlave::Config ideal;
  AxiMemSlave::Config hbm;
  hbm.lat_r = 40;
  hbm.lat_b = 20;
  AxiMemSlave::Config pcie;
  pcie.lat_r = 300;
  pcie.lat_b = 60;
  AxiMemSlave::Config late = pcie;
  late.lat_vis = 200;
  AxiMemSlave::Config hbm_pat = hbm;
  hbm_pat.pat_pct = 30;
  hbm_pat.pat_max = 8;
  hbm_pat.seed = 3;
  AxiMemSlave::Config pcie_pat = pcie;
  pcie_pat.pat_pct = 30;
  pcie_pat.pat_max = 8;
  pcie_pat.seed = 5;
  AxiMemSlave::Config bridge;
  bridge.bridge_lat = 40;
  return {
    {"ideal",   ideal,    ideal},
    {"u55c",    pcie,     hbm},
    {"late",    late,     hbm},
    {"pattern", pcie_pat, hbm_pat},
    {"bridge",  pcie,     bridge},
  };
}

struct PerfCase {
  uint8_t  op;
  uint64_t size;
  uint32_t src_off;
  uint32_t dst_off;
};

inline std::vector<PerfCase> perf_cases(bool aligned_only) {
  std::vector<PerfCase> v;
  const uint8_t ops[] = {OP_COPY, OP_WRITE, OP_READ};
  const uint64_t sizes[] = {64, 256, 4096, 65536, 1u << 20};
  for (uint8_t op : ops) {
    for (uint64_t sz : sizes) {
      v.push_back({op, sz, 0, 0});
      if (!aligned_only) {
        v.push_back({op, sz, 8, 0});
        v.push_back({op, sz, 0x3A, 0x11});
        v.push_back({op, sz, 0x11, 0x3A});
      }
    }
  }
  return v;
}

constexpr uint64_t PERF_SRC = 0x1000000;
constexpr uint64_t PERF_DST = 0x3000000;

} // namespace cpdma
