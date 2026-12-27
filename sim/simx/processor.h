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

#pragma once

#include <stdint.h>
#include <functional>

namespace vortex {

class RAM;
class Memory;
class ProcessorImpl;

class Processor {
public:
  Processor();
  ~Processor();

  void attach_ram(RAM* mem);

  void reset();

  int run();

  // End the simulation: a run() in progress returns after its current cycle,
  // and later ones on this processor after their first. For a host going away
  // with a launch still running, at close or exit (see SimPlatform::shutdown).
  void shutdown();

  // Advance the simulator by one cycle. On the first call after a
  // reset() (or on the very first call), the KMU is started so warps
  // dispatch into the cluster. Returns true while work remains
  // (clusters running or channels carrying packets); false once the
  // program has finished and the channels have drained.
  //
  // Used by external simulators that drive Vortex's clock from their
  // own event loop (SST in sim/simx/sst/, gem5 in sim/simx/gem5/).
  bool cycle();

  // Start a launch for cycle() to run, as run() does at its top: the
  // per-launch reset, the KMU, and the profiling window.
  void start_launch();

  void start_kmu();

  bool any_running() const;

  class Core* get_first_core() const;

  // Install a hook that mirrors every accepted memory request to an
  // external simulator (e.g. SST memHierarchy) for timing observability.
  // Host-side plumbing like attach_ram: the local data path stays in
  // Vortex's RAM.
  void set_mem_telemetry_hook(std::function<void(const struct MemReq&)> hook);

  int dcr_write(uint32_t addr, uint32_t value);

  int dcr_read(uint32_t addr, uint32_t tag, uint32_t* value);

  // Device-memory access through the command processor's port into the
  // last-level cache, when the configuration has one (VX_CFG_CP_ON_LLC). A
  // write returns once every request entered the port; the next launch is
  // ordered behind it. A read returns with its data.
  void cp_mem_write(uint64_t addr, const void* src, uint64_t size, bool noalloc);

  void cp_mem_read(uint64_t addr, void* dst, uint64_t size);

  // The command processor's DMA is a client of the last-level cache, of
  // this size in bytes.
  bool cp_llc_client() const;
  uint64_t cp_llc_size() const;

private:
  ProcessorImpl* impl_;
};

}
