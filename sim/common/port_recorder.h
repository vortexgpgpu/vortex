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

#include <verilated.h>
#include <verilated_syms.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace vortex {

// Records, at every model evaluation, the value of each signal of the
// modules made public by the SAIF build's .vlt (their ports). The Xilinx DUT
// flow replays the recording into the post-route netlist of the same module, so
// its netlist SAIF is driven by the workload that produced the RTL SAIF.
// The simulator samples after every evaluation, and also just before each
// rising clock edge, so a replay can apply what the edge samples separately
// from what changes with it.
// Format (text): "scope <name>", "var <id> <bits> <scope-index> <name>", then
// per sample "#<step>" followed by "<id> <hex>" for each signal that changed.
class PortRecorder {
public:
  PortRecorder() = default;
  ~PortRecorder() { close(); }

  static std::string path_for(const char *saif_file) {
    std::string path(saif_file ? saif_file : "trace.saif");
    const std::string ext = ".saif";
    if (path.size() > ext.size() && path.compare(path.size() - ext.size(), ext.size(), ext) == 0)
      path.resize(path.size() - ext.size());
    return path + ".ports";
  }

  void open(VerilatedContext *context, const std::string &path) {
    fp_ = std::fopen(path.c_str(), "w");
    if (!fp_) {
      std::fprintf(stderr, "Error: cannot open port recording %s\n", path.c_str());
      return;
    }
    std::fprintf(fp_, "vxports 1\n");
    std::vector<std::string> scopes;
    for (const auto &s : *context->scopeNameMap()) {
      auto vars = s.second->varsp();
      if (!vars)
        continue;
      int scope_id = -1;
      for (auto &v : *vars) {
        auto &var = v.second;
        if (var.isParam() || var.udims() > 1)
          continue;
        if (scope_id < 0) {
          scope_id = scopes.size();
          scopes.push_back(s.first);
          std::fprintf(fp_, "scope %s\n", s.first);
        }
        int elems = var.udims() ? var.elements(1) : 1;
        int low = var.udims() ? var.low(1) : 0;
        for (int i = 0; i < elems; ++i) {
          sig_t sig;
          sig.bits = var.entBits();
          sig.bytes = var.entSize();
          sig.datap = static_cast<const uint8_t *>(var.datap());
          if (var.udims())
            sig.datap += i * sig.bytes;
          sig.last.assign(sig.bytes, 0);
          std::string name = v.first;
          if (var.udims())
            name += "[" + std::to_string(low + i) + "]";
          std::fprintf(fp_, "var %zu %u %d %s\n", sigs_.size(), sig.bits, scope_id, name.c_str());
          sigs_.push_back(std::move(sig));
        }
      }
    }
  }

  void sample(uint64_t step) {
    if (!fp_)
      return;
    bool stamped = false;
    for (size_t i = 0; i < sigs_.size(); ++i) {
      auto &sig = sigs_[i];
      if (step != 0 && std::memcmp(sig.last.data(), sig.datap, sig.bytes) == 0)
        continue;
      std::memcpy(sig.last.data(), sig.datap, sig.bytes);
      if (!stamped) {
        std::fprintf(fp_, "#%lu\n", (unsigned long)step);
        stamped = true;
      }
      std::fprintf(fp_, "%zu ", i);
      int nibbles = (sig.bits + 3) / 4;
      for (int n = nibbles - 1; n >= 0; --n) {
        int byte = n / 2;
        int v = (sig.last[byte] >> ((n & 1) * 4)) & 0xf;
        if (n == nibbles - 1 && (sig.bits % 4))
          v &= (1 << (sig.bits % 4)) - 1;
        std::fputc("0123456789abcdef"[v], fp_);
      }
      std::fputc('\n', fp_);
    }
  }

  void close() {
    if (fp_) {
      std::fclose(fp_);
      fp_ = nullptr;
    }
  }

private:
  struct sig_t {
    uint32_t bits;
    uint32_t bytes;
    const uint8_t *datap;
    std::vector<uint8_t> last;
  };
  std::vector<sig_t> sigs_;
  FILE *fp_ = nullptr;
};

} // namespace vortex
