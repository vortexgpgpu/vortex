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

#include "types.h"

namespace vortex {

// A two-input priority mux on a memory port: First goes whenever it has a
// request, Second only in a cycle First has none. Its inputs hold what the
// port's reader held, and it passes a request on in the cycle it arrives, to a
// reader created after it.
// Mirrors: the copy fill mux in hw/rtl/core/VX_lsu_mem_path.sv.
template <typename Req>
class CpaPortMux : public SimObject<CpaPortMux<Req>> {
public:
  SimPortIn<Req> First;
  SimPortIn<Req> Second;
  SimPortOut<Req> Out;

  // capacity: each input's.
  CpaPortMux(const SimContext &ctx, const char *name, uint32_t capacity)
      : SimObject<CpaPortMux<Req>>(ctx, name)
      , First(this, capacity)
      , Second(this, capacity)
      , Out(this) {}

  void on_reset() {}

  void on_tick() {
    if (Out.full())
      return;
    if (!First.empty()) {
      Out.send(First.peek(), 0);
      First.pop();
      return;
    }
    if (!Second.empty()) {
      Out.send(Second.peek(), 0);
      Second.pop();
    }
  }

  bool busy() const { return false; }
};

} // namespace vortex
