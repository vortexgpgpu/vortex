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

class LocalMemSwitch : public SimObject<LocalMemSwitch> {
public:
  using Ptr = std::shared_ptr<LocalMemSwitch>;

  // The LSU's request lanes toward each output buffer: wires to ReqOutDC and
  // ReqOutLmem. The LSU splits the request by address and checks each
  // buffer's room on its own outputs, which is the switch's ready.
  SimPortIn<LsuReq> ReqInDC;
  SimPortIn<LsuReq> ReqInLmem;
  SimPortOut<LsuRsp> RspOut;

  SimPortOut<LsuReq> ReqOutLmem;
  SimPortIn<LsuRsp> RspInLmem;

  SimPortOut<LsuReq> ReqOutDC;
  SimPortIn<LsuRsp> RspInDC;

  LocalMemSwitch(const SimContext &ctx, const char *name);

protected:
  void on_tick();
  bool busy() const { return false; }  // no work beyond its inputs

private:
  friend class SimObject<LocalMemSwitch>;
};

}
