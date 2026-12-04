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

#include "local_mem_switch.h"

using namespace vortex;

LocalMemSwitch::LocalMemSwitch(const SimContext &ctx, const char *name)
    : SimObject<LocalMemSwitch>(ctx, name)
    , ReqInDC(this, 1)
    , ReqInLmem(this, 1)
    , RspOut(this)
    , ReqOutLmem(this)
    , RspInLmem(this)
    , ReqOutDC(this)
    , RspInDC(this) {
  ReqInDC.bypass_to(ReqOutDC);
  ReqInLmem.bypass_to(ReqOutLmem);
}

void LocalMemSwitch::on_tick() {
  // process outgoing responses
  if (!RspInLmem.empty()) {
    auto& out_rsp = RspInLmem.peek();
    if (RspOut.try_send(out_rsp, 1)) {
      DT(4, this->name() << " lmem-rsp: " << out_rsp);
      RspInLmem.pop();
    }
  }
  if (!RspInDC.empty()) {
    auto& out_rsp = RspInDC.peek();
    if (RspOut.try_send(out_rsp, 1)) {
      DT(4, this->name() << " dc-rsp: " << out_rsp);
      RspInDC.pop();
    }
  }
}
