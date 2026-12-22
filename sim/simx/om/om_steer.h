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

// The OM fork on a socket->L2 trunk input. An aperture store is
// an ordinary IO store to every cache level; here it leaves the trunk for the
// OM ingress, posted, and everything else goes on to the L2. The fork holds a
// flush token until the OM has drained, so the token cannot pass an export the
// trunk carried before it.
class OmSteer : public SimObject<OmSteer> {
public:
  using Ptr = std::shared_ptr<OmSteer>;

  SimPortIn<MemReq> ReqIn; // from the socket
  SimPortOut<MemRsp> RspOut;
  SimPortOut<MemReq> ReqOut; // to the L2
  SimPortIn<MemRsp> RspIn;
  SimPortOut<MemReq> OmOut;     // aperture stores -> OM ingress
  SimPortOut<uint32_t> FlushReqOut; // a flush token is held: its fence operation
  SimPortIn<bool> FlushAckIn;       // the OM side was flushed after the request

  OmSteer(const SimContext &ctx, const char *name);

  static bool is_aperture(const MemReq &req) {
    return req.flags.io && req.addr >= VX_MEM_OM_BASE_ADDR && req.addr < VX_MEM_OM_END_ADDR;
  }

protected:
  void on_reset();
  void on_tick();
  // a flush token held toward the OM
  bool busy() const { return flush_ != Flush::Idle; }

private:
  enum class Flush { Idle,
                     Wait,
                     Pass };
  Flush flush_ = Flush::Idle;

  friend class SimObject<OmSteer>;
};

} // namespace vortex
