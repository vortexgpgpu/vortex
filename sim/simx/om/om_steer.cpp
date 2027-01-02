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

#include "om_steer.h"
#include "debug.h"

using namespace vortex;

OmSteer::OmSteer(const SimContext &ctx, const char *name)
    : SimObject<OmSteer>(ctx, name)
    , ReqIn(this, 2)
    , RspOut(this)
    , ReqOut(this)
    , RspIn(this, 2)
    , OmOut(this)
    , FlushReqOut(this)
    , FlushAckIn(this, 2) {}

void OmSteer::on_reset() {
  flush_ = Flush::Idle;
}

void OmSteer::on_tick() {
  // Only the L2 leg answers: aperture stores are posted. Its reader ticks
  // before the steer and sees a response a cycle on either way, so it is
  // sent registered, which also lets it cross a domain boundary.
  if (!RspIn.empty() && RspOut.try_send(RspIn.peek(), 1)) {
    RspIn.pop();
  }

  if (!FlushAckIn.empty()) {
    FlushAckIn.pop();
    assert(flush_ == Flush::Wait);
    flush_ = Flush::Pass;
  }

  if (!ReqIn.empty()) {
    auto &req = ReqIn.peek();
    // each leg is a registered output (OUT_BUF 3)
    if (is_aperture(req)) {
      if (OmOut.try_send(req, 1)) {
        DT(3, this->name() << " om-req: " << req);
        ReqIn.pop();
      }
    } else if (req.flags.flush && flush_ != Flush::Pass) {
      if (flush_ == Flush::Idle) {
        FlushReqOut.send(req.flags.fence_op, 1);
        flush_ = Flush::Wait;
      }
    } else if (ReqOut.try_send(req, 1)) {
      if (req.flags.flush) {
        flush_ = Flush::Idle;
      }
      ReqIn.pop();
    }
  }
}
