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

// VX_kmu_bus_if — the device launch stream.
//
// The unit of arbitration is a MESSAGE, not a beat: the arbiters lock an
// input->output pair from a message's first beat until its `eop` and never
// load-balance across it. A message is therefore whatever must land together:
//
//   COMPUTE  — one CLUSTER. Its K CTAs are guaranteed co-resident on the same
//              core (shared LMEM pages addressed by rank, and a per-core barrier
//              slot for their rendezvous), so the fan-out picks a ready core for
//              the first member and the lock keeps the rest with it. `eop` marks
//              the last member. cluster_dim (1,1,1) -- the default -- makes every
//              CTA its own message, i.e. the plain per-CTA round-robin.
//   FRAGMENT — one wave: its header, then its payload beat (`eop`). Routed by
//              `dest` rather than balanced, because fragment work is bin->core
//              affine.
//
// A header beat is a kmu_req_t, which the endpoints cast; a header with
// has_lane_payload is followed by one payload beat of lane launch words.
//
// The master must hold `valid` bubble-free from the first beat through `eop`: the
// lock releases on `eop`, not on a lull. A mid-message bubble would let another
// master's beat interleave into the same output stream — and for a compute
// message that would split a cluster across cores.
//
// `dest` is the global core index a FRAGMENT launch must land on. Fragment work
// is bin->core affine — that affinity is what keeps same-pixel blend order
// correct — so a fragment message cannot be load-balanced the way a compute CTA
// can. Each fan-out level consumes its own digit of `dest` (KMU_DEST_DIV_*);
// compute launches ignore it and go to any ready output.
//
// `tail` marks a COMPUTE message among the grid's last CTAs (VX_kmu): the
// fan-out binds it only to a core that can start it now, where an earlier
// message goes to any ready output (VX_kmu_bus_arb). A link that presents
// nothing reads `tail` set, so the readiness it reports upward is that of the
// late binding.

interface VX_kmu_bus_if import VX_gpu_pkg::*; ();
    logic                   valid;
    logic                   kind;   // KMU_KIND_COMPUTE | KMU_KIND_FRAGMENT
    logic                   eop;    // last beat of the message
    logic [KMU_DEST_W-1:0]  dest;   // placement hint (fragment only)
    logic                   tail;   // one of the grid's last CTAs (compute only)
    logic [KMU_DATAW-1:0]   data;   // a kmu_req_t header, or a payload beat
    logic                   ready;

    modport master (
        output valid,
        output kind,
        output eop,
        output dest,
        output tail,
        output data,
        input  ready
    );

    modport slave (
        input  valid,
        input  kind,
        input  eop,
        input  dest,
        input  tail,
        input  data,
        output ready
    );

endinterface
