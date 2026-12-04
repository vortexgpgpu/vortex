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

`include "VX_define.vh"

// VX_sched_unlock_if — an execution unit releases a warp it wstall'd at decode.
//
//   valid/wid  — release the warp, when the op that stalled it retires, never on
//                an asynchronous event: decode set the stall strictly earlier, so
//                the pulse cannot race it.
//
// One master per SFU block. Several raisers for the same warps (the SFU block,
// the TCU blocks) merge inside the execution slice or unit wiring, behind a
// register; the warp scheduler sees one port per SFU block. The raiser
// registers valid/wid at its output.

interface VX_sched_unlock_if import VX_gpu_pkg::*; ();

    logic                valid;      // pulse: release the wstall'd warp
    logic [NW_WIDTH-1:0] wid;

    modport master (
        output valid,
        output wid
    );

    modport slave (
        input  valid,
        input  wid
    );

endinterface
