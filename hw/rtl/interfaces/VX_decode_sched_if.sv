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

interface VX_decode_sched_if import VX_gpu_pkg::*; ();

    wire                valid;
    wire                unlock;
    // the second instruction of the warp's fetch group, which no schedule counted
    wire                group_next;
    // decode consumed a window write (vx_rwin, vx_rpfx) alone: it never enters
    // the instruction buffer
    wire                drop;
    // decode took a window write and the instruction after it together: PC + 4 more
    wire                fused;
`ifdef VX_CFG_EXT_C_ENABLE
    wire                is_rvc;
`endif
    wire [NW_WIDTH-1:0] wid;
    // per slice warp: the instruction buffer has room for one more than those
    // fetched for it
    wire [PER_FETCH_WARPS-1:0] ibuf_room;
`ifdef VX_CFG_EXT_RWIN_ENABLE
    // per slice warp: the warp starts a new life (CTA launch, wspawn), so its
    // register windows go back to 0 and a pending prefix is dropped
    wire [PER_FETCH_WARPS-1:0] rwin_clr;
    // per slice warp: trap entry saves the windows and runs the handler in
    // window 0; mret restores the saved windows
    wire [PER_FETCH_WARPS-1:0] rwin_trap;
    wire [PER_FETCH_WARPS-1:0] rwin_mret;
`endif

    modport master (
        output valid,
        output unlock,
        output group_next,
        output drop,
        output fused,
    `ifdef VX_CFG_EXT_C_ENABLE
        output is_rvc,
    `endif
        output wid,
    `ifdef VX_CFG_EXT_RWIN_ENABLE
        input  rwin_clr,
        input  rwin_trap,
        input  rwin_mret,
    `endif
        input  ibuf_room
    );

    modport slave (
        input valid,
        input unlock,
        input group_next,
        input drop,
        input fused,
    `ifdef VX_CFG_EXT_C_ENABLE
        input is_rvc,
    `endif
        input wid,
    `ifdef VX_CFG_EXT_RWIN_ENABLE
        output rwin_clr,
        output rwin_trap,
        output rwin_mret,
    `endif
        output ibuf_room
    );

endinterface
