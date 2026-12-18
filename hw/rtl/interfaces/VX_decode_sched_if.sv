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
`ifdef VX_CFG_EXT_C_ENABLE
    wire                is_rvc;
`endif
    wire [NW_WIDTH-1:0] wid;
    // the decoded instruction may write FP state: mstatus.FS becomes Dirty
    wire                fs_dirty;
    // per slice warp: mstatus.FS is Off
    wire [PER_FETCH_WARPS-1:0] fs_off;
    // per slice warp: the instruction buffer has room for one more than those
    // fetched for it
    wire [PER_FETCH_WARPS-1:0] ibuf_room;
    // fetch ahead: the fetch was dropped; the warp's fetches in flight are
    // squashed and its stream restarts at PC
    wire                drop;
    wire                squash;
    wire [PC_BITS-1:0]  PC;

    modport master (
        output valid,
        output unlock,
        output group_next,
        output drop,
        output squash,
        output PC,
    `ifdef VX_CFG_EXT_C_ENABLE
        output is_rvc,
    `endif
        output wid,
        output fs_dirty,
        input  fs_off,
        input  ibuf_room
    );

    modport slave (
        input valid,
        input unlock,
        input group_next,
        input drop,
        input squash,
        input PC,
    `ifdef VX_CFG_EXT_C_ENABLE
        input is_rvc,
    `endif
        input wid,
        input fs_dirty,
        output fs_off,
        output ibuf_room
    );

endinterface
