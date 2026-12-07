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
    // the instruction is a following word of its warp's fetched group: the
    // warp's PC and instruction-buffer count advance past it
    wire                block_cont;
`ifdef VX_CFG_EXT_C_ENABLE
    wire                is_rvc;
`endif
    wire [NW_WIDTH-1:0] wid;
    // the decoded instruction may write FP state: mstatus.FS becomes Dirty
    wire                fs_dirty;
    // per slice warp: mstatus.FS is Off
    wire [PER_FETCH_WARPS-1:0] fs_off;
    // per slice warp: its instruction-buffer count, the instructions scheduled
    // or decoded and not yet popped (FETCH_BLOCK: the room a group may take)
    wire [PER_FETCH_WARPS-1:0][IBUF_SIZE_W-1:0] ibuf_size;

    modport master (
        output valid,
        output unlock,
        output block_cont,
    `ifdef VX_CFG_EXT_C_ENABLE
        output is_rvc,
    `endif
        output wid,
        output fs_dirty,
        input  fs_off,
        input  ibuf_size
    );

    modport slave (
        input valid,
        input unlock,
        input block_cont,
    `ifdef VX_CFG_EXT_C_ENABLE
        input is_rvc,
    `endif
        input wid,
        input fs_dirty,
        output fs_off,
        output ibuf_size
    );

endinterface
