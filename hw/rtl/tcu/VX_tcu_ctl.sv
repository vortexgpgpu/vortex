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

`ifdef VX_CFG_TCU_ASYNC_ENABLE

// Async WGMMA control ops at the input of one TCU block. WG_COMMIT, WG_WAIT
// and WG_ARRIVE retire here, through a one-entry result register ahead of the
// block's results; every other op passes to the block. WG_WAIT and WG_ARRIVE
// release their warp through a registered pulse.
//
// Every WGMMA completes in issue order and its accumulators are scoreboarded,
// so the warp's later accumulator reads wait in the scoreboard: a WG_WAIT
// releases its warp when it reaches the block, and a warpgroup's turn is
// granted on its WG_ARRIVE. A WG_WAIT does not wait for the tile buffers to
// read the warp's shared-memory operands.
//
// Forward progress (V-FP-1): a held warp is released when its op is accepted
// here, which waits only for the result register; that drains to commit,
// which never waits on the held warp. Stress: DISPATCH_QUEUE_SIZE=2.
module VX_tcu_ctl import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = ""
) (
    input wire                  clk,
    input wire                  reset,

    VX_execute_if.slave         execute_in_if,
    VX_execute_if.master        execute_out_if,

    VX_result_if.slave          result_in_if,
    VX_result_if.master         result_out_if,

    output wire                 unlock_valid,
    output wire [NW_WIDTH-1:0]  unlock_wid
);
    `UNUSED_SPARAM (INSTANCE_ID)

    typedef result_out_if.header_t header_t;

    wire [INST_OP_BITS-1:0] op_type = execute_in_if.data.op_type;
    wire is_ctl = (op_type == INST_OP_BITS'(INST_TCU_WG_COMMIT))
               || (op_type == INST_OP_BITS'(INST_TCU_WG_WAIT))
               || (op_type == INST_OP_BITS'(INST_TCU_WG_ARRIVE));
    wire is_release = (op_type != INST_OP_BITS'(INST_TCU_WG_COMMIT));

    reg      ctl_valid_r;
    header_t ctl_header_r;
    reg      unlock_valid_r;
    reg [NW_WIDTH-1:0] unlock_wid_r;

    wire ctl_out_fire = ctl_valid_r && result_out_if.ready;
    wire ctl_ready    = ~ctl_valid_r || ctl_out_fire;
    wire ctl_fire     = execute_in_if.valid && is_ctl && ctl_ready;

    assign execute_out_if.valid = execute_in_if.valid && ~is_ctl;
    assign execute_out_if.data  = execute_in_if.data;
    assign execute_in_if.ready  = is_ctl ? ctl_ready : execute_out_if.ready;

    always @(posedge clk) begin
        if (reset) begin
            ctl_valid_r    <= 1'b0;
            unlock_valid_r <= 1'b0;
        end else begin
            if (ctl_fire) begin
                ctl_valid_r <= 1'b1;
            end else if (ctl_out_fire) begin
                ctl_valid_r <= 1'b0;
            end
            unlock_valid_r <= ctl_fire && is_release;
        end
        if (ctl_fire) begin
            ctl_header_r <= execute_in_if.data.header;
            unlock_wid_r <= execute_in_if.data.header.wid;
        end
    end

    // A control op's result writes nothing; it retires the op.
    assign result_out_if.valid = ctl_valid_r || result_in_if.valid;
    always_comb begin
        if (ctl_valid_r) begin
            result_out_if.data        = '0;
            result_out_if.data.header = ctl_header_r;
        end else begin
            result_out_if.data = result_in_if.data;
        end
    end
    assign result_in_if.ready = result_out_if.ready && ~ctl_valid_r;

    assign unlock_valid = unlock_valid_r;
    assign unlock_wid   = unlock_wid_r;

    `RUNTIME_ASSERT (~(ctl_fire && execute_in_if.data.header.wb),
        ("%t: *** %s: an async WGMMA control op writes a register (#%0d)", $time, INSTANCE_ID, execute_in_if.data.header.uuid))

endmodule

`endif // VX_CFG_TCU_ASYNC_ENABLE
