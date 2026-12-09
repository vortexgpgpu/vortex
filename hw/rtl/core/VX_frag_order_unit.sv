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

`ifdef VX_CFG_EXT_RASTER_ENABLE

// The primitive-order merge beside the core scheduler (VX_frag_order). It only
// watches the scheduler's ports and releases warps through the barrier-unlock
// hook, so the scheduler and the CTA dispatcher stay as they are.
//  - launch: a fragment launch is a header with a lane payload, then its
//    payload beat. Its footprint is taken from the payload beat as the
//    dispatcher accepts it, its quad count from the header, and the ticket goes
//    to the warp the dispatcher fires next (its CTA-id write, a cycle after the
//    fire, which is no earlier than the payload beat). The dispatcher takes one
//    launch at a time and fires a fragment's single warp before it accepts the
//    next.
//  - FRAG_WAIT, FRAG_RELEASE and warp exits are the warp-control requests the
//    shared unit accepts, one a cycle.
//  - grants are registered and ORed into the barrier-unlock mask.
module VX_frag_order_unit import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = ""
) (
    input wire              clk,
    input wire              reset,

    // the KMU beat the CTA dispatcher accepts
    input wire              kmu_fire,
    input wire [KMU_DATAW-1:0] kmu_data,

    // the dispatcher's warp fires (CTA-id writes), one per frontend slice
    input wire [`VX_CFG_FETCH_WIDTH-1:0] id_write,
    input wire [`VX_CFG_FETCH_WIDTH-1:0][FETCH_WFS_W-1:0] id_waddr,

    // the warp-control requests the shared unit accepts
    input wire [`VX_CFG_NUM_SFU_BLOCKS-1:0] wsh_fire,
    input warp_shared_req_t [`VX_CFG_NUM_SFU_BLOCKS-1:0] wsh_req,

`ifdef PERF_ENABLE
    output frag_perf_t      perf,
`endif

    // warps admitted to the merge, a cycle after the grant
    output wire             unlock_valid,
    output wire [`VX_CFG_NUM_WARPS-1:0] unlock_mask
);
    `UNUSED_SPARAM (INSTANCE_ID)
    localparam FW  = `VX_CFG_FETCH_WIDTH;
    localparam NSB = `VX_CFG_NUM_SFU_BLOCKS;

    // launch: a header with a lane payload, its quad count, and the footprint
    // of the payload beat that follows it, held until its warp fires
    kmu_req_t kmu_req;
    assign kmu_req = kmu_req_t'(kmu_data[$bits(kmu_req_t)-1:0]);
    wire [`VX_CFG_NUM_THREADS-1:0][FRAG_LANE_BITS-1:0] kmu_payload = kmu_data[KMU_LANE_PAYLOAD_DATAW-1:0];

    reg       payload_beat;
    reg       is_frag_r;
    reg [KMU_FRAG_COUNT_BITS-1:0] frag_count_r;
    frag_fp_t frag_fp_r;
    wire hdr_fire = kmu_fire && ~payload_beat;
    always @(posedge clk) begin
        if (hdr_fire) begin
            frag_count_r <= KMU_FRAG_COUNT_BITS'(kmu_req.args.block_size >> 2);
        end
        if (kmu_fire && payload_beat) begin
            frag_fp_r <= frag_footprint(kmu_payload, frag_count_r);
        end
    end
    `UNUSED_VAR (kmu_req)   // the rest of the header is the dispatcher's

    wire [FW-1:0][NW_WIDTH-1:0] fire_wid;
    for (genvar p = 0; p < FW; ++p) begin : g_fire_wid
        assign fire_wid[p] = wfs_to_wid(id_waddr[p], FETCH_FSW_W'(p));
    end
    wire launch_valid = is_frag_r && (| id_write);
    wire [NW_WIDTH-1:0] launch_wid;
    VX_onehot_mux #(
        .DATAW (NW_WIDTH),
        .N     (FW)
    ) launch_mux (
        .data_in  (fire_wid),
        .sel_in   (id_write),
        .data_out (launch_wid)
    );
    always @(posedge clk) begin
        if (reset) begin
            payload_beat <= 1'b0;
            is_frag_r    <= 1'b0;
        end else if (hdr_fire) begin
            payload_beat <= kmu_req.has_lane_payload;
            is_frag_r    <= kmu_req.has_lane_payload;
        end else begin
            if (kmu_fire) begin
                payload_beat <= 1'b0;
            end
            // one ticket per header: its warp's fire takes it, and a later
            // id_write (a wspawn) before the next header is no fragment launch
            if (launch_valid) begin
                is_frag_r <= 1'b0;
            end
        end
    end

    // FRAG_WAIT, FRAG_RELEASE and exits. A sole requester's op is registered,
    // as the shared unit registers the retirement it acts on.
    wire [NSB-1:0] op_fire;
    wire [NSB-1:0][NW_WIDTH+1:0] op_req;
    for (genvar b = 0; b < NSB; ++b) begin : g_op
        wire is_wait    = (wsh_req[b].kind == WSH_FWAIT);
        wire is_release = (wsh_req[b].kind == WSH_FRELEASE);
        wire is_exit    = (wsh_req[b].kind == WSH_EXIT);
        assign op_fire[b] = wsh_fire[b] && (is_wait || is_release || is_exit);
        assign op_req[b]  = {is_release, is_exit, wsh_req[b].wid};
        `UNUSED_VAR (wsh_req[b])
    end

    wire [NW_WIDTH+1:0] op_sel;
    VX_onehot_mux #(
        .DATAW (NW_WIDTH + 2),
        .N     (NSB)
    ) op_mux (
        .data_in  (op_req),
        .sel_in   (op_fire),
        .data_out (op_sel)
    );

    wire op_valid, op_release, op_exit;
    wire [NW_WIDTH-1:0] op_wid;
    VX_pipe_register #(
        .DATAW  (1 + 2 + NW_WIDTH),
        .RESETW (1),
        .DEPTH  ((NSB == 1) ? 1 : 0)
    ) op_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (1'b1),
        .data_in  ({(| op_fire), op_sel}),
        .data_out ({op_valid, op_release, op_exit, op_wid})
    );

`ifdef PERF_ENABLE
    wire perf_wait, perf_skip;
`endif
    wire grant_valid;
    wire [`VX_CFG_NUM_WARPS-1:0] grant_mask;

    VX_frag_order frag_order (
        .clk          (clk),
        .reset        (reset),
        .launch_valid (launch_valid),
        .launch_wid   (launch_wid),
        .launch_fp    (frag_fp_r),
        .wait_valid   (op_valid && ~op_release && ~op_exit),
        .release_valid(op_valid && op_release),
        .exit_valid   (op_valid && op_exit),
        .wid          (op_wid),
    `ifdef PERF_ENABLE
        .perf_wait    (perf_wait),
        .perf_skip    (perf_skip),
    `endif
        .grant_valid  (grant_valid),
        .grant_mask   (grant_mask)
    );

    // the grant leaves through a register: nothing here deepens the unlock path
    VX_pipe_register #(
        .DATAW  (1 + `VX_CFG_NUM_WARPS),
        .RESETW (1)
    ) grant_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (1'b1),
        .data_in  ({grant_valid, grant_mask}),
        .data_out ({unlock_valid, unlock_mask})
    );

`ifdef PERF_ENABLE
    reg [PERF_CTR_BITS-1:0] perf_waits_r, perf_skips_r;
    always @(posedge clk) begin
        if (reset) begin
            perf_waits_r <= '0;
            perf_skips_r <= '0;
        end else begin
            perf_waits_r <= perf_waits_r + PERF_CTR_BITS'(perf_wait);
            perf_skips_r <= perf_skips_r + PERF_CTR_BITS'(perf_skip);
        end
    end
    assign perf.waits = perf_waits_r;
    assign perf.skips = perf_skips_r;
`endif

    `RUNTIME_ASSERT(~is_frag_r || ((id_write & (id_write - FW'(1))) == 0), ("%t: *** %s several fragment launches in one cycle", $time, INSTANCE_ID))
    `RUNTIME_ASSERT(~(is_frag_r && payload_beat && (| id_write)), ("%t: *** %s a fragment warp fired before its payload beat", $time, INSTANCE_ID))
    `RUNTIME_ASSERT((op_fire & (op_fire - NSB'(1))) == 0, ("%t: *** %s several warp-control requests in one cycle", $time, INSTANCE_ID))

endmodule

`endif
