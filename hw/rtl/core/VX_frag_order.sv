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

// Primitive-order merge. Each fragment warp takes a ticket at launch and the
// merge between its FRAG_WAIT and FRAG_RELEASE runs only once every warp
// launched before it on this core that may cover one of its pixels has
// released. Vulkan orders fragment operations per sample location only, and the
// fragments of one pixel all shade on one core and launch in primitive order,
// so that orders every pair of overlapping merges while warps that share no
// pixel skip the wait.
//
// "May cover": the footprints overlap (frag_fp_t: quad bounding box and a
// periodic occupancy signature; any shared pixel is a shared quad, so a miss
// proves the warps disjoint). The conflicts are captured at launch, against the
// tickets held then -- exactly the older unreleased warps -- into one row per
// warp; a release clears its column from every row, and a waiting warp whose row
// empties is granted. Rows only point at older warps, so no cycle can form.
//
// Known-bad controls for the ordering tests (VX_DBG_FRAG_ORDER_MODE, never
// synthesized; 1 when undefined): MODE 0 conflicts with every older ticket
// (strict launch order: the FIFO this unit replaces, as long as releases come
// in ticket order), so it never skips; MODE 2 conflicts with none -- no
// ordering at all.
//
// A warp releases at most once and before it exits (a warp that never waits
// releases at exit). A release at exit orders but does not drain the warp's
// stores -- only FRAG_RELEASE waits for them -- so it must never be what admits
// a waiting warp.

module VX_frag_order import VX_gpu_pkg::*; (
    input wire                  clk,
    input wire                  reset,

    // a fragment warp was launched, with its footprint
    input wire                  launch_valid,
    input wire [NW_WIDTH-1:0]   launch_wid,
    input frag_fp_t             launch_fp,

    // warp-control events, at most one per cycle
    input wire                  wait_valid,
    input wire                  release_valid,
    input wire                  exit_valid,
    input wire [NW_WIDTH-1:0]   wid,

`ifdef PERF_ENABLE
    // a FRAG_WAIT was taken; it was granted at once while an older ticket was held
    output wire                 perf_wait,
    output wire                 perf_skip,
`endif

    // admit parked or requesting warps to the merge
    output wire                 grant_valid,
    output wire [`VX_CFG_NUM_WARPS-1:0] grant_mask
);
    localparam NW   = `VX_CFG_NUM_WARPS;
`ifdef VX_DBG_FRAG_ORDER_MODE
    localparam MODE = `VX_DBG_FRAG_ORDER_MODE;
`else
    localparam MODE = 1;
`endif
    `STATIC_ASSERT((MODE >= 0) && (MODE <= 2), ("invalid parameter: VX_DBG_FRAG_ORDER_MODE=%0d", MODE))

    reg [NW-1:0]           held_r, waiting_r;
    reg [NW-1:0][NW-1:0]   conflict_r;     // [w][j]: w waits for older ticket j
    frag_fp_t [NW-1:0]     fp_r;

    wire [NW-1:0] wid_mask = NW'(1) << wid;

    // which warps' rows name ticket `wid` (the exit check below)
    wire [NW-1:0] wid_column;
    for (genvar w = 0; w < NW; ++w) begin : g_column
        assign wid_column[w] = conflict_r[w][wid];
    end
    `UNUSED_VAR (wid_column)

    wire do_release = release_valid || (exit_valid && held_r[wid]);
    wire [NW-1:0] release_mask = do_release ? wid_mask : '0;

    // the tickets still held after this cycle's release: a launch must not take
    // a conflict on a ticket released in the same cycle, whose column clear
    // would miss the new row and leave the warp waiting forever
    wire [NW-1:0] held_eff = held_r & ~release_mask;

    // footprint overlap of the launching warp with each held ticket
    wire [NW-1:0] launch_overlap;
    for (genvar j = 0; j < NW; ++j) begin : g_overlap
        if (MODE == 0) begin : g_strict
            assign launch_overlap[j] = 1'b1;
        end else if (MODE == 2) begin : g_none
            assign launch_overlap[j] = 1'b0;
        end else begin : g_fp
            wire sig_hit = (| (fp_r[j].sig & launch_fp.sig));
            wire box_hit = (fp_r[j].x0 <= launch_fp.x1) && (launch_fp.x0 <= fp_r[j].x1)
                        && (fp_r[j].y0 <= launch_fp.y1) && (launch_fp.y0 <= fp_r[j].y1);
            assign launch_overlap[j] = sig_hit && box_hit;
        end
    end
    wire [NW-1:0] launch_row = held_eff & launch_overlap;
    if (MODE != 1) begin : g_fp_unused
        `UNUSED_VAR (fp_r)
        `UNUSED_VAR (launch_fp)
    end

    // rows as they stand, and as a release of ticket `wid` would leave them
    wire [NW-1:0] row_empty, row_clear;
    for (genvar w = 0; w < NW; ++w) begin : g_rows
        assign row_empty[w] = (conflict_r[w] == '0);
        assign row_clear[w] = ((conflict_r[w] & ~wid_mask) == '0);
    end

    // A wait shares the wid bus with releases and exits, so it never meets one
    // in its cycle: its row is granted as it stands. A release admits every
    // waiting warp whose row it empties. Neither test waits on do_release.
    wire          turn_now  = wait_valid && row_empty[wid];
    wire [NW-1:0] wake_mask = waiting_r & row_clear & {NW{do_release}};

    assign grant_mask  = (turn_now ? wid_mask : '0) | wake_mask;
    assign grant_valid = (| grant_mask);

    always @(posedge clk) begin
        if (reset) begin
            held_r    <= '0;
            waiting_r <= '0;
        end else begin
            held_r    <= (held_r & ~release_mask) | (launch_valid ? (NW'(1) << launch_wid) : '0);
            waiting_r <= (waiting_r & ~wake_mask) | ((wait_valid && !turn_now) ? wid_mask : '0);
        end
    end

    // The rows and footprints need no reset: a row is written whole at its
    // warp's launch and nothing reads it unless that warp holds a ticket.
    always @(posedge clk) begin
        for (integer w = 0; w < NW; ++w) begin
            if (launch_valid && (launch_wid == NW_WIDTH'(w))) begin
                conflict_r[w] <= launch_row;
            end else begin
                conflict_r[w] <= conflict_r[w] & ~release_mask;
            end
        end
        if (launch_valid) begin
            fp_r[launch_wid] <= launch_fp;
        end
    end

`ifdef PERF_ENABLE
    // Age, for the skip counter only: the tickets held when each warp launched.
    reg [NW-1:0][NW-1:0] older_r;
    always @(posedge clk) begin
        for (integer w = 0; w < NW; ++w) begin
            if (launch_valid && (launch_wid == NW_WIDTH'(w))) begin
                older_r[w] <= held_eff;
            end else begin
                older_r[w] <= older_r[w] & ~release_mask;
            end
        end
    end
    assign perf_wait = wait_valid;
    assign perf_skip = turn_now && (| older_r[wid]);
`endif

    `RUNTIME_ASSERT(~(wait_valid || release_valid) || held_r[wid],
        ("%t: *** frag order op from a warp holding no ticket: wid=%0d", $time, wid))
    `RUNTIME_ASSERT(~wait_valid || ~waiting_r[wid],
        ("%t: *** FRAG_WAIT from a warp already waiting: wid=%0d", $time, wid))
    `RUNTIME_ASSERT(~release_valid || (conflict_r[wid] == '0),
        ("%t: *** FRAG_RELEASE before the warp's wait was granted: wid=%0d", $time, wid))
    // an exit release does not drain the warp's stores, so no waiting warp may depend on it
    `RUNTIME_ASSERT(~(exit_valid && held_r[wid]) || ~(| (waiting_r & wid_column)),
        ("%t: *** fragment warp exited unreleased while a waiting warp depends on it: wid=%0d", $time, wid))
    `RUNTIME_ASSERT(~launch_valid || ~held_r[launch_wid],
        ("%t: *** fragment launch into a warp still holding a ticket: wid=%0d", $time, launch_wid))
`ifdef SIMULATION
    // the software contract: a warp that has waited ends its merge with
    // FRAG_RELEASE, so an exit release never admits a warp behind a waiter
    reg [NW-1:0] waited_r;
    always @(posedge clk) begin
        if (reset) begin
            waited_r <= '0;
        end else begin
            waited_r <= (waited_r & ~((release_valid || exit_valid) ? wid_mask : '0)) | (wait_valid ? wid_mask : '0);
        end
    end
    `RUNTIME_ASSERT(~(exit_valid && held_r[wid]) || ~waited_r[wid],
        ("%t: *** fragment warp exited after FRAG_WAIT without FRAG_RELEASE: wid=%0d", $time, wid))
`endif

endmodule
