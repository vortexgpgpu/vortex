// Copyright © 2019-2026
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

`include "VX_raster_define.vh"

// Bin expander, the raster engine's input from the geometry front end: a record
// from VX_geom_core covers the bins its bbox touches; each one this raster
// instance owns goes to the walk as VX_raster_mem would hand it from a bin list:
// the bin's pixel origin, the record's rectangle narrowed to the draw's, its
// edges, depth plane and pid. Bins are taken row by row. A bin belongs to the
// instance whose index it is congruent to (the tile buffer interleave
// VX_raster_mem walks: header i to instance i % NUM_INSTANCES).
module VX_raster_bins import VX_gpu_pkg::*, VX_raster_pkg::*; #(
    parameter NUM_INSTANCES = 1,
    parameter TILE_LOGSIZE  = 5
) (
    input  wire clk,
    input  wire reset,

    input  wire [`LOG2UP(NUM_INSTANCES)-1:0] instance_idx,
    input  wire [15:0]              bin_cols,
    input  raster_rect_t            dst,          // the draw's rectangle (RASTER DCRs)

    input  wire                     in_valid,
    output wire                     in_ready,
    input  wire [`VX_RASTER_PID_BITS-1:0] in_pid,
    input  wire [13:0][31:0]        in_head,
    input  wire [3:0][15:0]         in_bbox,     // bbL, bbR, bbT, bbB (right/bottom exclusive)

    output wire                     valid_out,
    output wire [`VX_RASTER_DIM_BITS-1:0] xloc_out,
    output wire [`VX_RASTER_DIM_BITS-1:0] yloc_out,
    output wire [2:0][2:0][`RASTER_DATA_BITS-1:0] edges_out,
    output raster_rect_t            scissor_out,
    output wire [2:0][`RASTER_DATA_BITS-1:0] zplane_out,
    output wire [`VX_RASTER_PID_BITS-1:0] pid_out,
    input  wire                     ready_out,
    output wire                     busy
);
    localparam BW = 16;
    logic active;
    logic [`VX_RASTER_PID_BITS-1:0] pid;
    logic [13:0][31:0] head;
    logic [BW-1:0] bx, by, bx0, bx1, by1;     // current bin; first column; last column/row

    wire [BW-1:0] in_bx0 = in_bbox[0] >> TILE_LOGSIZE;
    wire [BW-1:0] in_bx1 = (in_bbox[1] - 16'd1) >> TILE_LOGSIZE;
    wire [BW-1:0] in_by0 = in_bbox[2] >> TILE_LOGSIZE;
    wire [BW-1:0] in_by1 = (in_bbox[3] - 16'd1) >> TILE_LOGSIZE;

    wire [31:0] bin = 32'(by) * 32'(bin_cols) + 32'(bx);
    wire owns = (NUM_INSTANCES == 1) || (32'(instance_idx) == (bin % NUM_INSTANCES));
    wire last_bin = (bx == bx1) && (by == by1);
    wire step = active && (~owns || ready_out);

    assign in_ready = ~active;
    always_ff @(posedge clk) begin
        if (reset) begin
            active <= 1'b0;
        end else if (in_valid && in_ready) begin
            active <= 1'b1;
            pid <= in_pid; head <= in_head;
            bx <= in_bx0; bx0 <= in_bx0; bx1 <= in_bx1; by <= in_by0; by1 <= in_by1;
        end else if (step) begin
            if (last_bin) begin
                active <= 1'b0;
            end else if (bx == bx1) begin
                bx <= bx0; by <= by + 1'b1;
            end else begin
                bx <= bx + 1'b1;
            end
        end
    end

    // the record's rectangle ({max[31:16], min[15:0]}) narrowed to the draw's
    wire [`VX_RASTER_DIM_BITS-1:0] p_xmin = head[0][0 +: `VX_RASTER_DIM_BITS];
    wire [`VX_RASTER_DIM_BITS-1:0] p_xmax = head[0][16 +: `VX_RASTER_DIM_BITS];
    wire [`VX_RASTER_DIM_BITS-1:0] p_ymin = head[1][0 +: `VX_RASTER_DIM_BITS];
    wire [`VX_RASTER_DIM_BITS-1:0] p_ymax = head[1][16 +: `VX_RASTER_DIM_BITS];
    assign scissor_out.xmin = (p_xmin > dst.xmin) ? p_xmin : dst.xmin;
    assign scissor_out.xmax = (p_xmax < dst.xmax) ? p_xmax : dst.xmax;
    assign scissor_out.ymin = (p_ymin > dst.ymin) ? p_ymin : dst.ymin;
    assign scissor_out.ymax = (p_ymax < dst.ymax) ? p_ymax : dst.ymax;

    assign valid_out  = active && owns;
    assign xloc_out   = `VX_RASTER_DIM_BITS'(bx << TILE_LOGSIZE);
    assign yloc_out   = `VX_RASTER_DIM_BITS'(by << TILE_LOGSIZE);
    assign edges_out  = head[10:2];
    assign zplane_out = head[13:11];
    assign pid_out    = pid;
    assign busy       = active;
    `UNUSED_VAR ({head[0][31:16+`VX_RASTER_DIM_BITS], head[0][15:`VX_RASTER_DIM_BITS],
                  head[1][31:16+`VX_RASTER_DIM_BITS], head[1][15:`VX_RASTER_DIM_BITS]})

endmodule
