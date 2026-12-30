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

module VX_kmu import VX_gpu_pkg::*; import VX_trace_pkg::*; #(
    parameter `STRING INSTANCE_ID = ""
) (
    input wire clk,
    input wire reset,

    // DCR interface
    input  wire                         dcr_req_valid,
    input  wire                         dcr_req_rw,
    input  wire [VX_DCR_ADDR_WIDTH-1:0] dcr_req_addr,
    input  wire [VX_DCR_DATA_WIDTH-1:0] dcr_req_data,

    // Kernel dispatch
    input  wire                         start,
    output wire                         busy,

`ifdef VX_CFG_EXT_RASTER_ENABLE
    // Delegated draw launch (grid-less start → raster frame kick)
    VX_raster_launch_if.master          raster_launch_if,
`endif

    VX_kmu_bus_if.master                kmu_bus_if
);
    `UNUSED_SPARAM (INSTANCE_ID)

    // Configuration registers
    reg [`VX_CFG_XLEN-1:0] dcr_PC;
    reg [`VX_CFG_XLEN-1:0] dcr_entry;
    reg [2:0][31:0] dcr_grid_dim;
    reg [2:0][CTA_TID_WIDTH:0] dcr_block_dim;
    reg [`VX_CFG_XLEN-1:0] dcr_param;
    reg [CTA_TID_WIDTH:0] dcr_block_size;
    reg [`VX_CFG_LMEM_LOG_SIZE:0] dcr_lmem_size;
`ifdef VX_CFG_TCU_UMMA_ENABLE
    reg [31:0] dcr_tmem_cols;
`endif
    reg [KMU_NUM_REGS_BITS-1:0] dcr_num_regs;
    reg [2:0][CTA_TID_WIDTH-1:0] dcr_warp_step;
    // Cluster shape: CTAs in the same cluster are guaranteed
    // co-resident on the same core. Default (1,1,1) reproduces the
    // pre-cluster (size-1) walk order.
    // Internal-only (not a CSR, not on the kmu bus) and bounded by NUM_WARPS
    // (cluster members co-resident on one core), so sized NW_WIDTH+1 at the
    // source rather than stored 32-bit and sliced at each use.
    reg [2:0][NW_WIDTH:0] dcr_cluster_dim;
    `UNUSED_VAR(dcr_param)

    // Internal counters for CTA distribution.
    // The grid walk is split into two nested levels:
    //   group_origin[i] — origin of the current cluster along axis i;
    //                     advances in steps of dcr_cluster_dim[i].
    //   intra_offset[i] — offset within the cluster along axis i;
    //                     advances by 1, wraps at dcr_cluster_dim[i].
    // Effective block_idx[i] = group_origin[i] + intra_offset[i].
    reg [31:0] cta_id;
    reg [2:0][31:0] group_origin;
    // intra_offset is bounded by dcr_cluster_dim (≤ NUM_WARPS, since cluster
    // members are co-resident on one core), so NW_WIDTH+1 bits suffice; this
    // keeps the nested wrap chain narrow instead of a full 32-bit counter.
    reg [2:0][NW_WIDTH:0] intra_offset;
    reg running;
    reg [KMU_CTX_ID_BITS-1:0] ctx_id_r;

    // block_idx and is_first_of_cluster are registered walk variables, updated
    // in lockstep with the grid walk, so the broadcast output is flop-driven:
    // the 32-bit block_idx add stays an internal reg->reg path (single add per
    // axis), off the output and the KMU->core route.
    reg [2:0][31:0] block_idx_r;
    reg             is_first_r;

`ifdef VX_CFG_TCU_UMMA_ENABLE
    // A CTA's TMEM budget, a power-of-two run of 32-column chunks, counts toward
    // occupancy like its LMEM: m CTAs fit iff m budgets fit the core's TMEM.
    // tmem_budget_max(m) is the largest budget of which m copies fit in
    // TMEM_COLS (0 when not even 32 columns do), a constant per m. m CTAs fit
    // iff the requested columns are at most tmem_budget_max(m), so slot m is
    // one compare against a constant, as in lmem_slots_fit.
    // The budgets run from 32 to 1024 columns, the most TMEM_COLS allows.
    `STATIC_ASSERT(`VX_CFG_TCU_TMEM_COLS <= 1024, ("tmem_budget_max tries budgets up to 1024 columns"))
    function automatic logic [31:0] tmem_budget_max(input integer m);
        tmem_budget_max = 0;
        for (integer i = 0; i < 6; ++i) begin
            if ((32 << i) * m <= `VX_CFG_TCU_TMEM_COLS) begin
                tmem_budget_max = 32 << i;
            end
        end
    endfunction
    function automatic logic [`VX_CFG_NUM_WARPS-1:0] tmem_slots_fit(input logic [31:0] cols);
        for (integer m = 1; m <= `VX_CFG_NUM_WARPS; ++m) begin
            tmem_slots_fit[m-1] = (m == 1) || (cols <= tmem_budget_max(m));
        end
    endfunction
`endif

    // Per-kernel launch constants, computed once here and broadcast to every
    // core's dispatcher (identical for all cores, stable for the whole kernel).
    //   cluster_size : K = cluster_dim product, bounded by NUM_WARPS (cluster
    //                  members are co-resident on one core), so NW_WIDTH+1 bits
    //                  suffice; each dim is sliced to that width.
    //   aligned_lmem_size : per-CTA LMEM footprint rounded up to LMEM_SLOT_ALIGN.
    //   lmem_slots        : the CTA slots that footprint fits (lmem_slots_fit).
    // Registered so the broadcast path is flop-driven. All three settle one
    // cycle after their DCR write, and DCRs are written before `start`, so all
    // are settled before the first CTA is dispatched.
    // The cluster size is maintained as the cluster dimensions are written: a
    // write multiplies the new dimension by the registered product of the
    // other two (each pairwise product kept the same way), so a single
    // multiply separates the write from the registered size, which settles
    // with the dimension itself. Products are taken modulo 2^(NW_WIDTH+1).
    `STATIC_ASSERT(`IS_POW2(LMEM_SLOT_ALIGN), ("LMEM_SLOT_ALIGN must be a power of two"))
    wire [`VX_CFG_LMEM_LOG_SIZE:0] aligned_lmem_size_w =
        ((`VX_CFG_LMEM_LOG_SIZE+1)'(dcr_lmem_size) + (`VX_CFG_LMEM_LOG_SIZE+1)'(LMEM_SLOT_ALIGN - 1))
        & ~((`VX_CFG_LMEM_LOG_SIZE+1)'(LMEM_SLOT_ALIGN - 1));
    reg [NW_WIDTH:0]                 cluster_size_r;
    reg [NW_WIDTH:0]                 cluster_xy_r, cluster_xz_r, cluster_yz_r;
    reg [`VX_CFG_LMEM_LOG_SIZE:0]    aligned_lmem_size_r;
    reg [`VX_CFG_NUM_WARPS-1:0]      lmem_slots_r;
    wire [NW_WIDTH:0] dcr_dim_in = dcr_req_data[NW_WIDTH:0];
    wire dcr_dim_write = dcr_req_valid && dcr_req_rw;
    always_ff @(posedge clk) begin
        if (reset) begin
            cluster_size_r <= (NW_WIDTH+1)'(1);
            cluster_xy_r   <= (NW_WIDTH+1)'(1);
            cluster_xz_r   <= (NW_WIDTH+1)'(1);
            cluster_yz_r   <= (NW_WIDTH+1)'(1);
        end else if (dcr_dim_write) begin
            case (dcr_req_addr)
            `VX_DCR_KMU_CLUSTER_DIM_X: begin
                cluster_size_r <= (NW_WIDTH+1)'(dcr_dim_in * cluster_yz_r);
                cluster_xy_r   <= (NW_WIDTH+1)'(dcr_dim_in * dcr_cluster_dim[1]);
                cluster_xz_r   <= (NW_WIDTH+1)'(dcr_dim_in * dcr_cluster_dim[2]);
            end
            `VX_DCR_KMU_CLUSTER_DIM_Y: begin
                cluster_size_r <= (NW_WIDTH+1)'(dcr_dim_in * cluster_xz_r);
                cluster_xy_r   <= (NW_WIDTH+1)'(dcr_cluster_dim[0] * dcr_dim_in);
                cluster_yz_r   <= (NW_WIDTH+1)'(dcr_dim_in * dcr_cluster_dim[2]);
            end
            `VX_DCR_KMU_CLUSTER_DIM_Z: begin
                cluster_size_r <= (NW_WIDTH+1)'(dcr_dim_in * cluster_xy_r);
                cluster_xz_r   <= (NW_WIDTH+1)'(dcr_cluster_dim[0] * dcr_dim_in);
                cluster_yz_r   <= (NW_WIDTH+1)'(dcr_cluster_dim[1] * dcr_dim_in);
            end
            default: ;
            endcase
        end
    end
    always_ff @(posedge clk) begin
        if (reset) begin
            aligned_lmem_size_r <= '0;
            lmem_slots_r        <= '1;
        end else begin
            aligned_lmem_size_r <= aligned_lmem_size_w;
        `ifdef VX_CFG_TCU_UMMA_ENABLE
            lmem_slots_r        <= lmem_slots_fit(aligned_lmem_size_w) & tmem_slots_fit(dcr_tmem_cols);
        `else
            lmem_slots_r        <= lmem_slots_fit(aligned_lmem_size_w);
        `endif
        end
    end

    wire kmu_bus_if_fire = kmu_bus_if.valid && kmu_bus_if.ready;
`ifdef VX_CFG_TCU_UMMA_ENABLE
    `RUNTIME_ASSERT (~kmu_bus_if_fire || dcr_tmem_cols <= tmem_budget_max(1),
        ("%t: %s: a CTA TMEM budget of %0d columns exceeds the %0d of a core", $time, INSTANCE_ID, dcr_tmem_cols, `VX_CFG_TCU_TMEM_COLS))
`endif

    // DCR write logic
    always_ff @(posedge clk) begin
        if (reset) begin
            // Defaults to (1,1,1): the cluster shape sizes the launch message, so
            // a launch that never programs it would otherwise stall the stream.
            dcr_cluster_dim <= {3{(NW_WIDTH+1)'(1)}};
        `ifdef VX_CFG_TCU_UMMA_ENABLE
            // a launch that never programs it reserves no TMEM
            dcr_tmem_cols   <= '0;
        `endif
            // a launch that never programs it takes a full register set
            dcr_num_regs    <= KMU_NUM_REGS_BITS'(GPR_SET_REGS);
        end else if (dcr_req_valid && dcr_req_rw) begin
            case(dcr_req_addr)
                // Program startup PC
                `VX_DCR_KMU_STARTUP_ADDR0: dcr_PC[31:0] <= dcr_req_data;
                // Kernel entry PC
                `VX_DCR_KMU_KERNEL_ENTRY0: dcr_entry[31:0] <= dcr_req_data;
            `ifdef VX_CFG_XLEN_64
                `VX_DCR_KMU_STARTUP_ADDR1: dcr_PC[63:32] <= dcr_req_data;
                `VX_DCR_KMU_KERNEL_ENTRY1: dcr_entry[63:32] <= dcr_req_data;
            `endif
                // PARAM
                `VX_DCR_KMU_STARTUP_ARG0:  dcr_param[31:0] <= dcr_req_data;
            `ifdef VX_CFG_XLEN_64
                `VX_DCR_KMU_STARTUP_ARG1:  dcr_param[63:32] <= dcr_req_data;
            `endif
                // Grid_dim
                `VX_DCR_KMU_GRID_DIM_X:  dcr_grid_dim[0] <= dcr_req_data;
                `VX_DCR_KMU_GRID_DIM_Y:  dcr_grid_dim[1] <= dcr_req_data;
                `VX_DCR_KMU_GRID_DIM_Z:  dcr_grid_dim[2] <= dcr_req_data;
                // Block_dim
                `VX_DCR_KMU_BLOCK_DIM_X: dcr_block_dim[0] <= dcr_req_data[CTA_TID_WIDTH:0];
                `VX_DCR_KMU_BLOCK_DIM_Y: dcr_block_dim[1] <= dcr_req_data[CTA_TID_WIDTH:0];
                `VX_DCR_KMU_BLOCK_DIM_Z: dcr_block_dim[2] <= dcr_req_data[CTA_TID_WIDTH:0];
                // Local memory size
                `VX_DCR_KMU_LMEM_SIZE:   dcr_lmem_size  <= dcr_req_data[`VX_CFG_LMEM_LOG_SIZE:0];
            `ifdef VX_CFG_TCU_UMMA_ENABLE
                // TMEM columns a CTA may allocate
                `VX_DCR_KMU_TMEM_COLS:   dcr_tmem_cols  <= dcr_req_data;
            `endif
                `VX_DCR_KMU_NUM_REGS:    dcr_num_regs   <= kmu_num_regs(32'(dcr_req_data));
                // Block size (total threads per CTA)
                `VX_DCR_KMU_BLOCK_SIZE:  dcr_block_size <= dcr_req_data[CTA_TID_WIDTH:0];
                // Warp steps
                `VX_DCR_KMU_WARP_STEP_X: dcr_warp_step[0] <= dcr_req_data[CTA_TID_WIDTH-1:0];
                `VX_DCR_KMU_WARP_STEP_Y: dcr_warp_step[1] <= dcr_req_data[CTA_TID_WIDTH-1:0];
                `VX_DCR_KMU_WARP_STEP_Z: dcr_warp_step[2] <= dcr_req_data[CTA_TID_WIDTH-1:0];
                // Cluster dimensions
                `VX_DCR_KMU_CLUSTER_DIM_X: dcr_cluster_dim[0] <= dcr_req_data[NW_WIDTH:0];
                `VX_DCR_KMU_CLUSTER_DIM_Y: dcr_cluster_dim[1] <= dcr_req_data[NW_WIDTH:0];
                `VX_DCR_KMU_CLUSTER_DIM_Z: dcr_cluster_dim[2] <= dcr_req_data[NW_WIDTH:0];
                default: ;
            endcase
        end
    end

    // Nested counter advance.
    // - intra_offset wraps when it reaches dcr_cluster_dim[i]-1.
    // - When intra_offset fully wraps, group_origin advances by
    // dcr_cluster_dim[i] along the appropriate axis.
    wire [NW_WIDTH:0] intra_x_n = intra_offset[0] + 1'b1;
    wire [NW_WIDTH:0] intra_y_n = intra_offset[1] + 1'b1;
    wire [NW_WIDTH:0] intra_z_n = intra_offset[2] + 1'b1;

    wire intra_x_wrap = (intra_x_n == dcr_cluster_dim[0]);
    wire intra_y_wrap = intra_x_wrap && (intra_y_n == dcr_cluster_dim[1]);
    wire intra_z_wrap = intra_y_wrap && (intra_z_n == dcr_cluster_dim[2]);
    wire group_complete = intra_z_wrap;

    wire [31:0] origin_x_n = group_origin[0] + 32'(dcr_cluster_dim[0]);
    wire [31:0] origin_y_n = group_origin[1] + 32'(dcr_cluster_dim[1]);
    wire [31:0] origin_z_n = group_origin[2] + 32'(dcr_cluster_dim[2]);

    // An empty grid (any dimension zero) has no CTAs to dispatch: the walk's
    // wrap comparisons (origin_*_n == dcr_grid_dim[*]) can never reach a zero
    // bound, so starting it would fire CTAs forever. A grid-less launch is a
    // delegated draw launch: the KMU walks no CTAs and forwards the frame
    // kick to the raster engines instead.
    wire grid_nonempty = (dcr_grid_dim[0] != 0)
                      && (dcr_grid_dim[1] != 0)
                      && (dcr_grid_dim[2] != 0);

    // Delegated draw launch: a grid-less start is forwarded to the raster
    // engines over the launch interface. raster_start_r holds `busy` from
    // the start pulse until every engine has acknowledged, so the launch
    // fence always observes the frame.
    reg raster_start_r;
    always @(posedge clk) begin
        if (reset) begin
            raster_start_r <= 1'b0;
        end else if (start) begin
            raster_start_r <= ~grid_nonempty;
    `ifdef VX_CFG_EXT_RASTER_ENABLE
        end else if (raster_start_r && raster_launch_if.ready) begin
            raster_start_r <= 1'b0;
    `else
        end else begin
            // No raster engines: self-complete so the launch fence retires.
            raster_start_r <= 1'b0;
    `endif
        end
    end

`ifdef VX_CFG_EXT_RASTER_ENABLE
    assign raster_launch_if.valid  = raster_start_r;
    // Set by the same start as raster_start_r, so it holds for the whole kick.
    assign raster_launch_if.ctx_id = ctx_id_r;
    `RUNTIME_ASSERT(~(start && raster_start_r),
        ("%t: %s: overlapping delegated draw launches", $time, INSTANCE_ID))
`endif

    // A cluster is one message on the launch bus, so `eop` marks its last member
    // rather than every CTA: the arbiters hold an input->output pair for a whole
    // message, and that is what keeps a cluster's CTAs on one core. A (1,1,1)
    // cluster marks every CTA.
    // `eop` is the walk's own group_complete, one beat early: taken from the same
    // wrap flags the walk latches, so it cannot drift from the CTA it describes,
    // and registered because every field this module drives onto the bus is.
    wire [NW_WIDTH:0] intra_nx = intra_x_wrap ? '0 : intra_x_n;
    wire [NW_WIDTH:0] intra_ny = intra_x_wrap ? (intra_y_wrap ? '0 : intra_y_n)
                                              : intra_offset[1];
    wire [NW_WIDTH:0] intra_nz = intra_y_wrap ? (intra_z_wrap ? '0 : intra_z_n)
                                              : intra_offset[2];
    wire next_is_last = ((intra_nx + 1'b1) == dcr_cluster_dim[0])
                     && ((intra_ny + 1'b1) == dcr_cluster_dim[1])
                     && ((intra_nz + 1'b1) == dcr_cluster_dim[2]);
    // A launch restarts the walk at offset 0, so its first CTA is also its last
    // exactly when the cluster holds one.
    wire first_is_last = ((NW_WIDTH+1)'(1) == dcr_cluster_dim[0])
                      && ((NW_WIDTH+1)'(1) == dcr_cluster_dim[1])
                      && ((NW_WIDTH+1)'(1) == dcr_cluster_dim[2]);

    reg is_last_r;
    always_ff @(posedge clk) begin
        if (reset) begin
            is_last_r <= 1'b1;
        end else if (start) begin
            is_last_r <= first_is_last;
        end else if (kmu_bus_if_fire) begin
            is_last_r <= next_is_last;
        end
    end

    // A cluster whose `eop` never arrives would hold the arbiters' lock forever,
    // so the two derivations must agree on every beat.
    `RUNTIME_ASSERT(~kmu_bus_if_fire || (is_last_r == group_complete),
        ("%t: %s: cluster eop out of step with the grid walk", $time, INSTANCE_ID))

    // Launch tail: the grid's last wave, the CTAs the device holds at once,
    // carries `tail`, and the launch fan-out binds it only to a core that can
    // start a CTA now (VX_kmu_bus_arb). Earlier CTAs bind to any core with room
    // and wait there for its warps, which hides the bind round trip while every
    // core has work queued; the last wave instead goes where it starts first,
    // so none waits on a busy core while another idles.
    // The grid size is the product of the grid DCRs, built one shift-add per
    // cycle (x*y, then *z, each pass ending when the multiplier runs out of
    // ones) after every grid-dimension write, so it is settled a few cycles
    // after the write, long before `start`. A start that finds it still busy
    // marks the whole launch as tail, which only binds every CTA late.
    localparam NUM_CORES_ALL = `VX_CFG_NUM_CLUSTERS * `VX_CFG_NUM_CORES;
    localparam TAIL_CTAS = NUM_CORES_ALL * `VX_CFG_NUM_WARPS;

    // The wave: NUM_CORES_ALL times the CTAs a core holds at once, the most
    // whose LMEM slots (and TMEM budgets) and warps fit, counted one CTA per
    // cycle after a write to any DCR they depend on. A warp's registers fit by
    // the dispatcher's test (VX_cta_dispatch warp_fits): warps interleave over
    // the GPR_NC operand collectors, so warp w takes set w / GPR_NC. A
    // cluster's CTAs are counted singly, which can only lengthen the tail.
    localparam GPR_NC  = `VX_CFG_ISSUE_WIDTH * `VX_CFG_NUM_OPCS;
    localparam WAVE_W  = NW_WIDTH + 2;
    localparam TAIL_W  = `CLOG2(TAIL_CTAS + 2);
    // The bound falls with the set, so the sets that fit come first and the
    // warps that fit are GPR_NC per fitting set, at most NUM_WARPS.
    localparam GPR_SETS = (`VX_CFG_NUM_WARPS + GPR_NC - 1) / GPR_NC;
    reg [NW_WIDTH:0] kmu_fit_warps;
    always @(*) begin
        kmu_fit_warps = '0;
        for (integer s = 0; s < GPR_SETS; ++s) begin
            if (32'(dcr_num_regs) <= 32'((`VX_CFG_GPR_ROWS / (s + 1)) & ~(GPR_ALIGN - 1))) begin
                kmu_fit_warps = (NW_WIDTH+1)'(((s + 1) * GPR_NC < `VX_CFG_NUM_WARPS) ? ((s + 1) * GPR_NC) : `VX_CFG_NUM_WARPS);
            end
        end
    end
    // the warps a CTA takes, saturated past the core's
    wire [CTA_TID_WIDTH:0] cta_warps_w;
    if (NT_BITS > 0) begin : g_cta_warps
        assign cta_warps_w = (CTA_TID_WIDTH+1)'(dcr_block_size[CTA_TID_WIDTH:NT_BITS])
                           + (CTA_TID_WIDTH+1)'(|dcr_block_size[NT_BITS-1:0]);
    end else begin : g_cta_warps_1
        assign cta_warps_w = dcr_block_size;
    end
    wire wave_write = dcr_req_valid && dcr_req_rw
                   && ((dcr_req_addr == `VX_DCR_KMU_LMEM_SIZE)
                `ifdef VX_CFG_TCU_UMMA_ENABLE
                    || (dcr_req_addr == `VX_DCR_KMU_TMEM_COLS)
                `endif
                    || (dcr_req_addr == `VX_DCR_KMU_NUM_REGS)
                    || (dcr_req_addr == `VX_DCR_KMU_BLOCK_SIZE));
    reg               wave_load;   // a wave DCR was written in the last cycle
    reg               wave_busy;
    reg [WAVE_W-1:0]  wave_cta_warps;
    reg [NW_WIDTH:0]  wave_fit_warps;  // the warps whose registers fit
    reg [NW_WIDTH:0]  wave_ctas;   // CTAs counted
    reg [WAVE_W-1:0]  wave_warps;  // their warps
    reg [TAIL_W-1:0]  wave_end;    // the wave plus one: NUM_CORES_ALL x wave_ctas + 1
    wire [WAVE_W-1:0] wave_warps_n = wave_warps + wave_cta_warps;
    // the next CTA fits: its slot (thermometer bit = CTAs counted) and its warps
    wire wave_more = (32'(wave_ctas) < 32'(`VX_CFG_NUM_WARPS)) && lmem_slots_r[NW_WIDTH'(wave_ctas)]
                  && (32'(wave_warps_n) <= 32'(wave_fit_warps));
    always_ff @(posedge clk) begin
        if (reset) begin
            wave_load      <= 1'b0;
            wave_busy      <= 1'b0;
            wave_cta_warps <= '0;
            wave_fit_warps <= '0;
            wave_ctas      <= '0;
            wave_warps     <= '0;
            wave_end       <= TAIL_W'(TAIL_CTAS + 1);
        end else begin
            wave_load <= wave_write;
            if (wave_load) begin
                // lmem_slots_r settles with this cycle's edge, read from the next
                wave_busy      <= 1'b1;
                wave_cta_warps <= (32'(cta_warps_w) > 32'(`VX_CFG_NUM_WARPS)) ? WAVE_W'(`VX_CFG_NUM_WARPS + 1)
                                                                              : WAVE_W'(cta_warps_w);
                wave_fit_warps <= kmu_fit_warps;
                wave_ctas      <= '0;
                wave_warps     <= '0;
                wave_end       <= TAIL_W'(1);
            end else if (wave_busy) begin
                if (wave_more && (wave_cta_warps != '0)) begin
                    wave_ctas  <= wave_ctas + (NW_WIDTH+1)'(1);
                    wave_warps <= wave_warps_n;
                    wave_end   <= wave_end + TAIL_W'(NUM_CORES_ALL);
                end else begin
                    wave_busy <= 1'b0;
                    // a CTA that fits nowhere (refused by the runtime) still
                    // binds late
                    if (wave_ctas == '0) begin
                        wave_end <= TAIL_W'(TAIL_CTAS + 1);
                    end
                end
            end
        end
    end
    wire wave_ready = ~(wave_busy || wave_load || wave_write);
    wire grid_dim_write = dcr_req_valid && dcr_req_rw
                       && ((dcr_req_addr == `VX_DCR_KMU_GRID_DIM_X)
                        || (dcr_req_addr == `VX_DCR_KMU_GRID_DIM_Y)
                        || (dcr_req_addr == `VX_DCR_KMU_GRID_DIM_Z));
    reg        size_load;   // a grid dimension was written in the last cycle
    reg        size_busy;
    reg        size_by_z;   // second pass: (x*y) * z
    reg [31:0] size_acc, size_mcand, size_mplier;
    always_ff @(posedge clk) begin
        if (reset) begin
            size_load   <= 1'b0;
            size_busy   <= 1'b0;
            size_by_z   <= 1'b0;
            size_acc    <= '0;
            size_mcand  <= '0;
            size_mplier <= '0;
        end else begin
            size_load <= grid_dim_write;
            if (size_load) begin
                size_busy   <= 1'b1;
                size_by_z   <= 1'b0;
                size_acc    <= '0;
                size_mcand  <= dcr_grid_dim[0];
                size_mplier <= dcr_grid_dim[1];
            end else if (size_busy) begin
                if (size_mplier == '0) begin
                    if (~size_by_z) begin
                        size_by_z   <= 1'b1;
                        size_acc    <= '0;
                        size_mcand  <= size_acc;
                        size_mplier <= dcr_grid_dim[2];
                    end else begin
                        size_busy <= 1'b0;
                    end
                end else begin
                    if (size_mplier[0]) begin
                        size_acc <= size_acc + size_mcand;
                    end
                    size_mcand  <= size_mcand << 1;
                    size_mplier <= size_mplier >> 1;
                end
            end
        end
    end
    wire size_ready = ~(size_busy || size_load || grid_dim_write) && wave_ready;

    // rem_r counts the CTAs left including the one presented (zero when the
    // size was not ready), and tail_r is registered like every bus field.
    reg [31:0] rem_r;
    reg        tail_r;
    always_ff @(posedge clk) begin
        if (reset) begin
            rem_r  <= '0;
            tail_r <= 1'b1;
        end else if (start) begin
            rem_r  <= size_ready ? size_acc : '0;
            tail_r <= ~size_ready || (size_acc < 32'(wave_end));
        end else if (kmu_bus_if_fire) begin
            rem_r  <= (rem_r != '0) ? (rem_r - 32'd1) : '0;
            tail_r <= (rem_r <= 32'(wave_end));
        end
    end

    // CTA distribution state machine
    always_ff @(posedge clk) begin
        if (reset) begin
            running   <= 0;
            ctx_id_r  <= '0;
            block_idx_r <= '0;
            is_first_r  <= 1'b0;
        end else if (start) begin
            running   <= grid_nonempty;
            cta_id    <= 0;
            group_origin <= '0;
            intra_offset <= '0;
            // every launch, compute or draw, takes the next context
            ctx_id_r  <= ctx_id_r + KMU_CTX_ID_BITS'(1);
            block_idx_r <= '0;        // CTA0 = (0,0,0)
            is_first_r  <= 1'b1;      // first CTA is the first of its cluster
        end else if (kmu_bus_if_fire) begin
            cta_id <= cta_id + 1;

            // Advance intra-cluster offset first (fills the cluster).
            if (intra_x_wrap) begin
                intra_offset[0] <= 0;
            end else begin
                intra_offset[0] <= intra_x_n;
            end

            if (intra_x_wrap) begin
                if (intra_y_wrap) begin
                    intra_offset[1] <= 0;
                end else begin
                    intra_offset[1] <= intra_y_n;
                end
            end

            if (intra_y_wrap) begin
                if (intra_z_wrap) begin
                    intra_offset[2] <= 0;
                end else begin
                    intra_offset[2] <= intra_z_n;
                end
            end

            // Group complete → advance group_origin in (X, Y, Z) order.
            if (group_complete) begin
                if (origin_x_n == dcr_grid_dim[0]) begin
                    group_origin[0] <= 0;
                    if (origin_y_n == dcr_grid_dim[1]) begin
                        group_origin[1] <= 0;
                        if (origin_z_n == dcr_grid_dim[2]) begin
                            group_origin[2] <= 0;
                            running <= 0; // all CTAs have been sent
                        end else begin
                            group_origin[2] <= origin_z_n;
                        end
                    end else begin
                        group_origin[1] <= origin_y_n;
                    end
                end else begin
                    group_origin[0] <= origin_x_n;
                end
            end

            // block_idx / is_first tracked in lockstep (single 32-bit add/axis).
            // Next intra is all-zero exactly when this fire completes a cluster.
            is_first_r <= group_complete;
            if (group_complete) begin
                // intra resets to 0 -> block_idx follows the next group origin
                if (origin_x_n == dcr_grid_dim[0]) begin
                    block_idx_r[0] <= '0;
                    if (origin_y_n == dcr_grid_dim[1]) begin
                        block_idx_r[1] <= '0;
                        block_idx_r[2] <= (origin_z_n == dcr_grid_dim[2]) ? 32'd0 : origin_z_n;
                    end else begin
                        block_idx_r[1] <= origin_y_n;
                        block_idx_r[2] <= group_origin[2];
                    end
                end else begin
                    block_idx_r[0] <= origin_x_n;
                    block_idx_r[1] <= group_origin[1];
                    block_idx_r[2] <= group_origin[2];
                end
            end else begin
                // advance within the cluster: block_idx = group_origin + intra_n,
                // which is the current block_idx plus one along the advancing axis
                block_idx_r[0] <= intra_x_wrap ? group_origin[0] : (block_idx_r[0] + 32'd1);
                if (intra_x_wrap) begin
                    block_idx_r[1] <= intra_y_wrap ? group_origin[1] : (block_idx_r[1] + 32'd1);
                end
                if (intra_y_wrap) begin
                    block_idx_r[2] <= block_idx_r[2] + 32'd1;
                end
            end
        end
    end

    // Flop-driven broadcast output: every field is a register (block_idx and
    // is_first are the registered walk variables above; the rest are config /
    // walk flops), so the KMU's chip-spanning output has no combinational logic
    // on the source side and adds no latency.
    // Compute kernel arguments: the full CTA grid descriptor.
    kmu_compute_args_t kmu_comp;
    assign kmu_comp.grid_dim   = dcr_grid_dim;
    assign kmu_comp.block_idx  = block_idx_r;
    assign kmu_comp.block_dim  = dcr_block_dim;
    assign kmu_comp.block_size = dcr_block_size;
    assign kmu_comp.warp_step  = dcr_warp_step;
    assign kmu_comp.cluster_size = cluster_size_r;
    assign kmu_comp.is_first_of_cluster = is_first_r;

    kmu_req_t kmu_req;
    assign kmu_req.PC        = from_fullPC(dcr_PC);
    assign kmu_req.entry     = from_fullPC(dcr_entry);
    assign kmu_req.param     = `VX_CFG_MEM_ADDR_WIDTH'(dcr_param);
    assign kmu_req.ctx_id    = ctx_id_r;
    assign kmu_req.aligned_lmem_size = aligned_lmem_size_r;
    assign kmu_req.num_regs  = dcr_num_regs;
    assign kmu_req.lmem_slots = lmem_slots_r;
    assign kmu_req.args      = kmu_comp;
`ifdef KMU_LANE_PAYLOAD_ENABLE
    assign kmu_req.has_lane_payload = 1'b0;
`endif
`ifdef VX_CFG_TCU_UMMA_ENABLE
    assign kmu_req.tmem = (dcr_tmem_cols != 0);
`endif

    // A compute message is one CLUSTER and carries no placement hint: the fan-out
    // drops its first member on any ready core and the lock keeps the rest with
    // it, so clusters -- not CTAs -- are what round-robin across the machine.
    assign kmu_bus_if.valid = running;
    assign kmu_bus_if.data  = KMU_DATAW'(kmu_req);
    assign kmu_bus_if.kind  = KMU_KIND_COMPUTE;
    assign kmu_bus_if.eop   = is_last_r;
    assign kmu_bus_if.dest  = '0;
    assign kmu_bus_if.tail  = tail_r;

    assign busy = running | raster_start_r;

`ifdef DBG_TRACE_PIPELINE
    always @(posedge clk) begin
        // DCR configuration writes
        if (dcr_req_valid && dcr_req_rw) begin
            `TRACE(1, ("%t: %s dcr-write: ", $time, INSTANCE_ID))
            trace_kmu_dcr(1, dcr_req_addr);
            `TRACE(1, ("=0x%0h\n", dcr_req_data))
        end
        // Delegated draw launch (grid-less start)
        if (start && ~grid_nonempty) begin
            `TRACE(1, ("%t: %s delegated draw launch\n", $time, INSTANCE_ID))
        end
        // Kernel start pulse
        if (start) begin
            `TRACE(1, ("%t: %s start: PC=0x%0h, param=0x%0h, grid=[%0d,%0d,%0d], block=[%0d,%0d,%0d], lmem_size=%0d\n",
                $time, INSTANCE_ID,
                dcr_PC, dcr_param,
                dcr_grid_dim[0], dcr_grid_dim[1], dcr_grid_dim[2],
                dcr_block_dim[0], dcr_block_dim[1], dcr_block_dim[2],
                dcr_lmem_size))
        end
        // CTA fired to dispatcher
        if (kmu_bus_if_fire) begin
            `TRACE(1, ("%t: %s cta-fire: cta_id=%0d, block_idx=[%0d,%0d,%0d], PC=0x%0h, param=0x%0h, aligned_lmem_size=%0d\n",
                $time, INSTANCE_ID,
                cta_id,
                block_idx_r[0], block_idx_r[1], block_idx_r[2],
                to_fullPC(kmu_req.PC), kmu_req.param,
                kmu_req.aligned_lmem_size))
        end
        // KMU stalled (running but dispatcher not ready)
        if (running && !kmu_bus_if.ready) begin
            `TRACE(4, ("%t: %s stall: cta_id=%0d, block_idx=[%0d,%0d,%0d]\n",
                $time, INSTANCE_ID,
                cta_id,
                block_idx_r[0], block_idx_r[1], block_idx_r[2]))
        end
    end
`endif

endmodule
