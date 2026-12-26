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

// VX_raster_launch — turns a packed covered-quad wave into a fragment launch.
//
// The stamp rides inside the launch, as mainstream GPUs deliver a pixel-shader
// wave's payload: the shader never fetches its own stamp. A fragment wave is a
// degenerate CTA -- grid 1, block 0, block_dim {4 x quads, 1, 1}, alone in its
// cluster, no LMEM -- whose lanes start with their quad's stamp slice in place of
// a thread index (the launch's lane payload). The CTA dispatcher needs no notion
// of a fragment.
//
// A launch is one message on the KMU bus (see VX_kmu_bus_if): the kmu_req_t
// header, then the payload beat with the lanes' stamp slices (`eop`). `valid` is
// held bubble-free from the header to `eop`, which is the contract the launch
// arbiters' message lock relies on.
//
// `dest` is the wave's owner core, computed by the same bin->core map the raster
// bus arbiter used. The packer guarantees every quad in the wave shares that
// owner, so the affinity that keeps same-pixel blend order correct survives.

`include "VX_raster_define.vh"

module VX_raster_launch import VX_gpu_pkg::*, VX_raster_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_LANES = `VX_CFG_NUM_THREADS
) (
    input wire clk,
    input wire reset,

    // DCR snoop (startup PC + FS entry/param descriptor).
    input wire                          dcr_write_valid,
    input wire [VX_DCR_ADDR_WIDTH-1:0]  dcr_write_addr,
    input wire [VX_DCR_DATA_WIDTH-1:0]  dcr_write_data,

    // the draw's launch context (from its kick)
    input wire [KMU_CTX_ID_BITS-1:0]    ctx_id,

    // packed covered-quad waves in (from VX_raster_packer)
    VX_raster_bus_if.slave  raster_bus_if,
    input wire [RASTER_DEST_W-1:0] raster_owner_in,
    input wire [`CLOG2(`VX_CFG_NUM_THREADS / FRAG_QUAD_LANES + 1)-1:0] raster_count_in,

    // fragment launches out (merged onto the cluster's launch stream)
    VX_kmu_bus_if.master    kmu_bus_if,

    output wire busy
);
    `UNUSED_SPARAM (INSTANCE_ID)

    // A pixel quad owns four adjacent lanes, so a warp carries NUM_QUADS stamps
    // and each lane receives one quarter-slice of its quad's stamp.
    localparam NUM_QUADS = NUM_LANES / FRAG_QUAD_LANES;

    `STATIC_ASSERT((NUM_LANES % FRAG_QUAD_LANES) == 0, ("invalid parameter: NUM_LANES=%0d must be a multiple of the quad size", NUM_LANES))
    `STATIC_ASSERT(FRAG_STAMP_BITS == RASTER_STAMP_BITS, ("fragment stamp width disagrees with raster_stamp_t"))
    `STATIC_ASSERT((FRAG_STAMP_BITS % FRAG_QUAD_LANES) == 0, ("the stamp must divide evenly across the quad's lanes"))
    `STATIC_ASSERT(KMU_LANE_PAYLOAD_BITS == FRAG_LANE_BITS, ("the launch's lane word is not a stamp slice"))

    // ── DCR-snooped launch descriptor ────────────────────────────────────
    reg [`VX_CFG_XLEN-1:0] startup_pc_r;
    reg [KMU_NUM_REGS_BITS-1:0] num_regs_r;
    reg [`VX_CFG_XLEN-1:0] frag_entry_r;
    reg [`VX_CFG_XLEN-1:0] frag_param_r;
    `UNUSED_VAR (dcr_write_data[31])
    // The param is a memory address, so it is consumed truncated to
    // VX_CFG_MEM_ADDR_WIDTH; the DCR still writes the full XLEN in 32-bit halves,
    // leaving the bits above the address width unused when XLEN exceeds it.
`ifdef VX_CFG_XLEN_64
    `UNUSED_VAR (frag_param_r[`VX_CFG_XLEN-1:`VX_CFG_MEM_ADDR_WIDTH])
`endif

    always @(posedge clk) begin
        if (reset) begin
            startup_pc_r <= '0;
            num_regs_r   <= KMU_NUM_REGS_BITS'(GPR_SET_REGS);
            frag_entry_r <= '0;
            frag_param_r <= '0;
        end else if (dcr_write_valid) begin
            case (dcr_write_addr)
                // Program image base (__vx_cta_entry): the shared KMU startup PC,
                // so an injected fragment warp starts exactly where a KMU-launched
                // CTA does.
                `VX_DCR_KMU_STARTUP_ADDR0:    startup_pc_r[31:0] <= dcr_write_data;
                // The fragment shader is in the same image, so it has the
                // image's register counts.
                `VX_DCR_KMU_NUM_REGS:         num_regs_r <= kmu_num_regs(32'(dcr_write_data));
            `ifdef VX_CFG_XLEN_64
                `VX_DCR_KMU_STARTUP_ADDR1:    startup_pc_r[63:32] <= dcr_write_data;
            `endif
                `VX_DCR_RASTER_FRAG_ENTRY_LO: frag_entry_r[31:0] <= dcr_write_data;
            `ifdef VX_CFG_XLEN_64
                `VX_DCR_RASTER_FRAG_ENTRY_HI: frag_entry_r[63:32] <= dcr_write_data;
            `endif
                `VX_DCR_RASTER_FRAG_PARAM_LO: frag_param_r[31:0] <= dcr_write_data;
            `ifdef VX_CFG_XLEN_64
                `VX_DCR_RASTER_FRAG_PARAM_HI: frag_param_r[63:32] <= dcr_write_data;
            `endif
                default:;
            endcase
        end
    end

    // ── latched wave ─────────────────────────────────────────────────────
    raster_stamp_t [NUM_QUADS-1:0] wave_r;
    reg [RASTER_DEST_W-1:0]        owner_r;
    reg [`CLOG2(NUM_QUADS + 1)-1:0] count_r; // quads in the wave
    reg                            wave_valid_r;

    assign raster_bus_if.req_ready = ~wave_valid_r;
    wire in_fire = raster_bus_if.req_valid && raster_bus_if.req_ready;

    // ── the launch ───────────────────────────────────────────────────────
    // `count` quads take 4 lanes each, so an unfilled quad's four lanes are
    // thread-INACTIVE (they have no covered neighbour to help and would only run
    // the shader and decline to export).
    wire [NUM_LANES-1:0][FRAG_LANE_BITS-1:0] lane_slice;
    wire [CTA_TID_WIDTH:0] active_lanes = (CTA_TID_WIDTH+1)'(count_r) * (CTA_TID_WIDTH+1)'(FRAG_QUAD_LANES);

    kmu_req_t frag_req;
    always @(*) begin
        frag_req                   = '0;
        frag_req.PC                = from_fullPC(startup_pc_r);   // __vx_cta_entry
        frag_req.entry             = from_fullPC(frag_entry_r);   // FS function
        frag_req.param             = `VX_CFG_MEM_ADDR_WIDTH'(frag_param_r);
        frag_req.ctx_id            = ctx_id;
        frag_req.aligned_lmem_size = '0;                          // FS declares no LMEM
        frag_req.num_regs          = num_regs_r;
        frag_req.lmem_slots        = '1;
        frag_req.args.grid_dim     = {3{32'd1}};
        frag_req.args.block_idx    = '0;
        frag_req.args.block_dim    = {(CTA_TID_WIDTH+1)'(1), (CTA_TID_WIDTH+1)'(1), active_lanes};
        frag_req.args.block_size   = active_lanes;
        frag_req.args.warp_step    = {CTA_TID_WIDTH'(0), CTA_TID_WIDTH'(0), CTA_TID_WIDTH'(`VX_CFG_NUM_THREADS)};
        frag_req.args.cluster_size = (NW_WIDTH+1)'(1);
        frag_req.args.is_first_of_cluster = 1'b1;
        frag_req.has_lane_payload  = 1'b1;
    end

    // ── the wave's stamps ────────────────────────────────────────────────
    // The stamp is a property of the quad, not of the pixel, so it is striped
    // across the quad's four lanes rather than replicated: lane l carries slice
    // (l & 3) of quad (l >> 2)'s stamp, and the CSR read gathers the four back.
    wire [NUM_QUADS-1:0][FRAG_STAMP_BITS-1:0] wave_bits;
    for (genvar q = 0; q < NUM_QUADS; ++q) begin : g_wave_bits
        assign wave_bits[q] = wave_r[q];
    end

    for (genvar l = 0; l < NUM_LANES; ++l) begin : g_slice
        localparam QUAD = l / FRAG_QUAD_LANES;
        localparam SUB  = l % FRAG_QUAD_LANES;
        assign lane_slice[l] = wave_bits[QUAD][SUB * FRAG_LANE_BITS +: FRAG_LANE_BITS];
    end

    reg payload_beat_r;

    assign kmu_bus_if.valid = wave_valid_r;
    assign kmu_bus_if.kind  = KMU_KIND_FRAGMENT;
    assign kmu_bus_if.eop   = payload_beat_r;
    assign kmu_bus_if.dest  = KMU_DEST_W'(owner_r);
    assign kmu_bus_if.tail  = 1'b1;   // compute only; an idle link reads it set
    assign kmu_bus_if.data  = payload_beat_r ? KMU_DATAW'(lane_slice) : KMU_DATAW'(frag_req);

    wire out_fire = kmu_bus_if.valid && kmu_bus_if.ready;

    always @(posedge clk) begin
        if (reset) begin
            wave_valid_r   <= 1'b0;
            payload_beat_r <= 1'b0;
            owner_r        <= '0;
            count_r        <= '0;
        end else begin
            if (in_fire) begin
                wave_r       <= raster_bus_if.req_data.stamps;
                owner_r      <= raster_owner_in;
                count_r      <= raster_count_in;
                wave_valid_r <= 1'b1;
            end else if (out_fire) begin
                // header, then payload: the payload beat ends the launch
                payload_beat_r <= ~payload_beat_r;
                if (payload_beat_r) begin
                    wave_valid_r <= 1'b0;
                end
            end
        end
    end

    assign busy = wave_valid_r || raster_bus_if.req_valid;

`ifdef DBG_TRACE_RASTER
    always @(posedge clk) begin
        if (out_fire && ~payload_beat_r) begin
            `TRACE(1, ("%d: %s frag-launch: PC=0x%0h entry=0x%0h param=0x%0h dest=%0d\n",
                $time, INSTANCE_ID, to_fullPC(frag_req.PC), to_fullPC(frag_req.entry),
                frag_param_r, owner_r))
        end
    end
`endif

endmodule
