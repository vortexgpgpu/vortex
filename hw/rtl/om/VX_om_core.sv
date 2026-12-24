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

`include "VX_om_define.vh"

module VX_om_core import VX_gpu_pkg::*; import VX_om_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_LANES = 4
) (
    `SCOPE_IO_DECL

    input wire clk,
    input wire reset,

    // PERF
`ifdef PERF_ENABLE
    VX_om_perf_if.master   perf_om_if,
`endif

    // Memory interface
    VX_mem_bus_if.master    cache_bus_if [OCACHE_NUM_REQS],

    // Inputs
    VX_dcr_bus_if.slave     dcr_bus_if,
    VX_om_bus_if.slave      om_bus_if,

    // High while any fragment is in flight (queued request, pending read
    // response, or buffered writeback). vx_om4 is fire-and-forget, so this is
    // the only signal that can hold the device busy until the ROP drains.
    output wire             busy,

    // decoded DCRs (broadcast; the OM ingress reads the aperture fields)
    output om_dcrs_t        om_dcrs,

    // Free-running count of the fragments that passed the depth/stencil test
    // while occlusion counting was enabled.
    output wire [31:0]      occ_count
);
    localparam MEM_TAG_WIDTH   = UUID_WIDTH + OM_RT_IDX_BITS + NUM_LANES * (`VX_OM_DIM_BITS + `VX_OM_DIM_BITS + 32 + `VX_OM_DEPTH_BUS_BITS + 1);
    localparam DS_TAG_WIDTH    = UUID_WIDTH + OM_RT_IDX_BITS + NUM_LANES * (`VX_OM_DIM_BITS + `VX_OM_DIM_BITS + 1 + 1 + 32);
    localparam BLEND_TAG_WIDTH = UUID_WIDTH + OM_RT_IDX_BITS + NUM_LANES * (`VX_OM_DIM_BITS + `VX_OM_DIM_BITS + 1);

    // DCRs

    om_rt_dcrs_t om_rt_dcrs [`VX_OM_MAX_RT];
    wire occ_enable;
    wire [OM_EARLYZ_MODE_BITS-1:0] earlyz_mode;

    VX_om_dcr #(
        .INSTANCE_ID (`SFORMATF(("%s-dcr", INSTANCE_ID)))
    ) om_dcr (
        .clk        (clk),
        .reset      (reset),
        .dcr_bus_if (dcr_bus_if),
        .om_dcrs    (om_dcrs),
        .om_rt_dcrs (om_rt_dcrs),
        .occ_enable (occ_enable),
        .earlyz_mode(earlyz_mode)
    );

    // The depth state the depth/stencil stage and the memory unit run with: in
    // a draw whose depth test early-Z owns, a read-only re-test (below).
    om_dcrs_t ds_dcrs;
    reg [OM_DEPTH_FUNC_BITS-1:0] ds_depth_func_r;
    reg ds_depth_writemask_r;
    always @(*) begin
        ds_dcrs = om_dcrs;
        ds_dcrs.depth_func      = ds_depth_func_r;
        ds_dcrs.depth_writemask = ds_depth_writemask_r;
    end

    ///////////////////////////////////////////////////////////////////////////

    wire                                    mem_req_valid, mem_req_valid_r;
    wire [NUM_LANES-1:0]                    mem_req_ds_mask, mem_req_ds_mask_r;
    wire [NUM_LANES-1:0]                    mem_req_z_mask, mem_req_z_mask_r;
    wire [NUM_LANES-1:0]                    mem_req_c_mask, mem_req_c_mask_r;
    wire                                    mem_req_rw, mem_req_rw_r;
    wire [NUM_LANES-1:0][`VX_OM_DIM_BITS-1:0] mem_req_pos_x, mem_req_pos_x_r;
    wire [NUM_LANES-1:0][`VX_OM_DIM_BITS-1:0] mem_req_pos_y, mem_req_pos_y_r;
    om_color_t [NUM_LANES-1:0]              mem_req_color, mem_req_color_r;
    wire [NUM_LANES-1:0][`VX_OM_DEPTH_BUS_BITS-1:0] mem_req_depth, mem_req_depth_r;
    wire [NUM_LANES-1:0][`VX_OM_STENCIL_BITS-1:0] mem_req_stencil, mem_req_stencil_r;
    wire [NUM_LANES-1:0]                    mem_req_face, mem_req_face_r;
    wire [OM_RT_IDX_BITS-1:0]               mem_req_rt, mem_req_rt_r;
    wire [MEM_TAG_WIDTH-1:0]                mem_req_tag, mem_req_tag_r;
    wire                                    mem_req_ready, mem_req_ready_r;

    wire                                    mem_rsp_valid;
    wire [NUM_LANES-1:0]                    mem_rsp_mask;
    om_color_t [NUM_LANES-1:0]              mem_rsp_color;
    wire [NUM_LANES-1:0][`VX_OM_DEPTH_BUS_BITS-1:0] mem_rsp_depth;
    wire [NUM_LANES-1:0][`VX_OM_STENCIL_BITS-1:0] mem_rsp_stencil;
    wire [MEM_TAG_WIDTH-1:0]                mem_rsp_tag;
    wire                                    mem_rsp_ready;
    wire                                    mem_write_notify;
    wire                                    mem_unit_busy;
    `UNUSED_VAR (mem_write_notify)

    VX_om_mem #(
        .INSTANCE_ID (`SFORMATF(("%s-mem", INSTANCE_ID))),
        .NUM_LANES   (NUM_LANES),
        .TAG_WIDTH   (MEM_TAG_WIDTH)
    ) om_mem (
        .clk            (clk),
        .reset          (reset),

        .dcrs           (ds_dcrs),
        .rt_dcrs        (om_rt_dcrs[mem_req_rt_r]),

        .cache_bus_if   (cache_bus_if),

        .req_valid      (mem_req_valid_r),
        .req_ds_mask    (mem_req_ds_mask_r),
        .req_z_mask     (mem_req_z_mask_r),
        .req_c_mask     (mem_req_c_mask_r),
        .req_rw         (mem_req_rw_r),
        .req_pos_x      (mem_req_pos_x_r),
        .req_pos_y      (mem_req_pos_y_r),
        .req_color      (mem_req_color_r),
        .req_depth      (mem_req_depth_r),
        .req_stencil    (mem_req_stencil_r),
        .req_face       (mem_req_face_r),
        .req_tag        (mem_req_tag_r),
        .req_ready      (mem_req_ready_r),
        .write_notify   (mem_write_notify),
        .busy           (mem_unit_busy),

        .rsp_valid      (mem_rsp_valid),
        .rsp_mask       (mem_rsp_mask),
        .rsp_color      (mem_rsp_color),
        .rsp_depth      (mem_rsp_depth),
        .rsp_stencil    (mem_rsp_stencil),
        .rsp_tag        (mem_rsp_tag),
        .rsp_ready      (mem_rsp_ready)
    );

    ///////////////////////////////////////////////////////////////////////////

    wire                    ds_valid_in;
    wire [DS_TAG_WIDTH-1:0] ds_tag_in;
    wire                    ds_ready_in;
    wire                    ds_valid_out;
    wire [DS_TAG_WIDTH-1:0] ds_tag_out;
    wire                    ds_ready_out;

    wire [NUM_LANES-1:0]    ds_face;

    wire [NUM_LANES-1:0][`VX_OM_DEPTH_BUS_BITS-1:0]    ds_depth_ref;
    wire [NUM_LANES-1:0][`VX_OM_DEPTH_BUS_BITS-1:0]    ds_depth_val;
    wire [NUM_LANES-1:0][`VX_OM_STENCIL_BITS-1:0]  ds_stencil_val;

    wire [NUM_LANES-1:0][`VX_OM_DEPTH_BUS_BITS-1:0]    ds_depth_out;
    wire [NUM_LANES-1:0][`VX_OM_STENCIL_BITS-1:0]  ds_stencil_out;
    wire [NUM_LANES-1:0]                           ds_pass_out;

    VX_om_ds #(
        .INSTANCE_ID (`SFORMATF(("%s-ds", INSTANCE_ID))),
        .NUM_LANES   (NUM_LANES),
        .TAG_WIDTH   (DS_TAG_WIDTH)
    ) om_ds (
        .clk            (clk),
        .reset          (reset),

        .dcrs           (ds_dcrs),

        .valid_in       (ds_valid_in),
        .tag_in         (ds_tag_in),
        .ready_in       (ds_ready_in),

        .valid_out      (ds_valid_out),
        .tag_out        (ds_tag_out),
        .ready_out      (ds_ready_out),

        .face           (ds_face),
        .depth_ref      (ds_depth_ref),
        .depth_val      (ds_depth_val),
        .stencil_val    (ds_stencil_val),

        .depth_out      (ds_depth_out),
        .stencil_out    (ds_stencil_out),
        .pass_out       (ds_pass_out)
    );

    ///////////////////////////////////////////////////////////////////////////

    wire                    blend_valid_in;
    wire [BLEND_TAG_WIDTH-1:0] blend_tag_in;
    wire                    blend_ready_in;
    wire                    blend_valid_out;
    wire [BLEND_TAG_WIDTH-1:0] blend_tag_out;
    wire                    blend_ready_out;

    om_color_t [NUM_LANES-1:0]  blend_src_color;
    om_color_t [NUM_LANES-1:0]  blend_dst_color;
    om_color_t [NUM_LANES-1:0]  blend_color_out;

    wire [OM_RT_IDX_BITS-1:0] mem_rsp_rt;

    VX_om_blend #(
        .INSTANCE_ID (`SFORMATF(("%s-blend", INSTANCE_ID))),
        .NUM_LANES   (NUM_LANES),
        .TAG_WIDTH   (BLEND_TAG_WIDTH)
    ) om_blend (
        .clk            (clk),
        .reset          (reset),

        .rt_dcrs        (om_rt_dcrs),

        .valid_in       (blend_valid_in),
        .rt_in          (mem_rsp_rt),
        .tag_in         (blend_tag_in),
        .ready_in       (blend_ready_in),

        .valid_out      (blend_valid_out),
        .tag_out        (blend_tag_out),
        .ready_out      (blend_ready_out),

        .src_color      (blend_src_color),
        .dst_color      (blend_dst_color),
        .color_out      (blend_color_out)
    );

    ///////////////////////////////////////////////////////////////////////////

    // Draw modes are pure functions of the registered DCR file and change only
    // between draws while the pipe is idle, so a one-cycle-later derivation is
    // free — and it keeps the DCR decode off every admission path. The colour
    // modes are per attachment, so they are derived for all of them and selected
    // by the fragment's attachment index where they are used.
    //
    // In an owned draw (VX_OM_EARLYZ_OWNED; the decode mirrors the raster unit's
    // early-Z) early-Z has already tested every fragment in primitive order and
    // written its depth, so the OM writes no depth. An opaque attachment re-tests
    // read-only with the relaxed function, which settles the colour order of
    // fragments that reach the OM out of order: an earlier fragment either merges
    // before a later nearer one's colour, or finds its depth and fails. A blended
    // attachment ignores the re-test (the early-Z decision is final), since it
    // would drop an earlier fragment's contribution once a later one has
    // written; its merge order comes from the ordered merge, as for any blend.
    // The depth/stencil stage still runs for every attachment, so the two
    // stages stay paired on each fragment. Occlusion is counted on arrival,
    // which is the early-Z pass set. An owned draw that also merges in
    // primitive order (VX_OM_EARLYZ_OWNED_ORDERED) has no out-of-order
    // arrivals to settle, so the OM runs no depth test: an opaque attachment
    // writes its colour without reading depth, and a blended one reads only
    // its colour.
    reg [OM_DEPTH_FUNC_BITS-1:0] relaxed_func_w;
    always @(*) begin
        case (om_dcrs.depth_func)
            `VX_OM_DEPTH_FUNC_LESS,
            `VX_OM_DEPTH_FUNC_LEQUAL  : relaxed_func_w = `VX_OM_DEPTH_FUNC_LEQUAL;
            `VX_OM_DEPTH_FUNC_GREATER,
            `VX_OM_DEPTH_FUNC_GEQUAL  : relaxed_func_w = `VX_OM_DEPTH_FUNC_GEQUAL;
            default                   : relaxed_func_w = `VX_OM_DEPTH_FUNC_ALWAYS;
        endcase
    end
    wire depth_d24_w = ~om_dcrs.depth_float && ~om_dcrs.depth_d16 && ~om_dcrs.depth_s8;
    wire ez_ordered_mode_w = (earlyz_mode == OM_EARLYZ_MODE_BITS'(`VX_OM_EARLYZ_OWNED_ORDERED));
    wire ez_owns_w   = ((earlyz_mode == OM_EARLYZ_MODE_BITS'(`VX_OM_EARLYZ_OWNED)) || ez_ordered_mode_w)
                    && depth_d24_w
                    && (relaxed_func_w != `VX_OM_DEPTH_FUNC_ALWAYS)
                    && om_dcrs.depth_writemask
                    && ~(| om_dcrs.stencil_enable);

    wire ez_ordered_w    = ez_owns_w && ez_ordered_mode_w;
    wire depth_enable_w  = om_dcrs.depth_enable && ~ez_ordered_w;
    wire depth_writeen_w = om_dcrs.depth_enable && (om_dcrs.depth_writemask != 0) && ~ez_owns_w;

    wire stencil_enable_w  = (| om_dcrs.stencil_enable);
    wire stencil_writeen_w = (om_dcrs.stencil_enable[0] && (om_dcrs.stencil_writemask[0] != 0))
                          || (om_dcrs.stencil_enable[1] && (om_dcrs.stencil_writemask[1] != 0));

    wire ds_enable_w  = depth_enable_w || stencil_enable_w;
    wire ds_writeen_w = depth_writeen_w || stencil_writeen_w;

    wire [`VX_OM_MAX_RT-1:0] color_writeen_w, blend_enable_w, blend_writeen_w;
    wire [`VX_OM_MAX_RT-1:0] ds_color_writeen_w, mem_readen_w, write_bypass_w;

    for (genvar i = 0; i < `VX_OM_MAX_RT; ++i) begin : g_rt_modes
        assign color_writeen_w[i]    = (om_rt_dcrs[i].cbuf_writemask != 0);
        assign blend_enable_w[i]     = om_rt_dcrs[i].blend_enable;
        assign blend_writeen_w[i]    = om_rt_dcrs[i].blend_enable && color_writeen_w[i];
        // An occlusion count needs the test result even of a draw that writes
        // nothing, so counting keeps the depth/stencil read-back alive.
        assign ds_color_writeen_w[i] = ds_writeen_w || (ds_enable_w && (color_writeen_w[i] || (occ_enable && ~ez_owns_w)));
        assign mem_readen_w[i]       = ds_color_writeen_w[i] || blend_writeen_w[i];
        assign write_bypass_w[i]     = ~ds_enable_w && ~blend_enable_w[i] && color_writeen_w[i];
    end

    reg depth_writeen_r, stencil_writeen_r, ds_enable_r, occ_enable_r, ez_owns_r;
    reg [`VX_OM_MAX_RT-1:0] color_writeen_r, blend_enable_r, blend_writeen_r;
    reg [`VX_OM_MAX_RT-1:0] ds_color_writeen_r, mem_readen_r, write_bypass_r;

    always @(posedge clk) begin
        if (reset) begin
            color_writeen_r    <= '0;
            depth_writeen_r    <= 1'b0;
            stencil_writeen_r  <= 1'b0;
            ds_enable_r        <= 1'b0;
            occ_enable_r       <= 1'b0;
            ez_owns_r          <= 1'b0;
            blend_enable_r     <= '0;
            blend_writeen_r    <= '0;
            ds_color_writeen_r <= '0;
            mem_readen_r       <= '0;
            write_bypass_r     <= '0;
        end else begin
            color_writeen_r    <= color_writeen_w;
            depth_writeen_r    <= depth_writeen_w;
            stencil_writeen_r  <= stencil_writeen_w;
            ds_enable_r        <= ds_enable_w;
            occ_enable_r       <= occ_enable;
            ez_owns_r          <= ez_owns_w;
            blend_enable_r     <= blend_enable_w;
            blend_writeen_r    <= blend_writeen_w;
            ds_color_writeen_r <= ds_color_writeen_w;
            mem_readen_r       <= mem_readen_w;
            write_bypass_r     <= write_bypass_w;
        end
        ds_depth_func_r      <= ez_owns_w ? relaxed_func_w : om_dcrs.depth_func;
        ds_depth_writemask_r <= om_dcrs.depth_writemask && ~ez_owns_w;
    end

    ///////////////////////////////////////////////////////////////////////////

    wire [NUM_LANES-1:0][`VX_OM_DIM_BITS-1:0] mem_rsp_pos_x, mem_rsp_pos_y;
    wire [UUID_WIDTH-1:0] mem_rsp_uuid;
    `UNUSED_VAR (mem_rsp_uuid)

    wire [NUM_LANES-1:0][`VX_OM_DIM_BITS-1:0] ds_write_pos_x, ds_write_pos_y;
    wire [NUM_LANES-1:0] ds_write_face, ds_rsp_mask;
    om_color_t [NUM_LANES-1:0] ds_write_color;
    wire [UUID_WIDTH-1:0] ds_write_uuid;
    wire [OM_RT_IDX_BITS-1:0] ds_write_rt;

    wire [NUM_LANES-1:0][`VX_OM_DIM_BITS-1:0] blend_write_pos_x, blend_write_pos_y;
    wire [NUM_LANES-1:0] blend_rsp_mask;
    wire [UUID_WIDTH-1:0] blend_write_uuid;
    wire [OM_RT_IDX_BITS-1:0] blend_write_rt;

    wire [MEM_TAG_WIDTH-1:0] def_mem_req_tag, ds_write_tag, blend_write_tag;

    wire pending_reads_full;

    assign {mem_rsp_uuid, mem_rsp_rt, mem_rsp_pos_x, mem_rsp_pos_y, blend_src_color, ds_depth_ref, ds_face} = mem_rsp_tag;

    assign ds_tag_in = {mem_rsp_pos_x, mem_rsp_pos_y, mem_rsp_mask, ds_face, blend_src_color, mem_rsp_rt, mem_rsp_uuid};
    assign {ds_write_pos_x, ds_write_pos_y, ds_rsp_mask, ds_write_face, ds_write_color, ds_write_rt, ds_write_uuid} = ds_tag_out;
    assign ds_write_tag = {ds_write_uuid, (MEM_TAG_WIDTH-UUID_WIDTH)'(0)};

    assign blend_tag_in = {mem_rsp_pos_x, mem_rsp_pos_y, mem_rsp_mask, mem_rsp_rt, mem_rsp_uuid};
    assign {blend_write_pos_x, blend_write_pos_y, blend_rsp_mask, blend_write_rt, blend_write_uuid} = blend_tag_out;
    assign blend_write_tag = {blend_write_uuid, (MEM_TAG_WIDTH-UUID_WIDTH)'(0)};

    // ── admission stage ────────────────────────────────────────────────────
    // Incoming fragments land in a skid buffer, so the om_bus ready is a
    // registered occupancy flag: the hazard state, draw modes, buffer levels,
    // and write priority all resolve one stage later, at issue.
    wire                                        adm_valid;
    wire [UUID_WIDTH-1:0]                       adm_uuid;
    wire [NUM_LANES-1:0]                        adm_mask;
    wire [NUM_LANES-1:0][`VX_OM_DIM_BITS-1:0]   adm_pos_x, adm_pos_y;
    om_color_t [NUM_LANES-1:0]                  adm_color;
    wire [NUM_LANES-1:0][`VX_OM_DEPTH_BUS_BITS-1:0] adm_depth;
    wire [NUM_LANES-1:0]                        adm_face;
    wire [OM_RT_IDX_BITS-1:0]                   adm_rt;
    wire                                        adm_ready;

    VX_elastic_buffer #(
        .DATAW (UUID_WIDTH + OM_RT_IDX_BITS + NUM_LANES * (1 + 2 * `VX_OM_DIM_BITS + $bits(om_color_t) + `VX_OM_DEPTH_BUS_BITS + 1)),
        .SIZE  (2)
    ) admit_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (om_bus_if.req_valid),
        .ready_in  (om_bus_if.req_ready),
        .data_in   ({om_bus_if.req_data.uuid, om_bus_if.req_data.mask, om_bus_if.req_data.pos_x, om_bus_if.req_data.pos_y, om_bus_if.req_data.color, om_bus_if.req_data.depth, om_bus_if.req_data.face, om_bus_if.req_data.rt}),
        .data_out  ({adm_uuid, adm_mask, adm_pos_x, adm_pos_y, adm_color, adm_depth, adm_face, adm_rt}),
        .valid_out (adm_valid),
        .ready_out (adm_ready)
    );

    assign def_mem_req_tag = {adm_uuid, adm_rt, adm_pos_x, adm_pos_y, adm_color, adm_depth, adm_face};

    // The modes a fragment merges under belong to its own attachment. The
    // admitted fragment and the one returning from memory need not share one, so
    // each side selects with the index it carries.
    wire adm_color_writeen = color_writeen_r[adm_rt];
    wire adm_blend_writeen = blend_writeen_r[adm_rt];
    wire adm_mem_readen    = mem_readen_r[adm_rt];
    wire adm_write_bypass  = write_bypass_r[adm_rt];

    wire rsp_blend_enable  = blend_enable_r[mem_rsp_rt];

    // A fragment awaiting writeback is held by whichever of the two stages has
    // it; with both enabled they hold the same fragment, so either index serves.
    wire [OM_RT_IDX_BITS-1:0] wb_rt = ds_valid_out ? ds_write_rt : blend_write_rt;
    wire wb_ds_color_writeen = ds_color_writeen_r[wb_rt];
    wire wb_color_writeen    = color_writeen_r[wb_rt];
    wire wb_blend_writeen    = blend_writeen_r[wb_rt];
    wire wb_blend_enable     = blend_enable_r[wb_rt];

    wire pxh_conflict;

    // Issue eligibility (must not depend on mem_req_ready: valid before ready).
    // A draw whose modes neither read nor write consumes and drops the request.
    wire ds_blend_read = adm_valid && adm_mem_readen && ~pxh_conflict && ~pending_reads_full;
    wire color_write   = adm_valid && adm_write_bypass;
    wire adm_drop      = adm_valid && ~adm_mem_readen && ~adm_write_bypass;

    wire ds_write = wb_ds_color_writeen && ds_valid_out;

    wire blend_write = wb_blend_writeen && blend_valid_out;

    wire ds_blend_write_any = ds_write || blend_write;

    wire ds_blend_write_sync = (wb_ds_color_writeen && wb_blend_writeen) ? (ds_valid_out && blend_valid_out) : ds_blend_write_any;

    wire [NUM_LANES-1:0] ds_read_mask, ds_write_mask, ds_depth_write_mask;
    wire [NUM_LANES-1:0] blend_read_mask, blend_write_mask;
    wire [NUM_LANES-1:0] color_bypass_mask, ds_color_write_mask;

    for (genvar i = 0;  i < NUM_LANES; ++i) begin : g_masks
        assign ds_read_mask[i]        = adm_mask[i] && ds_enable_r;
        assign blend_read_mask[i]     = adm_mask[i] && adm_blend_writeen;
        assign ds_write_mask[i]       = ds_rsp_mask[i] && (stencil_writeen_r || (depth_writeen_r && ds_pass_out[i]));
        assign ds_depth_write_mask[i] = ds_rsp_mask[i] && depth_writeen_r && ds_pass_out[i];
        assign blend_write_mask[i]    = blend_rsp_mask[i] && wb_blend_writeen && (~ds_enable_r || ds_pass_out[i] || (ez_owns_r && wb_blend_enable));
        assign color_bypass_mask[i]   = adm_mask[i] && adm_color_writeen;
        assign ds_color_write_mask[i] = ds_rsp_mask[i] && ds_pass_out[i] && wb_color_writeen;
    end

    // A read (or bypass write) may only issue when no ds/blend write is
    // pending: with both units enabled, a half-ready writeback (one unit's
    // result waiting for the other) drives the write-side field muxes, and a
    // concurrent read request would issue as a phantom write built from that
    // half-ready state — repeatedly, since nothing pops it.
    assign mem_req_valid    = ds_blend_write_sync
                           || (~ds_blend_write_any && (ds_blend_read || color_write));
    assign mem_req_ds_mask  = ds_valid_out ? ds_write_mask : ds_read_mask;
    assign mem_req_z_mask   = ds_valid_out ? ds_depth_write_mask : '0;
    // A writeback wins the port, so the staged fragment's bypass mode must not
    // reach these muxes while one is issuing: with several attachments in flight
    // the two fragments no longer share a mode.
    assign mem_req_c_mask   = (~ds_blend_write_any && adm_write_bypass) ? color_bypass_mask
                            : (blend_valid_out ? blend_write_mask
                            : (ds_valid_out ? ds_color_write_mask : blend_read_mask));
    assign mem_req_rw       = ds_blend_write_any || adm_write_bypass;
    assign mem_req_face     = ds_write_face;
    assign mem_req_pos_x    = ds_valid_out ? ds_write_pos_x : (blend_valid_out ? blend_write_pos_x : adm_pos_x);
    assign mem_req_pos_y    = ds_valid_out ? ds_write_pos_y : (blend_valid_out ? blend_write_pos_y : adm_pos_y);
    assign mem_req_color    = ds_blend_write_any ? (wb_blend_enable ? blend_color_out : ds_write_color) : adm_color;
    assign mem_req_depth    = ds_depth_out;
    assign mem_req_stencil  = ds_stencil_out;
    assign mem_req_rt       = ds_blend_write_any ? wb_rt : adm_rt;
    assign mem_req_tag      = ds_valid_out ? ds_write_tag : (blend_valid_out ? blend_write_tag : def_mem_req_tag);

    // A staged request leaves when it issues to the request buffer or when the
    // draw's modes discard it.
    assign adm_ready = adm_drop
                    || (~ds_blend_write_any && mem_req_ready && (ds_blend_read || color_write));

    // ── same-pixel interlock ───────────────────────────────────────────────
    // A depth/blend fragment is a read-modify-write, so a second fragment landing
    // on a pixel whose first write has not reached the cache would read the stale
    // destination and lose the earlier one. Hold a pixel from the cycle its read
    // issues until the cycle after its write enters the (in-order) request
    // buffer, and hold back a staged request that lands on a held pixel.
    //
    // A counter per pixel-hash bucket rather than a full address CAM: the pixel is
    // hashed to its position within an 8x8 tile, so two pixels alias only across
    // tiles and an alias costs a stall, never a wrong result. Every issued lane
    // increments exactly one bucket and its write decrements the same one, so the
    // counts stay balanced.
    //
    // The hash decode and per-bucket increments are pure functions of the staged
    // request, and the decrement side is registered off the write's departure —
    // the issue-side feedback is only "held AND set-mask, reduce, gate".
    localparam PXH_BITS  = 6;                       // {y[2:0], x[2:0]}
    localparam PXH_SETS  = 1 << PXH_BITS;
    // A bucket is held from the cycle after any increment, and only one staged
    // request issues per cycle, so a bucket can only ever be incremented from
    // zero by the lanes of a SINGLE request: the true maximum is NUM_LANES.
    localparam PXH_CNT_W = `CLOG2(NUM_LANES + 1);

    wire [NUM_LANES-1:0][PXH_BITS-1:0] rd_hash, wr_hash;
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_pxh
        assign rd_hash[i] = {adm_pos_y[i][2:0], adm_pos_x[i][2:0]};
        assign wr_hash[i] = ds_valid_out ? {ds_write_pos_y[i][2:0], ds_write_pos_x[i][2:0]}
                                         : {blend_write_pos_y[i][2:0], blend_write_pos_x[i][2:0]};
    end

    wire [NUM_LANES-1:0] rd_lanes = adm_mask;
    wire                 rd_fire  = ds_blend_read && ~ds_blend_write_any && mem_req_ready;

    // Lanes retiring this cycle carry the mask their read was admitted with, not the
    // depth-test survivors: a lane that fails the test still took a bucket.
    wire [NUM_LANES-1:0] wr_lanes = ds_valid_out ? ds_rsp_mask : blend_rsp_mask;
    wire                 wr_fire  = mem_req_valid && mem_req_ready && ds_blend_write_any;

    // The clear is registered: it lands one cycle after the write is already in
    // the request buffer ahead of any later same-pixel read, so the hold window
    // only lengthens.
    reg                                wr_fire_r;
    reg [NUM_LANES-1:0]                wr_lanes_r;
    reg [NUM_LANES-1:0][PXH_BITS-1:0]  wr_hash_r;

    always @(posedge clk) begin
        if (reset) begin
            wr_fire_r <= 1'b0;
        end else begin
            wr_fire_r <= wr_fire;
        end
        wr_lanes_r <= wr_lanes;
        wr_hash_r  <= wr_hash;
    end

    // Per-bucket membership of the staged request (issue side) and the retired
    // write (clear side).
    wire [PXH_SETS-1:0] rd_set_mask;
    wire [PXH_SETS-1:0][PXH_CNT_W-1:0] rd_set_incr, wr_set_decr;
    for (genvar s = 0; s < PXH_SETS; ++s) begin : g_pxh_set_sel
        wire [NUM_LANES-1:0] rd_lane_hit, wr_lane_hit;
        for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lane
            assign rd_lane_hit[i] = rd_lanes[i] && (rd_hash[i] == PXH_BITS'(s));
            assign wr_lane_hit[i] = wr_lanes_r[i] && (wr_hash_r[i] == PXH_BITS'(s));
        end
        assign rd_set_mask[s] = (| rd_lane_hit);
        `POP_COUNT(rd_set_incr[s], rd_lane_hit);
        `POP_COUNT(wr_set_decr[s], wr_lane_hit);
    end

    reg [PXH_SETS-1:0][PXH_CNT_W-1:0] pxh_cnt;
    wire [PXH_SETS-1:0] pxh_held;
    for (genvar s = 0; s < PXH_SETS; ++s) begin : g_pxh_set
        assign pxh_held[s] = (pxh_cnt[s] != '0);
    end

    always @(posedge clk) begin
        if (reset) begin
            pxh_cnt <= '0;
        end else begin
            for (integer s = 0; s < PXH_SETS; ++s) begin
                pxh_cnt[s] <= pxh_cnt[s] + (rd_fire  ? rd_set_incr[s] : '0)
                                         - (wr_fire_r ? wr_set_decr[s] : '0);
            end
        end
    end

    // Does the staged request land on a pixel still held by an earlier one?
    assign pxh_conflict = (| (rd_set_mask & pxh_held));

    assign ds_ready_out     = mem_req_ready && (~wb_blend_writeen || blend_valid_out);
    assign blend_ready_out  = mem_req_ready && (~wb_ds_color_writeen || ds_valid_out);

    assign ds_valid_in      = ds_enable_r && mem_rsp_valid && (~rsp_blend_enable || blend_ready_in);
    assign blend_valid_in   = rsp_blend_enable && mem_rsp_valid && (~ds_enable_r || ds_ready_in);
    assign blend_dst_color  = mem_rsp_color;

    assign ds_depth_val     = mem_rsp_depth;
    assign ds_stencil_val   = mem_rsp_stencil;
    assign mem_rsp_ready    = (ds_enable_r && rsp_blend_enable) ? (ds_ready_in && blend_ready_in) :
                                (ds_enable_r ? ds_ready_in :
                                    (rsp_blend_enable ? blend_ready_in :
                                        1'b0));

    wire mem_req_fire = mem_req_valid && mem_req_ready;
    `UNUSED_VAR (mem_req_fire)

    // Read responses must always drain: a response's ds/blend result advances
    // only if the request buffer has room, and the cache can stall requests
    // for as long as ITS response queue is blocked — a circular wait unless
    // every admitted read has a reserved buffer slot for its writeback.
    // Count a read from buffer admission until its write leaves for the cache
    // and size the buffer for the full reservation, so response consumption
    // never depends on cache-side request progress.
    wire pending_reads_empty;
    // Read credits: one per admitted read, released when its response beat is
    // consumed (exactly one per read; the scheduler merges full responses).
    // Both endpoints are local to this module and mode-independent. Capping
    // outstanding reads at SIZE bounds pending ds/blend results by SIZE, and
    // the 2*SIZE request buffer therefore always has room for them — so
    // response consumption never depends on cache-side request progress.
    VX_pending_size #(
        .SIZE (`VX_CFG_OM_MEM_QUEUE_SIZE)
    ) pending_reads (
        .clk   (clk),
        .reset (reset),
        .incr  (rd_fire),
        .decr  (mem_rsp_valid && mem_rsp_ready),
        .empty (pending_reads_empty),
        `UNUSED_PIN (alm_empty),
        .full  (pending_reads_full),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );

    wire mem_req_valid_unqual_r;

    VX_elastic_buffer #(
        .DATAW   (1 + OM_RT_IDX_BITS + NUM_LANES * (1 + 1 + 1 + 2 * `VX_OM_DIM_BITS + $bits(om_color_t) + `VX_OM_DEPTH_BUS_BITS + `VX_OM_STENCIL_BITS + 1) + MEM_TAG_WIDTH),
        .SIZE    (2 * `VX_CFG_OM_MEM_QUEUE_SIZE),
        .OUT_REG (1)
    ) mem_req_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (mem_req_valid),
        .ready_in  (mem_req_ready),
        .data_in   ({mem_req_rw, mem_req_ds_mask, mem_req_z_mask, mem_req_c_mask, mem_req_pos_x, mem_req_pos_y, mem_req_color, mem_req_depth, mem_req_stencil, mem_req_face, mem_req_rt, mem_req_tag}),
        .data_out  ({mem_req_rw_r, mem_req_ds_mask_r, mem_req_z_mask_r, mem_req_c_mask_r, mem_req_pos_x_r, mem_req_pos_y_r, mem_req_color_r, mem_req_depth_r, mem_req_stencil_r, mem_req_face_r, mem_req_rt_r, mem_req_tag_r}),
        .valid_out (mem_req_valid_unqual_r),
        .ready_out (mem_req_ready_r)
    );

    wire is_degenerate_req = (mem_req_ds_mask_r | mem_req_c_mask_r) == 0;

    assign mem_req_valid_r = mem_req_valid_unqual_r && ~is_degenerate_req;

    // ── occlusion counter ──────────────────────────────────────────────────
    // A fragment is counted where its test resolves: leaving the depth/stencil
    // stage, or at admission when the stage is off and every fragment passes or
    // when early-Z owned the test and only its survivors arrive. A
    // fragment covering several colour attachments arrives once per attachment,
    // each arrival with the same result, and attachment zero is always among
    // them, so only that arrival counts.
    wire occ_ds_fire  = ds_valid_out && ds_ready_out && (ds_write_rt == '0) && ~ez_owns_r;
    wire occ_adm_fire = adm_valid && adm_ready && (~ds_enable_r || ez_owns_r) && (adm_rt == '0);

    wire [NUM_LANES-1:0] occ_ds_lanes  = (occ_enable_r && occ_ds_fire) ? (ds_rsp_mask & ds_pass_out) : '0;
    wire [NUM_LANES-1:0] occ_adm_lanes = (occ_enable_r && occ_adm_fire) ? adm_mask : '0;

    reg [2*NUM_LANES-1:0] occ_lanes_r;
    wire [`CLOG2(2*NUM_LANES+1)-1:0] occ_lanes_cnt;
    reg [31:0] occ_count_r;

    `POP_COUNT(occ_lanes_cnt, occ_lanes_r);

    always @(posedge clk) begin
        if (reset) begin
            occ_lanes_r <= '0;
            occ_count_r <= '0;
        end else begin
            occ_lanes_r <= {occ_ds_lanes, occ_adm_lanes};
            occ_count_r <= occ_count_r + 32'(occ_lanes_cnt);
        end
    end

    assign occ_count = occ_count_r;

    // Several colour attachments share one depth attachment, so a fragment
    // covering them arrives here once per attachment and each arrival runs the
    // depth/stencil stage. The repeats only agree with one another if the stage
    // leaves the buffers alone: otherwise the second export tests against what
    // the first just wrote, and re-applies the stencil op on top.
    `RUNTIME_ASSERT(~(adm_valid && adm_ready && (adm_rt != '0) && (depth_writeen_r || stencil_writeen_r)),
        ("%t: *** %s: colour attachment %0d exported while the depth/stencil write is enabled", $time, INSTANCE_ID, adm_rt))

    `RUNTIME_ASSERT(~(mem_req_valid && mem_req_ready && mem_req_rw && (| mem_req_z_mask) && ez_owns_r),
        ("%t: *** %s: depth written in a draw whose depth test early-Z owns", $time, INSTANCE_ID))


    // In-flight fragment work: queued or staged om_bus request, buffered
    // request/writeback, outstanding read chain, or a response still inside the
    // memory scheduler.
    assign busy = om_bus_if.req_valid || adm_valid || mem_req_valid_unqual_r
               || ~pending_reads_empty || mem_rsp_valid || mem_unit_busy;

`ifdef SCOPE
    `SCOPE_IO_SWITCH (1);
`ifdef DBG_SCOPE_OM
    wire cache_bus_req_fire_0 = cache_bus_if[0].req_valid && cache_bus_if[0].req_ready;
    wire cache_bus_rsp_fire_0 = cache_bus_if[0].rsp_valid && cache_bus_if[0].rsp_ready;
    wire [OCACHE_TAG_WIDTH-UUID_WIDTH-1:0] cache_bus_req_tag  = cache_bus_if[0].req_data.tag[OCACHE_TAG_WIDTH-UUID_WIDTH-1:0];
    wire [UUID_WIDTH-1:0] cache_bus_req_uuid = cache_bus_if[0].req_data.tag[OCACHE_TAG_WIDTH-1 -: UUID_WIDTH];
    wire [OCACHE_TAG_WIDTH-UUID_WIDTH-1:0] cache_bus_rsp_tag  = cache_bus_if[0].rsp_data.tag[OCACHE_TAG_WIDTH-UUID_WIDTH-1:0];
    wire [UUID_WIDTH-1:0] cache_bus_rsp_uuid = cache_bus_if[0].rsp_data.tag[OCACHE_TAG_WIDTH-1 -: UUID_WIDTH];
    wire om_bus_fire = om_bus_if.req_valid && om_bus_if.req_ready;
    `NEG_EDGE (reset_negedge, reset);
    `SCOPE_TAP_EX (0, 6, 6, 4, (
            OCACHE_ADDR_WIDTH + 1 + OCACHE_TAG_WIDTH +
            (OCACHE_WORD_SIZE * 8) + OCACHE_TAG_WIDTH +
            VX_DCR_ADDR_WIDTH + VX_DCR_DATA_WIDTH +
            1 * (1 + `VX_OM_DIM_BITS + `VX_OM_DIM_BITS + $bits(om_color_t) + `VX_OM_DEPTH_BUS_BITS + 1) +
            `OM_ADDR_BITS + OM_PITCH_BITS + `OM_ADDR_BITS + OM_PITCH_BITS + UUID_WIDTH
        ), {
            cache_bus_if[0].req_valid,
            cache_bus_if[0].req_ready,
            cache_bus_if[0].rsp_valid,
            cache_bus_if[0].rsp_ready,
            om_bus_if.req_valid,
            om_bus_if.req_ready
        }, {
            cache_bus_req_fire_0,
            cache_bus_rsp_fire_0,
            dcr_bus_if.write_valid,
            om_bus_fire
        }, {
            cache_bus_if[0].req_data.addr,
            cache_bus_if[0].req_data.rw,
            cache_bus_req_tag,
            cache_bus_req_uuid,
            cache_bus_if[0].rsp_data.data,
            cache_bus_rsp_tag,
            cache_bus_rsp_uuid,
            dcr_bus_if.write_addr,
            dcr_bus_if.write_data,
            om_bus_if.req_data.mask[0],
            om_bus_if.req_data.pos_x[0],
            om_bus_if.req_data.pos_y[0],
            om_bus_if.req_data.color[0],
            om_bus_if.req_data.depth[0],
            om_bus_if.req_data.face[0],
            om_bus_if.req_data.uuid,
            om_rt_dcrs[0].cbuf_addr,
            om_rt_dcrs[0].cbuf_pitch,
            om_dcrs.zbuf_addr,
            om_dcrs.zbuf_pitch
        },
        reset_negedge, 1'b0, 4096
    );
`else
    `SCOPE_IO_UNUSED(0)
`endif
`endif
`ifdef CHIPSCOPE
    ila_om ila_om_inst (
        .clk    (clk),
        .probe0 ({cache_bus_if[0].rsp_data.data, cache_bus_if[0].rsp_data.tag, cache_bus_if[0].rsp_ready, cache_bus_if[0].rsp_valid, cache_bus_if[0].req_data.tag, cache_bus_if[0].req_data.addr, cache_bus_if[0].req_data.rw, cache_bus_if[0].req_valid, cache_bus_if[0].req_ready}),
        .probe1 ({dcr_bus_if.write_valid, dcr_bus_if.write_addr, dcr_bus_if.write_data}),
        .probe2 ({om_bus_if.req_valid, om_bus_if.req_data, om_bus_if.req_ready})
    );
`endif

`ifdef PERF_ENABLE

    wire [`CLOG2(OCACHE_NUM_REQS+1)-1:0] perf_mem_rd_req_per_cycle;
    wire [`CLOG2(OCACHE_NUM_REQS+1)-1:0] perf_mem_wr_req_per_cycle;
    wire [`CLOG2(OCACHE_NUM_REQS+1)-1:0] perf_mem_rd_rsp_per_cycle;
    wire [`CLOG2(OCACHE_NUM_REQS+1)+1-1:0] perf_pending_reads_cycle;

    wire [OCACHE_NUM_REQS-1:0] perf_mem_rd_req_fire;
    for (genvar i = 0; i < OCACHE_NUM_REQS; ++i) begin : g_perf_mem_rd_req_fire
        assign perf_mem_rd_req_fire[i] = cache_bus_if[i].req_valid && ~cache_bus_if[i].req_data.rw && cache_bus_if[i].req_ready;
    end

    wire [OCACHE_NUM_REQS-1:0] perf_mem_wr_req_fire;
    for (genvar i = 0; i < OCACHE_NUM_REQS; ++i) begin : g_perf_mem_wr_req_fire
        assign perf_mem_wr_req_fire[i] = cache_bus_if[i].rsp_valid && cache_bus_if[i].req_data.rw && cache_bus_if[i].rsp_ready;
    end

    wire [OCACHE_NUM_REQS-1:0] perf_mem_rd_rsp_fire;
    for (genvar i = 0; i < OCACHE_NUM_REQS; ++i) begin : g_perf_mem_rd_rsp_fire
        assign perf_mem_rd_rsp_fire[i] = cache_bus_if[i].rsp_valid && cache_bus_if[i].rsp_ready;
    end

    `POP_COUNT(perf_mem_rd_req_per_cycle, perf_mem_rd_req_fire);
    `POP_COUNT(perf_mem_wr_req_per_cycle, perf_mem_wr_req_fire);
    `POP_COUNT(perf_mem_rd_rsp_per_cycle, perf_mem_rd_rsp_fire);

    reg [PERF_CTR_BITS-1:0] perf_pending_reads;
    assign perf_pending_reads_cycle = perf_mem_rd_req_per_cycle - perf_mem_rd_rsp_per_cycle;

    always @(posedge clk) begin
        if (reset) begin
            perf_pending_reads <= '0;
        end else begin
            perf_pending_reads <= $signed(perf_pending_reads) + PERF_CTR_BITS'($signed(perf_pending_reads_cycle));
        end
    end

    wire perf_stall_cycle = om_bus_if.req_valid & ~om_bus_if.req_ready;

    reg [PERF_CTR_BITS-1:0] perf_mem_reads;
    reg [PERF_CTR_BITS-1:0] perf_mem_writes;
    reg [PERF_CTR_BITS-1:0] perf_mem_latency;
    reg [PERF_CTR_BITS-1:0] perf_stall_cycles;

    always @(posedge clk) begin
        if (reset) begin
            perf_mem_reads    <= '0;
            perf_mem_writes   <= '0;
            perf_mem_latency  <= '0;
            perf_stall_cycles <= '0;
        end else begin
            perf_mem_reads    <= perf_mem_reads    + PERF_CTR_BITS'(perf_mem_rd_req_per_cycle);
            perf_mem_writes   <= perf_mem_writes   + PERF_CTR_BITS'(perf_mem_wr_req_per_cycle);
            perf_mem_latency  <= perf_mem_latency  + PERF_CTR_BITS'(perf_pending_reads);
            perf_stall_cycles <= perf_stall_cycles + PERF_CTR_BITS'(perf_stall_cycle);
        end
    end

    assign perf_om_if.mem_reads    = perf_mem_reads;
    assign perf_om_if.mem_writes   = perf_mem_writes;
    assign perf_om_if.mem_latency  = perf_mem_latency;
    assign perf_om_if.stall_cycles = perf_stall_cycles;

`endif

endmodule
