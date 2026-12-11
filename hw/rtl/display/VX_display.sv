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

// Display engine: a scanout CRTC with one primary plane. The DCR side, the
// flip and the line fetch run on clk; timing, unpack and CRC run on vid_clk
// (VX_display_crtc). Lines cross in a VX_async_fifo of 64-byte words.
//
// A flip armed by a write of FB_ADDR0 takes effect, with the pitch written
// before it, at the next vblank, where
// the fetch restarts at the first line of the active frame. With
// FLIP_CTRL.immediate set when it is armed, it takes effect instead at the next
// line the fetch starts: that line and the rest of the frame come from the new
// base at the same line offset and pitch, so the frame tears at a line
// boundary. The vblank record and the FLIP_CYCLE / VBLANK_CYCLE registers time
// both kinds of flip with `timestamp` (the CP's CP_CYCLE counter). Bursts still in
// flight for the previous frame are dropped on return, and the pixel side
// drops words up to the first one of a frame, so the stream realigns at every
// frame even after an underflow. Words also carry the enable epoch, and
// those of an earlier enable are dropped, so a modeset never shows a frame
// the previous mode left in the buffer.
//
// The registers have two ports: DCRs from the command processor, which a
// queue orders, and a memory-mapped port for a kernel driver, served when no
// DCR request is presented.
module VX_display import VX_gpu_pkg::*; #(
    parameter ADDR_W      = 64,
    parameter WORD_W      = 512,
    parameter FIFO_DEPTH  = 256,
    parameter MAX_BURST   = 16,
    parameter [ADDR_W-1:0] ADDR_OFFSET = '0
) (
    input  wire                         clk,
    input  wire                         reset,

    input  wire                         dcr_req_valid,
    input  wire                         dcr_req_rw,
    input  wire [VX_DCR_ADDR_WIDTH-1:0] dcr_req_addr,
    input  wire [VX_DCR_DATA_WIDTH-1:0] dcr_req_data,
    output wire                         dcr_rsp_valid,
    output wire [VX_DCR_DATA_WIDTH-1:0] dcr_rsp_data,

    // memory-mapped register port, by DCR address; every request is answered
    input  wire                         mmio_req_valid,
    output wire                         mmio_req_ready,
    input  wire                         mmio_req_rw,
    input  wire [VX_DCR_ADDR_WIDTH-1:0] mmio_req_addr,
    input  wire [VX_DCR_DATA_WIDTH-1:0] mmio_req_data,
    output wire                         mmio_rsp_valid,
    output wire [VX_DCR_DATA_WIDTH-1:0] mmio_rsp_data,

    // a pending vblank the driver enabled; a level
    output wire                         interrupt,

    // the device timebase (CP_CYCLE), on clk
    input  wire [63:0]                  timestamp,

    VX_mem_axi_if.master                axi_m,

    input  wire                         vid_clk,
    input  wire                         vid_reset,
    output wire [23:0]                  vid_rgb,
    output wire                         vid_de,
    output wire                         vid_hsync,
    output wire                         vid_vsync
);
    localparam WORD_BYTES = WORD_W / 8;
    localparam WORD_BITS  = `CLOG2(WORD_BYTES);
    localparam SPACE_W    = `CLOG2(FIFO_DEPTH) + 1;
    localparam LEN_W      = `CLOG2(MAX_BURST) + 1;
    // Scanout addresses are bus addresses: the device's, or a driver's
    // framebuffer mapped above them.
    localparam FB_ADDR_W  = 48;

    `STATIC_ASSERT(WORD_W == 512, ("invalid parameter: WORD_W=%0d", WORD_W))
    `STATIC_ASSERT(`IS_POW2(MAX_BURST) && MAX_BURST <= 64 && FIFO_DEPTH >= 2 * MAX_BURST,
        ("invalid parameter: MAX_BURST=%0d, FIFO_DEPTH=%0d", MAX_BURST, FIFO_DEPTH))

    // ------------------------------------------------------------------------
    // Registers
    // ------------------------------------------------------------------------

    reg        enable_r;
    reg [1:0]  format_r;
    reg        hsync_high_r;
    reg        vsync_high_r;
    reg [63:0] fb_pending_r;
    reg        armed_r;
    reg        armed_imm_r;     // the armed flip is immediate
    reg        flip_imm_r;      // FLIP_CTRL[0]
    reg [31:0] pitch_r;
    reg [15:0] hdisplay_r, htotal_r, hsync_start_r, hsync_end_r;
    reg [15:0] vdisplay_r, vtotal_r, vsync_start_r, vsync_end_r;
    reg [63:0] vblank_addr_r;
    reg [23:0] border_r;
    reg        irq_mask_r;
    reg        irq_status_r;

    // Gray count of disables: words in the line buffer carry it, so the
    // pixel side drops whatever an earlier enable left behind.
    reg [1:0]  epoch_r;

    reg [31:0] frame_count_r;
    reg [63:0] active_addr_r;
    reg [31:0] active_pitch_r;
    reg        has_frame_r;
    reg [31:0] crc_r;
    reg [31:0] underflow_r;
    reg [63:0] vblank_cycle_r;
    reg [63:0] flip_cycle_r;

    wire        vblank_ev;
    wire        imm_take;       // the fetch takes the armed immediate flip
    wire [31:0] vid_crc;
    wire [31:0] vid_underflow;

    // One register access per cycle: the CP's, else the driver's.
    wire                         acc_mmio = !dcr_req_valid;
    wire                         acc_valid = dcr_req_valid || mmio_req_valid;
    wire                         acc_rw    = acc_mmio ? mmio_req_rw   : dcr_req_rw;
    wire [VX_DCR_ADDR_WIDTH-1:0] acc_addr  = acc_mmio ? mmio_req_addr : dcr_req_addr;
    wire [VX_DCR_DATA_WIDTH-1:0] acc_data  = acc_mmio ? mmio_req_data : dcr_req_data;
    wire                         acc_wr    = acc_valid && acc_rw;

    assign mmio_req_ready = acc_mmio;

    always @(posedge clk) begin
        if (reset) begin
            enable_r      <= 1'b0;
            epoch_r       <= '0;
            format_r      <= '0;
            hsync_high_r  <= 1'b0;
            vsync_high_r  <= 1'b0;
            fb_pending_r  <= '0;
            armed_r       <= 1'b0;
            armed_imm_r   <= 1'b0;
            flip_imm_r    <= 1'b0;
            pitch_r       <= '0;
            hdisplay_r    <= '0;
            htotal_r      <= '0;
            hsync_start_r <= '0;
            hsync_end_r   <= '0;
            vdisplay_r    <= '0;
            vtotal_r      <= '0;
            vsync_start_r <= '0;
            vsync_end_r   <= '0;
            vblank_addr_r <= '0;
            border_r      <= '0;
            irq_mask_r  <= 1'b0;
            irq_status_r  <= 1'b0;
            frame_count_r <= '0;
            active_addr_r <= '0;
            active_pitch_r <= '0;
            has_frame_r   <= 1'b0;
            crc_r         <= '0;
            underflow_r   <= '0;
            vblank_cycle_r <= '0;
            flip_cycle_r  <= '0;
        end else begin
            if (acc_wr && acc_addr == VX_DCR_ADDR_WIDTH'(`VX_DCR_DISP_IRQ_STATUS) && acc_data[0]) begin
                irq_status_r <= 1'b0;
            end
            if (vblank_ev) begin
                irq_status_r  <= 1'b1;
                frame_count_r <= frame_count_r + 32'd1;
                crc_r         <= vid_crc;
                underflow_r   <= vid_underflow;
                vblank_cycle_r <= timestamp;
                if (armed_r) begin
                    active_addr_r  <= fb_pending_r;
                    active_pitch_r <= pitch_r;
                    has_frame_r   <= 1'b1;
                    armed_r       <= 1'b0;
                    armed_imm_r   <= 1'b0;
                    flip_cycle_r  <= timestamp;
                end
            end else if (imm_take) begin
                // The pitch stays: it is latched only at vblank.
                active_addr_r <= fb_pending_r;
                has_frame_r   <= 1'b1;
                armed_r       <= 1'b0;
                armed_imm_r   <= 1'b0;
                flip_cycle_r  <= timestamp;
            end
            if (acc_wr) begin
                case (acc_addr)
                `VX_DCR_DISP_CTRL: begin
                    enable_r     <= acc_data[0];
                    format_r     <= acc_data[2:1];
                    hsync_high_r <= acc_data[3];
                    vsync_high_r <= acc_data[4];
                    if (acc_data[0] && !enable_r) begin
                        frame_count_r  <= '0;
                        has_frame_r    <= 1'b0;
                        vblank_cycle_r <= '0;
                        flip_cycle_r   <= '0;
                    end
                    if (!acc_data[0] && enable_r) begin
                        epoch_r <= {epoch_r[0], !epoch_r[1]};
                    end
                end
                `VX_DCR_DISP_FB_ADDR0: begin
                    fb_pending_r[31:0] <= acc_data;
                    armed_r            <= 1'b1;
                    armed_imm_r        <= flip_imm_r;
                end
                `VX_DCR_DISP_FB_ADDR1:    fb_pending_r[63:32]  <= acc_data;
                `VX_DCR_DISP_FB_PITCH:    pitch_r              <= acc_data;
                `VX_DCR_DISP_HTIMING0:    {htotal_r, hdisplay_r}       <= acc_data;
                `VX_DCR_DISP_HTIMING1:    {hsync_end_r, hsync_start_r} <= acc_data;
                `VX_DCR_DISP_VTIMING0:    {vtotal_r, vdisplay_r}       <= acc_data;
                `VX_DCR_DISP_VTIMING1:    {vsync_end_r, vsync_start_r} <= acc_data;
                `VX_DCR_DISP_VBLANK_ADDR0: vblank_addr_r[31:0]  <= acc_data;
                `VX_DCR_DISP_VBLANK_ADDR1: vblank_addr_r[63:32] <= acc_data;
                `VX_DCR_DISP_BORDER:      border_r             <= acc_data[23:0];
                `VX_DCR_DISP_IRQ_MASK:  irq_mask_r         <= acc_data[0];
                `VX_DCR_DISP_FLIP_CTRL:   flip_imm_r           <= acc_data[0];
                default:;
                endcase
            end
        end
    end

    reg                         dcr_rsp_r;
    reg                         mmio_rsp_r;
    reg [VX_DCR_DATA_WIDTH-1:0] rsp_data_r;

    always @(posedge clk) begin
        dcr_rsp_r  <= dcr_req_valid && !dcr_req_rw && !reset;
        mmio_rsp_r <= acc_mmio && mmio_req_valid && !reset;
        case (acc_addr)
        `VX_DCR_DISP_CTRL:         rsp_data_r <= {27'b0, vsync_high_r, hsync_high_r, format_r, enable_r};
        `VX_DCR_DISP_FB_ADDR0:     rsp_data_r <= fb_pending_r[31:0];
        `VX_DCR_DISP_FB_ADDR1:     rsp_data_r <= fb_pending_r[63:32];
        `VX_DCR_DISP_FB_PITCH:     rsp_data_r <= pitch_r;
        `VX_DCR_DISP_HTIMING0:     rsp_data_r <= {htotal_r, hdisplay_r};
        `VX_DCR_DISP_HTIMING1:     rsp_data_r <= {hsync_end_r, hsync_start_r};
        `VX_DCR_DISP_VTIMING0:     rsp_data_r <= {vtotal_r, vdisplay_r};
        `VX_DCR_DISP_VTIMING1:     rsp_data_r <= {vsync_end_r, vsync_start_r};
        `VX_DCR_DISP_VBLANK_ADDR0: rsp_data_r <= vblank_addr_r[31:0];
        `VX_DCR_DISP_VBLANK_ADDR1: rsp_data_r <= vblank_addr_r[63:32];
        `VX_DCR_DISP_BORDER:       rsp_data_r <= {8'b0, border_r};
        `VX_DCR_DISP_FRAME_COUNT:  rsp_data_r <= frame_count_r;
        `VX_DCR_DISP_ACTIVE_ADDR0: rsp_data_r <= has_frame_r ? active_addr_r[31:0] : '0;
        `VX_DCR_DISP_ACTIVE_ADDR1: rsp_data_r <= has_frame_r ? active_addr_r[63:32] : '0;
        `VX_DCR_DISP_CRC:          rsp_data_r <= crc_r;
        `VX_DCR_DISP_UNDERFLOW:    rsp_data_r <= underflow_r;
        `VX_DCR_DISP_IRQ_MASK:   rsp_data_r <= {31'b0, irq_mask_r};
        `VX_DCR_DISP_IRQ_STATUS:   rsp_data_r <= {31'b0, irq_status_r};
        `VX_DCR_DISP_FLIP_CTRL:    rsp_data_r <= {31'b0, flip_imm_r};
        `VX_DCR_DISP_VBLANK_CYCLE0: rsp_data_r <= vblank_cycle_r[31:0];
        `VX_DCR_DISP_VBLANK_CYCLE1: rsp_data_r <= vblank_cycle_r[63:32];
        `VX_DCR_DISP_FLIP_CYCLE0:  rsp_data_r <= flip_cycle_r[31:0];
        `VX_DCR_DISP_FLIP_CYCLE1:  rsp_data_r <= flip_cycle_r[63:32];
        default:                   rsp_data_r <= '0;
        endcase
    end

    assign dcr_rsp_valid  = dcr_rsp_r;
    assign dcr_rsp_data   = rsp_data_r;
    assign mmio_rsp_valid = mmio_rsp_r;
    assign mmio_rsp_data  = rsp_data_r;

    reg interrupt_r;
    always @(posedge clk) begin
        interrupt_r <= irq_status_r && irq_mask_r && !reset;
    end
    assign interrupt = interrupt_r;

    // ------------------------------------------------------------------------
    // vblank from the pixel domain
    // ------------------------------------------------------------------------

    wire vblank_tgl_vid;
    wire vblank_tgl;
    reg  vblank_tgl_r;

    VX_cdc_sync #(
        .DATAW (1)
    ) vblank_sync (
        .clk      (clk),
        .reset    (reset),
        .data_in  (vblank_tgl_vid),
        .data_out (vblank_tgl)
    );

    always @(posedge clk) begin
        if (reset) begin
            vblank_tgl_r <= 1'b0;
        end else begin
            vblank_tgl_r <= vblank_tgl;
        end
    end

    assign vblank_ev = enable_r && (vblank_tgl != vblank_tgl_r);

    // The flip and the fetch restart see the frame the vblank selected.
    reg vblank_d_r;
    always @(posedge clk) begin
        vblank_d_r <= vblank_ev && !reset;
    end

    // ------------------------------------------------------------------------
    // Line fetch
    // ------------------------------------------------------------------------

    wire [SPACE_W-1:0] fifo_space;
    wire               fifo_push;
    wire [WORD_W+2:0]  fifo_wdata;

    reg  [15:0]        words_per_line_r;
    always @(posedge clk) begin
        words_per_line_r <= (format_r == 2'(`VX_DISP_FMT_RGB565)) ? ((hdisplay_r + 16'd31) >> 5)
                                                                  : ((hdisplay_r + 16'd15) >> 4);
    end

    reg                fetching_r;
    reg                restart_r;
    reg  [15:0]        line_r;
    reg  [15:0]        words_left_r;
    reg  [FB_ADDR_W-1:0] line_addr_r;
    reg  [FB_ADDR_W-1:0] word_addr_r;
    reg  [SPACE_W-1:0] inflight_r;
    reg  [SPACE_W-1:0] drop_r;
    reg                sof_r;

    reg                arvalid_r;
    reg  [FB_ADDR_W-1:0] araddr_r;
    reg  [LEN_W-1:0]   arlen_r;

    // The next burst is planned over two cycles after each issue: its length
    // (up to MAX_BURST words, within the line and its 4 KB page), then the
    // addresses that follow it.
    reg  [1:0]         plan_r;
    reg  [LEN_W-1:0]   burst_len_r;
    reg                burst_eol_r;
    reg                last_line_r;
    reg  [FB_ADDR_W-1:0] next_word_addr_r;
    reg  [FB_ADDR_W-1:0] next_line_addr_r;
    // An immediate flip at a line boundary (plan state 3, issue held), one
    // step a cycle: the next line's offset in the current frame; that offset
    // from the new base; the line address. A flip re-armed while the new base
    // is being added (`reb_dirty_r`) is not taken here: it stays armed for the
    // next line.
    reg  [1:0]         reb_step_r;
    reg                reb_dirty_r;
    reg  [FB_ADDR_W-1:0] reb_off_r;
    wire               fb_arm_wr = acc_wr && (acc_addr == VX_DCR_ADDR_WIDTH'(`VX_DCR_DISP_FB_ADDR0));
    wire               reb_take  = armed_imm_r && !reb_dirty_r;

    wire [6:0]  to_page  = 7'd64 - {1'b0, word_addr_r[11:6]};
    wire [15:0] len_line = (words_left_r < 16'(MAX_BURST)) ? words_left_r : 16'(MAX_BURST);
    // A burst reserves its line buffer space when issued. The check is
    // registered: an issue waits two planning cycles, by which time it sees
    // the previous burst's reservation.
    reg         credit_ok_r;
    always @(posedge clk) begin
        credit_ok_r <= (SPACE_W+1)'(fifo_space) >= ((SPACE_W+1)'(inflight_r) + (SPACE_W+1)'(burst_len_r));
    end
    wire        ready_to_issue = fetching_r && !arvalid_r && (plan_r == 2'd2) && credit_ok_r;

    wire ar_fire = arvalid_r && axi_m.arready;
    wire issue   = ready_to_issue && !(restart_r && !arvalid_r);
    wire r_fire  = axi_m.rvalid;

    always @(posedge clk) begin
        if (reset || !enable_r) begin
            fetching_r       <= 1'b0;
            restart_r        <= 1'b0;
            line_r           <= '0;
            words_left_r     <= '0;
            line_addr_r      <= '0;
            word_addr_r      <= '0;
            sof_r            <= 1'b0;
            arvalid_r        <= 1'b0;
            araddr_r         <= '0;
            arlen_r          <= '0;
            plan_r           <= '0;
            burst_len_r      <= '0;
            burst_eol_r      <= 1'b0;
            last_line_r      <= 1'b0;
            next_word_addr_r <= '0;
            next_line_addr_r <= '0;
            reb_step_r       <= '0;
            reb_dirty_r      <= 1'b0;
            reb_off_r        <= '0;
        end else begin
            if (vblank_d_r) begin
                restart_r <= 1'b1;
            end
            if (ar_fire) begin
                arvalid_r <= 1'b0;
            end
            case (plan_r)
            2'd0: begin
                burst_len_r <= (16'(to_page) < len_line) ? LEN_W'(to_page) : LEN_W'(len_line);
                burst_eol_r <= (16'(to_page) >= len_line) && (words_left_r <= 16'(MAX_BURST));
                plan_r      <= 2'd1;
            end
            2'd1: begin
                next_word_addr_r <= word_addr_r + FB_ADDR_W'(burst_len_r) * WORD_BYTES;
                next_line_addr_r <= line_addr_r + FB_ADDR_W'(active_pitch_r);
                last_line_r      <= (line_r + 16'd1) == vdisplay_r;
                plan_r           <= 2'd2;
            end
            2'd3: begin
                case (reb_step_r)
                2'd0: begin
                    reb_off_r   <= next_line_addr_r - FB_ADDR_W'(active_addr_r);
                    reb_step_r  <= 2'd1;
                end
                2'd1: begin
                    reb_off_r   <= reb_off_r + FB_ADDR_W'(fb_pending_r);
                    reb_dirty_r <= fb_arm_wr;
                    reb_step_r  <= 2'd2;
                end
                default: begin
                    // Not taken (re-armed meanwhile, or as a vblank flip):
                    // the frame goes on.
                    line_addr_r <= reb_take ? reb_off_r : next_line_addr_r;
                    word_addr_r <= reb_take ? reb_off_r : next_line_addr_r;
                    reb_step_r  <= 2'd0;
                    reb_dirty_r <= 1'b0;
                    plan_r      <= 2'd0;
                end
                endcase
            end
            default:;
            endcase
            if (restart_r && !arvalid_r) begin
                // Between bursts: what is in flight now belongs to the frame
                // that just ended.
                restart_r    <= vblank_d_r;
                fetching_r   <= has_frame_r && (words_per_line_r != 0) && (vdisplay_r != 0);
                line_r       <= '0;
                words_left_r <= words_per_line_r;
                line_addr_r  <= FB_ADDR_W'(active_addr_r);
                word_addr_r  <= FB_ADDR_W'(active_addr_r);
                sof_r        <= 1'b1;
                plan_r       <= 2'd0;
                reb_step_r   <= 2'd0;
                reb_dirty_r  <= 1'b0;
            end else if (issue) begin
                arvalid_r <= 1'b1;
                araddr_r  <= word_addr_r;
                arlen_r   <= burst_len_r;
                plan_r    <= 2'd0;
                if (burst_eol_r) begin
                    line_r       <= line_r + 16'd1;
                    words_left_r <= words_per_line_r;
                    fetching_r   <= !last_line_r;
                    if (armed_imm_r && !last_line_r) begin
                        plan_r <= 2'd3;     // the next line comes from the new base
                    end else begin
                        line_addr_r <= next_line_addr_r;
                        word_addr_r <= next_line_addr_r;
                    end
                end else begin
                    words_left_r <= words_left_r - 16'(burst_len_r);
                    word_addr_r  <= next_word_addr_r;
                end
            end
            if (fifo_push && fifo_wdata[WORD_W]) begin
                sof_r <= 1'b0;
            end
        end
    end

    // Read data: the beats owed to an abandoned frame are dropped; the first
    // one kept after a restart starts the new frame.
    always @(posedge clk) begin
        if (reset) begin
            inflight_r <= '0;
            drop_r     <= '0;
        end else begin
            inflight_r <= inflight_r + (issue ? SPACE_W'(burst_len_r) : '0) - (r_fire ? SPACE_W'(1) : '0);
            if (restart_r && !arvalid_r && enable_r) begin
                drop_r <= inflight_r - (r_fire ? SPACE_W'(1) : '0);
            end else if (r_fire && drop_r != '0) begin
                drop_r <= drop_r - SPACE_W'(1);
            end
        end
    end

    assign fifo_push  = r_fire && enable_r && (drop_r == '0) && !(restart_r && !arvalid_r);
    assign fifo_wdata = {epoch_r, sof_r, axi_m.rdata};

    assign axi_m.arvalid = arvalid_r;
    assign axi_m.araddr  = ADDR_W'(araddr_r) + ADDR_OFFSET;
    assign axi_m.arid    = '0;
    assign axi_m.arlen   = 8'(arlen_r - LEN_W'(1));
    assign axi_m.arsize  = 3'(WORD_BITS);
    assign axi_m.arburst = 2'b01;
    assign axi_m.rready  = 1'b1;

    `UNUSED_VAR ({axi_m.rid, axi_m.rlast, axi_m.rresp})

    assign imm_take = (plan_r == 2'd3) && (reb_step_r == 2'd2) && reb_take
                   && !(restart_r && !arvalid_r) && enable_r;

    // ------------------------------------------------------------------------
    // vblank record write
    // ------------------------------------------------------------------------

    reg        awvalid_r;
    reg        wvalid_r;
    reg        bwait_r;
    reg [63:0] vb_addr_r;
    reg [63:0] vb_count_r;
    reg [63:0] vb_active_r;
    reg [63:0] vb_vblank_r;
    reg [63:0] vb_flip_r;

    always @(posedge clk) begin
        if (reset) begin
            awvalid_r  <= 1'b0;
            wvalid_r   <= 1'b0;
            bwait_r    <= 1'b0;
            vb_addr_r   <= '0;
            vb_count_r  <= '0;
            vb_active_r <= '0;
            vb_vblank_r <= '0;
            vb_flip_r   <= '0;
        end else begin
            if (awvalid_r && axi_m.awready) begin
                awvalid_r <= 1'b0;
            end
            if (wvalid_r && axi_m.wready) begin
                wvalid_r <= 1'b0;
            end
            if (axi_m.bvalid) begin
                bwait_r <= 1'b0;
            end
            // A vblank that finds the previous record write still pending
            // skips its own.
            if (vblank_d_r && enable_r && vblank_addr_r != '0 && !bwait_r) begin
                awvalid_r  <= 1'b1;
                wvalid_r   <= 1'b1;
                bwait_r    <= 1'b1;
                vb_addr_r   <= vblank_addr_r;
                vb_count_r  <= 64'(frame_count_r);
                vb_active_r <= has_frame_r ? active_addr_r : '0;
                vb_vblank_r <= vblank_cycle_r;
                vb_flip_r   <= flip_cycle_r;
            end
        end
    end

    assign axi_m.awvalid = awvalid_r;
    assign axi_m.awaddr  = ADDR_W'({vb_addr_r[63:WORD_BITS], WORD_BITS'(0)}) + ADDR_OFFSET;
    assign axi_m.awid    = '0;
    assign axi_m.awlen   = 8'd0;
    assign axi_m.awsize  = 3'(WORD_BITS);
    assign axi_m.awburst = 2'b01;
    assign axi_m.wvalid  = wvalid_r;
    assign axi_m.wdata   = {(WORD_W / 256){vb_flip_r, vb_vblank_r, vb_active_r, vb_count_r}};
    assign axi_m.wstrb   = (WORD_BYTES)'(32'hFFFFFFFF) << {vb_addr_r[WORD_BITS-1:5], 5'b0};
    assign axi_m.wlast   = 1'b1;
    assign axi_m.bready  = 1'b1;

    `UNUSED_VAR ({axi_m.bid, axi_m.bresp, vb_addr_r[4:0]})

    // ------------------------------------------------------------------------
    // Pixel domain
    // ------------------------------------------------------------------------

    wire [WORD_W+2:0] word_data;
    wire            word_empty;
    wire            word_pop;

    VX_async_fifo #(
        .DATAW (WORD_W + 3),
        .DEPTH (FIFO_DEPTH)
    ) line_fifo (
        .wclk     (clk),
        .wreset   (reset),
        .push     (fifo_push),
        .data_in  (fifo_wdata),
        `UNUSED_PIN (full),
        .wr_space (fifo_space),
        .rclk     (vid_clk),
        .rreset   (vid_reset),
        .pop      (word_pop),
        .data_out (word_data),
        .empty    (word_empty)
    );

    wire       vid_enable;
    wire       vid_has_frame;
    wire [1:0] vid_epoch;

    VX_cdc_sync #(
        .DATAW (2)
    ) epoch_sync (
        .clk      (vid_clk),
        .reset    (vid_reset),
        .data_in  (epoch_r),
        .data_out (vid_epoch)
    );

    VX_cdc_sync #(
        .DATAW (2)
    ) ctrl_sync (
        .clk      (vid_clk),
        .reset    (vid_reset),
        .data_in  ({has_frame_r, enable_r}),
        .data_out ({vid_has_frame, vid_enable})
    );

    VX_display_crtc #(
        .WORD_W (WORD_W)
    ) crtc (
        .clk           (vid_clk),
        .reset         (vid_reset),
        .enable        (vid_enable),
        .has_frame     (vid_has_frame),
        .epoch         (vid_epoch),
        .format        (format_r),
        .hsync_high    (hsync_high_r),
        .vsync_high    (vsync_high_r),
        .hdisplay      (hdisplay_r),
        .hsync_start   (hsync_start_r),
        .hsync_end     (hsync_end_r),
        .htotal        (htotal_r),
        .vdisplay      (vdisplay_r),
        .vsync_start   (vsync_start_r),
        .vsync_end     (vsync_end_r),
        .vtotal        (vtotal_r),
        .border        (border_r),
        .word_data     (word_data),
        .word_empty    (word_empty),
        .word_pop      (word_pop),
        .vblank_toggle (vblank_tgl_vid),
        .frame_crc     (vid_crc),
        .underflow     (vid_underflow),
        .vid_rgb       (vid_rgb),
        .vid_de        (vid_de),
        .vid_hsync     (vid_hsync),
        .vid_vsync     (vid_vsync)
    );

endmodule
