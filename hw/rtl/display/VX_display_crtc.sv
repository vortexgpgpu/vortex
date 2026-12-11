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

// Pixel-clock half of the display engine: the timing generator, the line
// word unpacker and the frame CRC. Mode registers come from the other clock
// domain; they are captured here while the engine is disabled and held while
// it runs.
module VX_display_crtc #(
    parameter WORD_W = 512
) (
    input  wire              clk,
    input  wire              reset,

    input  wire              enable,
    input  wire              has_frame,
    input  wire [1:0]        format,
    input  wire              hsync_high,
    input  wire              vsync_high,
    input  wire [15:0]       hdisplay,
    input  wire [15:0]       hsync_start,
    input  wire [15:0]       hsync_end,
    input  wire [15:0]       htotal,
    input  wire [15:0]       vdisplay,
    input  wire [15:0]       vsync_start,
    input  wire [15:0]       vsync_end,
    input  wire [15:0]       vtotal,
    input  wire [23:0]       border,

    // the epoch words of this enable carry (see VX_display)
    input  wire [1:0]        epoch,

    // line words, first-word fall-through: {epoch, first word of a frame, word}
    input  wire [WORD_W+2:0] word_data,
    input  wire              word_empty,
    output wire              word_pop,

    // toggles at every vblank, after crc/underflow below are updated
    output wire              vblank_toggle,
    output wire [31:0]       frame_crc,
    output wire [31:0]       underflow,

    output wire [23:0]       vid_rgb,
    output wire              vid_de,
    output wire              vid_hsync,
    output wire              vid_vsync
);
    // A word holds 16 XRGB8888 or 32 RGB565 pixels.
    `STATIC_ASSERT(WORD_W == 512, ("invalid parameter: WORD_W=%0d", WORD_W))

    function automatic logic [31:0] crc32_rgb(input logic [31:0] crc, input logic [23:0] rgb);
        logic [31:0] c;
        c = crc;
        for (integer i = 23; i >= 0; --i) begin
            c = {c[30:0], 1'b0} ^ ((c[31] ^ rgb[i]) ? 32'h04C11DB7 : 32'h0);
        end
        return c;
    endfunction

    // The mode, captured while the engine is disabled and held while it runs.
    // `enable` crosses to this clock through a synchronizer and the mode
    // registers do not, so a CTRL write that disables the output and changes
    // its format or sync polarity, or a modeset's timing writes right after
    // it, arrive while the line being cut still runs: it keeps the old mode.
    // The mode is stable for the synchronizer's latency before `enable`
    // rises, so the last capture is clean.
    reg [1:0]  format_r;
    reg        hsync_high_r;
    reg        vsync_high_r;
    reg [15:0] hdisplay_r;
    reg [15:0] hsync_start_r;
    reg [15:0] hsync_end_r;
    reg [15:0] vdisplay_r;
    reg [15:0] vsync_start_r;
    reg [15:0] vsync_end_r;
    reg [15:0] hdisp_m1_r;
    reg [15:0] htotal_m1_r;
    reg [15:0] vtotal_m1_r;

    always @(posedge clk) begin
        if (!enable) begin
            format_r      <= format;
            hsync_high_r  <= hsync_high;
            vsync_high_r  <= vsync_high;
            hdisplay_r    <= hdisplay;
            hsync_start_r <= hsync_start;
            hsync_end_r   <= hsync_end;
            vdisplay_r    <= vdisplay;
            vsync_start_r <= vsync_start;
            vsync_end_r   <= vsync_end;
            hdisp_m1_r    <= hdisplay - 16'd1;
            htotal_m1_r   <= htotal - 16'd1;
            vtotal_m1_r   <= vtotal - 16'd1;
        end
    end

    // Stage 0: the beam position.
    reg         running_r;
    reg  [15:0] h_r;
    reg  [15:0] v_r;

    wire h_last = (h_r == htotal_m1_r);
    wire v_last = (v_r == vtotal_m1_r);
    wire is_565 = (format_r == 2'(`VX_DISP_FMT_RGB565));

    always @(posedge clk) begin
        if (reset || !enable) begin
            running_r <= 1'b0;
            h_r       <= '0;
            v_r       <= vdisplay;
        end else begin
            running_r <= 1'b1;
            if (running_r) begin
                h_r <= h_last ? 16'd0 : (h_r + 16'd1);
                if (h_last) begin
                    v_r <= v_last ? 16'd0 : (v_r + 16'd1);
                end
            end
        end
    end

    // Stage 1: what the position means, registered.
    reg        s1_valid_r;
    reg        s1_active_r;
    reg        s1_in_vbl_r;
    reg        s1_vbl_edge_r;
    reg        s1_hs_r;
    reg        s1_vs_r;
    reg        s1_word_end_r;
    reg  [4:0] s1_px_idx_r;

    always @(posedge clk) begin
        if (reset || !enable) begin
            s1_valid_r    <= 1'b0;
            s1_active_r   <= 1'b0;
            s1_in_vbl_r   <= 1'b0;
            s1_vbl_edge_r <= 1'b0;
            s1_hs_r       <= 1'b0;
            s1_vs_r       <= 1'b0;
            s1_word_end_r <= 1'b0;
            s1_px_idx_r   <= '0;
        end else begin
            s1_valid_r    <= running_r;
            s1_active_r   <= running_r && (h_r < hdisplay_r) && (v_r < vdisplay_r);
            s1_in_vbl_r   <= running_r && (v_r >= vdisplay_r);
            s1_vbl_edge_r <= running_r && (h_r == 16'd0) && (v_r == vdisplay_r);
            s1_hs_r       <= running_r && (h_r >= hsync_start_r) && (h_r < hsync_end_r);
            s1_vs_r       <= running_r && (v_r >= vsync_start_r) && (v_r < vsync_end_r);
            s1_word_end_r <= (is_565 ? (h_r[4:0] == 5'd31) : (h_r[3:0] == 4'd15)) || (h_r == hdisp_m1_r);
            s1_px_idx_r   <= is_565 ? h_r[4:0] : {1'b0, h_r[3:0]};
        end
    end

    // A frame's words are consumed only while a frame is shown; in vertical
    // blanking any word ahead of the next frame's first one is dropped, which
    // realigns the stream after an underflow.
    // Words of an earlier enable are dropped whenever they reach the head,
    // enabled or not, so a frame left in the buffer is never shown later.
    wire head_sof      = word_data[WORD_W];
    wire head_stale    = !word_empty && (word_data[WORD_W+2:WORD_W+1] != epoch);
    wire word_none     = word_empty || head_stale;
    wire px_needs_word = s1_active_r && has_frame;
    wire px_underflow  = px_needs_word && word_none;
    wire drop_word     = s1_in_vbl_r && !word_none && !head_sof;
    assign word_pop    = head_stale || (px_needs_word && !word_none && s1_word_end_r) || drop_word;

    wire [31:0] px32   = word_data[s1_px_idx_r[3:0] * 32 +: 32];
    wire [15:0] px16   = word_data[s1_px_idx_r * 16 +: 16];
    wire [23:0] rgb565 = {px16[15:11], px16[15:13], px16[10:5], px16[10:9], px16[4:0], px16[4:2]};
    wire [23:0] px_rgb = (!has_frame || word_none) ? border : (is_565 ? rgb565 : px32[23:0]);

    `UNUSED_VAR (px32[31:24])
    `UNUSED_VAR (s1_valid_r)

    // Stage 2: the video outputs, and the CRC of what they carry.
    reg  [23:0] rgb_r;
    reg         de_r;
    reg         hs_r;
    reg         vs_r;
    reg         first_vblank_r;
    reg  [31:0] crc_acc_r;
    reg  [31:0] ufl_cnt_r;

    wire [31:0] crc_next = de_r ? crc32_rgb(crc_acc_r, rgb_r) : crc_acc_r;

    always @(posedge clk) begin
        if (reset || !enable) begin
            rgb_r          <= '0;
            de_r           <= 1'b0;
            hs_r           <= !hsync_high;
            vs_r           <= !vsync_high;
            first_vblank_r <= 1'b1;
            crc_acc_r      <= 32'hFFFFFFFF;
            ufl_cnt_r      <= '0;
        end else begin
            rgb_r <= s1_active_r ? px_rgb : 24'h0;
            de_r  <= s1_active_r;
            hs_r  <= s1_hs_r ? hsync_high_r : !hsync_high_r;
            vs_r  <= s1_vs_r ? vsync_high_r : !vsync_high_r;
            if (px_underflow) begin
                ufl_cnt_r <= ufl_cnt_r + 32'd1;
            end
            if (s1_vbl_edge_r) begin
                first_vblank_r <= 1'b0;
                crc_acc_r      <= 32'hFFFFFFFF;
            end else begin
                crc_acc_r <= crc_next;
            end
        end
    end

    // Status outlives a disable, so the last values stay readable.
    reg         vblank_tgl_r;
    reg  [31:0] crc_frame_r;
    reg  [31:0] ufl_frame_r;

    always @(posedge clk) begin
        if (reset) begin
            vblank_tgl_r <= 1'b0;
            crc_frame_r  <= '0;
            ufl_frame_r  <= '0;
        end else if (enable && s1_vbl_edge_r) begin
            vblank_tgl_r <= !vblank_tgl_r;
            if (!first_vblank_r) begin
                crc_frame_r <= crc_next;
            end
            ufl_frame_r <= ufl_cnt_r;
        end
    end

    assign vblank_toggle = vblank_tgl_r;
    assign frame_crc     = crc_frame_r;
    assign underflow     = ufl_frame_r;

    assign vid_rgb   = rgb_r;
    assign vid_de    = de_r;
    assign vid_hsync = hs_r;
    assign vid_vsync = vs_r;

endmodule
