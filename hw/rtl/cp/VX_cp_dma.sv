// Copyright © 2019-2023
// Licensed under the Apache License, Version 2.0.

`include "VX_define.vh"

// ============================================================================
// VX_cp_dma — dual-port burst DMA engine for CMD_MEM_WRITE / CMD_MEM_READ /
// CMD_MEM_COPY. Owned by the DMA resource arbiter.
//
// Command encoding:
//   arg0 = dst address
//   arg1 = src address
//   arg2 = transfer size in bytes (any size, any alignment)
//
// Dual port: XRT pins each kernel AXI master to exactly one memory resource
// (an HBM/DDR bank or HOST[0]), so the CP carries two masters — axi_host for
// host memory (the command ring lives there and it is one end of every
// upload/download) and axi_dev for device memory. The opcode selects the
// read-source and write-destination port:
//   CMD_MEM_WRITE : src = host,   dst = device   (upload)
//   CMD_MEM_READ  : src = device, dst = host     (download)
//   CMD_MEM_COPY  : src = device, dst = device   (device-local copy)
//
// Transfers are streamed in <=4 KB chunks; each chunk is one AXI INCR read
// burst and one write burst (up to MAX_BURST 512-bit beats), so no burst
// crosses a 4 KB address boundary. A chunk is read fully into chunk_buf, then
// written out — sequential, not pipelined.
//
// BYTE GRANULAR, as a CUDA/Vulkan copy engine. Destination line k holds the
// source bytes of beat k + skip and the beat before it, where skip is set when
// the source's offset in its line exceeds the destination's: each beat is
// rotated by (src - dst) mod 64 bytes the cycle after it arrives and merged
// with the previous rotated beat into chunk_buf. A chunk therefore reads one
// source line per destination line, and its length is the lines to the
// nearer 4 KB edge of the destination and of the paired source line (src_cl).
// The rotated beat carries over from chunk to chunk, so no line is read
// twice. Two corrections, once per transfer: with skip, the first chunk reads
// one more line first (the prime); when the last destination line's pair lies
// past the source, that line needs no beat (the tail) and is written from the
// previous one, as one more line of the last write burst, or as a chunk of its
// own when that burst ends the destination's page. The first and last
// destination lines' strobes are limited to the copied bytes. Aligned
// operands read and write exactly the lines and bursts of a line copy.
//
// FSM:
//   S_IDLE   : grant -> latch op/dst/src/size, the line count and the byte
//              alignment of the transfer                      -> S_XLATE_AR
//              (no device operand to translate)               -> S_SETUP
//   S_XLATE_AR/S_XLATE_R : page-table walk of each device operand, one PTE
//              read per level on the device port; the leaf rewrites the
//              operand with its physical address              -> S_SETUP
//   S_SETUP  : first, if due, correct the line count by one (an unaligned
//              transfer's, one cycle); then no lines left     -> S_DONE
//              else size the chunk                            -> S_REQ_AR
//   S_REQ_AR : drive AR on the read port (the prime line first, as a burst
//              of its own); arready                           -> S_READ
//              (a tail-only chunk reads nothing)              -> S_REQ_AW
//   S_READ   : capture rdata beats, realigned into chunk_buf the next
//              cycle; last beat                               -> S_REQ_AW
//   S_REQ_AW : drive AW on the write port; awready            -> S_WRITE
//   S_WRITE  : drive W beats from chunk_buf; last beat        -> S_WAIT_B
//   S_WAIT_B : bvalid -> host-direction: validate the chunk   -> S_FLUSH_AR
//              device-direction: advance chunk                -> S_SETUP
//   S_FLUSH_AR/S_FLUSH_R : host-direction only -- read back the last line of
//              the chunk just written and COMPARE its written bytes against
//              the copy still held in chunk_buf; mismatch re-issues the
//              read                                           -> S_SETUP
//   S_DONE   : pulse `done` for one cycle                     -> S_IDLE
//
// WHY THE VALIDATING FLUSH EXISTS. On the V80's HBM host path, a write's
// BRESP does not mean the data is visible to another master: the response
// can be issued upstream of the memory controller while the beats are still
// in flight, and the host's QDMA reads (a different master, and the CP's
// completion writer a different AXI ID) have no ordering against them. The
// only proof of commitment is a read of the written address RETURNING THE
// WRITTEN DATA: HBM serializes per address, so a matching read-back means
// the write reached the controller, and every earlier write on this ID to
// the same destination is ordered before it. Each chunk lives inside one
// 4 KB page (see beats_to_4k), so its beats share one destination and the
// chunk's last line vouches for the whole chunk. A stale read-back simply
// retries -- the write is in flight and lands within microseconds. Only
// after every chunk has validated does `done` (and therefore the retire the
// host polls, and the completion line that follows it) fire. The compare
// sees only the bytes the last beat wrote: where they already held the
// written values, a read-back that is still stale matches.
// Device-direction writes don't need this: nothing reads them through a
// foreign port on the strength of Q_SEQNUM alone.
//
// VIRTUAL MEMORY. With a page-table root in CP_SATP, a device operand is a
// virtual address, as on a GPU copy engine. Every allocation maps to one
// contiguous physical range, so translating the operand's base covers the
// whole transfer. Commands flagged F_MEM_PHYSICAL (the page tables
// themselves) skip the walk. Translation keeps an address's offset in its
// page, so the alignment latched from the virtual operands holds.
//
// Not handled: rresp/bresp, aborting a transfer, a bound on the
// validation retries. Overlapping source and destination ranges are
// undefined, as in Vulkan and CUDA.
// ============================================================================

module VX_cp_dma
  import VX_cp_pkg::*;
#(
  parameter int ID_W = VX_CP_AXI_TID_WIDTH_C,
  parameter logic [ID_W-1:0] TID_PREFIX = '0
)(
  input  wire                       clk,
  input  wire                       reset,

  input  wire                       grant,
  input  cmd_t                      cmd,
  output logic                      done,

  // CP_SATP: page-table root for the device operands (0 or bare: physical).
  input  wire [63:0]                satp,

  // Host-memory AXI master (command-ring side / upload source / download dst).
  VX_mem_axi_if.master             axi_host,
  // Device-memory AXI master.
  VX_mem_axi_if.master             axi_dev
);

  localparam int MAX_BURST = 64;          // 64 x 64 B = 4 KB max per burst
  localparam int BIDX_W    = 6;           // beat index 0..63
  localparam int BCNT_W    = 7;           // chunk length 1..64

  typedef enum logic [3:0] {
    S_IDLE, S_XLATE_AR, S_XLATE_R, S_SETUP, S_REQ_AR, S_READ, S_REQ_AW,
    S_WRITE, S_WAIT_B, S_FLUSH_AR, S_FLUSH_R, S_DONE
  } state_e;

  // Page-table geometry: Sv32 at XLEN=32, Sv39 at XLEN=64.
  localparam int PAGE_LOG2  = `VX_VM_PAGE_LOG2_SIZE;
  localparam int PT_LEVELS  = `VX_VM_PT_LEVEL;
  localparam int LEVEL_BITS = `CLOG2(`VX_VM_PT_SIZE / `VX_VM_PTE_SIZE);
  localparam int PTE_BITS   = `VX_VM_PTE_SIZE * 8;
  localparam int PTE_SHIFT  = `CLOG2(`VX_VM_PTE_SIZE);
  localparam int PTE_SEL_W  = 6 - PTE_SHIFT;
  localparam int PPN_W      = (PTE_BITS == 32) ? 22 : 44;
  localparam int LVL_W      = `UP(`CLOG2(PT_LEVELS));

  state_e               state;
  logic [7:0]           op_r;             // latched opcode (host/dev routing)
  logic [63:0]          dst_r, src_r;     // next destination line, next source line to read
  logic [63:0]          rem_beats;        // destination lines still to chunk
  logic [BCNT_W-1:0]    chunk_beats;      // destination lines in the current chunk
  logic [BCNT_W-1:0]    beat_idx;         // read beat (up to 65 with the prime), then write beat
  logic [CL_BITS-1:0]   buf_rdata;

  // Byte alignment of the transfer, latched at the grant.
  logic [5:0]           src_cl;           // src[11:6] of the line paired with dst_r
  logic                 skip_r;
  logic [5:0]           rot_r;            // (src - dst) mod 64
  logic [CL_BYTES-1:0]  hi_mask_r;        // line bytes taken from the newer beat
  logic [CL_BYTES-1:0]  first_mask_r;     // copied bytes of the first destination line
  logic [CL_BYTES-1:0]  last_mask_r;      // copied bytes of the last destination line
  logic                 tail_merge_r;     // tail line not counted in rem_beats
  logic                 tail_sep_r;       // tail line of a one-line transfer
  logic                 first_r;          // no chunk sized yet
  logic                 rem_adj;          // the line count is one off
  logic                 rem_dec;          // one too many rather than one too few

  // The current chunk.
  logic                 chunk_first;      // first chunk: writes the first line, reads the prime
  logic                 chunk_final;      // rem_beats fit in it
  logic                 tail_only;        // a tail line that ended up in a chunk of its own
  logic                 tail_only_next;
  logic                 ar_prime;         // the prime line's read burst is due
  logic                 ar_main;          // the chunk's read burst is due
  logic [BCNT_W-1:0]    rd_total;         // source beats it reads
  logic [BCNT_W-1:0]    wr_lines;         // destination lines it writes
  logic [BCNT_W-1:0]    chunk_sub;        // lines it takes off rem_beats
  logic                 tail_left;        // its tail line is left for a chunk of its own
  logic                 has_last;         // it writes the transfer's last line
  logic                 aw_ok;            // a one-line burst's line is in chunk_buf
  logic [CL_BYTES-1:0]  flush_strb;       // the bytes the chunk's last beat wrote

  // Realigner.
  logic                 prime_pend;       // the next beat only primes the realigner
  logic                 tail_pend;
  logic [CL_BITS-1:0]   cur_r;            // last captured beat
  logic [CL_BITS-1:0]   prev_rot;         // the beat before it, rotated
  logic                 stage_go, stage_emit;
  logic [BIDX_W-1:0]    widx, stage_idx;
  logic                 line0_done;

  // Beats from a 64 B-aligned address to the next 4 KB boundary. `cl_idx`
  // is the cache-line index inside the 4 KB page (addr[11:6], 0..63).
  function automatic logic [BCNT_W-1:0] beats_to_4k(input logic [5:0] cl_idx);
    return BCNT_W'(MAX_BURST) - BCNT_W'({1'b0, cl_idx});
  endfunction

  // Next chunk length = min(rem_beats, src 4K span, dst 4K span).
  //
  // The span comparison is done on the cache-line indices rather than on the
  // spans: since beats_to_4k is (MAX_BURST - cl_idx) and cl_idx is 6 bits so
  // never underflows, min(MAX_BURST - s, MAX_BURST - d) == MAX_BURST -
  // max(s, d). That is one 6-bit compare followed by one subtract, instead of
  // two subtracts followed by a compare, and it shortens the src_cl ->
  // chunk_beats path that limits this design at 300 MHz.
  logic [BCNT_W-1:0] next_chunk;
  always_comb begin
    logic [5:0]        cl_max;
    logic [BCNT_W-1:0] lim;
    cl_max = (src_cl > dst_r[11:6]) ? src_cl : dst_r[11:6];
    lim    = beats_to_4k(cl_max);
    if (rem_beats < 64'({1'b0, lim}))
      next_chunk = BCNT_W'(rem_beats);
    else
      next_chunk = lim;
  end

  // Read-source / write-destination port selection from the latched opcode.
  wire rd_from_host = (cp_opcode_e'(op_r) == CMD_MEM_WRITE);  // upload: read host
  wire wr_to_host   = (cp_opcode_e'(op_r) == CMD_MEM_READ);   // download: write host

  // ---- Line count and byte alignment of the command ----
  // With q = (size + 63) >> 6 and r = (size - 1) mod 64, the destination
  // touches W = q + e lines and the source R = q + es, e and es the carries
  // of dst[5:0] + r and src[5:0] + r. The last destination line needs no
  // beat of its own when W + skip > R; unless it is the only line it is left
  // out of rem_beats. rem_beats latches q; S_SETUP adds
  // e and takes the merged tail line off.
  logic        cmd_skip, cmd_tail_merge, cmd_tail_sep, cmd_inc, cmd_dec;
  logic [5:0]  cmd_last_off;
  always_comb begin
    logic [5:0] so, dof, r;
    logic [6:0] ed;
    logic       nz, e, es, tail, one_line;
    logic [6:0] fit;
    so       = cmd.arg1[5:0];
    dof      = cmd.arg0[5:0];
    nz       = (cmd.arg2 != 64'd0);
    r        = cmd.arg2[5:0] - 6'd1;
    ed       = {1'b0, dof} + {1'b0, r};
    e        = ed[6] & nz;
    es       = (({1'b0, so} + {1'b0, r}) >= 7'd64) & nz;
    cmd_skip = (so > dof);
    tail     = ({1'b0, e} + {1'b0, cmd_skip}) > {1'b0, es};
    fit      = 7'd64 - {1'b0, dof};
    one_line = (cmd.arg2[63:7] == '0) && (cmd.arg2[6:0] <= fit);
    cmd_tail_merge = tail && ~one_line;
    cmd_tail_sep   = tail && one_line;
    cmd_last_off   = ed[5:0];
    cmd_inc        = e && ~cmd_tail_merge;
    cmd_dec        = cmd_tail_merge && ~e;
  end

  // ---- Page-table walk of the device operands ----
`ifdef VX_VM_ADDR_MODE_SV32
  wire             satp_on  = satp[31];
  wire [PPN_W-1:0] satp_ppn = satp[PPN_W-1:0];
  `UNUSED_VAR (satp[63:32])
  `UNUSED_VAR (satp[30:PPN_W])
`else
  wire             satp_on  = (satp[63:60] != '0);
  wire [PPN_W-1:0] satp_ppn = satp[PPN_W-1:0];
  `UNUSED_VAR (satp[59:PPN_W])
`endif

  wire cmd_is_mem   = (cp_opcode_e'(cmd.hdr.opcode) == CMD_MEM_WRITE)
                   || (cp_opcode_e'(cmd.hdr.opcode) == CMD_MEM_READ)
                   || (cp_opcode_e'(cmd.hdr.opcode) == CMD_MEM_COPY);
  wire cmd_xlate    = (`VX_CFG_VM_ENABLED != 0) && satp_on && cmd_is_mem
                   && ~cmd.hdr.flags[F_MEM_PHYSICAL];
  wire cmd_xl_dst   = cmd_xlate && (cp_opcode_e'(cmd.hdr.opcode) != CMD_MEM_READ);
  wire cmd_xl_src   = cmd_xlate && (cp_opcode_e'(cmd.hdr.opcode) != CMD_MEM_WRITE);

  logic             xl_dst_r, xl_src_r;   // operands still to translate (dst first)
  logic [LVL_W-1:0] xl_level_r;
  logic [PPN_W-1:0] xl_ppn_r;             // table base at the current level

  wire [63:0]           xl_va     = xl_dst_r ? dst_r : src_r;
  wire [LEVEL_BITS-1:0] xl_vpn    = xl_va[PAGE_LOG2 + xl_level_r * LEVEL_BITS +: LEVEL_BITS];
  wire [63:0]           pte_addr  = (64'(xl_ppn_r) << PAGE_LOG2) | (64'(xl_vpn) << PTE_SHIFT);
  wire [PTE_SEL_W-1:0]  pte_sel   = pte_addr[5:PTE_SHIFT];
  wire [PTE_BITS-1:0]   pte       = axi_dev.rdata[pte_sel * PTE_BITS +: PTE_BITS];
  wire [PPN_W-1:0]      pte_ppn   = pte[10 +: PPN_W];
  wire                  pte_v     = pte[0];
  wire                  pte_leaf  = pte[1] | pte[2] | pte[3];   // R | W | X
  // A leaf above level 0 is a superpage: the VA supplies its low bits.
  wire [63:0]           off_mask  = (64'(1) << (PAGE_LOG2 + xl_level_r * LEVEL_BITS)) - 64'(1);
  wire [63:0]           leaf_pa   = ((64'(pte_ppn) << PAGE_LOG2) & ~off_mask) | (xl_va & off_mask);
  // An unmapped or leafless walk leaves the address as it is, as the
  // functional model does.
  wire                  xl_last   = ~pte_v || pte_leaf || (xl_level_r == '0);
  wire [63:0]           xl_result = (pte_v && pte_leaf) ? leaf_pa : xl_va;
  if (PTE_BITS > 10 + PPN_W) begin : g_pte_unused
    `UNUSED_VAR (pte[PTE_BITS-1:10+PPN_W])
  end
  `UNUSED_VAR (pte[9:4])

  // ---- The current chunk's bursts, settled in S_REQ_AR ----
  wire              final_now  = (rem_beats[63:BCNT_W] == '0) && (rem_beats[BCNT_W-1:0] == chunk_beats);
  wire [BCNT_W:0]   dst_end    = {1'b0, BCNT_W'(dst_r[11:6])} + {1'b0, chunk_beats};
  wire              tail_add   = final_now && tail_merge_r && ~tail_only && ~dst_end[BCNT_W-1];
  wire              tail_keep  = final_now && tail_merge_r && ~tail_only && dst_end[BCNT_W-1];

  wire last_rbeat = (beat_idx == (rd_total - BCNT_W'(1)));
  wire last_wbeat = (beat_idx == (wr_lines - BCNT_W'(1)));

  // ---- Logical read channel ----
  wire               rd_arvalid = ar_prime || ar_main;
  wire [7:0]         rd_arlen   = ar_prime ? 8'd0 : 8'({1'b0, chunk_beats - BCNT_W'(1)});
  wire               rd_rready  = (state == S_READ);
  wire               rd_arready = rd_from_host ? axi_host.arready : axi_dev.arready;
  wire               rd_rvalid  = rd_from_host ? axi_host.rvalid  : axi_dev.rvalid;
  wire [CL_BITS-1:0] rd_rdata   = rd_from_host ? axi_host.rdata   : axi_dev.rdata;
  wire               rd_fire    = (state == S_READ) && rd_rvalid && rd_rready;

  // Realigned line: the low bytes from the previous beat, the high bytes from
  // this one, both rotated into destination position.
  logic [CL_BITS-1:0] cur_rot, line_data;
  always_comb begin
    logic [2*CL_BITS-1:0] dbl;
    dbl     = {cur_r, cur_r};
    cur_rot = CL_BITS'(dbl >> {rot_r, 3'b000});
    for (int i = 0; i < CL_BYTES; ++i) begin
      line_data[i*8 +: 8] = hi_mask_r[i] ? cur_rot[i*8 +: 8] : prev_rot[i*8 +: 8];
    end
  end

  // The chunk buffer holds the realigned destination lines; it is read at the
  // write beat, which stays on the burst's last line for the read-back.
  VX_dp_ram #(
    .DATAW (CL_BITS),
    .SIZE  (MAX_BURST)
  ) chunk_buf (
    .clk   (clk),
    .reset (reset),
    .read  (1'b1),
    .write (~reset && stage_emit),
    .wren  (1'b1),
    .waddr (stage_idx),
    .wdata (line_data),
    .raddr (BIDX_W'(beat_idx)),
    .rdata (buf_rdata)
  );

  // ---- Logical write channel ----
  wire               wr_awvalid = (state == S_REQ_AW) && aw_ok;
  wire               wr_wvalid  = (state == S_WRITE);
  wire               wr_bready  = (state == S_WAIT_B);
  wire               wr_awready = wr_to_host ? axi_host.awready : axi_dev.awready;
  wire               wr_wready  = wr_to_host ? axi_host.wready  : axi_dev.wready;
  wire               wr_bvalid  = wr_to_host ? axi_host.bvalid  : axi_dev.bvalid;

  wire [CL_BYTES-1:0] wr_strb_lo = (chunk_first && (beat_idx == '0)) ? first_mask_r : {CL_BYTES{1'b1}};
  wire [CL_BYTES-1:0] wr_strb_hi = (has_last && last_wbeat) ? last_mask_r : {CL_BYTES{1'b1}};
  wire [CL_BYTES-1:0] wr_strb    = wr_strb_lo & wr_strb_hi;

  // The read-back against the bytes the chunk's last beat wrote.
  wire [CL_BYTES-1:0] flush_diff;
  for (genvar i = 0; i < CL_BYTES; ++i) begin : g_flush_diff
    assign flush_diff[i] = flush_strb[i] && (axi_host.rdata[i*8 +: 8] != buf_rdata[i*8 +: 8]);
  end

  // The source cursor moves past the prime line at its read, and past the
  // chunk's lines at its response: one adder for both.
  wire [BCNT_W-1:0] src_step = (state == S_WAIT_B) ? chunk_beats : BCNT_W'(1);
  wire [63:0]       src_next = src_r + (64'({1'b0, src_step}) << 6);

  wire tail_go = tail_pend || ((state == S_REQ_AR) && ~ar_prime && ~ar_main);

  // ---- FSM ----
  always_ff @(posedge clk) begin
    if (reset) begin
      state          <= S_IDLE;
      op_r           <= '0;
      dst_r          <= '0;
      src_r          <= '0;
      rem_beats      <= '0;
      chunk_beats    <= '0;
      beat_idx       <= '0;
      xl_dst_r       <= 1'b0;
      xl_src_r       <= 1'b0;
      xl_level_r     <= '0;
      xl_ppn_r       <= '0;
      src_cl         <= '0;
      skip_r         <= 1'b0;
      rot_r          <= '0;
      hi_mask_r      <= '0;
      first_mask_r   <= '0;
      last_mask_r    <= '0;
      tail_merge_r   <= 1'b0;
      tail_sep_r     <= 1'b0;
      first_r        <= 1'b0;
      chunk_first    <= 1'b0;
      chunk_final    <= 1'b0;
      tail_only      <= 1'b0;
      tail_only_next <= 1'b0;
      rem_adj        <= 1'b0;
      rem_dec        <= 1'b0;
      ar_prime       <= 1'b0;
      ar_main        <= 1'b0;
      rd_total       <= '0;
      wr_lines       <= '0;
      chunk_sub      <= '0;
      tail_left      <= 1'b0;
      has_last       <= 1'b0;
      flush_strb     <= '0;
    end else begin
      case (state)
        S_IDLE: begin
          if (grant) begin
            op_r           <= cmd.hdr.opcode;
            dst_r          <= cmd.arg0;
            src_r          <= cmd.arg1;
            // Round the byte count up to a whole cache line.
            rem_beats      <= (cmd.arg2 + 64'd63) >> 6;
            rem_adj        <= cmd_inc || cmd_dec;
            rem_dec        <= cmd_dec;
            src_cl         <= cmd.arg1[11:6] + 6'(cmd_skip);
            skip_r         <= cmd_skip;
            rot_r          <= cmd.arg1[5:0] - cmd.arg0[5:0];
            hi_mask_r      <= {CL_BYTES{1'b1}} << (cmd.arg0[5:0] - cmd.arg1[5:0]);
            first_mask_r   <= {CL_BYTES{1'b1}} << cmd.arg0[5:0];
            last_mask_r    <= {CL_BYTES{1'b1}} >> (6'd63 - cmd_last_off);
            tail_merge_r   <= cmd_tail_merge;
            tail_sep_r     <= cmd_tail_sep;
            first_r        <= 1'b1;
            tail_only_next <= 1'b0;
            xl_dst_r       <= cmd_xl_dst;
            xl_src_r       <= cmd_xl_src;
            xl_level_r     <= LVL_W'(PT_LEVELS - 1);
            xl_ppn_r       <= satp_ppn;
            state          <= (cmd_xl_dst || cmd_xl_src) ? S_XLATE_AR : S_SETUP;
          end
        end
        S_XLATE_AR: begin
          if (axi_dev.arvalid && axi_dev.arready) begin
            state <= S_XLATE_R;
          end
        end
        S_XLATE_R: begin
          if (axi_dev.rvalid && axi_dev.rready) begin
            if (xl_last) begin
              if (xl_dst_r) begin
                dst_r    <= xl_result;
                xl_dst_r <= 1'b0;
              end else begin
                src_r    <= xl_result;
                xl_src_r <= 1'b0;
              end
              xl_level_r <= LVL_W'(PT_LEVELS - 1);
              xl_ppn_r   <= satp_ppn;
              state      <= (xl_dst_r && xl_src_r) ? S_XLATE_AR : S_SETUP;
            end else begin
              xl_level_r <= xl_level_r - LVL_W'(1);
              xl_ppn_r   <= pte_ppn;
              state      <= S_XLATE_AR;
            end
          end
        end
        S_SETUP: begin
          if (rem_adj) begin
            rem_beats <= rem_dec ? (rem_beats - 64'd1) : (rem_beats + 64'd1);
            rem_adj   <= 1'b0;
          end else if (rem_beats == 64'd0) begin
            // Every host-direction chunk validated inline (S_WAIT_B ->
            // S_FLUSH_*), so nothing is left to prove here.
            state <= S_DONE;
          end else begin
            chunk_beats    <= next_chunk;
            chunk_first    <= first_r;
            first_r        <= 1'b0;
            tail_only      <= tail_only_next;
            tail_only_next <= 1'b0;
            // The prime line, then the chunk's lines; a one-line transfer's
            // tail and a tail-only chunk read nothing more.
            ar_prime       <= first_r && skip_r;
            ar_main        <= ~tail_only_next && ~tail_sep_r;
            beat_idx       <= '0;
            state          <= S_REQ_AR;
          end
        end
        S_REQ_AR: begin
          chunk_final <= final_now;
          rd_total    <= BCNT_W'(ar_prime) + (ar_main ? chunk_beats : '0);
          wr_lines    <= chunk_beats + BCNT_W'(tail_add);
          chunk_sub   <= chunk_beats - BCNT_W'(tail_keep);
          tail_left   <= tail_keep;
          has_last    <= tail_only || (final_now && (~tail_merge_r || tail_add));
          if (~ar_prime && ~ar_main) begin
            state <= S_REQ_AW;
          end else if (rd_arvalid && rd_arready) begin
            if (ar_prime) begin
              ar_prime <= 1'b0;
              src_r    <= src_next;
            end else begin
              ar_main  <= 1'b0;
            end
            beat_idx <= '0;
            state    <= S_READ;
          end
        end
        S_READ: begin
          if (rd_arvalid && rd_arready) begin
            ar_main <= 1'b0;
          end
          if (rd_fire) begin
            if (last_rbeat) begin
              beat_idx <= '0;
              state    <= S_REQ_AW;
            end else begin
              beat_idx <= beat_idx + BCNT_W'(1);
            end
          end
        end
        S_REQ_AW: begin
          if (wr_awvalid && wr_awready) begin
            beat_idx <= '0;
            state    <= S_WRITE;
          end
        end
        S_WRITE: begin
          if (wr_wvalid && wr_wready) begin
            if (last_wbeat) begin
              flush_strb <= wr_strb;
              state <= S_WAIT_B;
            end else begin
              beat_idx <= beat_idx + BCNT_W'(1);
            end
          end
        end
        S_WAIT_B: begin
          if (wr_bvalid && wr_bready) begin
            src_r          <= src_next;
            dst_r          <= dst_r + (64'({1'b0, wr_lines}) << 6);
            src_cl         <= src_cl + 6'(chunk_beats);
            // A tail line that would cross the destination page stays in
            // rem_beats, for a chunk of its own.
            rem_beats      <= rem_beats - 64'({1'b0, chunk_sub});
            tail_only_next <= tail_left;
            // Host-direction: prove this chunk committed before moving on.
            // (dst_r advances this cycle, so the flush address computed in
            // S_FLUSH_AR, the line before dst_r, is this chunk's last line.)
            state          <= wr_to_host ? S_FLUSH_AR : S_SETUP;
          end
        end
        S_FLUSH_AR: begin
          if (axi_host.arvalid && axi_host.arready) begin
            state <= S_FLUSH_R;
          end
        end
        S_FLUSH_R: begin
          if (axi_host.rvalid && axi_host.rready) begin
            // Validate: the read-back must hold the bytes the last beat
            // wrote. Stale data means the write has not reached the memory
            // controller yet -- re-issue the read until it has.
            state <= (flush_diff == '0) ? S_SETUP : S_FLUSH_AR;
          end
        end
        S_DONE: begin
          state <= S_IDLE;
        end
        default: state <= S_IDLE;
      endcase
    end
  end

  // ---- Realigner: capture, then rotate and merge into chunk_buf ----
  always_ff @(posedge clk) begin
    if (rd_fire) begin
      cur_r <= rd_rdata;
    end
    if (stage_go) begin
      prev_rot <= cur_rot;
    end
  end

  always_ff @(posedge clk) begin
    if (reset) begin
      prime_pend <= 1'b0;
      tail_pend  <= 1'b0;
      stage_go   <= 1'b0;
      stage_emit <= 1'b0;
      stage_idx  <= '0;
      widx       <= '0;
      line0_done <= 1'b0;
      aw_ok      <= 1'b0;
    end else begin
      stage_go   <= rd_fire || tail_go;
      stage_emit <= (rd_fire && ~prime_pend) || tail_go;
      if ((rd_fire && ~prime_pend) || tail_go) begin
        stage_idx <= widx;
        widx      <= widx + BIDX_W'(1);
      end
      if (state == S_IDLE) begin
        prime_pend <= cmd_skip;
      end else if (rd_fire) begin
        prime_pend <= 1'b0;
      end
      if (rd_fire && last_rbeat) begin
        tail_pend <= chunk_final && (tail_sep_r || (wr_lines != chunk_beats));
      end else begin
        tail_pend <= 1'b0;
      end
      if (state == S_SETUP) begin
        widx       <= '0;
        line0_done <= 1'b0;
      end else if (stage_emit && (stage_idx == '0)) begin
        line0_done <= 1'b1;
      end
      // An AW may go once its burst's first line is in chunk_buf by the time
      // W reads it: a longer burst's lines all land ahead of their beats.
      aw_ok <= ~((state == S_REQ_AR) ? ((chunk_beats == BCNT_W'(1)) && ~tail_add)
                                     : (wr_lines == BCNT_W'(1)))
            || (((rd_fire && ~prime_pend) || tail_go) && (widx == '0))
            || ((state != S_SETUP) && (line0_done || (stage_emit && (stage_idx == '0))));
    end
  end

  wire [7:0] wr_len = 8'(wr_lines - BCNT_W'(1));

  // The read-ready decode drives the clock enable of every bit of the stream
  // buffer feeding this engine -- 264 enables that the placer spreads well
  // away from this FSM. At 300 MHz that path is the design's critical one:
  // three logic levels carrying 0.267ns of logic behind 2.008ns of route.
  // Replicating the decode lets each copy enable a nearby group. Logically
  // identical to inlining these expressions; affects implementation only.
  (* MAX_FANOUT = 32 *) wire host_rready = (rd_rready & rd_from_host) || (state == S_FLUSH_R);
  (* MAX_FANOUT = 32 *) wire dev_rready  = (rd_rready & ~rd_from_host) || (state == S_XLATE_R);

  // ---- Drive both AXI masters; only the routed port asserts valid ----
  always_comb begin
    // ----- axi_host -----
    axi_host.arvalid = (rd_arvalid & rd_from_host) || (state == S_FLUSH_AR);
    axi_host.araddr  = (state == S_FLUSH_AR) ? {dst_r[63:6] - 58'd1, 6'd0} : {src_r[63:6], 6'd0};
    axi_host.arid    = TID_PREFIX;
    axi_host.arlen   = (state == S_FLUSH_AR) ? 8'd0 : rd_arlen;
    axi_host.arsize  = 3'd6;                 // 64 bytes per beat
    axi_host.arburst = 2'b01;                // INCR
    axi_host.rready  = host_rready;

    axi_host.awvalid = wr_awvalid &  wr_to_host;
    axi_host.awaddr  = {dst_r[63:6], 6'd0};
    axi_host.awid    = TID_PREFIX;
    axi_host.awlen   = wr_len;
    axi_host.awsize  = 3'd6;
    axi_host.awburst = 2'b01;
    axi_host.wvalid  = wr_wvalid  &  wr_to_host;
    axi_host.wdata   = buf_rdata;
    axi_host.wstrb   = wr_strb;
    axi_host.wlast   = last_wbeat;
    axi_host.bready  = wr_bready  &  wr_to_host;

    // ----- axi_dev -----
    axi_dev.arvalid  = (rd_arvalid & ~rd_from_host) || (state == S_XLATE_AR);
    axi_dev.araddr   = (state == S_XLATE_AR) ? {pte_addr[63:6], 6'd0} : {src_r[63:6], 6'd0};
    axi_dev.arid     = TID_PREFIX;
    axi_dev.arlen    = (state == S_XLATE_AR) ? 8'd0 : rd_arlen;
    axi_dev.arsize   = 3'd6;
    axi_dev.arburst  = 2'b01;
    axi_dev.rready   = dev_rready;

    axi_dev.awvalid  = wr_awvalid & ~wr_to_host;
    axi_dev.awaddr   = {dst_r[63:6], 6'd0};
    axi_dev.awid     = TID_PREFIX;
    axi_dev.awlen    = wr_len;
    axi_dev.awsize   = 3'd6;
    axi_dev.awburst  = 2'b01;
    axi_dev.wvalid   = wr_wvalid  & ~wr_to_host;
    axi_dev.wdata    = buf_rdata;
    axi_dev.wstrb    = wr_strb;
    axi_dev.wlast    = last_wbeat;
    axi_dev.bready   = wr_bready  & ~wr_to_host;

    done = (state == S_DONE);
  end

  // Sanity / unused.
  `UNUSED_VAR (cmd.hdr.flags)
  `UNUSED_VAR (pte_addr[5:0])
  `UNUSED_VAR (cmd.hdr.reserved)
  `UNUSED_VAR (cmd.profile_slot)
  `UNUSED_VAR (dst_end[BCNT_W])
  `UNUSED_VAR (axi_host.bid)
  `UNUSED_VAR (axi_host.bresp)
  `UNUSED_VAR (axi_host.rid)
  `UNUSED_VAR (axi_host.rlast)
  `UNUSED_VAR (axi_host.rresp)
  `UNUSED_VAR (axi_dev.bid)
  `UNUSED_VAR (axi_dev.bresp)
  `UNUSED_VAR (axi_dev.rid)
  `UNUSED_VAR (axi_dev.rlast)
  `UNUSED_VAR (axi_dev.rresp)

endmodule : VX_cp_dma
