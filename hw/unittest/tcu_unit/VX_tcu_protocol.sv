`include "VX_define.vh"

module VX_tcu_protocol import VX_gpu_pkg::*, VX_tcu_pkg::*; ();
    // A packed micro-op runs two passes and is accepted on its second.
    localparam PASSES = MTX_PACKED ? 2 : 1;
    // the micro-ops of 33 back-to-back issue cycles
    localparam DEPTH_UOPS = (33 + PASSES - 1) / PASSES;
    logic clk = 0;
    logic reset = 1;
    always #1 clk = ~clk;
    VX_execute_if #(.NUM_LANES (`VX_CFG_NUM_THREADS)) warp_in();
    VX_execute_if #(.NUM_LANES (`VX_CFG_NUM_THREADS)) core_in();
    VX_result_if #(.NUM_LANES (`VX_CFG_NUM_THREADS)) result();
    VX_tcu_job_if job();
    VX_mem_bus_if #(
        .DATA_SIZE  (`VX_CFG_LMEM_NUM_BANKS * LSU_WORD_SIZE),
        .TAG_WIDTH  (TCU_LMEM_BLK_TAG_W),
        .ATTR_WIDTH (LMEM_DMA_ATTR_W),
        .ADDR_WIDTH (LMEM_DMA_ADDR_WIDTH)
    ) lmem();

    VX_tcu_block dut (
        .clk          (clk),
        .reset        (reset),
        .exec_if      (core_in),
        .bbuf_rs2_data('0),
        .bbuf_ready   (1'b1),
        .cta_conflict (1'b0),
        .abuf_lmem_if (lmem),
        .job_if       (job),
        .execute_if   (warp_in),
        .result_if    (result)
    );

    initial begin
        repeat (300) @(posedge clk);
        $fatal(1, "no forward progress");
    end

    initial begin
        lmem.req_ready = 1;
        lmem.rsp_valid = 0;
        lmem.rsp_data = '0;
        job.job_valid = 0;
        job.job_data = '0;
        job.op_ready = 1;
        job.rsp_valid = 0;
        job.rsp_data = '1;
        job.tbuf_req = '0;
        job.a_fill_valid = 0;
        job.a_fill_idx = '0;
        job.a_fill_data = '0;
        warp_in.valid = 0;
        warp_in.data = '0;
        warp_in.data.header.wb = 1;
        warp_in.data.header.tmask = '1;
        warp_in.data.op_type = INST_TCU_WMMA;
        warp_in.data.op_args.tcu.fmt_s = TCU_FP16_ID;
        result.ready = 0;
        repeat (5) @(negedge clk);
        reset = 0;
        warp_in.valid = 1;
        if ($test$plusargs("input")) begin
            do @(posedge clk); while (warp_in.ready);
            @(negedge clk);
            job.job_valid = 1;
            @(posedge clk);
            if (!core_in.valid || core_in.data != warp_in.data || job.core_ready) begin
                $fatal(1, "UMMA replaced a blocked warp input");
            end
        end else if ($test$plusargs("depth")) begin
            repeat (DEPTH_UOPS) begin
                repeat (PASSES - 1) begin
                    @(posedge clk);
                    if (warp_in.ready) begin
                        $fatal(1, "packed micro-op accepted before its last pass");
                    end
                end
                @(posedge clk);
                if (!warp_in.ready) begin
                    $fatal(1, "unexpected input stall");
                end
            end
            @(negedge clk);
            warp_in.valid = 0;
            result.ready = 1;
            repeat (DEPTH_UOPS) begin
                do @(posedge clk); while (!result.valid);
            end
        end else begin
            do @(posedge clk); while (!warp_in.ready);
            @(negedge clk);
            warp_in.valid = 0;
            do @(posedge clk); while (!result.valid);
            @(negedge clk);
            job.rsp_valid = 1;
            @(posedge clk);
            if (!result.valid || result.data == job.rsp_data) begin
                $fatal(1, "UMMA replaced a blocked warp result");
            end
            @(negedge clk);
            result.ready = 1;
            @(posedge clk);
            if (job.rsp_ready) begin
                $fatal(1, "warp lost its grant");
            end
            @(posedge clk);
            if (!job.rsp_ready || result.data != job.rsp_data) begin
                $fatal(1, "missing UMMA response");
            end
        end
        $display("PASSED");
        $finish;
    end
endmodule
