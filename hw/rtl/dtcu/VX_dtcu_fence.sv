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

// Keeps the done flag of a socket engine behind the D lines it announces.
//
// The socket's dcache acknowledges a D store when it has put it into its
// memory request queue. Every later read through that dcache sees the new
// line, so the engine may go on. But a core of another socket, the DXA or an
// engine that takes this D as an operand reads at L2, and the store is still
// on its way there, on the memory ports of the dcache and behind whatever the
// socket has queued. The done flag leaves on the engine's read port and takes
// another L2 lane. When L2 is busy the flag could get there first, and such a
// reader would see done = 1 and the contents of D from before the GEMM.
//
// This module counts the D stores that are between the two points: one more
// when the dcache takes a store from the D port, one less when L2 takes one
// from a memory port of the socket (the 'dstore' attribute tells it from the
// stores of the cores). A write on the read port waits until none is left;
// the engine writes nothing there but the done flag. Reads are not held, but
// those queued behind the flag wait with it. This cannot lock up: the stores
// drain to L2 without any help from the read port.
//
// L2 is the point where it matters: it serves the requests to one line in the
// order it accepted them. Its request crossbar keeps one queue per bank for
// this (see core_req_xbar in VX_cache).

module VX_dtcu_fence import VX_gpu_pkg::*; #(
    parameter NUM_PORTS   = 1,  // memory ports of the socket
    parameter COUNT_WIDTH = 8   // the dcache path holds fewer stores than 2^COUNT_WIDTH
) (
    input wire                  clk,
    input wire                  reset,

    input wire                  store_in,   // the dcache took a D store
    input wire [NUM_PORTS-1:0]  store_out,  // L2 took a D store from this port

    VX_mem_bus_if.slave         bus_in_if,  // read port of the engine
    VX_mem_bus_if.master        bus_out_if
);
    reg [COUNT_WIDTH-1:0] stores_left;

    wire [`CLOG2(NUM_PORTS+1)-1:0] out_count;
    `POP_COUNT (out_count, store_out);

    always @(posedge clk) begin
        if (reset) begin
            stores_left <= '0;
        end else begin
            stores_left <= stores_left + COUNT_WIDTH'(store_in) - COUNT_WIDTH'(out_count);
        end
    end

    wire pass = ~bus_in_if.req_data.rw || (stores_left == '0);

    assign bus_out_if.req_valid = bus_in_if.req_valid && pass;
    assign bus_out_if.req_data  = bus_in_if.req_data;
    assign bus_in_if.req_ready  = bus_out_if.req_ready && pass;

    assign bus_in_if.rsp_valid  = bus_out_if.rsp_valid;
    assign bus_in_if.rsp_data   = bus_out_if.rsp_data;
    assign bus_out_if.rsp_ready = bus_in_if.rsp_ready;

    `RUNTIME_ASSERT (COUNT_WIDTH'(out_count) <= stores_left, ("%t: more D stores leave the socket than entered its dcache", $time))
    `RUNTIME_ASSERT (~(store_in && (& stores_left)), ("%t: D store counter overflow", $time))

endmodule
