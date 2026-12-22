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

// DTCU start bus: a core submits the address of a GEMM descriptor to one of
// the two engines and gets the ticket back. The tag is opaque to the engine;
// the arbiters on the way use it to route the ticket to the submitting core.

interface VX_dtcu_bus_if import VX_gpu_pkg::*; #(
    parameter TAG_WIDTH = 1
) ();

    typedef struct packed {
        logic                               engine; // 0: socket engine, 1: cluster engine
        logic [`VX_CFG_MEM_ADDR_WIDTH-1:0]  addr;   // byte address of the descriptor
        logic [TAG_WIDTH-1:0]               tag;
    } req_data_t;

    typedef struct packed {
        logic [31:0]                        ticket; // 0: the queue was full, not taken
        logic [TAG_WIDTH-1:0]               tag;
    } rsp_data_t;

    logic      req_valid;
    req_data_t req_data;
    logic      req_ready;

    logic      rsp_valid;
    rsp_data_t rsp_data;
    logic      rsp_ready;

    modport master (
        output req_valid,
        output req_data,
        input  req_ready,

        input  rsp_valid,
        input  rsp_data,
        output rsp_ready
    );

    modport slave (
        input  req_valid,
        input  req_data,
        output req_ready,

        output rsp_valid,
        output rsp_data,
        input  rsp_ready
    );

endinterface
