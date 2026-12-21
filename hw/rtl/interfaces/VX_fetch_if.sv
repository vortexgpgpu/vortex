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

interface VX_fetch_if import VX_gpu_pkg::*; ();

    logic  valid;
    fetch_t data;
    fetch_spec_t spec;
    logic  ready;
    logic [`VX_CFG_NUM_WARPS-1:0] ibuf_pop;
    // the next instruction is the second of the fetch group just taken
    logic group_next;

    modport master (
        output valid,
        output data,
        output spec,
        input  ready,
        input  ibuf_pop,
        input  group_next
    );

    modport slave (
        input  valid,
        input  data,
        input  spec,
        output ready,
        output ibuf_pop,
        output group_next
    );

endinterface
