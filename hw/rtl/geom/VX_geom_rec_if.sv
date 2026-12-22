// Copyright © 2019-2026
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

// The geometry front end's records to one raster engine, in primitive order:
// a released record's pid, head (rast_prim_t words 0..13: rectangle, edges,
// depth plane) and screen bbox. Two levels ride beside the stream: the pass's
// bins across the target, and busy, high from the frame kick until every record
// of the pass bound for this engine has been taken.
interface VX_geom_rec_if ();

    typedef struct packed {
        logic [`VX_RASTER_PID_BITS-1:0] pid;
        logic [13:0][31:0]              head;
        logic [3:0][15:0]               bbox;   // bbL, bbR, bbT, bbB (right/bottom exclusive)
    } data_t;

    logic        valid;
    data_t       data;
    logic        ready;
    logic [15:0] bin_cols;
    logic        busy;

    modport master (
        output valid,
        output data,
        input  ready,
        output bin_cols,
        output busy
    );

    modport slave (
        input  valid,
        input  data,
        output ready,
        input  bin_cols,
        input  busy
    );

endinterface
