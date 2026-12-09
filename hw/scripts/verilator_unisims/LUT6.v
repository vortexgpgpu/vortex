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

// Zero-delay Verilator model of the Xilinx UNISIM primitive (see README.md).

`timescale 1ps/1ps
module LUT6 #(parameter [63:0] INIT = 64'h0) (
  output O,
  input I0,
  input I1,
  input I2,
  input I3,
  input I4,
  input I5
);
  assign O = INIT[{ I5, I4, I3, I2, I1, I0}];
endmodule
