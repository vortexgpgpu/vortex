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

// TEX format extension: the BPTC (BC6H, BC7) two-subset partition and anchor
// tables, included inside VX_tex_bc6_dec / VX_tex_bc7_dec; the three-subset
// ones, which only BC7 has, are in VX_tex_bc7_dec.

    localparam logic [31:0] PART2 [64] = '{32'h50505050, 32'h40404040, 32'h54545454, 32'h54505040, 32'h50404000, 32'h55545450, 32'h55545040, 32'h54504000, 32'h50400000, 32'h55555450, 32'h55544000, 32'h54400000, 32'h55555440, 32'h55550000, 32'h55555500, 32'h55000000, 32'h55150100, 32'h4054, 32'h15010000, 32'h405054, 32'h4050, 32'h15050100, 32'h5010000, 32'h40505054, 32'h404050, 32'h5010100, 32'h14141414, 32'h5141450, 32'h1155440, 32'h555500, 32'h15014054, 32'h5414150, 32'h44444444, 32'h55005500, 32'h11441144, 32'h5055050, 32'h5500550, 32'h11114444, 32'h41144114, 32'h44111144, 32'h15055054, 32'h1055040, 32'h5041050, 32'h5455150, 32'h14414114, 32'h50050550, 32'h41411414, 32'h141400, 32'h41504, 32'h105410, 32'h10541000, 32'h4150400, 32'h50410514, 32'h41051450, 32'h5415014, 32'h14054150, 32'h41050514, 32'h41505014, 32'h40011554, 32'h54150140, 32'h50505500, 32'h555050, 32'h15151010, 32'h54540404};
    localparam logic [3:0] ANCH2 [64] = '{4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'h2, 4'h8, 4'h2, 4'h2, 4'h8, 4'h8, 4'hf, 4'h2, 4'h8, 4'h2, 4'h2, 4'h8, 4'h8, 4'h2, 4'h2, 4'hf, 4'hf, 4'h6, 4'h8, 4'h2, 4'h8, 4'hf, 4'hf, 4'h2, 4'h8, 4'h2, 4'h2, 4'h2, 4'hf, 4'hf, 4'h6, 4'h6, 4'h2, 4'h6, 4'h8, 4'hf, 4'hf, 4'h2, 4'h2, 4'hf, 4'hf, 4'hf, 4'hf, 4'hf, 4'h2, 4'h2, 4'hf};
