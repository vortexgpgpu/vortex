//!/bin/bash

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

`include "VX_tex_define.vh"

module VX_tex_stride import VX_tex_pkg::*; (
    input wire [TEX_FORMAT_BITS-1:0]    format,
    output wire [`TEX_LGSTRIDE_BITS-1:0] log_stride
);  

    reg [`TEX_LGSTRIDE_BITS-1:0] log_stride_r;  

    always @(*) begin
        case (format)
            `VX_TEX_FORMAT_A8R8G8B8,
            TEX_FMT_D32F,
            TEX_FMT_D24:             log_stride_r = 2;
            `VX_TEX_FORMAT_R5G6B5,
            `VX_TEX_FORMAT_A1R5G5B5,
            `VX_TEX_FORMAT_A4R4G4B4,
            `VX_TEX_FORMAT_A8L8,
            TEX_FMT_D16:             log_stride_r = 1;
            `VX_TEX_FORMAT_L8,
            `VX_TEX_FORMAT_A8:       log_stride_r = 0;
        `ifdef VX_CFG_EXT_TEX_FMT_ENABLE
            `VX_TEX_FORMAT_R8,
            `VX_TEX_FORMAT_A8_UNORM: log_stride_r = 0;
            `VX_TEX_FORMAT_RG8,
            `VX_TEX_FORMAT_B5G6R5_PACK16,
            `VX_TEX_FORMAT_R5G6B5_PACK16,
            `VX_TEX_FORMAT_R5G5B5A1_PACK16,
            `VX_TEX_FORMAT_B5G5R5A1_PACK16,
            `VX_TEX_FORMAT_A1B5G5R5_PACK16,
            `VX_TEX_FORMAT_A1R5G5B5_PACK16,
            `VX_TEX_FORMAT_A4R4G4B4_PACK16,
            `VX_TEX_FORMAT_A4B4G4R4_PACK16,
            `VX_TEX_FORMAT_B4G4R4A4_PACK16: log_stride_r = 1;
            `VX_TEX_FORMAT_RGBA8,
            `VX_TEX_FORMAT_BGRA8,
            `VX_TEX_FORMAT_RGBX8,
            `VX_TEX_FORMAT_BGRX8:    log_stride_r = 2;
            // the wide uncompressed formats
            `VX_TEX_FORMAT_R8SN:     log_stride_r = 0;
            `VX_TEX_FORMAT_R16F,
            `VX_TEX_FORMAT_RG8SN:    log_stride_r = 1;
            `VX_TEX_FORMAT_RG16F,
            `VX_TEX_FORMAT_R11G11B10F,
            `VX_TEX_FORMAT_RGB9E5,
            `VX_TEX_FORMAT_RGBA8SN,
            `VX_TEX_FORMAT_SRGB8,
            `VX_TEX_FORMAT_SRGB8A8,
            `VX_TEX_FORMAT_SRGBA8,
            `VX_TEX_FORMAT_SBGRA8,
            `VX_TEX_FORMAT_SRGBX8,
            `VX_TEX_FORMAT_SBGRX8:   log_stride_r = 2;
            `VX_TEX_FORMAT_RGBA16F:  log_stride_r = 3;
            // 4x4 blocks: 8 bytes for BC1 and BC4, 16 for the others
            `VX_TEX_FORMAT_BC1,
            `VX_TEX_FORMAT_BC1A,
            `VX_TEX_FORMAT_BC4,
            `VX_TEX_FORMAT_BC4SN,
            `VX_TEX_FORMAT_BC1_SRGB,
            `VX_TEX_FORMAT_BC1A_SRGB: log_stride_r = 3;
            `VX_TEX_FORMAT_BC2,
            `VX_TEX_FORMAT_BC3,
            `VX_TEX_FORMAT_BC5,
            `VX_TEX_FORMAT_BC5SN,
            `VX_TEX_FORMAT_BC6UF,
            `VX_TEX_FORMAT_BC6SF,
            `VX_TEX_FORMAT_BC7,
            `VX_TEX_FORMAT_BC2_SRGB,
            `VX_TEX_FORMAT_BC3_SRGB,
            `VX_TEX_FORMAT_BC7_SRGB: log_stride_r = 4;
        `endif
            default:                 log_stride_r = 'x;
        endcase
    end

    assign log_stride = log_stride_r;

endmodule
