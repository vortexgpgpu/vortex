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

`ifndef VX_FPU_DEFINE_VH
`define VX_FPU_DEFINE_VH

`include "VX_define.vh"

// VX_CFG_FPU_USE_DSP (mantissa multipliers -> FPGA DSP48 vs ASIC/LUT) is defined
// solely in VX_config.toml (mirrors VX_CFG_TCU_USE_DSP) and passed to RTL as a
// +define; the VX_fma_unit datapath takes it as a plain parameter.

// Each flag is one OR reduction over the masked lanes: an accumulating loop
// elaborates into a mux chain as long as the lane count.
`define FPU_MERGE_FFLAGS(out, in, mask, lanes) \
    logic [lanes-1:0] __``out``_nv, __``out``_dz, __``out``_of, __``out``_uf, __``out``_nx; \
    fflags_t __``out; \
    always @(*) begin \
        for (integer __i = 0; __i < lanes; ++__i) begin \
            __``out``_nv[__i] = mask[__i] & in[__i].NV; \
            __``out``_dz[__i] = mask[__i] & in[__i].DZ; \
            __``out``_of[__i] = mask[__i] & in[__i].OF; \
            __``out``_uf[__i] = mask[__i] & in[__i].UF; \
            __``out``_nx[__i] = mask[__i] & in[__i].NX; \
        end \
        __``out.NV = |__``out``_nv; \
        __``out.DZ = |__``out``_dz; \
        __``out.OF = |__``out``_of; \
        __``out.UF = |__``out``_uf; \
        __``out.NX = |__``out``_nx; \
    end \
    assign out = __``out

`define FP_CLASS_BITS   $bits(VX_fpu_pkg::fclass_t)
`define FP_FLAGS_BITS   $bits(VX_fpu_pkg::fflags_t)

`endif // VX_FPU_DEFINE_VH
