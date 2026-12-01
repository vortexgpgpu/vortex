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

`ifndef VX_TEX_DEFINE_VH
`define VX_TEX_DEFINE_VH

`include "VX_define.vh"

// Texture-coordinate fixed-point fraction bits, derived from the VX_types leaves.
`define TEX_FXD_FRAC        (`VX_TEX_DIM_BITS + `VX_TEX_SUBPIXEL_BITS)
`define TEX_FXD_INT         (`VX_TEX_FXD_BITS - `TEX_FXD_FRAC)
`define TEX_FXD_ONE         (2 ** `TEX_FXD_FRAC)
`define TEX_FXD_HALF        (`TEX_FXD_ONE >> 1)
`define TEX_FXD_MASK        (`TEX_FXD_ONE - 1)

// Texture base: a cache-block index. Under VM it is a virtual address, which
// spans the whole 32-bit space on Sv32.
`ifdef VX_CFG_XLEN_64
`define TEX_ADDR_BITS       32
`elsif VX_CFG_VM_ENABLE
`define TEX_ADDR_BITS       26
`else
`define TEX_ADDR_BITS       25
`endif
// TEX field widths (FORMAT/WRAP/FILTER/LOD/STAGE) are localparams in
// VX_tex_pkg, derived from the VX_types value set.
`define TEX_MIPOFF_BITS     (2*`VX_TEX_DIM_BITS+1)

`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
// TEX format extension: up to 16-byte units (8-byte texels, 4x4 blocks).
`define TEX_LGSTRIDE_MAX    4
`define TEX_LGSTRIDE_BITS   3
// Registers of the texel decoder at the tcache response (VX_tex_decode) and of
// the wide filter (VX_tex_wide), per target (VX_config.toml).
`define TEX_DEC_STAGES      `VX_CFG_TEX_DEC_STAGES
`define TEX_WIDE_STAGES     `VX_CFG_TEX_WIDE_STAGES
`endif
// FPGA-only cuts (VX_config.toml VX_CFG_TEX_XCUTS; 0 on every ASIC flow).
`ifdef VX_CFG_TEX_XCUTS
`define TEX_XCUTS           `VX_CFG_TEX_XCUTS
`else
`define TEX_XCUTS           0
`endif
// TEX_XCUTS is a mask, one bit per group of cuts, so each can be measured alone:
//  1 the address and memory cuts: the tex_addr stage-1 hold register, the tex_mem
//    request register and the BC6H product register
//  2 the sampler's stage after the compare (pipe_regb)
//  4 the compare reference's fraction stored with the reference (req_reffx)
//  8 the tex_core request buffer ahead of the layer multiply (xin_buf)
// 16 the narrow hold RAM in distributed RAM
// 32 (with 8) the request buffer one entry deep instead of two
`define TEX_XCUT_ADDR_MEM   ((`TEX_XCUTS & 1) != 0)
`define TEX_XCUT_SB         ((`TEX_XCUTS & 2) != 0)
`define TEX_XCUT_FX         ((`TEX_XCUTS & 4) != 0)
`define TEX_XCUT_IN         ((`TEX_XCUTS & 8) != 0)
`define TEX_XCUT_HL         ((`TEX_XCUTS & 16) != 0)
`define TEX_XCUT_IN1        ((`TEX_XCUTS & 32) != 0)
`ifdef VX_CFG_EXT_TEX_FMT_ENABLE
// The pair buffer (filtered-B,A form): a four-channel wide sample's first op
// fetches and filters all four channels and keeps B,A; its PAIR op takes them
// with no fetch (VX_config.toml: VX_CFG_TEX_PAIR_BUF, VX_CFG_TEX_PAIR_ENTRIES).
`define TEX_PAIR_BUF        `VX_CFG_TEX_PAIR_BUF
`define TEX_PAIR_ENTRIES    `VX_CFG_TEX_PAIR_ENTRIES
`else
`define TEX_LGSTRIDE_MAX    2
`define TEX_LGSTRIDE_BITS   2
`endif

// The sampler's width (VX_CFG_TEX_FILTER_LANES, at most the request's lanes)
// and the mip-linear pairs in flight (VX_CFG_TEX_TRI_PAIRS); VX_tex_addr's
// lanes per canonical layer-offset product (VX_CFG_TEX_LOFF_GROUP). The 8-bit
// lerp reads VX_CFG_TEX_LERP_PREADD itself.
`define TEX_FILTER_LANES    `VX_CFG_TEX_FILTER_LANES
`define TEX_TRI_PAIRS       `VX_CFG_TEX_TRI_PAIRS
`define TEX_LOFF_GROUP      `VX_CFG_TEX_LOFF_GROUP

// Descriptor-mode TEX's slot count (VX_DBG_TEX_DESC_SLOTS overrides it for
// sensitivity runs).
`ifdef VX_DBG_TEX_DESC_SLOTS
`define TEX_DESC_SLOTS      `VX_DBG_TEX_DESC_SLOTS
`else
`define TEX_DESC_SLOTS      `VX_TEX_DESC_SLOTS
`endif

`define TEX_BLEND_FRAC      `VX_TEX_SUBPIXEL_BITS
`define TEX_BLEND_ONE       (2 ** `TEX_BLEND_FRAC)

`define TRACE_TEX_DCR(level, addr) \
    case (addr) \
        `VX_DCR_TEX_STAGE:  `TRACE(level, ("STAGE")) \
        `VX_DCR_TEX_ADDR:   `TRACE(level, ("ADDR")) \
        `VX_DCR_TEX_DIM: `TRACE(level, ("DIM")) \
        `VX_DCR_TEX_FORMAT: `TRACE(level, ("FORMAT")) \
        `VX_DCR_TEX_FILTER: `TRACE(level, ("FILTER")) \
        `VX_DCR_TEX_WRAP:   `TRACE(level, ("WRAP")) \
        `VX_DCR_TEX_BORDER: `TRACE(level, ("BORDER")) \
        `VX_DCR_TEX_LAYER_STRIDE: `TRACE(level, ("LAYER_STRIDE")) \
        //`VX_DCR_TEX_MIPOFF \
        default:            `TRACE(level, ("MIPOFF")) \
    endcase

`define TRACE_TEX_CSR(level, addr) \
    case (addr) \
        default: `TRACE(level, ("?")) \
    endcase

`define PERF_TEX_ADD(dst, src, dcount, scount) \
    `PERF_COUNTER_ADD_EX (dst, src, mem_reads,   `PERF_CTR_BITS, dcount, scount, (((scount + dcount - 1) / dcount) > 1)) \
    `PERF_COUNTER_ADD_EX (dst, src, mem_latency, `PERF_CTR_BITS, dcount, scount, (((scount + dcount - 1) / dcount) > 1)) \
    `PERF_COUNTER_ADD_EX (dst, src, stall_cycles,`PERF_CTR_BITS, dcount, scount, (((scount + dcount - 1) / dcount) > 1))

`endif // VX_TEX_DEFINE_VH
