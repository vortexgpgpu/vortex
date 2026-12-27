#include <vx_spawn2.h>
#include <vx_graphics.h>
#include "common.h"

using namespace vortex::graphics;

// One thread per output pixel. Maps (gx, gy) to (u, v) in fixed-point texture
// coords and issues a vx_tex sample: u/v/lod ride registers, the texel comes back
// in rd. TEX takes its operands in registers.
static inline uint32_t tex_sample(uint32_t fu, uint32_t fv, uint32_t lod) {
    return vx_tex(0, fu, fv, lod);
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
    uint32_t gx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= arg->dst_width || gy >= arg->dst_height) return;

    // Pixel center in fixed-point u/v space:
    //   fu = deltaX/2 + deltaX * gx
    //   fv = deltaY/2 + deltaY * gy
    uint32_t fu = (arg->deltaX >> 1) + arg->deltaX * gx;
    uint32_t fv = (arg->deltaY >> 1) + arg->deltaY * gy;

    uint32_t color;
    if (arg->use_trilinear) {
        uint32_t lod0 = arg->lod;
        uint32_t lod1 = (lod0 + 1 < (uint32_t)VX_TEX_LOD_MAX) ? (lod0 + 1) : (uint32_t)VX_TEX_LOD_MAX;
        uint32_t t0 = tex_sample(fu, fv, lod0);
        uint32_t t1 = tex_sample(fu, fv, lod1);
        // Per-channel lerp by frac/256 between two LODs (manual unpack/pack).
        uint32_t frac = arg->frac & 0xff;
        uint32_t inv  = 256 - frac;
        uint32_t r = ((t0 & 0xff) * inv + (t1 & 0xff) * frac) >> 8;
        uint32_t g = (((t0 >> 8) & 0xff) * inv + ((t1 >> 8) & 0xff) * frac) >> 8;
        uint32_t b = (((t0 >> 16) & 0xff) * inv + ((t1 >> 16) & 0xff) * frac) >> 8;
        uint32_t a = (((t0 >> 24) & 0xff) * inv + ((t1 >> 24) & 0xff) * frac) >> 8;
        color = (a << 24) | (b << 16) | (g << 8) | r;
    } else {
        color = tex_sample(fu, fv, arg->lod);
    }

    auto dst_row = reinterpret_cast<uint32_t*>(arg->dst_addr + gy * arg->dst_pitch);
    dst_row[gx] = color;
}

// A span wider than the texture, so the outer margin of the destination leaves
// [0,1) on both axes. A separate entry rather than a flag: the shader above is
// what the perf baseline pins, down to the instruction.
__kernel void kernel_main_border(kernel_arg_t* __UNIFORM__ arg) {
    uint32_t gx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= arg->dst_width || gy >= arg->dst_height) return;

    uint32_t fu = (uint32_t)(arg->uv_bias + arg->uv_delta * (int32_t)gx);
    uint32_t fv = (uint32_t)(arg->uv_bias + arg->uv_delta * (int32_t)gy);

    uint32_t color = tex_sample(fu, fv, arg->lod);

    auto dst_row = reinterpret_cast<uint32_t*>(arg->dst_addr + gy * arg->dst_pitch);
    dst_row[gx] = color;
}

// Per-lane state in the lod operand: a layer, a tap (bilinear or point) and a
// two-level blend that differ pixel to pixel, against a stage whose FILTER is
// point, so only the operand can produce them.
__kernel void kernel_main_lanes(kernel_arg_t* __UNIFORM__ arg) {
    uint32_t gx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= arg->dst_width || gy >= arg->dst_height) {
        return;
    }
    uint32_t fu = (uint32_t)(arg->uv_bias + arg->uv_delta * (int32_t)gx);
    uint32_t fv = (uint32_t)(arg->uv_bias + arg->uv_delta * (int32_t)gy);
    uint32_t op = lanes_tex_op(gx, gy, arg->lod);
    uint32_t color = vx_tex(0, fu, fv, op);
    auto dst_row = reinterpret_cast<uint32_t*>(arg->dst_addr + gy * arg->dst_pitch);
    dst_row[gx] = color;
}

// Depth compare in the unit: each pixel's own layer, tap filter and reference
// (cmp_layer/cmp_bilinear/cmp_ref_bits), its PCF result written as an f32.
__kernel void kernel_main_fmt(kernel_arg_t* __UNIFORM__ arg) {
    uint32_t gx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= arg->dst_width || gy >= arg->dst_height) {
        return;
    }
    uint32_t fu = (uint32_t)(arg->uv_bias + arg->uv_delta * (int32_t)gx);
    uint32_t fv = (uint32_t)(arg->uv_bias + arg->uv_delta * (int32_t)gy);
    uint32_t color = vx_tex(0, fu, fv, fmt_tex_op(gx, gy, arg->fmt_mix));
    auto dst_row = reinterpret_cast<uint32_t*>(arg->dst_addr + gy * arg->dst_pitch);
    dst_row[gx] = color;
}

// -F with a wide format: both channel pairs of each pixel's sample (the op,
// then its VX_TEX_ARG_PAIR twin), two words a pixel.
__kernel void kernel_main_fmtw(kernel_arg_t* __UNIFORM__ arg) {
    uint32_t gx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= arg->dst_width || gy >= arg->dst_height) {
        return;
    }
    uint32_t fu = (uint32_t)(arg->uv_bias + arg->uv_delta * (int32_t)gx);
    uint32_t fv = (uint32_t)(arg->uv_bias + arg->uv_delta * (int32_t)gy);
    uint32_t op = fmt_tex_op(gx, gy, arg->fmt_mix);
    uint32_t rg = vx_tex(0, fu, fv, op);
    uint32_t ba = vx_tex(0, fu, fv, op | (1u << VX_TEX_ARG_PAIR));
    auto dst_row = reinterpret_cast<uint32_t*>(arg->dst_addr + gy * arg->dst_pitch);
    dst_row[2 * gx] = rg;
    dst_row[2 * gx + 1] = ba;
}

__kernel void kernel_main_cmp(kernel_arg_t* __UNIFORM__ arg) {
    uint32_t gx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= arg->dst_width || gy >= arg->dst_height) {
        return;
    }
    int32_t fu = arg->uv_bias + arg->uv_delta * (int32_t)gx;
    int32_t fv = arg->uv_bias + arg->uv_delta * (int32_t)gy;
    unsigned u, v;
    vx_tex_cmp_uv(fu, fv, cmp_layer(gx, gy), 0, true, cmp_bilinear(gx, gy), &u, &v);
    auto dst_row = reinterpret_cast<uint32_t*>(arg->dst_addr + gy * arg->dst_pitch);
    dst_row[gx] = vx_tex_cmp(0, u, v, cmp_ref_bits(gx, gy));
}

// textureGather in the unit: the chosen channel of the bilinear footprint's four
// taps at the base level, packed in GL gather order, written as the pixel.
// -X: the TEX-bound benchmark. Sixteen independent trilinear samples per thread,
// issued back to back (their results are combined only at the end, so a warp
// keeps sixteen requests in flight), with the B,A op of a four-channel wide format
// right after each when bench_pair is set (the driver's order); the XOR of the texels is stored so none is
// dead. The unit sees the format extension's request stream with almost no ALU
// work between requests.
#define BENCH_TEX(k) vx_tex(0, fu + (uint32_t)(k * arg->bench_step), fv + (uint32_t)(k * 3 * arg->bench_step), op)
#define BENCH_PAIR(k) vx_tex(0, fu + (uint32_t)(k * arg->bench_step), fv + (uint32_t)(k * 3 * arg->bench_step), op | (1u << VX_TEX_ARG_PAIR))
__kernel void kernel_main_bench(kernel_arg_t* __UNIFORM__ arg) {
    uint32_t gx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= arg->dst_width || gy >= arg->dst_height) {
        return;
    }
    const uint32_t fu = (arg->deltaX >> 1) + arg->deltaX * gx;
    const uint32_t fv = (arg->deltaY >> 1) + arg->deltaY * gy;
    const uint32_t op = arg->lod;
    uint32_t acc;
    if (arg->bench_pair) {
        // as the driver issues a four-channel wide sample: R,G then B,A
        uint32_t r0 = BENCH_TEX(0), p0 = BENCH_PAIR(0), r1 = BENCH_TEX(1), p1 = BENCH_PAIR(1);
        uint32_t r2 = BENCH_TEX(2), p2 = BENCH_PAIR(2), r3 = BENCH_TEX(3), p3 = BENCH_PAIR(3);
        uint32_t r4 = BENCH_TEX(4), p4 = BENCH_PAIR(4), r5 = BENCH_TEX(5), p5 = BENCH_PAIR(5);
        uint32_t r6 = BENCH_TEX(6), p6 = BENCH_PAIR(6), r7 = BENCH_TEX(7), p7 = BENCH_PAIR(7);
        uint32_t r8 = BENCH_TEX(8), p8 = BENCH_PAIR(8), r9 = BENCH_TEX(9), p9 = BENCH_PAIR(9);
        uint32_t ra = BENCH_TEX(10), pa = BENCH_PAIR(10), rb = BENCH_TEX(11), pb = BENCH_PAIR(11);
        uint32_t rc = BENCH_TEX(12), pc = BENCH_PAIR(12), rd = BENCH_TEX(13), pd = BENCH_PAIR(13);
        uint32_t re = BENCH_TEX(14), pe = BENCH_PAIR(14), rf = BENCH_TEX(15), pf = BENCH_PAIR(15);
        acc = r0 ^ r1 ^ r2 ^ r3 ^ r4 ^ r5 ^ r6 ^ r7 ^ r8 ^ r9 ^ ra ^ rb ^ rc ^ rd ^ re ^ rf
            ^ p0 ^ p1 ^ p2 ^ p3 ^ p4 ^ p5 ^ p6 ^ p7 ^ p8 ^ p9 ^ pa ^ pb ^ pc ^ pd ^ pe ^ pf;
    } else {
        uint32_t r0 = BENCH_TEX(0), r1 = BENCH_TEX(1), r2 = BENCH_TEX(2), r3 = BENCH_TEX(3);
        uint32_t r4 = BENCH_TEX(4), r5 = BENCH_TEX(5), r6 = BENCH_TEX(6), r7 = BENCH_TEX(7);
        uint32_t r8 = BENCH_TEX(8), r9 = BENCH_TEX(9), ra = BENCH_TEX(10), rb = BENCH_TEX(11);
        uint32_t rc = BENCH_TEX(12), rd = BENCH_TEX(13), re = BENCH_TEX(14), rf = BENCH_TEX(15);
        acc = r0 ^ r1 ^ r2 ^ r3 ^ r4 ^ r5 ^ r6 ^ r7 ^ r8 ^ r9 ^ ra ^ rb ^ rc ^ rd ^ re ^ rf;
    }
    auto dst_row = reinterpret_cast<uint32_t*>(arg->dst_addr + gy * arg->dst_pitch);
    dst_row[gx] = acc;
}

__kernel void kernel_main_bench_tight(kernel_arg_t* __UNIFORM__ arg) {
    uint32_t gx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= arg->dst_width || gy >= arg->dst_height) {
        return;
    }
    const uint32_t fu = (arg->deltaX >> 1) + arg->deltaX * gx;
    const uint32_t fv = (arg->deltaY >> 1) + arg->deltaY * gy;
    const uint32_t op = arg->lod;
    const uint32_t pop = op | (1u << VX_TEX_ARG_PAIR);
    uint32_t acc = 0;
    if (arg->bench_pair) {
        for (int k = 0; k < 16; ++k) {
            acc ^= vx_tex(0, fu, fv, op);
            acc ^= vx_tex(0, fu, fv, pop);
        }
    } else {
        for (int k = 0; k < 16; ++k) {
            acc ^= vx_tex(0, fu, fv, op);
        }
    }
    auto dst_row = reinterpret_cast<uint32_t*>(arg->dst_addr + gy * arg->dst_pitch);
    dst_row[gx] = acc;
}

__kernel void kernel_main_gather(kernel_arg_t* __UNIFORM__ arg) {
    uint32_t gx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= arg->dst_width || gy >= arg->dst_height) {
        return;
    }
    uint32_t fu = (uint32_t)(arg->uv_bias + arg->uv_delta * (int32_t)gx);
    uint32_t fv = (uint32_t)(arg->uv_bias + arg->uv_delta * (int32_t)gy);
    uint32_t op = (1u << VX_TEX_ARG_GATHER) | (arg->gather_comp << VX_TEX_ARG_GATHER_COMP);
    uint32_t color = vx_tex(0, fu, fv, op);
    auto dst_row = reinterpret_cast<uint32_t*>(arg->dst_addr + gy * arg->dst_pitch);
    dst_row[gx] = color;
}

// -z with -Z: the same compare issued with funct2 = 2 (stage 0, descriptor
// select). On a device with descriptor-mode compare (VX_ISA_EXT_TEX_DESC_CMP)
// the host passes the depth texture's descriptor in cmp_desc and the compare
// samples it, with the descriptor's compare function; without it cmp_desc is 0
// and the compare samples stage 0, bit 1 unread.
__kernel void kernel_main_cmp_f2(kernel_arg_t* __UNIFORM__ arg) {
    uint32_t gx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= arg->dst_width || gy >= arg->dst_height) {
        return;
    }
    int32_t fu = arg->uv_bias + arg->uv_delta * (int32_t)gx;
    int32_t fv = arg->uv_bias + arg->uv_delta * (int32_t)gy;
    unsigned u, v;
    vx_tex_cmp_uv(fu, fv, cmp_layer(gx, gy), 0, true, cmp_bilinear(gx, gy), &u, &v);
    if (arg->cmp_desc) {
        __asm__ volatile ("csrw %0, %1" :: "i"(VX_CSR_TEX_DESC), "r"((uintptr_t)arg->cmp_desc));
    }
    auto dst_row = reinterpret_cast<uint32_t*>(arg->dst_addr + gy * arg->dst_pitch);
    dst_row[gx] = vx_tex_cmp(2, u, v, cmp_ref_bits(gx, gy));
}
