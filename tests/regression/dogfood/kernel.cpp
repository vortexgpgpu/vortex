#include <vx_spawn2.h>
#include <math.h>
#include "common.h"

typedef void (*PFN_Kernel)(kernel_arg_t* __UNIFORM__ arg);

inline float __ieee754_sqrtf (float x) {
  asm ("fsqrt.s %0, %1" : "=r" (x) : "r" (x));
  return x;
}

void kernel_iadd(kernel_arg_t* __UNIFORM__ arg) {
	size_t count  = arg->task_size;
	auto src0_ptr = (int32_t*)arg->src0_addr;
	auto src1_ptr = (int32_t*)arg->src1_addr;
	auto dst_ptr  = (int32_t*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		int32_t a = src0_ptr[offset+i];
		int32_t b = src1_ptr[offset+i];
		int32_t c = a + b;
		dst_ptr[offset+i] = c;
	}
}

void kernel_imul(kernel_arg_t* __UNIFORM__ arg) {
	size_t count  = arg->task_size;
	auto src0_ptr = (int32_t*)arg->src0_addr;
	auto src1_ptr = (int32_t*)arg->src1_addr;
	auto dst_ptr  = (int32_t*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		auto a = src0_ptr[offset+i];
		auto b = src1_ptr[offset+i];
		auto c = a * b;
		dst_ptr[offset+i] = c;
	}
}

void kernel_idiv(kernel_arg_t* __UNIFORM__ arg) {
	size_t count  = arg->task_size;
	auto src0_ptr = (int32_t*)arg->src0_addr;
	auto src1_ptr = (int32_t*)arg->src1_addr;
	auto dst_ptr  = (int32_t*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		auto a = src0_ptr[offset+i];
		auto b = src1_ptr[offset+i];
		auto c = a / b;
		dst_ptr[offset+i] = c;
	}
}

void kernel_idiv_mul(kernel_arg_t* __UNIFORM__ arg) {
	size_t count  = arg->task_size;
	auto src0_ptr = (int32_t*)arg->src0_addr;
	auto src1_ptr = (int32_t*)arg->src1_addr;
	auto dst_ptr  = (int32_t*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		auto a = src0_ptr[offset+i];
		auto b = src1_ptr[offset+i];
		auto c = a / b;
		auto d = a * b;
		auto e = c + d;
		dst_ptr[offset+i] = e;
	}
}

void kernel_fadd(kernel_arg_t* __UNIFORM__ arg) {
	size_t count  = arg->task_size;
	auto src0_ptr = (float*)arg->src0_addr;
	auto src1_ptr = (float*)arg->src1_addr;
	auto dst_ptr  = (float*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		float a = src0_ptr[offset+i];
		float b = src1_ptr[offset+i];
		float c = a + b;
		dst_ptr[offset+i] = c;
	}
}

void kernel_fsub(kernel_arg_t* __UNIFORM__ arg) {
	size_t count  = arg->task_size;
	auto src0_ptr = (float*)arg->src0_addr;
	auto src1_ptr = (float*)arg->src1_addr;
	auto dst_ptr  = (float*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		auto a = src0_ptr[offset+i];
		auto b = src1_ptr[offset+i];
		auto c = a - b;
		dst_ptr[offset+i] = c;
	}
}

void kernel_fmul(kernel_arg_t* __UNIFORM__ arg) {
	size_t count  = arg->task_size;
	auto src0_ptr = (float*)arg->src0_addr;
	auto src1_ptr = (float*)arg->src1_addr;
	auto dst_ptr  = (float*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		auto a = src0_ptr[offset+i];
		auto b = src1_ptr[offset+i];
		auto c = a * b;
		dst_ptr[offset+i] = c;
	}
}

void kernel_fmadd(kernel_arg_t* __UNIFORM__ arg) {
	size_t count  = arg->task_size;
	auto src0_ptr = (float*)arg->src0_addr;
	auto src1_ptr = (float*)arg->src1_addr;
	auto dst_ptr  = (float*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		auto a = src0_ptr[offset+i];
		auto b = src1_ptr[offset+i];
		auto c = a * b + b;
		dst_ptr[offset+i] = c;
	}
}

void kernel_fmsub(kernel_arg_t* __UNIFORM__ arg) {
	size_t count  = arg->task_size;
	auto src0_ptr = (float*)arg->src0_addr;
	auto src1_ptr = (float*)arg->src1_addr;
	auto dst_ptr  = (float*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		auto a = src0_ptr[offset+i];
		auto b = src1_ptr[offset+i];
		auto c = a * b - b;
		dst_ptr[offset+i] = c;
	}
}

void kernel_fnmadd(kernel_arg_t* __UNIFORM__ arg) {
	size_t count  = arg->task_size;
	auto src0_ptr = (float*)arg->src0_addr;
	auto src1_ptr = (float*)arg->src1_addr;
	auto dst_ptr  = (float*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		auto a = src0_ptr[offset+i];
		auto b = src1_ptr[offset+i];
		auto c =-a * b - b;
		dst_ptr[offset+i] = c;
	}
}

void kernel_fnmsub(kernel_arg_t* __UNIFORM__ arg) {
	size_t count  = arg->task_size;
	auto src0_ptr = (float*)arg->src0_addr;
	auto src1_ptr = (float*)arg->src1_addr;
	auto dst_ptr  = (float*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		auto a = src0_ptr[offset+i];
		auto b = src1_ptr[offset+i];
		auto c =-a * b + b;
		dst_ptr[offset+i] = c;
	}
}

void kernel_fnmadd_madd(kernel_arg_t* __UNIFORM__ arg) {
	size_t count  = arg->task_size;
	auto src0_ptr = (float*)arg->src0_addr;
	auto src1_ptr = (float*)arg->src1_addr;
	auto dst_ptr  = (float*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		auto a = src0_ptr[offset+i];
		auto b = src1_ptr[offset+i];
		auto c =-a * b - b;
		auto d = a * b + b;
		auto e = c + d;
		dst_ptr[offset+i] = e;
	}
}

void kernel_fdiv(kernel_arg_t* __UNIFORM__ arg) {
	size_t count  = arg->task_size;
	auto src0_ptr = (float*)arg->src0_addr;
	auto src1_ptr = (float*)arg->src1_addr;
	auto dst_ptr  = (float*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		auto a = src0_ptr[offset+i];
		auto b = src1_ptr[offset+i];
		auto c = a / b;
		dst_ptr[offset+i] = c;
	}
}

void kernel_fdiv2(kernel_arg_t* __UNIFORM__ arg) {
	size_t count = arg->task_size;
	auto src0_ptr = (float*)arg->src0_addr;
	auto src1_ptr = (float*)arg->src1_addr;
	auto dst_ptr  = (float*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		auto a = src0_ptr[offset+i];
		auto b = src1_ptr[offset+i];
		auto c = a / b;
		auto d = b / a;
		auto e = c + d;
		dst_ptr[offset+i] = e;
	}
}

void kernel_fsqrt(kernel_arg_t* __UNIFORM__ arg) {
	size_t count  = arg->task_size;
	auto src0_ptr = (float*)arg->src0_addr;
	auto src1_ptr = (float*)arg->src1_addr;
	auto dst_ptr  = (float*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		auto a = src0_ptr[offset+i];
		auto b = src1_ptr[offset+i];
		auto c = __ieee754_sqrtf(a * b);
		dst_ptr[offset+i] = c;
	}
}

void kernel_fdiv_special(kernel_arg_t* __UNIFORM__ arg) {
	size_t count  = arg->task_size;
	auto src0_ptr = (float*)arg->src0_addr;
	auto src1_ptr = (float*)arg->src1_addr;
	auto dst_ptr  = (float*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		auto a = src0_ptr[offset+i];
		auto b = src1_ptr[offset+i];
		auto c = __ieee754_sqrtf(a) / b;
		dst_ptr[offset+i] = c;
	}
}

#if __riscv_xlen == 64
// Zero the upper word of a single-precision register. Zfinx keeps singles
// sign-extended in the x registers and FP operations ignore the upper word.
inline float unbox_f32(float x) {
	float r;
	asm volatile ("slli %0, %1, 32\n srli %0, %0, 32" : "=r"(r) : "r"(x));
	return r;
}

// A single-precision result as its x register holds it: Zfinx sign-extends
// it from bit 31. Any other upper word turns the result into a NaN, which
// the host's check then reports.
inline float check_sext_f32(float x) {
	int64_t raw, ext;
	asm volatile ("mv %0, %2\n addiw %1, %2, 0" : "=&r"(raw), "=&r"(ext) : "r"(x));
	return (raw == ext) ? x : __builtin_nanf("");
}
#endif

// The Zfinx register contract of singles at XLEN 64. Six cases per element:
// sqrt, div and each FMA operand (a, b, c) take an input with a zeroed upper
// word once (the operation must ignore it), plus one case with every input
// sign-extended; every result must come back sign-extended. At XLEN 32 the
// cases are plain arithmetic.
void kernel_fp_nanbox(kernel_arg_t* __UNIFORM__ arg) {
	size_t count  = arg->task_size;
	auto src0_ptr = (float*)arg->src0_addr;
	auto src1_ptr = (float*)arg->src1_addr;
	auto dst_ptr  = (float*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		auto a = src0_ptr[offset+i];
		auto b = src1_ptr[offset+i];
		auto ua = a, ub = b;
	#if __riscv_xlen == 64
		ua = unbox_f32(a);
		ub = unbox_f32(b);
	#endif
		float c;
		switch ((offset + i) % 6) {
		case 0:  c = __ieee754_sqrtf(ua) / b; break;
		case 1:  c = __ieee754_sqrtf(a) / ub; break;
		case 2:  asm volatile ("fmadd.s %0, %1, %2, %3" : "=r"(c) : "r"(ua), "r"(b), "r"(b)); break;
		case 3:  asm volatile ("fmadd.s %0, %1, %2, %3" : "=r"(c) : "r"(a), "r"(ub), "r"(a)); break;
		case 4:  asm volatile ("fmadd.s %0, %1, %2, %3" : "=r"(c) : "r"(a), "r"(b), "r"(ub)); break;
		default: c = __ieee754_sqrtf(a) / b; break;
		}
	#if __riscv_xlen == 64
		c = check_sext_f32(c);
	#endif
		dst_ptr[offset+i] = c;
	}
}

void kernel_fflags_lanes(kernel_arg_t* __UNIFORM__ arg) {
	size_t count  = arg->task_size;
	auto src0_ptr = (float*)arg->src0_addr;
	auto src1_ptr = (float*)arg->src1_addr;
	auto dst_ptr  = (uint32_t*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	uint32_t num_threads = vx_num_threads();
	uint32_t lane = gid % num_threads;
	uint32_t wid  = gid / num_threads;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		auto a = src0_ptr[offset+i];
		auto b = src1_ptr[offset+i];
		// keep the operands live in the lanes the branch below masks off
		asm volatile ("" : "+r"(a), "+r"(b));
		if (!fflags_lane_masked(lane, i, num_threads)) {
			float c;
			uint32_t flags;
			if ((i + wid) & 1) {
				asm volatile ("csrwi fflags, 0\n fadd.s %0, %2, %3\n frflags %1" : "=&r"(c), "=&r"(flags) : "r"(a), "r"(b));
			} else {
				asm volatile ("csrwi fflags, 0\n fdiv.s %0, %2, %3\n frflags %1" : "=&r"(c), "=&r"(flags) : "r"(a), "r"(b));
			}
			dst_ptr[offset+i] = flags;
		}
	}
}

void kernel_ftoi(kernel_arg_t* __UNIFORM__ arg) {
	size_t count  = arg->task_size;
	auto src0_ptr = (float*)arg->src0_addr;
	auto src1_ptr = (float*)arg->src1_addr;
	auto dst_ptr  = (int32_t*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		auto a = src0_ptr[offset+i];
		auto b = src1_ptr[offset+i];
		auto c = a + b;
		auto d = (int32_t)c;
		dst_ptr[offset+i] = d;
	}
}

void kernel_ftou(kernel_arg_t* __UNIFORM__ arg) {
	size_t count  = arg->task_size;
	auto src0_ptr = (float*)arg->src0_addr;
	auto src1_ptr = (float*)arg->src1_addr;
	auto dst_ptr  = (uint32_t*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		auto a = src0_ptr[offset+i];
		auto b = src1_ptr[offset+i];
		auto c = a + b;
		auto d = (uint32_t)c;
		dst_ptr[offset+i] = d;
	}
}

void kernel_itof(kernel_arg_t* __UNIFORM__ arg) {
	size_t count  = arg->task_size;
	auto src0_ptr = (int32_t*)arg->src0_addr;
	auto src1_ptr = (int32_t*)arg->src1_addr;
	auto dst_ptr  = (float*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		auto a = src0_ptr[offset+i];
		auto b = src1_ptr[offset+i];
		auto c = a + b;
		auto d = (float)c;
		dst_ptr[offset+i] = d;
	}
}

void kernel_utof(kernel_arg_t* __UNIFORM__ arg) {
	size_t count  = arg->task_size;
	auto src0_ptr = (int32_t*)arg->src0_addr;
	auto src1_ptr = (int32_t*)arg->src1_addr;
	auto dst_ptr  = (float*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		auto a = src0_ptr[offset+i];
		auto b = src1_ptr[offset+i];
		auto c = a + b;
		auto d = (float)c;
		dst_ptr[offset+i] = d;
	}
}

inline float fclamp(float a, float b, float c) {
  return fmin(fmax(a, b), c);
}

void kernel_fclamp(kernel_arg_t* __UNIFORM__ arg) {
	size_t count = arg->task_size;
	auto src0_ptr = (float*)arg->src0_addr;
	auto src1_ptr = (float*)arg->src1_addr;
	auto dst_ptr  = (float*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		auto a = src0_ptr[offset+i];
		auto b = src1_ptr[offset+i];
		dst_ptr[offset+i] = fclamp(1.0f, a, b);
	}
}

inline int iclamp(int a, int b, int c) {
  return std::min(std::max(a, b), c);
}

void kernel_iclamp(kernel_arg_t* __UNIFORM__ arg) {
	size_t count = arg->task_size;
	auto src0_ptr = (int*)arg->src0_addr;
	auto src1_ptr = (int*)arg->src1_addr;
	auto dst_ptr  = (int*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		auto a = src0_ptr[offset+i];
		auto b = src1_ptr[offset+i];
		dst_ptr[offset+i] = iclamp(1, a, b);
	}
}

void kernel_trigo(kernel_arg_t* __UNIFORM__ arg) {
	size_t count = arg->task_size;
	auto src0_ptr = (float*)arg->src0_addr;
	auto src1_ptr = (float*)arg->src1_addr;
	auto dst_ptr  = (float*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;
	for (size_t i = 0; i < count; ++i) {
		size_t j = offset + i;
		auto a = src0_ptr[j];
		auto b = src1_ptr[j];
		auto c = a * b;
		if ((j % 4) == 0) {
			c = sinf(c);
		}
		dst_ptr[j] = c;
	}
}

void kernel_bar(kernel_arg_t* __UNIFORM__ arg) {
	uint32_t count = arg->task_size;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	uint32_t num_threads = vx_num_threads();

	auto src0_ptr = (uint32_t*)arg->src0_addr;
	auto dst_ptr  = (uint32_t*)arg->dst_addr;

	// the block's first warp fills every word of the block while the other
	// warps go straight to the barrier
	if (threadIdx.x < num_threads) {
		uint32_t offset = blockIdx.x * blockDim.x * count;
		for (uint32_t i = threadIdx.x, n = blockDim.x * count; i < n; i += num_threads) {
			dst_ptr[offset + i] = src0_ptr[offset + i];
		}
	}

	// memory fence
	vx_fence();

	// the block's barrier: its own id and warp count. The block holds the
	// warps the kernel's registers fit, which on a smaller register file are
	// fewer than the core's, and another block may share the core.
	__syncthreads();

	// update this task's words
	for (uint32_t i = 0; i < count; ++i) {
		dst_ptr[gid * count + i] += 1;
	}
}

void kernel_gbar(kernel_arg_t* __UNIFORM__ arg) {
	uint32_t count = arg->task_size;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	uint32_t num_cores = vx_num_cores();

	auto src0_ptr = (uint32_t*)arg->src0_addr;
	auto dst_ptr  = (uint32_t*)arg->dst_addr;

	// the first block fills every word of the grid while the other blocks,
	// one per core, go straight to the barrier
	if (blockIdx.x == 0) {
		for (uint32_t i = threadIdx.x, n = arg->num_tasks * count; i < n; i += blockDim.x) {
			dst_ptr[i] = src0_ptr[i];
		}
	}

	// memory fence
	vx_fence();

	// global barrier
	vx_barrier(0x80000000, num_cores);

	// update this task's words
	for (uint32_t i = 0; i < count; ++i) {
		dst_ptr[gid * count + i] += 1;
	}
}

void kernel_imul64(kernel_arg_t* __UNIFORM__ arg) {
	size_t count  = arg->task_size;
	auto src0_ptr = (uint32_t*)arg->src0_addr;
	auto src1_ptr = (uint32_t*)arg->src1_addr;
	auto dst_ptr  = (uint32_t*)arg->dst_addr;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto offset = gid * count;

	for (size_t i = 0; i < count; ++i) {
		dst_ptr[offset+i] = imul64_mix(src0_ptr[offset+i], src1_ptr[offset+i]);
	}
}

// A thread-local gives the image per-hart TLS blocks, so the launch prologue
// sets tp from VX_CSR_TLS_PTR.
static __thread uint32_t s_lane_probe;

// Each lane records what the launch prologue reads: its hart id and the ids it
// is formed from, VX_CSR_STACK_PTR, VX_CSR_TLS_PTR, tp and its thread-local.
void kernel_lane_csrs(kernel_arg_t* __UNIFORM__ arg) {
	uint32_t count = arg->task_size;
	if (count < LANE_CSRS_WORDS)
		return;
	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	auto rec = (uint32_t*)arg->dst_addr + gid * count;
	s_lane_probe = gid;
	uintptr_t tp;
	asm volatile ("mv %0, tp" : "=r"(tp));
	rec[0] = csr_read(VX_CSR_MHARTID);
	rec[1] = vx_core_id();
	rec[2] = vx_warp_id();
	rec[3] = vx_thread_id();
	const uint64_t words[] = {(uint64_t)csr_read(VX_CSR_STACK_PTR), (uint64_t)csr_read(VX_CSR_TLS_PTR), (uint64_t)tp,
	                          (uint64_t)(uintptr_t)&s_lane_probe};
	for (uint32_t i = 0; i < 4; ++i) {
		rec[4 + 2 * i] = (uint32_t)words[i];
		rec[5 + 2 * i] = (uint32_t)(words[i] >> 32);
	}
}

static const PFN_Kernel sc_tests[] = {
	kernel_iadd, kernel_imul, kernel_idiv, kernel_idiv_mul,
	kernel_fadd, kernel_fsub, kernel_fmul, kernel_fmadd,
	kernel_fmsub, kernel_fnmadd, kernel_fnmsub, kernel_fnmadd_madd,
	kernel_fdiv, kernel_fdiv2, kernel_fsqrt, kernel_ftoi,
	kernel_ftou, kernel_itof, kernel_utof, kernel_fclamp,
	kernel_iclamp, kernel_trigo, kernel_bar, kernel_gbar,
	kernel_imul64,
	kernel_fdiv_special, kernel_fp_nanbox, kernel_fflags_lanes,
	kernel_lane_csrs,
};

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
	sc_tests[arg->testid](arg);
}