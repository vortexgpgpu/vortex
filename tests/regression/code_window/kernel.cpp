#include <vx_spawn2.h>
#include "common.h"

// One store per thread: proves the image loaded at its link address executes.
__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
	auto dst_ptr = reinterpret_cast<uint32_t*>(arg->dst_addr);
	uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= arg->num_points) {
		return;
	}
	dst_ptr[idx] = CODE_WINDOW_MAGIC | idx;
}
