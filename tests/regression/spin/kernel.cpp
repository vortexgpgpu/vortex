#include <vx_spawn2.h>
#include "common.h"

// Livelocks on purpose: every thread spins forever. Used by the reset
// acceptance test to prove a hung kernel is recoverable by the next
// open's reset, without JTAG or a reboot. Given a buffer (dst_addr), it
// stores a marker there and returns instead (spin -r, on the reopened device).
__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
	if (arg->dst_addr != 0) {
		*reinterpret_cast<volatile uint32_t*>(arg->dst_addr) = 0x5a17c0deu;
		return;
	}
	volatile uint32_t beat = 0;
	for (;;) {
		beat = beat + 1;
	}
}
