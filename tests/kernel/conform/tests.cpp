#include <VX_types.h>
#include "tests.h"
#include <stdio.h>
#include <algorithm>
#include <vx_intrinsics.h>
#include <vx_print.h>
#include <vx_spawn.h>

int __attribute__((noinline)) check_error(const int* __UNIFORM__  buffer, int __UNIFORM__  offset, int __UNIFORM__  size) {
	int errors = 0;
	for (int i = offset; i < size; i++)	{
		int value = buffer[i];
		int ref_value = 65 + i;
		if (value == ref_value)	{
		} else {
			PRINTF("*** error: [%d] 0x%x, expected 0x%x\n", i, value, ref_value);
			++errors;
		}
	}
	return errors;
}

int __attribute__((noinline)) make_select_tmask(int tid) {
	return (1 << tid);
}

int __attribute__((noinline)) make_full_tmask(int num_threads) {
	return (1 << num_threads) - 1;
}

///////////////////////////////////////////////////////////////////////////////

#define GLOBAL_MEM_SZ 8
int global_buffer[GLOBAL_MEM_SZ];

int test_global_memory() {
	PRINTF("Global Memory Test\n");

	for (int i = 0; i < GLOBAL_MEM_SZ; i++) {
		global_buffer[i] = 65 + i;
	}

	return check_error(global_buffer, 0, GLOBAL_MEM_SZ);
}

///////////////////////////////////////////////////////////////////////////////

volatile int* lmem_addr = (int*)VX_MEM_LMEM_BASE_ADDR;

int lmem_buffer[8];

void __attribute__((noinline)) do_lmem_wr() {
	unsigned tid = vx_thread_id();
	lmem_addr[tid] = 65 + tid;
	int x = lmem_addr[tid];
	lmem_addr[tid] = x;
}

void __attribute__((noinline)) do_lmem_rd() {
	unsigned tid = vx_thread_id();
	lmem_buffer[tid] = lmem_addr[tid];
}

int test_local_memory() {
	PRINTF("Local Memory Test\n");

	int num_threads = std::min(vx_num_threads(), 8);
	int tmask = make_full_tmask(num_threads);
	vx_tmc(tmask);
	do_lmem_wr();
	do_lmem_rd();
	vx_tmc_one();

	return check_error(lmem_buffer, 0, num_threads);
}

///////////////////////////////////////////////////////////////////////////////

int tmc_buffer[8];

void __attribute__((noinline)) do_tmc() {
	unsigned tid = vx_thread_id();
	tmc_buffer[tid] = 65 + tid;
}

int test_tmc() {
	PRINTF("TMC Test\n");

	int num_threads = std::min(vx_num_threads(), 8);
	int tmask = make_full_tmask(num_threads);
	vx_tmc(tmask);
	do_tmc();
	vx_tmc_one();

	return check_error(tmc_buffer, 0, num_threads);
}

///////////////////////////////////////////////////////////////////////////////

int pred_buffer[8];

void __attribute__((noinline)) do_pred() {
	unsigned tid = vx_thread_id();
	vx_pred((tid == 0), 1);
	pred_buffer[tid] = 65;
}

int test_pred() {
	PRINTF("PRED Test\n");
	int num_threads = std::min(vx_num_threads(), 8);
	int tmask = make_full_tmask(num_threads);

	for (int i = 1; i < num_threads; i++) {
		pred_buffer[i] = 65 + i;
	}

	vx_tmc(tmask);
	do_pred();
	vx_tmc_one();

	return check_error(pred_buffer, 0, num_threads);
}

///////////////////////////////////////////////////////////////////////////////

int wspawn_buffer[8];

void wspawn_kernel() {
	unsigned wid = vx_warp_id();
	wspawn_buffer[wid] = 65 + wid;
	vx_tmc(0 == wid);
}

int wspawn_all_buffer[8];

void wspawn_all_kernel() {
	unsigned wid = vx_warp_id();
	if (wid < 8) {
		wspawn_all_buffer[wid] = 65 + wid;
	}
	vx_tmc(0 == wid);
}

int test_wsapwn() {
	PRINTF("Wspawn Test\n");
	int num_warps = std::min(vx_num_warps(), 8);
	vx_wspawn(num_warps, wspawn_kernel);
	wspawn_kernel();
	int errors = check_error(wspawn_buffer, 0, num_warps);

	// A count above the warp count spawns every warp.
	vx_wspawn(1 << 16, wspawn_all_kernel);
	wspawn_all_kernel();
	errors += check_error(wspawn_all_buffer, 0, num_warps);

	return errors;
}

///////////////////////////////////////////////////////////////////////////////

int split_exit_buffer[8];

void __attribute__((noinline)) do_split_exit() {
	unsigned wid = vx_warp_id();
	int depth = vx_split(vx_thread_id() & 1);
	split_exit_buffer[wid] = 65 + wid + depth;
	vx_tmc_zero(); // retires with the split's entry on the divergence stack
}

void split_exit_kernel() {
	vx_tmc(-1);
	do_split_exit();
}

int test_split_exit() {
	PRINTF("Split Exit Test\n");
	int num_warps = std::min(vx_num_warps(), 8);
	// The second spawn reuses the warps of the first: their first split must
	// find an empty divergence stack again.
	vx_wspawn(num_warps, split_exit_kernel);
	vx_wspawn(num_warps, split_exit_kernel);
	vx_wspawn(1, nullptr); // resumes once the spawned warps have exited
	return check_error(split_exit_buffer, 1, num_warps);
}

///////////////////////////////////////////////////////////////////////////////

int dvg_buffer[4];

void __attribute__((noinline)) do_divergence() {
	int tid = vx_thread_id();
	int cond1 = tid < 2;
	int sp1 = vx_split(cond1);
	if (cond1) {
		{
			int cond2 = tid < 1;
			int sp2 = vx_split(cond2);
			if (cond2) {
				dvg_buffer[tid] = 65; // A
			} else {
				dvg_buffer[tid] = 66; // B
			}
			vx_join(sp2);
		}
		{
			int cond3 = tid < 0;
			int sp3 = vx_split(cond3);
			if (cond3) {
				dvg_buffer[tid] = 67; // C
			}
			vx_join(sp3);
		}
	} else {
		{
			int cond2 = tid < 3;
			int sp2 = vx_split(cond2);
			if (cond2) {
				dvg_buffer[tid] = 67; // C
			} else {
				dvg_buffer[tid] = 68; // D
			}
			vx_join(sp2);
		}
	}
	vx_join(sp1);
}

int test_divergence() {
	PRINTF("Control Divergence Test\n");

	int num_threads = std::min(vx_num_threads(), 4);
	int tmask = make_full_tmask(num_threads);
	vx_tmc(tmask);
	do_divergence();
	vx_tmc_one();

	return check_error(dvg_buffer, 0, num_threads);
}

///////////////////////////////////////////////////////////////////////////////

#define ST_BUF_SZ 8
typedef struct {
	int * src;
	int * dst;
} st_args_t;

int st_buffer_src[ST_BUF_SZ];
int st_buffer_dst[ST_BUF_SZ];

void st_kernel(const st_args_t * __UNIFORM__ arg) {
  arg->dst[blockIdx.x] = arg->src[blockIdx.x];
}

int test_spawn_tasks() {
	PRINTF("SpawnTasks Test\n");

	st_args_t arg;
	arg.src = st_buffer_src;
	arg.dst = st_buffer_dst;

	for (int i = 0; i < ST_BUF_SZ; i++) {
		st_buffer_src[i] = 65 + i;
	}

	uint32_t num_tasks(ST_BUF_SZ);
	vx_spawn_threads(1, &num_tasks, nullptr, (vx_kernel_func_cb)st_kernel, &arg);

	return check_error(st_buffer_dst, 0, ST_BUF_SZ);
}

///////////////////////////////////////////////////////////////////////////////

typedef struct {
	int * buf;
} sr_args_t;

int sr_buffer[8];

void sr_kernel(const sr_args_t * arg) {
	int tid = vx_thread_id();
  	arg->buf[tid] = 65 + tid;
}

void __attribute__((noinline)) do_serial() {
	sr_args_t arg;
	arg.buf = sr_buffer;
	vx_serial((vx_serial_cb)sr_kernel, &arg);
}

int test_serial() {
	PRINTF("Serial Test\n");
	int num_threads = std::min(vx_num_threads(), 8);
	int tmask = make_full_tmask(num_threads);
	vx_tmc(tmask);
	do_serial();
	vx_tmc_one();

	return check_error(sr_buffer, 0, num_threads);
}

///////////////////////////////////////////////////////////////////////////////

int barrier_buffer[8];
volatile int barrier_ctr;
volatile int barrier_stall;

void barrier_kernel() {
	unsigned wid = vx_warp_id();
	for (unsigned i = 0; i <= (wid * 256); ++i) {
		++barrier_stall;
	}
	barrier_buffer[wid] = 65 + wid;
	vx_barrier(0, barrier_ctr);
	vx_tmc(0 == wid);
}

int test_barrier() {
	PRINTF("Barrier Test\n");
	int num_warps = std::min(vx_num_warps(), 8);
	barrier_ctr = num_warps;
	barrier_stall = 0;
	vx_wspawn(num_warps, barrier_kernel);
	barrier_kernel();
	return check_error(barrier_buffer, 0, num_warps);
}

///////////////////////////////////////////////////////////////////////////////

int tls_buffer[8];
__thread int tls_var;

__attribute__((noinline)) void print_tls_var() {
	unsigned wid = vx_warp_id();
	tls_buffer[wid] = 65 + tls_var;
}

void tls_kernel() {
	unsigned wid = vx_warp_id();
	tls_var = wid;
	print_tls_var();
	vx_tmc(0 == wid);
}

int test_tls() {
	PRINTF("TLS Test\n");
	int num_warps = std::min(vx_num_warps(), 8);
	vx_wspawn(num_warps, tls_kernel);
	tls_kernel();
	return check_error(tls_buffer, 0, num_warps);
}

///////////////////////////////////////////////////////////////////////////////

#define VOTE_GROUP_SZ 4
int vote_buffer[VOTE_GROUP_SZ];

void __attribute__((noinline)) do_vote() {
	int num_threads = std::min(vx_num_threads(), VOTE_GROUP_SZ);
	int tmask = make_full_tmask(num_threads);
	int tid = vx_thread_id();

	// test predicate
	int predicate1 = (tid != -1);
	int predicate2 = (tid < 2);

	// Execute vote instructions
	int vote1_all = vx_vote_all(predicate1);
	int vote1_any = vx_vote_any(predicate1);
	int vote1_uni = vx_vote_uni(predicate1);
	int vote1_ballot = vx_vote_ballot(predicate1);
	int vote2_all = vx_vote_all(predicate2);
	int vote2_any = vx_vote_any(predicate2);
	int vote2_uni = vx_vote_uni(predicate2);
	int vote2_ballot = vx_vote_ballot(predicate2);

	// evaluate
	bool check_all = (vote1_all == 1) && (vote2_all == 0);
	bool check_any = (vote1_any == 1) && (vote2_any == 1);
	bool check_uni = (vote1_uni == 1) && (vote2_uni == 0);
	bool check_ballot = (vote1_ballot == tmask)
	                 && (vote2_ballot == (tmask & 0b11));
	int passed = (check_all && check_any && check_uni && check_ballot);

	// report per-thread result
	vote_buffer[tid] = passed ? (65 + tid) : 0;
}

int test_vote() {
	PRINTF("Vote Test\n");
	int num_threads = std::min(vx_num_threads(), VOTE_GROUP_SZ);
	int tmask = make_full_tmask(num_threads);
	vx_tmc(tmask); // active all threads
	do_vote();
  vx_tmc_one(); // back to thread0
	return check_error(vote_buffer, 0, num_threads);
}

///////////////////////////////////////////////////////////////////////////////

#define SHFL_GROUP_SZ 4
int shfl_buffer[SHFL_GROUP_SZ];

void __attribute__((noinline)) do_shfl() {
	int num_threads = std::min(vx_num_threads(), VOTE_GROUP_SZ);
	int tid = vx_thread_id();
	int value = 65 + tid;

	// compute exactly what each shuffle *should* have returned:
	int exp_up   = (tid >= 1) ? (65 + tid - 1) : value;
	int exp_down = (tid < num_threads - 1) ? (65 + tid + 1) : value;
	int exp_bfly = ((tid ^ 1) < num_threads) ? (65 + (tid ^ 1)) : value;
	int exp_idx  = (num_threads > 1) ? (65+1) : value;

	// Use single subgroup of all threads
  int subgroup_mask = 0;
  int subgroup_clamp = num_threads - 1;

	// lane test for each of the four shuffle ops:
	int v_up   = vx_shfl_up(value,   1, subgroup_clamp, subgroup_mask);
	int v_down = vx_shfl_down(value, 1, subgroup_clamp, subgroup_mask);
	int v_bfly = vx_shfl_bfly(value, 1, subgroup_clamp, subgroup_mask);
	int v_idx  = vx_shfl_idx(value,  1, subgroup_clamp, subgroup_mask);

  // pass only if *all* four match their expected result:
  int passed = (v_up == exp_up)
            && (v_down == exp_down)
            && (v_bfly == exp_bfly)
            && (v_idx  == exp_idx);

	// report per-thread result
	shfl_buffer[tid] = passed ? (65 + tid) : 0;
}

int test_shfl() {
	PRINTF("Shuffle Test\n");
	int num_threads = std::min(vx_num_threads(), SHFL_GROUP_SZ);
	int tmask = make_full_tmask(num_threads);
	vx_tmc(tmask); // active all threads
	do_shfl();
  vx_tmc_one(); // back to thread0
	return check_error(shfl_buffer, 0, num_threads);
}

///////////////////////////////////////////////////////////////////////////////

#define QSHFL_GROUP_SZ 4
int qshfl_buffer[QSHFL_GROUP_SZ];

// Every lane's XOR-1 partner is inactive here, so the segment-scoped shuffle
// must fall back to the reader's own value rather than read a masked lane's
// stale register.
void __attribute__((noinline)) do_qshfl_masked() {
	int tid = vx_thread_id();
	int value = 65 + tid;
	int v_bfly = vx_shfl_bfly(value, 1, VX_QUAD_CVAL, VX_QUAD_MASK);
	qshfl_buffer[tid] = (v_bfly == value) ? (65 + tid) : 0;
}

// With the whole quad active, the same shuffle reads the neighbour.
void __attribute__((noinline)) do_qshfl_full() {
	int tid = vx_thread_id();
	int value = 65 + tid;
	int v_bfly = vx_shfl_bfly(value, 1, VX_QUAD_CVAL, VX_QUAD_MASK);
	int v_bfly2 = vx_shfl_bfly(value, 2, VX_QUAD_CVAL, VX_QUAD_MASK);
	int passed = (v_bfly == (65 + (tid ^ 1))) && (v_bfly2 == (65 + (tid ^ 2)));
	qshfl_buffer[tid] = passed ? (65 + tid) : 0;
}

int test_qshfl() {
	PRINTF("Quad Shuffle Test\n");
	if (vx_num_threads() < QSHFL_GROUP_SZ) {
		return 0; // a quad does not fit in this warp
	}

	// masked-source-lane rule: activate lanes 0 and 2 only, so each active
	// lane's partner is masked. The inactive lanes' slots are pre-seeded so the
	// shared checker only sees what the active lanes wrote.
	for (int i = 0; i < QSHFL_GROUP_SZ; ++i) {
		qshfl_buffer[i] = 65 + i;
	}
	vx_tmc(0x5);
	do_qshfl_masked();
	vx_tmc_one();
	int errors = check_error(qshfl_buffer, 0, QSHFL_GROUP_SZ);

	// whole quad active: the shuffle reads its neighbours
	vx_tmc(make_full_tmask(QSHFL_GROUP_SZ));
	do_qshfl_full();
	vx_tmc_one();
	errors += check_error(qshfl_buffer, 0, QSHFL_GROUP_SZ);

	return errors;
}

///////////////////////////////////////////////////////////////////////////////

#define JALR_PASS_VALUE 0x13579bdf

uint32_t __attribute__((noinline)) do_jalr_misaligned() {
	uint32_t value = 0;
	asm volatile(
		// x1 is prepared so that the misaligned decode path can immediately
		// execute a valid JALR to label 3 and produce a deterministic failure
		// value instead of aborting in the decoder.
		"la x1, 3f\n"
		// 1744 matches the immediate embedded in the overlapped misaligned
		// instruction below: jalr x0, -1744(x1).
		"addi x1, x1, 1744\n"
		"la t0, 1f\n"
		// Add 1 on purpose. A correct JALR implementation must clear bit 0 and
		// land at 1f. An incorrect implementation enters at 1f + 1 instead.
		"addi t0, t0, 1\n"
		"jalr x0, t0, 0\n"
		".balign 4\n"
		"1:\n"
		// 0x00806713 is a hand-picked overlapped instruction word:
		// - from the aligned entry at 1f it decodes as: ori x14, x0, 8
		// - from the misaligned entry at 1f + 1 it decodes as:
		//   jalr x0, -1744(x1)
		// That lets both fixed and unfixed builds decode valid instructions
		// while still producing different results.
		".4byte 0x00806713\n"
		// next aligned instruction after the pass-path overlap word
		".4byte 0x00000093\n"
		"j 4f\n"
		"3:\n"
		// fail signature: JALR did not clear bit 0
		"li %[value], 0x2468ace0\n"
		"j 5f\n"
		"4:\n"
		// pass signature: JALR correctly cleared bit 0
		"li %[value], 0x13579bdf\n"
		"5:\n"
		: [value] "=r" (value)
		:
		: "x1", "t0", "x14");
	return value;
}

int test_jalr() {
	PRINTF("JALR Test\n");
	vx_tmc_one();
	uint32_t value = do_jalr_misaligned();
	if (value != JALR_PASS_VALUE) {
		PRINTF("*** error: jalr value=0x%x, expected=0x%x\n", value, JALR_PASS_VALUE);
		return 1;
	}
	return 0;
}

///////////////////////////////////////////////////////////////////////////////

void __attribute__((noinline)) do_feq_x0_scoreboard() {
	asm volatile(
		"fsgnj.s f24, f0, f0\n"
		"fsgnj.s f1, f0, f0\n"
		"feq.s x0, f24, f1\n"
		:
		:
		: "memory");
}

int test_feq_x0_scoreboard() {
	PRINTF("FEQ x0 Scoreboard Test\n");
	int num_threads = std::min(vx_num_threads(), 4);
	int tmask = make_full_tmask(num_threads);
	vx_tmc(tmask);
	do_feq_x0_scoreboard();
	vx_tmc_one();
	return 0;
}

///////////////////////////////////////////////////////////////////////////////

int test_reserved_funct7() {
	PRINTF("Reserved funct7 Test\n");
	vx_tmc_one();
	// funct7=0x3 is a reserved OP encoding. The RTL decoder's exact funct7
	// case-match falls through to the base-ALU default (ADD for funct3=0);
	// SimX must decode it identically instead of treating any odd funct7 as
	// an M-extension op (which executed this word as MUL).
	uint32_t a = 7, b = 9, r = 0;
	asm volatile(".insn r 0x33, 0x0, 0x3, %0, %1, %2"
	             : "=r"(r)
	             : "r"(a), "r"(b));
	if (r != a + b) {
		PRINTF("*** error: reserved funct7 decode: r=%d, expected=%d\n", r, a + b);
		return 1;
	}
	return 0;
}

///////////////////////////////////////////////////////////////////////////////

int test_mpm_csr() {
	PRINTF("MPM CSR Test\n");
	// The MPM counters are reachable only from the host: a kernel read of
	// any of them returns zero, while every unit keeps running.
	int num_threads = std::min(vx_num_threads(), 4);
	vx_tmc(make_full_tmask(num_threads));
	size_t lo = csr_read(VX_CSR_MPM_BASE + 3);
	size_t hi = csr_read(VX_CSR_MPM_BASE_H + 3);
	size_t last = csr_read(VX_CSR_MPM_BASE + 31);
	vx_tmc_one();
	if (lo != 0 || hi != 0 || last != 0) {
		PRINTF("*** error: MPM CSR read: lo=0x%x, hi=0x%x, last=0x%x, expected 0\n", (int)lo, (int)hi, (int)last);
		return 1;
	}
	return 0;
}
