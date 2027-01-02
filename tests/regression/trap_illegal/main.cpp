// Illegal-instruction traps raised at decode: F-register loads and moves (FP is
// Zfinx), reserved branch and SYSTEM encodings, custom-opcode encodings no
// extension decodes or that their extension reserves, and the window writes on
// a device without register windows, each at the faulting pc.
// WFI, and FP instructions and FP CSR accesses with mstatus.FS cleared, run
// without trapping: under Zfinx mstatus.FS reads zero and gates nothing.
#include <vortex2.h>
#include "common.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <unistd.h>

#define CHECK(expr) do { \
    vx_result_t _r = (expr); \
    if (_r != VX_SUCCESS) { \
        std::fprintf(stderr, "FAIL %s:%d: '%s' returned %s\n", \
                     __FILE__, __LINE__, #expr, vx_result_string(_r)); \
        std::exit(1); \
    } \
} while (0)

namespace {

constexpr int64_t CAUSE_ILLEGAL_INSTR = 2;
constexpr int64_t CAUSE_ECALL_MMODE   = 11;
constexpr uint64_t MSTATUS_FS_SHIFT = 13;

const char* probe_names[] = {
  "fadd.s with FS cleared", "csrr fflags with FS cleared", "flw", "fmv.x.w",
  "branch funct3=2", "branch funct3=3", "reserved SYSTEM", "SYSTEM funct3=4", "wfi",
  "ecall after csrw mcause", "custom-0 funct7=4 funct3=0", "custom-0 funct7=7",
  "custom-1 funct3=2", "custom-1 funct3=4 funct2=2", "custom-2 function 7", "custom-2 funct3=1",
  "custom-3 funct3=1",
  "custom-1 funct3=6 funct2=1", "custom-1 funct3=7 funct2=3",
  "custom-0 funct7=2 funct3=3", "custom-0 funct7=2 funct3=4", "sparse WMMA",
  "fixed-register vx_wmma", "fixed-register vx_wgmma", "vx_wmma format 6",
  "vx_wmma C/D at x21", "vx_wmma A at x12", "vx_wmma C/D at x28", "vx_wmma A at x30", "vx_wmma C/D at x0",
  "vx_wmma B at x0", "MMA funct3=2", "vx_wgmma rs1=1", "vx_wgmma 16-register C/D at x8",
  "vx_wgmma cd_nregs=3", "vx_wgmma in a UMMA build", "vx_tmem_ld of 8 at x28", "vx_tmem_st of 8 at x25",
  "vx_ldm shape 6", "vx_stm shape 7", "vx_flw.d f1", "vx_flw.q f2",
  "vx_fsw.d f1", "vx_fsw.q f2", "vx_flw.d offset 4", "vx_flw.q offset 8",
  "vx_fsw.d offset 4", "vx_fsw.q offset 8",
  "vx_rwin without windows", "vx_rpfx without windows",
};

// Whether the kernel runs probe i: some need the extension that owns the encoding,
// a sparse WMMA is legal where sparse is built, the MMA probes need the warp
// MMAs, and a well-formed vx_wgmma and the TMEM transfers need a UMMA build.
// The window writes trap only on a device without register windows.
bool probe_runs(int i, uint64_t isa) {
#if defined(VX_CFG_TCU_WGMMA_ENABLE) && !defined(VX_CFG_TCU_UMMA_ENABLE)
  // WG_COMMIT and WG_WAIT
  if (i == PROBE_TCU_FUNCT3_3 || i == PROBE_TCU_FUNCT3_4) {
    return false;
  }
#endif
#ifdef VX_CFG_TCU_SPARSE_ENABLE
  if (i == PROBE_TCU_SPARSE) {
    return false;
  }
#endif
#ifndef VX_CFG_TCU_WMMA_ENABLE
  if (i >= PROBE_TCU_SPARSE && i <= PROBE_WGMMA_CD_NREGS) {
    return false;
  }
#endif
#ifndef VX_CFG_TCU_UMMA_ENABLE
  if (i >= PROBE_WGMMA_UMMA && i <= PROBE_TMEM_ST_WINDOW) {
    return false;
  }
#endif
  if (i >= PROBE_TCU_FUNCT3_3 && i <= PROBE_TMEM_ST_WINDOW) {
    return (isa & VX_ISA_EXT_TCU) != 0;
  }
  if (i >= PROBE_LDM_SHAPE && i <= PROBE_STM_SHAPE) {
    return (isa & VX_ISA_EXT_LDST_MATRIX) != 0;
  }
  if (i >= PROBE_FLW_D_REG && i <= PROBE_FSW_Q_OFFSET) {
    return (isa & VX_ISA_EXT_LDST_WIDE) != 0;
  }
  if (i == PROBE_RWIN || i == PROBE_RPFX) {
    return VX_ISA_RV_REGS(isa) == 32;
  }
  return true;
}

} // namespace

int main(int argc, char** argv) {
  const char* kernel_file = "kernel.vxbin";
  int c;
  while ((c = getopt(argc, argv, "k:h")) != -1) {
    switch (c) {
    case 'k': kernel_file = optarg; break;
    default:
      std::cout << "Usage: [-k kernel] [-h]" << std::endl;
      return (c == 'h') ? 0 : -1;
    }
  }

  vx_device_h dev = nullptr;
  CHECK(vx_device_open(0, &dev));
  uint64_t isa = 0;
  CHECK(vx_device_query(dev, VX_CAPS_ISA_FLAGS, &isa));
  uint32_t xlen = VX_ISA_ARCH(isa);

  vx_queue_h q = nullptr;
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  CHECK(vx_queue_create(dev, &qi, &q));
  vx_module_h mod = nullptr;
  vx_kernel_h kern = nullptr;
  CHECK(vx_module_load_file(dev, kernel_file, &mod));
  CHECK(vx_module_get_kernel(mod, "main", &kern));

  trap_out_t out{};
  vx_buffer_h dst = nullptr;
  kernel_arg_t arg{};
  CHECK(vx_buffer_create(dev, sizeof(out), VX_MEM_WRITE, &dst));
  CHECK(vx_buffer_address(dst, &arg.dst_addr));

  // One thread: the probes install their own mtvec, which is per core.
  vx_launch_info_t li{};
  li.struct_size = sizeof(li);
  li.kernel      = kern;
  li.args_host   = &arg;
  li.args_size   = sizeof(arg);
  li.ndim        = 1;
  li.grid_dim[0] = 1;
  li.block_dim[0]= 1;
  vx_event_h launch_ev = nullptr, read_ev = nullptr;
  CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &launch_ev));
  CHECK(vx_enqueue_read(q, &out, dst, 0, sizeof(out), 1, &launch_ev, &read_ev));
  CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);

  int errors = 0;
  for (int i = 0; i < NUM_PROBES; ++i) {
    const probe_t& p = out.probes[i];
    // At XLEN 64 a dense vx_wmma's C/D group is 4 registers: at x28 it is legal.
    bool traps = (i != PROBE_WFI) && (i != PROBE_FS_OFF_FADD) && (i != PROBE_FS_OFF_FFLAGS)
              && !(i == PROBE_WMMA_C_X28 && xlen == 64) && probe_runs(i, isa);
    int64_t expected = !traps ? -1
                     : (i == PROBE_ECALL_MCAUSE) ? CAUSE_ECALL_MMODE
                     : CAUSE_ILLEGAL_INSTR;
    int64_t expected_offset = traps ? 0 : -1;
    if (p.cause != expected || p.epc_offset != expected_offset) {
      std::printf("*** %s: expected mcause %lld, mepc offset %lld; actual mcause %lld, mepc offset %lld\n",
                  probe_names[i], (long long)expected, (long long)expected_offset,
                  (long long)p.cause, (long long)p.epc_offset);
      ++errors;
    }
  }

  auto fs = [](uint64_t ms) { return (ms >> MSTATUS_FS_SHIFT) & 3; };
  auto sd = [xlen](uint64_t ms) { return (ms >> (xlen - 1)) & 1; };
  // FS and SD are read-only zero: neither a write of FS nor an FP write sets them
  const uint64_t* ms[] = {&out.mstatus_initial, &out.mstatus_dirty};
  const char* when[] = {"after a write of FS=Initial", "after an FP write"};
  for (int k = 0; k < 2; ++k) {
    if (fs(*ms[k]) != 0 || sd(*ms[k]) != 0) {
      std::printf("*** %s: expected FS=0 SD=0, actual FS=%llu SD=%llu (mstatus=0x%llx)\n", when[k],
                  (unsigned long long)fs(*ms[k]), (unsigned long long)sd(*ms[k]),
                  (unsigned long long)*ms[k]);
      ++errors;
    }
  }

  vx_buffer_release(dst);
  vx_kernel_release(kern);
  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_release(dev);

  if (errors) {
    std::cout << "Found " << errors << " errors!\nFAILED!" << std::endl;
    return 1;
  }
  std::cout << "PASSED!" << std::endl;
  return 0;
}
