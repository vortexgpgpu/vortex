// Bit-exact results and fflags of sign-injection, min/max and compare on NaN
// operands, and of conversions at their saturation bounds, checked against
// values taken from the RISC-V F/D specification (not softfloat, which the
// simulators share). A second launch checks that a read of the flags does not
// return the flag of a younger instruction.
#include <vortex2.h>
#include "common.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <unistd.h>
#include <vector>

#define CHECK(expr) do { \
    vx_result_t _r = (expr); \
    if (_r != VX_SUCCESS) { \
        std::fprintf(stderr, "FAIL %s:%d: '%s' returned %s\n", \
                     __FILE__, __LINE__, #expr, vx_result_string(_r)); \
        std::exit(1); \
    } \
} while (0)

namespace {

constexpr uint32_t NV = 0x10;

constexpr uint64_t S_QNAN = 0x7fc00000, S_SNAN = 0x7fa00000, S_NSNAN = 0xffa00000;
constexpr uint64_t S_ONE = 0x3f800000, S_NONE = 0xbf800000, S_TWO = 0x40000000;

constexpr uint64_t D_QNAN = 0x7ff8000000000000, D_SNAN = 0x7ff4000000000000, D_NSNAN = 0xfff4000000000000;
constexpr uint64_t D_ONE = 0x3ff0000000000000, D_NONE = 0xbff0000000000000, D_TWO = 0x4000000000000000;

const char* op_names[] = {"fsgnj", "fsgnjn", "fsgnjx", "fmin", "fmax", "feq", "flt", "fle", "overlap_fma", "frm_war",
                          "fcvt_wu", "fcvt_w", "fcvt_l", "fmadd", "fmsub", "fnmsub", "fnmadd",
                          "fmul", "fdiv"};

struct Case {
  uint32_t op;
  uint64_t a, b;
  uint64_t result;
  uint32_t fflags;
  uint32_t raw = 0;
  uint32_t rm = 0;
  uint64_t c = 0;
};

// One table per precision: sign injection never raises flags; fmin/fmax
// with two NaN operands return the canonical NaN and raise NV if either one is
// signaling. The compare rows check that NV still comes from compares.
std::vector<Case> cases(uint64_t qnan, uint64_t snan, uint64_t nsnan,
                        uint64_t one, uint64_t none, uint64_t two, uint32_t d) {
  return {
    {FF_OP_FSGNJ  + d, snan,  one,   snan,  0},
    {FF_OP_FSGNJN + d, snan,  one,   nsnan, 0},
    {FF_OP_FSGNJX + d, snan,  none,  nsnan, 0},
    {FF_OP_FSGNJ  + d, one,   nsnan, none,  0},
    {FF_OP_FSGNJN + d, snan,  snan,  nsnan, 0},
    {FF_OP_FSGNJX + d, qnan,  one,   qnan,  0},
    {FF_OP_FMIN   + d, snan,  snan,  qnan,  NV},
    {FF_OP_FMAX   + d, qnan,  snan,  qnan,  NV},
    {FF_OP_FMIN   + d, nsnan, qnan,  qnan,  NV},
    {FF_OP_FMAX   + d, snan,  qnan,  qnan,  NV},
    {FF_OP_FMIN   + d, qnan,  qnan,  qnan,  0},
    {FF_OP_FMAX   + d, qnan,  qnan,  qnan,  0},
    {FF_OP_FMIN   + d, snan,  one,   one,   NV},
    {FF_OP_FMAX   + d, qnan,  two,   two,   0},
    {FF_OP_FEQ    + d, snan,  one,   0,     NV},
    {FF_OP_FEQ    + d, qnan,  one,   0,     0},
    {FF_OP_FLT    + d, qnan,  one,   0,     NV},
    {FF_OP_FLE    + d, one,   two,   1,     0},
  };
}

// Single-precision ops on raw 64-bit registers (Zfinx, RV64): an operand is
// its low 32 bits, whatever the upper half holds, and every result is the
// single-precision value sign-extended to 64 bits.
constexpr uint64_t JUNK = 0x1234567800000000;
constexpr uint64_t SX_ONE = S_ONE, SX_TWO = S_TWO, SX_NONE = 0xffffffff00000000 | S_NONE;

std::vector<Case> raw_cases() {
  return {
    {FF_OP_FSGNJ,  S_ONE,        SX_NONE,       SX_NONE, 0,  1},
    {FF_OP_FSGNJN, S_ONE,        SX_ONE,        SX_NONE, 0,  1},
    {FF_OP_FSGNJ,  JUNK | S_ONE, S_TWO,         SX_ONE,  0,  1},
    {FF_OP_FSGNJX, JUNK | S_ONE, S_NONE,        SX_NONE, 0,  1},
    {FF_OP_FSGNJ,  SX_NONE,      JUNK | S_TWO,  SX_ONE,  0,  1},
    {FF_OP_FMIN,   JUNK | S_ONE, S_TWO,         SX_ONE,  0,  1},
    {FF_OP_FMAX,   S_ONE,        JUNK | S_TWO,  SX_TWO,  0,  1},
    {FF_OP_FMIN,   JUNK | S_SNAN, SX_ONE,       SX_ONE,  NV, 1},
    {FF_OP_FEQ,    JUNK | S_ONE, SX_ONE,        1,       0,  1},
    {FF_OP_FLT,    S_ONE,        JUNK | S_ONE,  0,       0,  1},
  };
}

constexpr uint32_t RNE = 0, RTZ = 1, RDN = 2, RUP = 3, RMM = 4;
constexpr uint32_t NX = 0x01, UF = 0x02;

// FCVT.WU: a positive input at or above 2^32 saturates to 2^32-1 and raises NV.
// The result is a W value, so RV64 sign-extends it, the saturated one included,
// as it does an in-range result with bit 31 set.
std::vector<Case> fcvt_wu_cases(uint32_t xlen, uint32_t d) {
  const uint64_t ones  = (xlen == 64) ? 0xffffffffffffffffull : 0xffffffffull;
  const uint64_t two31 = (xlen == 64) ? 0xffffffff80000000ull : 0x80000000ull;
  const uint64_t a_two32 = d ? 0x41f0000000000000ull : 0x4f800000ull;
  const uint64_t a_two31 = d ? 0x41e0000000000000ull : 0x4f000000ull;
  return {
    {FF_OP_FCVT_WU + d, a_two32, 0, ones,  NV, 0, RNE},
    {FF_OP_FCVT_WU + d, a_two31, 0, two31, 0,  0, RNE},
  };
}

// The overflow bounds a conversion only reaches through rounding or through a
// magnitude wider than the datapath: 2^32 - 0.5 rounds to 2^32 under RNE
// (out of range, NV) and to 2^32 - 1 under RTZ (in range, NX); -2^32 and
// -2^64 are one power of two past the signed minimum (NV), which itself is
// exact.
std::vector<Case> fcvt_bound_cases(uint32_t xlen) {
  const uint64_t ones = (xlen == 64) ? 0xffffffffffffffffull : 0xffffffffull;
  const uint64_t wmin = (xlen == 64) ? 0xffffffff80000000ull : 0x80000000ull;
  std::vector<Case> t = {
    {FF_OP_FCVT_W, 0xcf800000, 0, wmin, NV, 0, RNE},  // -2^32
    {FF_OP_FCVT_W, 0xcf000000, 0, wmin, 0,  0, RNE},  // -2^31
  };
  if (xlen == 64) {
    const uint32_t d = FF_NUM_OPS;
    const uint64_t lmin = 0x8000000000000000ull;
    std::vector<Case> t64 = {
      {FF_OP_FCVT_WU + d, 0x41effffffff00000, 0, ones, NV, 0, RNE},  // 2^32 - 0.5
      {FF_OP_FCVT_WU + d, 0x41effffffff00000, 0, ones, NX, 0, RTZ},
      {FF_OP_FCVT_W  + d, 0xc1f0000000000000, 0, wmin, NV, 0, RNE},  // -2^32
      {FF_OP_FCVT_L,      0xdf800000,         0, lmin, NV, 0, RNE},  // -2^64
      {FF_OP_FCVT_L,      0xdf000000,         0, lmin, 0,  0, RNE},  // -2^63
      {FF_OP_FCVT_L  + d, 0xc3f0000000000000, 0, lmin, NV, 0, RNE},  // -2^64
      {FF_OP_FCVT_L  + d, 0xc3e0000000000000, 0, lmin, 0,  0, RNE},  // -2^63
    };
    t.insert(t.end(), t64.begin(), t64.end());
  }
  return t;
}

// FMA results that are tiny and inexact: RISC-V detects tininess after
// rounding, so each raises UF with NX, and the value is the rounding of the
// exact result. The exact results lie far below the smallest subnormal
// (2^-149): the product of two of them is 2^-298; a subnormal addend that
// shares the product's kept bits leaves 2^-185; or they lie just above a
// multiple, or half of one, of the smallest subnormal.
std::vector<Case> fma_tiny_cases() {
  return {
    // 2^-149 * 2^-149 + 0: +-2^-298
    {FF_OP_FMADD,  0x00000001, 0x00000001, 0x00000000, UF | NX, 0, RNE, 0x00000000},
    {FF_OP_FMADD,  0x00000001, 0x00000001, 0x00000001, UF | NX, 0, RUP, 0x00000000},
    {FF_OP_FMSUB,  0x00000001, 0x00000001, 0x00000000, UF | NX, 0, RNE, 0x00000000},
    {FF_OP_FNMSUB, 0x00000001, 0x00000001, 0x80000000, UF | NX, 0, RNE, 0x00000000},
    {FF_OP_FNMADD, 0x00000001, 0x00000001, 0x80000000, UF | NX, 0, RNE, 0x00000000},
    // -2^-181: below every kept bit of the sum; RDN rounds it to -2^-149
    {FF_OP_FNMSUB, 0x39000002, 0x817ffffc, 0x80000001, UF | NX, 0, RDN, 0x80001000},
    // a subnormal addend with the larger exponent and the smaller magnitude
    {FF_OP_FMADD,  0x1a800800, 0x19fff001, 0x00000000, UF | NX, 0, RNE, 0x80000001},
    {FF_OP_FMADD,  0x8092963e, 0xb704ba0c, 0x00000002, UF | NX, 0, RTZ, 0x8000004a},
    {FF_OP_FMADD,  0x1af6e9d4, 0x9c7ae7e2, 0x80000002, UF | NX, 0, RNE, 0x0000003b},
  };
}

// Results at the subnormal/normal boundary, where RISC-V's tininess after
// rounding decides UF:
// - (2^-124 - 2^-148) / 4 = 2^-126 - 2^-150 is exact at full precision and
//   below 2^-126, so tiny (UF); as a subnormal it lies half a unit of 2^-149
//   off the grid (NX), and RNE, RUP and RMM round it up into the hidden bit:
//   the smallest normal, 0x00800000.
// - (1 + 2^-23) * -(2^-126 - 2^-149) = -(2^-126 - 2^-172): rounded at full
//   precision it is -2^-126 in RNE, RDN and RMM, a normal number, so not
//   tiny: NX only.
std::vector<Case> fp_boundary_cases() {
  std::vector<Case> t;
  for (uint32_t rm : {RNE, RUP, RMM}) {
    t.push_back({FF_OP_FDIV, 0x017fffff, 0x40800000, 0x00800000, UF | NX, 0, rm});
  }
  for (uint32_t rm : {RNE, RDN, RMM}) {
    t.push_back({FF_OP_FMUL, 0x3f800001, 0x807fffff, 0x80800000, NX, 0, rm});
  }
  return t;
}

// FMA, multiply and divide: the ops that run on the vendor operators of an
// FPGA DSP build, which round to nearest even whatever the rounding mode.
bool runs_on_vendor_operator(uint32_t op) {
  switch (op % FF_NUM_OPS) {
  case FF_OP_FMADD: case FF_OP_FMSUB: case FF_OP_FNMSUB: case FF_OP_FNMADD:
  case FF_OP_FMUL: case FF_OP_FDIV:
    return true;
  default:
    return false;
  }
}

// Reads of fflags and fcsr with a younger compare right behind them, one block
// of one warp on every warp of the device (run_read_war in kernel.cpp).
int check_read_war(vx_device_h dev, vx_queue_h q, vx_kernel_h kern) {
  uint64_t num_cores = 0, num_warps = 0, num_threads = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_CORES, &num_cores));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &num_warps));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &num_threads));
  std::vector<uint32_t> seen(num_cores * num_warps * num_threads * FF_WAR_STRIDE);
  uint64_t size = seen.size() * sizeof(uint32_t);

  vx_buffer_h dst = nullptr;
  kernel_arg_t arg{};
  arg.war_rounds = 32;
  CHECK(vx_buffer_create(dev, size, VX_MEM_READ_WRITE, &dst));
  CHECK(vx_buffer_address(dst, &arg.dst_addr));

  vx_launch_info_t li{};
  li.struct_size = sizeof(li);
  li.kernel = kern;
  li.args_host = &arg;
  li.args_size = sizeof(arg);
  li.ndim = 1;
  li.grid_dim[0] = num_cores * num_warps;
  li.block_dim[0] = num_threads;
  vx_event_h launch_ev = nullptr, read_ev = nullptr;
  CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &launch_ev));
  CHECK(vx_enqueue_read(q, seen.data(), dst, 0, size, 1, &launch_ev, &read_ev));
  CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);
  vx_buffer_release(dst);

  int errors = 0;
  bool probed = false;
  for (size_t i = 0; i < seen.size(); i += FF_WAR_STRIDE) {
    probed |= (seen[i] & FF_WAR_PROBED) != 0;
    uint32_t flags = seen[i] & ~FF_WAR_PROBED;
    if (flags != 0) {
      std::printf("*** read_war thread %zu: a read after a clear returned fflags 0x%x, fcsr 0x%x\n",
                  i / FF_WAR_STRIDE, flags & 0xff, flags >> 8);
      ++errors;
    }
  }
  if (!probed) {
    std::printf("*** read_war: no warp ran the probe\n");
    ++errors;
  }
  return errors;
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

  auto tests = cases(S_QNAN, S_SNAN, S_NSNAN, S_ONE, S_NONE, S_TWO, 0);
  tests.push_back({FF_OP_OVERLAP_FMA, 0, 0, 0x150109, 0x09});
  // RNE rounds 1.0 + 1.5*2^-24 up to 1.0+ulp; the younger csrw frm (RTZ) would round it down.
  tests.push_back({FF_OP_FRM_WAR, 0, 0, 0x3f800001, 0x01});
  auto ct = fcvt_wu_cases(xlen, 0);
  tests.insert(tests.end(), ct.begin(), ct.end());
  auto bt = fcvt_bound_cases(xlen);
  tests.insert(tests.end(), bt.begin(), bt.end());
  // A device that flushes subnormals or rounds to nearest only says so in its
  // caps, and those cases do not apply to it; an IEEE FPU runs every case.
  uint32_t skipped = 0;
  auto ft = fma_tiny_cases();
  auto pt = fp_boundary_cases();
  if (isa & VX_ISA_FPU_FTZ) {
    skipped += ft.size() + pt.size();
  } else {
    tests.insert(tests.end(), ft.begin(), ft.end());
    tests.insert(tests.end(), pt.begin(), pt.end());
  }
  if (xlen == 64) {
    auto cd = fcvt_wu_cases(xlen, FF_NUM_OPS);
    tests.insert(tests.end(), cd.begin(), cd.end());
    auto dt = cases(D_QNAN, D_SNAN, D_NSNAN, D_ONE, D_NONE, D_TWO, FF_NUM_OPS);
    tests.insert(tests.end(), dt.begin(), dt.end());
    auto rt = raw_cases();
    tests.insert(tests.end(), rt.begin(), rt.end());
  }
  if (isa & VX_ISA_FPU_RNE_ONLY) {
    std::vector<Case> kept;
    for (const Case& t : tests) {
      if (t.rm != RNE && runs_on_vendor_operator(t.op)) {
        ++skipped;
      } else {
        kept.push_back(t);
      }
    }
    tests.swap(kept);
  }
  uint32_t count = tests.size();

  std::vector<ff_case_t> in(count);
  for (uint32_t i = 0; i < count; ++i) {
    in[i] = {tests[i].op, tests[i].raw, tests[i].a, tests[i].b, tests[i].rm, 0, tests[i].c};
  }
  std::vector<ff_out_t> out(count);

  vx_queue_h q = nullptr;
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  CHECK(vx_queue_create(dev, &qi, &q));
  vx_module_h mod = nullptr;
  vx_kernel_h kern = nullptr;
  CHECK(vx_module_load_file(dev, kernel_file, &mod));
  CHECK(vx_module_get_kernel(mod, "main", &kern));

  uint64_t in_size = count * sizeof(ff_case_t);
  uint64_t out_size = count * sizeof(ff_out_t);
  vx_buffer_h src = nullptr, dst = nullptr;
  kernel_arg_t arg{};
  arg.count = count;
  CHECK(vx_buffer_create(dev, in_size, VX_MEM_READ, &src));
  CHECK(vx_buffer_create(dev, out_size, VX_MEM_WRITE, &dst));
  CHECK(vx_buffer_address(src, &arg.src_addr));
  CHECK(vx_buffer_address(dst, &arg.dst_addr));
  CHECK(vx_enqueue_write(q, src, 0, in.data(), in_size, 0, nullptr, nullptr));

  uint32_t grid[1], block[1];
  CHECK(vx_device_max_occupancy_grid(dev, 1, &count, grid, block));
  vx_launch_info_t li{};
  li.struct_size = sizeof(li);
  li.kernel      = kern;
  li.args_host   = &arg;
  li.args_size   = sizeof(arg);
  li.ndim        = 1;
  li.grid_dim[0] = grid[0];
  li.block_dim[0]= block[0];
  vx_event_h launch_ev = nullptr, read_ev = nullptr;
  CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &launch_ev));
  CHECK(vx_enqueue_read(q, out.data(), dst, 0, out_size, 1, &launch_ev, &read_ev));
  CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);

  int errors = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const Case& t = tests[i];
    bool is_d = t.op >= FF_NUM_OPS;
    if (out[i].result != t.result || out[i].fflags != t.fflags) {
      std::printf("*** %s.%c a=0x%llx b=0x%llx: expected 0x%llx/fflags 0x%x, actual 0x%llx/fflags 0x%x\n",
                  op_names[t.op % FF_NUM_OPS], t.raw ? 'r' : (is_d ? 'd' : 's'),
                  (unsigned long long)t.a, (unsigned long long)t.b,
                  (unsigned long long)t.result, t.fflags,
                  (unsigned long long)out[i].result, out[i].fflags);
      ++errors;
    }
  }
  std::printf("fp_flags: xlen=%u, %u cases, %u skipped\n", xlen, count, skipped);

  errors += check_read_war(dev, q, kern);

  vx_buffer_release(src);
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
