// foldsim_afu_ctl: the foldsim kernel already on the card, through its control
// registers alone (Foldsim's shell, include/foldsim_regs.h).
//
//   foldsim_afu_ctl dump [--tel]   the registers, read only
//   foldsim_afu_ctl status         the drain-then-reset's status, read only
//   foldsim_afu_ctl reset          a drain-then-reset sequence, and its outcome
//
// Environment: VRT_DEVICE_BDF (e.g. 01:00), FOLDSIM_AFU_BASE (the kernel's
// address, default 0x20200000000: foldsim_afu_0 in every foldsim image's
// system map).
//
// The kernel's BAR is opened through vrtd alone. vrt::Device is not used: its
// constructor programs the user clock to the image's rate even without
// programming the design, and a clock change makes the shell reset the kernel
// (ap_rst_n) -- what a read-only look must never do.
// `dump` writes nothing; --tel selects each virtual-memory controller's
// telemetry (FOLDSIM_REG_VMEM_TEL_SEL, a selection register: no state of the
// kernel changes) and reads its counters.
//
// Exit codes: 0 ok (reset: DONE); 2 REFUSED; 3 UNSETTLED; 4 the image has no
// drain-then-reset; 5 no outcome in time; 1 any other error.
#include <foldsim_regs.h>
#include <vrtd/bar.hpp>
#include <vrtd/bar_file.hpp>
#include <vrtd/device.hpp>
#include <vrtd/session.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

class afu_t {
public:
  afu_t(const std::string &bdf, uint64_t base)
      : base_(base) {
    session_ = std::make_unique<vrtd::Session>();
    auto dev = session_->getDeviceByBdf(bdf);
    bar_ = std::make_unique<vrtd::BarFile>(dev.getBar(0).openBarFile());
  }
  uint32_t rd(uint32_t off) {
    auto p = bar_->getPtr<uint32_t>(vrtd::BarFile::Direction::Read, at(off));
    return *p;
  }
  void wr(uint32_t off, uint32_t v) {
    auto p = bar_->getPtr<uint32_t>(vrtd::BarFile::Direction::Write, at(off));
    *p = v;
  }
  uint64_t rd64(uint32_t lo) {
    uint32_t h, l, h2;
    do {
      h = rd(lo + 4);
      l = rd(lo);
      h2 = rd(lo + 4);
    } while (h != h2);
    return (uint64_t(h) << 32) | l;
  }

private:
  size_t at(uint32_t off) const {
    const uint64_t len = bar_->getLen();
    if (base_ + off + 4 > len) {
      throw std::out_of_range("register offset past the BAR");
    }
    return size_t(base_ + off);
  }
  uint64_t base_;
  std::unique_ptr<vrtd::Session> session_;
  std::unique_ptr<vrtd::BarFile> bar_;
};

const char *verdict(uint32_t s) {
  return (s & FOLDSIM_RST_STATUS_DONE)        ? "DONE"
         : (s & FOLDSIM_RST_STATUS_REFUSED)   ? "REFUSED"
         : (s & FOLDSIM_RST_STATUS_UNSETTLED) ? "UNSETTLED"
                                              : "none";
}

void print_rst(afu_t &k) {
  const uint32_t s = k.rd(FOLDSIM_REG_RST_STATUS);
  printf("RST status 0x%08x: last %s%s%s%s%s%s, step %u, sequences %u\n", s, verdict(s),
         (s & FOLDSIM_RST_STATUS_BUSY) ? ", running" : "", (s & FOLDSIM_RST_STATUS_DIRTY) ? ", dirty" : "",
         (s & FOLDSIM_RST_STATUS_DRAINED) ? ", drained now" : ", TRANSACTIONS IN FLIGHT",
         (s & FOLDSIM_RST_STATUS_ISOLATED) ? ", isolated" : "", (s & FOLDSIM_RST_STATUS_WDOG) ? ", watchdog fired" : "",
         FOLDSIM_RST_STATUS_STEP(s), FOLDSIM_RST_STATUS_COUNT(s));
  const uint32_t w = k.rd(FOLDSIM_REG_RST_WDOG);
  printf("RST masters %u busy 0x%08x refused 0x%08x last %u host cycles; watchdog limit %u count %u (x65536)\n",
         k.rd(FOLDSIM_REG_RST_GATES), k.rd(FOLDSIM_REG_RST_BUSY), k.rd(FOLDSIM_REG_RST_REFUSED),
         k.rd(FOLDSIM_REG_RST_CYCLES), w & 0xffffu, w >> 16);
}

int dump(afu_t &k, bool tel) {
  const uint32_t id = k.rd(FOLDSIM_REG_ID);
  if (id == 0xffffffffu) {
    printf("ID reads all ones: the kernel does not answer\n");
    return 1;
  }
  printf("ID 0x%08x VERSION %u STATUS 0x%x CTRL 0x%x\n", id, k.rd(FOLDSIM_REG_VERSION), k.rd(FOLDSIM_REG_STATUS),
         k.rd(FOLDSIM_REG_CTRL));
  printf("TCYCLES %lu HCYCLES %lu MSTALL %lu\n", (unsigned long)k.rd64(FOLDSIM_REG_TCYCLES_LO),
         (unsigned long)k.rd64(FOLDSIM_REG_HCYCLES_LO), (unsigned long)k.rd64(FOLDSIM_REG_MSTALL_LO));
  printf("VMEM_BYTES 0x%x BASE 0x%x_%08x\n", k.rd(FOLDSIM_REG_VMEM_BYTES), k.rd(FOLDSIM_REG_VMEM_BASE_HI),
         k.rd(FOLDSIM_REG_VMEM_BASE_LO));
  const uint32_t info = k.rd(FOLDSIM_REG_VMEM_TEL_SEL);
  printf("VMEM_TEL_SEL info 0x%08x (controllers %u, counters %u, bits %u)\n", info, info & 0xffff,
         (info >> 16) & 0xff, info >> 24);
  if (k.rd(FOLDSIM_REG_RST_ID) == FOLDSIM_RST_ID) {
    print_rst(k);
  } else {
    printf("RST none in this image\n");
  }
  if (tel) {
    for (uint32_t c = 0; c < (info & 0xffff); ++c) {
      k.wr(FOLDSIM_REG_VMEM_TEL_SEL, c);
      k.rd(FOLDSIM_REG_VMEM_TEL_SEL); // (the kernel registers the pick twice)
      printf("slot %u:", c);
      for (uint32_t i = 0; i < ((info >> 16) & 0xff); ++i) {
        printf(" %lu", (unsigned long)k.rd64(FOLDSIM_REG_VMEM_TEL(i)));
      }
      printf("\n");
    }
  }
  return 0;
}

int reset(afu_t &k) {
  if (k.rd(FOLDSIM_REG_RST_ID) != FOLDSIM_RST_ID) {
    printf("DRAIN-RESET ctl: none in this image\n");
    return 4;
  }
  const uint32_t s0 = k.rd(FOLDSIM_REG_RST_STATUS);
  k.wr(FOLDSIM_REG_RST_CTRL, FOLDSIM_RST_GO);
  const auto t0 = std::chrono::steady_clock::now();
  uint32_t s = s0;
  for (;;) {
    s = k.rd(FOLDSIM_REG_RST_STATUS);
    if (FOLDSIM_RST_STATUS_COUNT(s) != FOLDSIM_RST_STATUS_COUNT(s0) && !(s & FOLDSIM_RST_STATUS_BUSY)) {
      break;
    }
    if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(2)) {
      printf("DRAIN-RESET ctl: FAILED (no outcome; status 0x%08x)\n", s);
      return 5;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  printf("DRAIN-RESET ctl: %s (status 0x%08x)\n", verdict(s), s);
  print_rst(k);
  return (s & FOLDSIM_RST_STATUS_DONE) ? 0 : (s & FOLDSIM_RST_STATUS_REFUSED) ? 2
                                                                              : 3;
}

} // namespace

int main(int argc, char **argv) {
  const char *bdf = getenv("VRT_DEVICE_BDF");
  if (argc < 2 || bdf == nullptr) {
    fprintf(stderr, "usage: VRT_DEVICE_BDF=<bdf> foldsim_afu_ctl dump [--tel] | status | reset\n");
    return 1;
  }
  const char *b = getenv("FOLDSIM_AFU_BASE");
  const uint64_t base = (b != nullptr && b[0] != '\0') ? strtoull(b, nullptr, 0) : 0x20200000000ull;
  const std::string cmd = argv[1];
  try {
    afu_t k(bdf, base);
    if (cmd == "dump") {
      return dump(k, argc > 2 && strcmp(argv[2], "--tel") == 0);
    }
    if (cmd == "status") {
      if (k.rd(FOLDSIM_REG_RST_ID) != FOLDSIM_RST_ID) {
        printf("RST none in this image\n");
        return 4;
      }
      print_rst(k);
      return 0;
    }
    if (cmd == "reset") {
      return reset(k);
    }
    fprintf(stderr, "foldsim_afu_ctl: unknown command '%s'\n", cmd.c_str());
  } catch (const std::exception &e) {
    fprintf(stderr, "foldsim_afu_ctl: %s\n", e.what());
  }
  return 1;
}
