// Copyright © 2019-2026
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The simulators' own .vxbin loader (RAM::loadVxImage, which simx, rtlsim,
// gem5 and SST use to run an image without the runtime) refuses an image of
// another FP register model than the device's, as the runtime's loader does
// (sw/common/vxbin.h, vx_fp_regs_compatible). Zfinx shares its encodings with
// F/D, so such an image would decode against the wrong registers and compute
// wrong results instead of trapping.
//
// The test writes a minimal image for each model of the VXLAYOUT flags (bits
// 4-5): not recorded, no FP, F/D and Zfinx. Each loads in a child process,
// since the loader stops the simulator with an error on a refused image. The
// device is DEVICE_FP: Zfinx when the build has F (there are no f registers),
// no FP without it. An image of the device's model, one without FP code and
// one written before the record load; the other models are refused.

#include "mem.h"
#include <vxbin.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <signal.h>
#include <string>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace vortex;

namespace {

constexpr uint64_t kBase = 0x80000000ull;
constexpr uint32_t kWord = 0x00000013; // nop

template <typename T>
void put(std::vector<uint8_t> &v, T x) {
  const auto *p = reinterpret_cast<const uint8_t *>(&x);
  v.insert(v.end(), p, p + sizeof(T));
}

// ['VXBIN\0'][version 2][min_vma][max_vma][bin: 4 nops]
// [VXLAYOUT: N = 0, tls_size = 0, align = 64, flags = model << 4]
std::vector<uint8_t> make_image(VxFpRegs model) {
  std::vector<uint8_t> v = {'V', 'X', 'B', 'I', 'N', '\0'};
  put<uint16_t>(v, 2);
  put<uint64_t>(v, kBase);
  put<uint64_t>(v, kBase + 16);
  for (int i = 0; i < 4; ++i) {
    put<uint32_t>(v, kWord);
  }
  put<uint32_t>(v, 0);
  put<uint32_t>(v, 0);
  put<uint32_t>(v, 64);
  put<uint32_t>(v, uint32_t(model) << 4);
  v.insert(v.end(), {'V', 'X', 'L', 'A', 'Y', 'O', 'U', 'T'});
  return v;
}

// Loads the image in a child: true when it loads (and its first word reads
// back), false when the loader stops the child with abort(). Any other end of
// the child fails the test.
bool loads(const std::string &path) {
  std::cout << std::flush;
  const pid_t pid = fork();
  if (pid < 0) {
    std::perror("fork");
    std::exit(2);
  }
  if (pid == 0) {
    const struct rlimit no_core = {0, 0};
    setrlimit(RLIMIT_CORE, &no_core);
    RAM ram(1ull << 33, 4096);
    ram.loadVxImage(path.c_str());
    uint32_t w = 0;
    ram.read(&w, kBase, sizeof(w));
    _exit(w == kWord ? 0 : 3);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) != pid) {
    std::perror("waitpid");
    std::exit(2);
  }
  if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
    return true;
  }
  if (WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT) {
    return false;
  }
  if (WIFEXITED(status) && WEXITSTATUS(status) == 3) {
    std::cerr << "the image loaded but its word did not read back" << std::endl;
  } else {
    std::cerr << "the loader ended the child with status " << status << std::endl;
  }
  std::exit(1);
}

} // namespace

int main() {
  const VxFpRegs device = VxFpRegs::DEVICE_FP;
  const VxFpRegs models[] = {VxFpRegs::Unknown, VxFpRegs::None, VxFpRegs::F, VxFpRegs::X};
  int errors = 0;
  for (auto m : models) {
    const std::string path = "fp_regs_" + std::to_string(int(m)) + ".vxbin";
    const auto img = make_image(m);
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f || std::fwrite(img.data(), 1, img.size(), f) != img.size() || std::fclose(f) != 0) {
      std::perror(path.c_str());
      return 2;
    }
    const bool expect = (m == VxFpRegs::Unknown || m == VxFpRegs::None || m == device);
    const bool got = loads(path);
    std::cout << "image " << vx_fp_regs_name(m) << " on a device of " << vx_fp_regs_name(device) << ": "
              << (got ? "loads" : "refused") << (got == expect ? "" : "  <-- WRONG") << std::endl;
    if (got != expect) {
      ++errors;
    }
    std::remove(path.c_str());
  }
  if (errors != 0) {
    std::cout << "FAILED!" << std::endl;
    return 1;
  }
  std::cout << "PASSED!" << std::endl;
  return 0;
}
