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

// vx_ldm/vx_stm fragment uops against the tensor core's operand layout.
//
// Every uop of a shape moves a register word the MMA reads, each word once:
// a whole register for an unpacked fragment (XLEN 32) or a K-paired packed
// one, whose two words are adjacent in the interleaved fragment, and one word
// for the other packed registers, at the address of the element the MMA reads
// from that word. A packed word shape moves all first words before any second
// word. Shapes 6 and 7 decode only on a packed core with two B sub-blocks.

#include <cstdint>
#include <cstdio>
#include <map>
#include <utility>

#include "fragment_layout.h"

using namespace vortex::frag;

namespace {

int failures = 0;

void fail(const char *shape, const char *what, uint32_t e) {
  printf("FAILED: shape %s uop %u: %s\n", shape, e, what);
  ++failures;
}

// The element the MMA reads from register word (reg, word): its row group
// and column, the address a word uop must use.
struct Elem {
  uint32_t grp, col;
};

using Layout = std::map<std::pair<uint32_t, uint32_t>, Elem>;

constexpr uint32_t kWordK = 1u << kLdmLgCsK;
constexpr uint32_t kWordN = 1u << kLdmLgCsN;

// The column of k-step (n-step) s in the lane's address frame: interleaved
// fragments put a pair's two words side by side.
uint32_t col_of(uint32_t s, uint32_t lg_cs, bool interleave) {
  return interleave ? ldm_col_i(s, lg_cs) : (s << lg_cs);
}

// The MMA's operand layout, from the offsets the tensor core reads with.
// Shapes 0 and 2 interleave K when packed; shapes 6 and 7 do not.
Layout layout_a(bool m_pair, bool interleave) {
  Layout l;
  for (uint32_t m = 0; m < cfg::m_steps; ++m) {
    for (uint32_t k = 0; k < cfg::k_steps; ++k) {
      Elem el{m, col_of(k, kLdmLgCsK, interleave)};
      if (!kPacked) {
        l[{ra_off(m, k), kLdmWhole}] = el;
      } else if (m_pair) {
        l[{pa_off_m(m / 2, k), m & 1}] = el;
      } else {
        l[{pa_off_k(m, k / 2), k & 1}] = el;
      }
    }
  }
  return l;
}

Layout layout_b(bool interleave) {
  Layout l;
  uint32_t rows = cfg::n_steps >> kLgBSb;
  for (uint32_t n = 0; n < rows; ++n) {
    for (uint32_t k = 0; k < cfg::k_steps; ++k) {
      Elem el{n, col_of(k, kLdmLgCsK, interleave)};
      if (!kPacked) {
        l[{rb_off(n << kLgBSb, k), kLdmWhole}] = el;
      } else if (!interleave || !kKPairOk) {
        l[{pb_off_m(n, k / 2), k & 1}] = el;
      } else {
        l[{pb_off_k(n, k / 2), k & 1}] = el;
      }
    }
  }
  return l;
}

// C, n over the B register's columns; K pairing interleaves N.
Layout layout_c(bool m_pair) {
  Layout l;
  for (uint32_t m = 0; m < cfg::m_steps; ++m) {
    for (uint32_t n = 0; n < cfg::n_steps; ++n) {
      Elem el{m, col_of(n, kLdmLgCsN, kPacked && !m_pair)};
      if (!kPacked) {
        l[{rc_off(m, n), kLdmWhole}] = el;
      } else if (m_pair) {
        l[{pc_off_m(m / 2, n), m & 1}] = el;
      } else {
        l[{pc_off_k(m, n / 2), n & 1}] = el;
      }
    }
  }
  return l;
}

// The WGMMA RS-mode A fragment (shape 6 with imm[3]): register k holds rows 0
// and 1 of k-step k, two k-steps.
Layout layout_a_rs() {
  Layout l;
  for (uint32_t k = 0; k < 2; ++k) {
    for (uint32_t m = 0; m < 2; ++m) {
      l[{k, m}] = {m, k * kWordK};
    }
  }
  return l;
}

// The warp-group C chunk: register n holds rows 0 and 1 (two registers
// unpacked).
Layout layout_wgc() {
  Layout l;
  for (uint32_t n = 0; n < 4; ++n) {
    for (uint32_t m = 0; m < 2; ++m) {
      if (kPacked) {
        l[{n, m}] = {m, n * kWordN};
      } else {
        l[{2 * n + m, kLdmWhole}] = {m, n * kWordN};
      }
    }
  }
  return l;
}

void check(const char *name, uint32_t shape, const Layout &want) {
  if (!ldm_valid(shape)) {
    fail(name, "shape not valid", 0);
    return;
  }
  bool whole = ldm_whole(shape);
  uint32_t count = ldm_count(shape);
  uint32_t words = 0;
  std::map<std::pair<uint32_t, uint32_t>, uint32_t> seen;
  for (uint32_t e = 0; e < count; ++e) {
    auto u = ldm_uop(shape, e);
    if (whole) {
      // both words of the register, adjacent in memory
      if (u.word != kLdmWhole) {
        fail(name, "K-paired register moved by words", e);
        continue;
      }
      for (uint32_t w = 0; w < 2; ++w) {
        auto it = want.find({u.reg_off, w});
        if (it == want.end()) {
          fail(name, "register word not in the operand layout", e);
          continue;
        }
        if (it->second.grp != u.grp || it->second.col != u.col + 4 * w) {
          fail(name, "word address", e);
        }
        if (seen[{u.reg_off, w}]++) {
          fail(name, "register word moved twice", e);
        }
        ++words;
      }
      continue;
    }
    if (kPacked && u.word == kLdmWhole) {
      fail(name, "packed word shape moves a whole register", e);
      continue;
    }
    if (kPacked && u.word != (e >= count / 2 ? 1u : 0u)) {
      fail(name, "second word before every first word", e);
    }
    auto it = want.find({u.reg_off, u.word});
    if (it == want.end()) {
      fail(name, "register word not in the operand layout", e);
      continue;
    }
    if (it->second.grp != u.grp || it->second.col != u.col) {
      fail(name, "word address", e);
    }
    if (seen[{u.reg_off, u.word}]++) {
      fail(name, "register word moved twice", e);
    }
    ++words;
  }
  if (words != want.size()) {
    printf("FAILED: shape %s: %u of %zu register words moved\n", name, words, want.size());
    ++failures;
  }
}

} // namespace

int main() {
  bool k_pair = kPacked && kKPairOk;
  check("A", kLdmA, layout_a(!k_pair, kPacked));
  check("B", kLdmB, layout_b(kPacked));
  check("C", kLdmC, layout_c(!k_pair));
  check("WgC", kLdmWgC, layout_wgc());
  if (k_pair) {
    // the MX formats pair along M and interleave nothing; their C is the
    // warp-group chunk's
    check("AM", kLdmAM, layout_a(true, false));
    check("BM", kLdmBM, layout_b(false));
    check("AMh", kLdmAMh, layout_a_rs());
    // imm[3] selects it on shape 6 only, and leaves the offset imm[11:4]
    if (ldm_shape(0x26 | 0x8) != kLdmAMh || ldm_offset(0x26 | 0x8, kLdmAMh) != 0x20 || ldm_shape(0x28 | kLdmA) != kLdmA) {
      printf("FAILED: shape 6 imm[3] decode\n");
      ++failures;
    }
    auto c = layout_c(true), wgc = layout_wgc();
    if (c.size() != wgc.size()) {
      printf("FAILED: M-paired C and the warp-group chunk differ in size\n");
      ++failures;
    }
    for (auto &[rw, elem] : c) {
      auto it = wgc.find(rw);
      if (it == wgc.end() || it->second.grp != elem.grp || it->second.col != elem.col) {
        printf("FAILED: M-paired C is not the warp-group chunk's layout\n");
        ++failures;
        break;
      }
    }
  } else if (ldm_valid(kLdmAM) || ldm_valid(kLdmBM) || ldm_shape(kLdmAM | 0x8) != kLdmAM) {
    printf("FAILED: shapes 6 and 7 decode without packed K pairing\n");
    ++failures;
  }
  if (failures != 0) {
    printf("ldm_layout (XLEN %d, %d threads): %d failures\n", VX_CFG_XLEN, VX_CFG_NUM_THREADS, failures);
    return 1;
  }
  printf("ldm_layout (XLEN %d, %d threads): PASSED\n", VX_CFG_XLEN, VX_CFG_NUM_THREADS);
  return 0;
}
