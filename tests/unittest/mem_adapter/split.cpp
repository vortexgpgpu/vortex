// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <stdexcept>
#include "split_read_responses.h"

namespace {

struct Beat {
  uint64_t tag;
  uint32_t data;
};

using Split = vortex::SplitReadResponses<Beat>;

void check_absent(Split& split, unsigned port) {
  if (split.offer(port))
    throw std::runtime_error("split response bypassed an incomplete line or a stalled beat");
}

Beat response(unsigned id) {
  return {(uint64_t{1} << 50) + 73 * id, 0xdead0000u + 3 * id};
}

void check_beat(Split& split, unsigned port, unsigned id) {
  auto* beat = split.offer(port);
  auto expected = response(id);
  if (!beat || beat->tag != expected.tag || beat->data != expected.data)
    throw std::runtime_error("split response lost its pin tag, data or beat position");
}

} // namespace

void test_split_read_responses() {
  Split split(32, 64, 2, 2);
  // Across interleaved pins both the requests and completions can arrive
  // tail first. A stalled offer keeps its data while another source completes.
  auto a1 = split.accept(0, 0x120, 1);
  auto a0 = split.accept(0, 0x100, 0);
  split.complete(a1, response(1));
  check_absent(split, 0);
  check_absent(split, 1);
  split.complete(a0, response(0));
  check_beat(split, 0, 0);
  split.complete(split.accept(1, 0x180, 0), response(2));
  split.complete(split.accept(1, 0x1a0, 1), response(3));
  check_beat(split, 0, 0);
  split.accepted(0);

  // Pin acceptance can end in a subtree buffer. A pending delivery blocks
  // switching pins for this source while the other source advances.
  check_absent(split, 1);
  check_beat(split, 0, 2);
  split.accepted(0);
  split.delivered(1);
  check_beat(split, 1, 3);
  split.delivered(0);
  check_beat(split, 1, 3);
  split.accepted(1);
  split.delivered(1);
  check_beat(split, 1, 1);
  split.accepted(1);
  split.delivered(0);
  check_absent(split, 0);
  check_absent(split, 1);

  // The same address can be read again after delivery. Its tail can still
  // be waiting for a request tag when the first beat releases its credit.
  split.complete(split.accept(0, 0x100, 0), response(4));
  check_beat(split, 0, 4);
  split.accepted(0);
  split.delivered(0);
  check_absent(split, 1);
  auto last = split.accept(0, 0x120, 1);
  check_absent(split, 1);
  split.complete(last, response(5));
  check_beat(split, 1, 5);
  split.reset();
  check_absent(split, 0);
  check_absent(split, 1);

  // Contiguous-bank mapping carries all beats along one ordered pin. A run
  // can enter the switch at one beat per clock before any delivery is seen.
  Split contiguous(16, 64, 1, 2);
  for (unsigned b = 4; b-- > 0;) {
    contiguous.complete(contiguous.accept(0, 0x100 + 16 * b, 0), response(b));
  }
  for (unsigned b = 0; b < 4; ++b) {
    check_beat(contiguous, 0, b);
    contiguous.accepted(0);
  }
  check_absent(contiguous, 0);
  for (unsigned b = 0; b < 4; ++b) {
    contiguous.delivered(0);
  }
  check_absent(contiguous, 0);
}
