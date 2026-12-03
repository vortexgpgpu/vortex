#pragma once

#include <iostream>
#include <vector>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vortex.h>
#include <VX_types.h>
#include "common.h"

void cleanup();

#define RT_CHECK(_expr)                                       \
   do {                                                       \
     int _ret = _expr;                                        \
     if (0 == _ret) break;                                    \
     printf("Error: '%s' returned %d!\n", #_expr, (int)_ret); \
     cleanup();                                               \
     exit(-1);                                                \
   } while (false)

class ITestCase;

class TestSuite {
public:
  TestSuite(vx_device_h device);
  ~TestSuite();

  ITestCase* get_test(int testid) const { return _tests.at(testid); }
  void add_test(ITestCase* t) { _tests.push_back(t); }
  size_t size() const { return _tests.size(); }
  vx_device_h device() const { return device_; }

private:
  std::vector<ITestCase*> _tests;
  vx_device_h device_;
};

class ITestCase {
public:
  ITestCase(TestSuite* suite, const char* name) : suite_(suite), name_(name) {}
  virtual ~ITestCase() {}

  TestSuite* suite() const { return suite_; }
  const char* name() const { return name_; }

  // Initialize the shared word and per-hart buffer to test-specific
  // initial values. `n` is num_harts (size of per_hart buffer in u32s).
  virtual void setup(uint32_t n, uint32_t* shared, uint32_t* per_hart) = 0;

  // Validate the post-run shared word and per-hart buffer.
  // Returns 0 on pass, error count on fail.
  virtual int verify(uint32_t n, uint32_t iters,
                     const uint32_t* shared, const uint32_t* per_hart) = 0;

protected:
  TestSuite* suite_;
  const char* const name_;
};

// 0) AMOADD hammer: each hart does +1 iter times. Final = n * iters.
class Test_AMOADD : public ITestCase {
public:
  Test_AMOADD(TestSuite* s) : ITestCase(s, "amoadd") {}
  void setup(uint32_t, uint32_t* shared, uint32_t* /*ph*/) override {
    *shared = 0;
  }
  int verify(uint32_t n, uint32_t iters,
             const uint32_t* shared, const uint32_t* /*ph*/) override {
    uint32_t expected = n * iters;
    if (*shared != expected) {
      std::cout << "  shared=" << *shared << " expected=" << expected << std::endl;
      return 1;
    }
    return 0;
  }
};

// 1) AMOOR hammer: each hart sets bit (hart_id % 32) idempotently.
//    Final = OR of all such bits = 0xFFFFFFFF for n>=32 (all bits 0..31 hit),
//    else (1 << n) - 1.
class Test_AMOOR : public ITestCase {
public:
  Test_AMOOR(TestSuite* s) : ITestCase(s, "amoor") {}
  void setup(uint32_t, uint32_t* shared, uint32_t*) override { *shared = 0; }
  int verify(uint32_t n, uint32_t /*iters*/,
             const uint32_t* shared, const uint32_t*) override {
    uint32_t expected = 0;
    for (uint32_t h = 0; h < n; ++h) expected |= 1u << (h & 31);
    if (*shared != expected) {
      std::cout << "  shared=0x" << std::hex << *shared
                << " expected=0x" << expected << std::dec << std::endl;
      return 1;
    }
    return 0;
  }
};

// 2) AMOAND hammer: start all-ones, each hart clears bit (hart_id % 32).
class Test_AMOAND : public ITestCase {
public:
  Test_AMOAND(TestSuite* s) : ITestCase(s, "amoand") {}
  void setup(uint32_t, uint32_t* shared, uint32_t*) override {
    *shared = 0xffffffff;
  }
  int verify(uint32_t n, uint32_t /*iters*/,
             const uint32_t* shared, const uint32_t*) override {
    uint32_t cleared = 0;
    for (uint32_t h = 0; h < n; ++h) cleared |= 1u << (h & 31);
    uint32_t expected = ~cleared;
    if (*shared != expected) {
      std::cout << "  shared=0x" << std::hex << *shared
                << " expected=0x" << expected << std::dec << std::endl;
      return 1;
    }
    return 0;
  }
};

// 3) AMOXOR hammer: each hart toggles its bit twice per iter. Final = initial.
class Test_AMOXOR : public ITestCase {
public:
  Test_AMOXOR(TestSuite* s) : ITestCase(s, "amoxor") {}
  void setup(uint32_t, uint32_t* shared, uint32_t*) override {
    *shared = 0xa5a5a5a5;
  }
  int verify(uint32_t /*n*/, uint32_t /*iters*/,
             const uint32_t* shared, const uint32_t*) override {
    if (*shared != 0xa5a5a5a5) {
      std::cout << "  shared=0x" << std::hex << *shared
                << " expected=0xa5a5a5a5" << std::dec << std::endl;
      return 1;
    }
    return 0;
  }
};

// 4) AMOMAX hammer (signed): each hart writes its hart_id. Final = n - 1.
class Test_AMOMAX : public ITestCase {
public:
  Test_AMOMAX(TestSuite* s) : ITestCase(s, "amomax") {}
  void setup(uint32_t, uint32_t* shared, uint32_t*) override {
    // INT32_MIN as initial so any unsigned hart_id wins.
    *shared = 0x80000000u;
  }
  int verify(uint32_t n, uint32_t /*iters*/,
             const uint32_t* shared, const uint32_t*) override {
    int32_t got = (int32_t)*shared;
    int32_t expected = (int32_t)(n - 1);
    if (got != expected) {
      std::cout << "  shared=" << got << " expected=" << expected << std::endl;
      return 1;
    }
    return 0;
  }
};

// 5) AMOMINU hammer (unsigned): each hart writes its hart_id (≥ 0).
//    Final = 0 (the lowest hart_id always wins).
class Test_AMOMINU : public ITestCase {
public:
  Test_AMOMINU(TestSuite* s) : ITestCase(s, "amominu") {}
  void setup(uint32_t, uint32_t* shared, uint32_t*) override {
    *shared = 0xffffffffu;
  }
  int verify(uint32_t /*n*/, uint32_t /*iters*/,
             const uint32_t* shared, const uint32_t*) override {
    if (*shared != 0) {
      std::cout << "  shared=0x" << std::hex << *shared
                << " expected=0" << std::dec << std::endl;
      return 1;
    }
    return 0;
  }
};

// 6) AMOSWAP exchange: each hart swaps in its hart_id; per-hart obs[]
//    captures last observed-old value. Validate:
//    - final shared is some hart_id (0..n-1) — some hart wrote it last.
//    - every observed value is either initial sentinel or a valid hart_id.
class Test_AMOSWAP : public ITestCase {
public:
  Test_AMOSWAP(TestSuite* s) : ITestCase(s, "amoswap") {}
  void setup(uint32_t n, uint32_t* shared, uint32_t* per_hart) override {
    *shared = 0xdeadbeefu; // sentinel (not a hart_id)
    for (uint32_t i = 0; i < n; ++i) per_hart[i] = 0xdeadbeefu;
  }
  int verify(uint32_t n, uint32_t /*iters*/,
             const uint32_t* shared, const uint32_t* per_hart) override {
    int errors = 0;
    if (*shared >= n) {
      std::cout << "  final shared=" << *shared
                << " not a valid hart_id (n=" << n << ")" << std::endl;
      ++errors;
    }
    for (uint32_t h = 0; h < n; ++h) {
      uint32_t obs = per_hart[h];
      bool ok = (obs == 0xdeadbeefu) || (obs < n);
      if (!ok) {
        std::cout << "  hart " << h << " observed garbage=0x" << std::hex
                  << obs << std::dec << std::endl;
        ++errors;
      }
    }
    return errors;
  }
};

// 7) LR/SC counter (lock-free): final = n * iters.
class Test_LRSC_COUNTER : public ITestCase {
public:
  Test_LRSC_COUNTER(TestSuite* s) : ITestCase(s, "lrsc_counter") {}
  void setup(uint32_t n, uint32_t* shared, uint32_t* per_hart) override {
    *shared = 0;
    for (uint32_t i = 0; i < n; ++i) per_hart[i] = 0;
  }
  int verify(uint32_t n, uint32_t iters,
             const uint32_t* shared, const uint32_t* /*ph*/) override {
    uint32_t expected = n * iters;
    if (*shared != expected) {
      std::cout << "  shared=" << *shared << " expected=" << expected << std::endl;
      return 1;
    }
    return 0;
  }
};

// 8) AMOADD.W.AQRL hammer: same expected as Test_AMOADD. Validates
//    the .aqrl encoding path; under SimX's SC ordering the observable
//    result is identical to the plain variant.
class Test_AMOADD_AQRL : public ITestCase {
public:
  Test_AMOADD_AQRL(TestSuite* s) : ITestCase(s, "amoadd_aqrl") {}
  void setup(uint32_t, uint32_t* shared, uint32_t*) override { *shared = 0; }
  int verify(uint32_t n, uint32_t iters,
             const uint32_t* shared, const uint32_t*) override {
    uint32_t expected = n * iters;
    if (*shared != expected) {
      std::cout << "  shared=" << *shared << " expected=" << expected << std::endl;
      return 1;
    }
    return 0;
  }
};

// 9) LR.W.AQ / SC.W.RL counter: same expected as Test_LRSC_COUNTER.
//    Validates the .aq / .rl encoding paths.
class Test_LRSC_COUNTER_AQRL : public ITestCase {
public:
  Test_LRSC_COUNTER_AQRL(TestSuite* s) : ITestCase(s, "lrsc_counter_aqrl") {}
  void setup(uint32_t /*n*/, uint32_t* shared, uint32_t*) override {
    *shared = 0;
  }
  int verify(uint32_t n, uint32_t iters,
             const uint32_t* shared, const uint32_t*) override {
    uint32_t expected = n * iters;
    if (*shared != expected) {
      std::cout << "  shared=" << *shared << " expected=" << expected << std::endl;
      return 1;
    }
    return 0;
  }
};

// 10) Atomic reduction (CUDA atomicAdd reduction). per_hart[h] = h+1
//     supplied by host; kernel atomicAdds each into shared. Expected
//     final = sum_{h=0..n-1} (h+1) = n*(n+1)/2.
class Test_ATOMIC_REDUCTION : public ITestCase {
public:
  Test_ATOMIC_REDUCTION(TestSuite* s) : ITestCase(s, "atomic_reduction") {}
  void setup(uint32_t n, uint32_t* shared, uint32_t* per_hart) override {
    *shared = 0;
    for (uint32_t i = 0; i < n; ++i) per_hart[i] = i + 1;
  }
  int verify(uint32_t n, uint32_t /*iters*/,
             const uint32_t* shared, const uint32_t*) override {
    uint32_t expected = n * (n + 1) / 2;
    if (*shared != expected) {
      std::cout << "  shared=" << *shared << " expected=" << expected << std::endl;
      return 1;
    }
    return 0;
  }
};

// 11) Atomic critical section (CUDA atomicCAS spinlock). Only thread 0
//     of each warp participates. Active harts = num_cores * num_warps
//     = num_harts / num_threads. Final counter = active * iters; lock must end at 0.
class Test_ATOMIC_CRITICAL : public ITestCase {
public:
  Test_ATOMIC_CRITICAL(TestSuite* s, uint32_t num_threads_per_warp)
    : ITestCase(s, "atomic_critical")
    , num_threads_(num_threads_per_warp) {}
  void setup(uint32_t /*n*/, uint32_t* shared, uint32_t* per_hart) override {
    *shared = 0;
    per_hart[0] = 0;  // lock starts unheld
  }
  int verify(uint32_t n, uint32_t iters,
             const uint32_t* shared, const uint32_t* per_hart) override {
    int errors = 0;
    uint32_t active   = n / num_threads_;          // one thread per warp
    uint32_t expected = active * iters;
    if (*shared != expected) {
      std::cout << "  counter=" << *shared << " expected=" << expected
                << " (active_harts=" << active << ")" << std::endl;
      ++errors;
    }
    if (per_hart[0] != 0) {
      std::cout << "  lock not released, lock=" << per_hart[0] << std::endl;
      ++errors;
    }
    return errors;
  }
private:
  uint32_t num_threads_;
};

// 12) Issuer self-consistency: each hart caches its own private word,
//     atomically increments it, and must observe the increment via a
//     later plain load. Final per_hart[hid] == 1 for every hart. Fails
//     when a non-LLC cache does not invalidate the issuer's stale copy
//     on the AMO (post-AMO plain load returns the pre-AMO value).
class Test_SELF_CONSISTENCY : public ITestCase {
public:
  Test_SELF_CONSISTENCY(TestSuite* s) : ITestCase(s, "self_consistency") {}
  void setup(uint32_t n, uint32_t* /*shared*/, uint32_t* per_hart) override {
    for (uint32_t h = 0; h < n; ++h) per_hart[h] = 0;
  }
  int verify(uint32_t n, uint32_t /*iters*/,
             const uint32_t* /*shared*/, const uint32_t* per_hart) override {
    int errors = 0;
    for (uint32_t h = 0; h < n; ++h) {
      if (per_hart[h] != 1) {
        if (errors < 4)
          std::cout << "  hart " << h << " observed " << per_hart[h]
                    << " expected 1 (stale post-AMO load)" << std::endl;
        ++errors;
      }
    }
    return errors;
  }
};

// 13) LMEM AMOADD hammer: the same contention as amoadd, on local memory, so
//     the LMEM banks resolve the read-modify-write rather than the dcache.
//     Local memory is per-workgroup, so each group's leader publishes its
//     group's final count and the published values sum to n * iters -- a closed
//     form independent of how the launch was shaped into groups.
class Test_AMOADD_LMEM : public ITestCase {
public:
  Test_AMOADD_LMEM(TestSuite* s) : ITestCase(s, "amoadd_lmem") {}
  void setup(uint32_t n, uint32_t* /*shared*/, uint32_t* per_hart) override {
    for (uint32_t h = 0; h < n; ++h) per_hart[h] = 0;
  }
  int verify(uint32_t n, uint32_t iters,
             const uint32_t* /*shared*/, const uint32_t* per_hart) override {
    uint64_t total = 0;
    uint32_t groups = 0;
    for (uint32_t h = 0; h < n; ++h) {
      if (per_hart[h] != 0) { total += per_hart[h]; ++groups; }
    }
    uint64_t expected = (uint64_t)n * iters;
    if (groups == 0) {
      std::cout << "  no group published a count -- the kernel did not run"
                << std::endl;
      return 1;
    }
    if (total != expected) {
      std::cout << "  published total=" << total << " expected=" << expected
                << " across " << groups << " group(s)" << std::endl;
      return 1;
    }
    return 0;
  }
};

// 14) LMEM LR/SC counter: the lock-free retry of test 7 on local memory, so
//     the LMEM banks resolve the reservation. Published per-group counts sum
//     to n * iters, independent of how the launch was shaped into groups.
class Test_LRSC_LMEM : public ITestCase {
public:
  Test_LRSC_LMEM(TestSuite* s) : ITestCase(s, "lrsc_lmem") {}
  void setup(uint32_t n, uint32_t* /*shared*/, uint32_t* per_hart) override {
    for (uint32_t h = 0; h < n; ++h) per_hart[h] = 0;
  }
  int verify(uint32_t n, uint32_t iters,
             const uint32_t* /*shared*/, const uint32_t* per_hart) override {
    uint64_t total = 0;
    uint32_t groups = 0;
    for (uint32_t h = 0; h < n; ++h) {
      if (per_hart[h] != 0) { total += per_hart[h]; ++groups; }
    }
    uint64_t expected = (uint64_t)n * iters;
    if (groups == 0) {
      std::cout << "  no group published a count -- no store-conditional succeeded"
                << std::endl;
      return 1;
    }
    if (total != expected) {
      std::cout << "  published total=" << total << " expected=" << expected
                << " across " << groups << " group(s)" << std::endl;
      return 1;
    }
    return 0;
  }
};

// 15) LMEM AMO op sweep: swap, and, or, xor, min, max, minu and maxu on local
//     memory. Each group's leader checks its group's final words in the kernel
//     and publishes the mismatch count with the group marker.
class Test_AMO_OPS_LMEM : public ITestCase {
public:
  Test_AMO_OPS_LMEM(TestSuite* s) : ITestCase(s, "amo_ops_lmem") {}
  void setup(uint32_t n, uint32_t* /*shared*/, uint32_t* per_hart) override {
    for (uint32_t h = 0; h < n; ++h) per_hart[h] = 0;
  }
  int verify(uint32_t n, uint32_t /*iters*/,
             const uint32_t* /*shared*/, const uint32_t* per_hart) override {
    uint32_t groups = 0, mismatches = 0;
    for (uint32_t h = 0; h < n; ++h) {
      uint32_t v = per_hart[h];
      if (v >= CAS_LMEM_GROUP_MARK) { ++groups; v -= CAS_LMEM_GROUP_MARK; }
      mismatches += v;
    }
    if (groups == 0) {
      std::cout << "  no group published -- the kernel did not run" << std::endl;
      return 1;
    }
    if (mismatches != 0) {
      std::cout << "  " << mismatches << " wrong final word(s) across "
                << groups << " group(s)" << std::endl;
      return 1;
    }
    return 0;
  }
};

// 16) Native compare-and-swap ladder: every hart races for each slot, so each
//     slot has exactly one winner. Summing the per-hart win counts checks the
//     per-lane return value, which a compare-and-swap that returned the wrong
//     old word would get wrong even while leaving the ladder itself plausible.
class Test_CAS_LADDER : public ITestCase {
public:
  Test_CAS_LADDER(TestSuite* s) : ITestCase(s, "cas_ladder") {}
  void setup(uint32_t n, uint32_t* shared, uint32_t* per_hart) override {
    for (uint32_t i = 0; i < n; ++i) per_hart[i] = 0;
    // The ladder lives in the shared region; iters slots, all unclaimed.
    for (uint32_t i = 0; i < CAS_LADDER_SLOTS; ++i) shared[i] = 0;
  }
  int verify(uint32_t n, uint32_t iters,
             const uint32_t* shared, const uint32_t* per_hart) override {
    const uint32_t slots = (iters < CAS_LADDER_SLOTS) ? iters : CAS_LADDER_SLOTS;
    uint64_t wins = 0;
    for (uint32_t h = 0; h < n; ++h) wins += per_hart[h];
    if (wins != slots) {
      std::cout << "  wins=" << wins << " expected=" << slots
                << " (each slot must have exactly one winner)" << std::endl;
      return 1;
    }
    // Every slot must hold some hart's claim, and no slot may still be empty.
    for (uint32_t i = 0; i < slots; ++i) {
      if (shared[i] == 0 || shared[i] > n) {
        std::cout << "  slot " << i << " holds " << shared[i]
                  << ", expected a claim in 1.." << n << std::endl;
        return 1;
      }
    }
    return 0;
  }
};

// 17) LMEM compare-and-swap ladder: the cas_ladder race on local memory, so
//     the LMEM banks resolve the swap and the returned old word. Each group
//     has its own ladder with exactly one winner per slot; the leaders' publish
//     marker carries the group count, so the win counts must sum to
//     groups * slots whatever the launch geometry.
class Test_CAS_LMEM : public ITestCase {
public:
  Test_CAS_LMEM(TestSuite* s) : ITestCase(s, "cas_lmem") {}
  void setup(uint32_t n, uint32_t* /*shared*/, uint32_t* per_hart) override {
    for (uint32_t h = 0; h < n; ++h) per_hart[h] = 0;
  }
  int verify(uint32_t n, uint32_t iters,
             const uint32_t* /*shared*/, const uint32_t* per_hart) override {
    const uint32_t slots = (iters < CAS_LMEM_SLOTS) ? iters : CAS_LMEM_SLOTS;
    uint64_t wins = 0;
    uint32_t groups = 0;
    for (uint32_t h = 0; h < n; ++h) {
      uint32_t v = per_hart[h];
      if (v >= CAS_LMEM_GROUP_MARK) { ++groups; v -= CAS_LMEM_GROUP_MARK; }
      wins += v;
    }
    if (groups == 0) {
      std::cout << "  no group published -- the kernel did not run" << std::endl;
      return 1;
    }
    uint64_t expected = (uint64_t)groups * slots;
    if (wins != expected) {
      std::cout << "  wins=" << wins << " expected=" << expected
                << " across " << groups << " group(s)"
                << " (each slot must have exactly one winner)" << std::endl;
      return 1;
    }
    return 0;
  }
};

// 20/21) LR/SC hart isolation (global / local memory; 16/17 without Zacas):
//     in each warp thread 0 holds an LR reservation while every other thread issues an SC to the
//     same word. A reservation belongs to one hart, so all those SCs must fail
//     and leave the word unwritten; thread 0's own SC may succeed or fail, but
//     the word must agree with what it reported.
class Test_LRSC_HART_ISOLATION : public ITestCase {
public:
  Test_LRSC_HART_ISOLATION(TestSuite *s, const char *name, uint32_t num_threads, bool lmem)
      : ITestCase(s, name)
      , num_threads_(num_threads)
      , lmem_(lmem) {}
  void setup(uint32_t n, uint32_t * /*shared*/, uint32_t *per_hart) override {
    for (uint32_t h = 0; h < n; ++h) {
      per_hart[h] = SENTINEL;
    }
  }
  int verify(uint32_t n, uint32_t /*iters*/,
             const uint32_t *shared, const uint32_t *per_hart) override {
    int errors = 0;
    uint32_t warps = 0;
    for (uint32_t w = 0; w + num_threads_ <= n; w += num_threads_) {
      if (per_hart[w] == SENTINEL) {
        continue; // warp not launched
      }
      ++warps;
      const uint32_t word = shared[w * 16 + 1]; // as thread 0 read it
      for (uint32_t t = 1; t < num_threads_; ++t) {
        if (per_hart[w + t] == 0) {
          if (errors < 8) {
            std::cout << "  hart " << (w + t) << " (warp hart " << w << ", thread " << t
                      << "): SC without a reservation succeeded" << std::endl;
          }
          ++errors;
        } else if (per_hart[w + t] == SENTINEL) {
          std::cout << "  hart " << (w + t) << " did not report" << std::endl;
          ++errors;
        }
      }
      const uint32_t expected = (per_hart[w] == 0) ? (LRSC_ISO_MARK + 0) : 0;
      if (word != expected || (!lmem_ && shared[w * 16] != word)) {
        if (errors < 8) {
          std::cout << "  warp hart " << w << ": word=0x" << std::hex << word
                    << " expected=0x" << expected << std::dec
                    << " (thread 0 SC " << (per_hart[w] == 0 ? "succeeded" : "failed") << ")"
                    << std::endl;
        }
        ++errors;
      }
    }
    if (warps == 0) {
      std::cout << "  no warp reported -- the kernel did not run" << std::endl;
      return 1;
    }
    return errors;
  }

private:
  static constexpr uint32_t SENTINEL = 0xdeadbeefu;
  uint32_t num_threads_;
  bool lmem_;
};

// 17) Compare-and-swap counter on global memory: each hart adds iters by
//     read/compare-and-swap retries from a nonzero base, so the final word is
//     base + n * iters only if every swap compared against the word it read.
class Test_CAS_COUNTER : public ITestCase {
public:
  Test_CAS_COUNTER(TestSuite* s) : ITestCase(s, "cas_counter") {}
  void setup(uint32_t, uint32_t* shared, uint32_t*) override {
    *shared = CAS_COUNTER_BASE;
  }
  int verify(uint32_t n, uint32_t iters,
             const uint32_t* shared, const uint32_t*) override {
    const uint32_t expected = CAS_COUNTER_BASE + n * iters;
    if (*shared != expected) {
      std::cout << "  shared=0x" << std::hex << *shared << " expected=0x"
                << expected << std::dec << std::endl;
      return 1;
    }
    return 0;
  }
};

// 18) Compare-and-swap counter on local memory: per-group counters from the same
//     nonzero base; the leaders' published increments sum to n * iters.
class Test_CAS_COUNTER_LMEM : public ITestCase {
public:
  Test_CAS_COUNTER_LMEM(TestSuite* s) : ITestCase(s, "cas_counter_lmem") {}
  void setup(uint32_t n, uint32_t* /*shared*/, uint32_t* per_hart) override {
    for (uint32_t h = 0; h < n; ++h) per_hart[h] = 0;
  }
  int verify(uint32_t n, uint32_t iters,
             const uint32_t* /*shared*/, const uint32_t* per_hart) override {
    uint64_t total = 0;
    uint32_t groups = 0;
    for (uint32_t h = 0; h < n; ++h) {
      if (per_hart[h] != 0) { total += per_hart[h]; ++groups; }
    }
    const uint64_t expected = (uint64_t)n * iters;
    if (groups == 0) {
      std::cout << "  no group published a count -- the kernel did not run"
                << std::endl;
      return 1;
    }
    if (total != expected) {
      std::cout << "  published total=" << total << " expected=" << expected
                << " across " << groups << " group(s)" << std::endl;
      return 1;
    }
    return 0;
  }
};


class Test_AMOADD_SCATTER : public ITestCase {
public:
  Test_AMOADD_SCATTER(TestSuite* s) : ITestCase(s, "amoadd_scatter") {}
  void setup(uint32_t n, uint32_t* shared, uint32_t*) override {
    for (uint32_t l = 0; l < AMO_SCATTER_LINES; ++l) {
      shared[n * 16 + l * 16] = 0;
    }
  }
  int verify(uint32_t n, uint32_t iters, const uint32_t* shared, const uint32_t*) override {
    std::vector<uint32_t> want(AMO_SCATTER_LINES, 0);
    for (uint32_t h = 0; h < n; ++h) {
      for (uint32_t i = 0; i < iters; ++i) {
        ++want[amo_scatter_line(h, i, n)];
      }
    }
    int errors = 0;
    for (uint32_t l = 0; l < AMO_SCATTER_LINES; ++l) {
      if (shared[n * 16 + l * 16] != want[l] && errors++ < 4) {
        std::cout << "  line " << l << "=" << shared[n * 16 + l * 16]
                  << " expected=" << want[l] << std::endl;
      }
    }
    return errors;
  }
};

// Each word of the burst lines counts the atomics its harts made.
class Test_AMO_LINE_BURST : public ITestCase {
public:
  Test_AMO_LINE_BURST(TestSuite* s) : ITestCase(s, "amo_line_burst") {}
  void setup(uint32_t n, uint32_t* shared, uint32_t*) override {
    for (uint32_t w = 0; w < AMO_SCATTER_LINES * 16; ++w) {
      shared[n * 16 + w] = 0;
    }
  }
  int verify(uint32_t n, uint32_t iters, const uint32_t* shared, const uint32_t*) override {
    std::vector<uint32_t> want(AMO_SCATTER_LINES * 16, 0);
    for (uint32_t i = 0; i < iters; ++i) {
      for (uint32_t h = 0; h < n; ++h) {
        ++want[amo_burst_line(i, h / AMO_BURST_HARTS) * 16 + (h % AMO_BURST_HARTS)];
      }
    }
    int errors = 0;
    for (uint32_t w = 0; w < AMO_SCATTER_LINES * 16; ++w) {
      if (shared[n * 16 + w] != want[w] && errors++ < 4) {
        std::cout << "  line " << (w / 16) << " word " << (w % 16) << "=" << shared[n * 16 + w]
                  << " expected=" << want[w] << std::endl;
      }
    }
    return errors;
  }
};

// Misaligned atomics trap precisely and change nothing from the LSU packet
// holding the first misaligned lane on; aligned ones still run.
class Test_AMO_MISALIGNED : public ITestCase {
public:
  Test_AMO_MISALIGNED(TestSuite* s, uint32_t num_threads_per_warp)
    : ITestCase(s, "amo_misaligned"), num_threads_(num_threads_per_warp) {}
  void setup(uint32_t n, uint32_t* shared, uint32_t*) override {
    for (uint32_t h = 0; h < n; ++h)
      for (uint32_t k = 0; k < AMO_MIS_BYTES / 4; ++k)
        shared[h * (AMO_MIS_BYTES / 4) + k] = amo_mis_word(h, k);
  }
  int verify(uint32_t n, uint32_t,
             const uint32_t* shared, const uint32_t* per_hart) override {
    const uint32_t st = AMO_MIS_CAUSE_AMO, ld = AMO_MIS_CAUSE_LOAD;
    const uint32_t cas = VX_CFG_EXT_ZACAS_ENABLED ? st : 0u;
    // a warp of one LSU packet, or of one SIMD slice, has no misaligned lane
    // in the packet and slice tries
    const bool packets = num_threads_ > VX_CFG_NUM_LSU_LANES;
    const bool slices  = num_threads_ > VX_CFG_SIMD_WIDTH;
    const uint32_t expected = st | (ld << 4) | (st << 8) | (cas << 12) | (st << 16)
                            | ((packets ? st : 0u) << 24) | ((slices ? st : 0u) << 28);
    const uint32_t last = AMO_MIS_BYTES / 4 - 1;
    int errors = 0;
    for (uint32_t h = 0; h < n; ++h) {
      if (per_hart[h] != expected && errors++ < 4) {
        std::cout << "  hart " << h << " causes=0x" << std::hex << per_hart[h]
                  << " expected=0x" << expected << std::dec << std::endl;
      }
      const uint32_t lane = h % num_threads_;
      for (uint32_t k = 0; k < AMO_MIS_BYTES / 4; ++k) {
        // word 3 takes the aligned atomic; words 5 and 8 the lanes ahead of
        // the misaligned packet and slice
        const bool add = (k == 3)
                      || (k == 5 && lane < VX_CFG_NUM_LSU_LANES)
                      || (k == 8 && lane < VX_CFG_SIMD_WIDTH);
        const uint32_t want = (k == last) ? 0x1ffu : amo_mis_word(h, k) + (add ? 1u : 0u);
        if (shared[h * (AMO_MIS_BYTES / 4) + k] != want && errors++ < 4) {
          std::cout << "  hart " << h << " word " << k << "=0x" << std::hex
                    << shared[h * (AMO_MIS_BYTES / 4) + k] << " expected=0x" << want
                    << std::dec << std::endl;
        }
      }
    }
    return errors;
  }

private:
  uint32_t num_threads_;
};


inline TestSuite::TestSuite(vx_device_h device) : device_(device) {
  // Test_ATOMIC_CRITICAL needs to know VX_CFG_NUM_THREADS to compute the
  // expected count; query it from the device caps.
  uint64_t num_threads = 0;
  vx_dev_caps(device, VX_CAPS_NUM_THREADS, &num_threads);

  add_test(new Test_AMOADD(this));
  add_test(new Test_AMOOR(this));
  add_test(new Test_AMOAND(this));
  add_test(new Test_AMOXOR(this));
  add_test(new Test_AMOMAX(this));
  add_test(new Test_AMOMINU(this));
  add_test(new Test_AMOSWAP(this));
  add_test(new Test_LRSC_COUNTER(this));
  add_test(new Test_AMOADD_AQRL(this));
  add_test(new Test_LRSC_COUNTER_AQRL(this));
  add_test(new Test_ATOMIC_REDUCTION(this));
  add_test(new Test_ATOMIC_CRITICAL(this, (uint32_t)num_threads));
  add_test(new Test_SELF_CONSISTENCY(this));
  add_test(new Test_AMOADD_LMEM(this));
  add_test(new Test_LRSC_LMEM(this));
  add_test(new Test_AMO_OPS_LMEM(this));
#if VX_CFG_EXT_ZACAS_ENABLED
  // Native compare-and-swap only exists when Zacas is built in. Without it a
  // compare-exchange lowers to an LR/SC retry loop, which is the construct
  // this instruction exists to replace and which does not survive contention.
  add_test(new Test_CAS_LADDER(this));
  add_test(new Test_CAS_LMEM(this));
  add_test(new Test_CAS_COUNTER(this));
  add_test(new Test_CAS_COUNTER_LMEM(this));
#endif
  add_test(new Test_LRSC_HART_ISOLATION(this, "lrsc_hart_isolation", (uint32_t)num_threads, false));
  add_test(new Test_LRSC_HART_ISOLATION(this, "lrsc_hart_isolation_lmem", (uint32_t)num_threads, true));
  add_test(new Test_AMOADD_SCATTER(this));
  add_test(new Test_AMO_LINE_BURST(this));
  add_test(new Test_AMO_MISALIGNED(this, (uint32_t)num_threads));
}

inline TestSuite::~TestSuite() {
  for (auto* t : _tests) delete t;
}
