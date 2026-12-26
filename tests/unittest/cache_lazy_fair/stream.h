#pragma once

// Sustained pressure: load misses to fresh sectors keep memory responses
// arriving back to back while a full-sector store and a load of the same
// sector wait on the lazy queue (the store's data-less fill, then the load's
// looped-back refetch). Memory answers each read a fixed latency after the
// request, one response per cycle. Without fairness the pair waits for the
// whole stream; with it, the wait does not depend on the stream's length.

#include <cstdint>
#include <deque>
#include <iostream>
#include "stimulus.h"

namespace lazy_fair {

constexpr unsigned marker_sector = 0;  // stream loads use sectors from 1
constexpr unsigned stream_latency = 8;
constexpr unsigned stream_warmup = 64;   // loads before the store
constexpr unsigned stream_loads = 2000;  // loads after it

inline uint8_t stream_byte(unsigned sector) {
  return uint8_t(1 + (sector * 7) % 250);
}

template <class CachePorts>
int run_stream(CachePorts& cache) {
  struct Pending { uint64_t ready; unsigned tag; uint8_t data; };
  std::deque<Pending> memory;
  constexpr unsigned total = stream_warmup + stream_loads;
  unsigned issued = 0, completed = 0, stage = 0;
  uint64_t fills = 0, fills_at_store = 0, fills_at_marker = 0, t_store = 0;
  bool written_back = false, saw_marker = false;
  for (uint64_t cycle = 0; cycle < 50 * uint64_t(total); ++cycle) {
    if (!memory.empty() && memory.front().ready <= cycle
     && cache.respond(memory.front().tag, memory.front().data)) {
      memory.pop_front();
      ++fills;
    }
    if (stage == 0 && issued == stream_warmup) {
      stage = 1;
    }
    if (stage == 1) {
      if (cache.request(true, marker_sector, stored_byte)) {
        stage = 2;
        t_store = cycle;
        fills_at_store = fills;
      }
    } else if (stage == 2) {
      stage += cache.request(false, marker_sector, 0);
    } else if (issued < total) {
      issued += cache.request(false, 1 + issued, 0);
    }
    unsigned tag, sector;
    bool write;
    if (cache.memory_request(tag, sector, write)) {
      if (write) {
        // Only the marker line is ever dirty; its write-back holds the store.
        if (sector != marker_sector) {
          fail("unexpected memory write");
        }
        written_back = true;
      } else {
        if (sector == marker_sector && !written_back) {
          fail("lazy fill read memory");
        }
        memory.push_back({cycle + stream_latency, tag,
                          sector == marker_sector ? stored_byte : stream_byte(sector)});
      }
    }
    uint8_t data;
    if (cache.core_response(tag, data)) {
      if (tag == marker_sector) {
        if (data != stored_byte || saw_marker) {
          fail("incorrect lazy refetch response");
        }
        saw_marker = true;
        fills_at_marker = fills;
        std::cout << "lazy store and load completed " << (cycle - t_store)
                  << " cycles and " << (fills - fills_at_store)
                  << " memory fills after the store\n";
      } else {
        if (data != stream_byte(tag)) {
          fail("incorrect memory fill response");
        }
        ++completed;
      }
    }
    cache.tick();
    if (saw_marker && completed == total) {
      // Fairness leaves most of the stream behind the pair.
      if (fills - fills_at_marker < stream_loads / 2) {
        fail("lazy fill starved behind the memory fill stream");
      }
      return 0;
    }
  }
  fail("cache did not drain");
}

} // namespace lazy_fair
