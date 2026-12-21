// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cassert>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace vortex {

// Each narrow-platform converter admits one wide read and reconstructs its
// beats by position. Pin tags are opaque and can differ between its beats.
template <typename Response>
class SplitReadResponses {
public:
  SplitReadResponses(unsigned beat_bytes, unsigned line_bytes, unsigned sources, unsigned ports)
      : beat_bytes_(beat_bytes)
      , beats_(line_bytes / beat_bytes)
      , sources_(sources)
      , ports_(ports) {
    assert(beats_ > 1 && line_bytes % beat_bytes == 0);
    for (auto &source : sources_) {
      source.slots.resize(beats_);
    }
  }

  uint64_t accept(unsigned source_id, uint64_t byte_addr, unsigned port_id) {
    assert(port_id < ports_.size());
    unsigned offset = (byte_addr / beat_bytes_) % beats_;
    auto &slot = sources_.at(source_id).slots[offset];
    assert(!slot);
    slot.emplace(port_id);
    return uint64_t(source_id) * beats_ + offset;
  }

  void complete(uint64_t ticket, Response response) {
    auto &slot = sources_.at(ticket / beats_).slots[ticket % beats_].value();
    assert(!slot.response);
    slot.response.emplace(std::move(response));
  }

  const Response *offer(unsigned port_id) {
    auto &port = ports_.at(port_id);
    if (!port.selected) {
      for (unsigned i = 0; i < sources_.size(); ++i) {
        unsigned index = (port.next_source + i) % sources_.size();
        const auto &source = sources_[index];
        if (source.issued == beats_) {
          continue;
        }
        // A bank-arbiter subtree can buffer beats. One pin preserves order;
        // switching pins waits until that run reaches the converter.
        if (source.issued != source.delivered && source.last_port != port_id) {
          continue;
        }
        const auto &slot = source.slots[source.issued];
        if (slot && slot->port == port_id && slot->response) {
          port.selected = index;
          break;
        }
      }
    }
    if (!port.selected) {
      return nullptr;
    }
    const auto &source = sources_[*port.selected];
    return &source.slots[source.issued]->response.value();
  }

  void accepted(unsigned port_id) {
    auto &port = ports_.at(port_id);
    unsigned index = port.selected.value();
    auto &source = sources_[index];
    ++source.issued;
    source.last_port = port_id;
    port.next_source = (index + 1) % sources_.size();
    port.selected.reset();
  }

  void delivered(unsigned source_id) {
    auto &source = sources_.at(source_id);
    assert(source.delivered < source.issued);
    source.slots[source.delivered++].reset();
    if (source.delivered == beats_) {
      source.issued = source.delivered = 0;
    }
  }

  void reset() {
    for (auto &source : sources_) {
      for (auto &slot : source.slots) {
        slot.reset();
      }
      source.issued = source.delivered = 0;
    }
    for (auto &port : ports_) {
      port = {};
    }
  }

private:
  struct Slot {
    explicit Slot(unsigned p)
        : port(p) {}
    unsigned port;
    std::optional<Response> response;
  };
  struct Source {
    std::vector<std::optional<Slot>> slots;
    unsigned issued = 0;
    unsigned delivered = 0;
    unsigned last_port = 0;
  };
  struct Port {
    std::optional<unsigned> selected;
    unsigned next_source = 0;
  };

  unsigned beat_bytes_, beats_;
  std::vector<Source> sources_;
  std::vector<Port> ports_;
};

} // namespace vortex
