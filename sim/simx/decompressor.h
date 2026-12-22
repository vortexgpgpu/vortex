// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <cstdint>
#include <vector>
#include "types.h"

namespace vortex {

struct instr_trace_t;

struct DecompResult {
    uint32_t instr32;  // 32-bit base-ISA encoding
    uint8_t  size;     // bytes consumed: 2 (RVC) or 4 (full)
    bool     illegal;  // reserved/unsupported 16-bit pattern
};

// Stateless RVC decompression. `word` is interpreted as either:
//  - a full 32-bit instruction (low2 == 0b11), returned unchanged with size=4;
//  - a 16-bit compressed instruction in the low half, expanded to 32 bits.
DecompResult rvc_decompress(uint32_t word);

// A frontend slice's RVC decompressor, the twin of VX_decompressor.sv. Per warp
// it holds one of:
//   EMPTY : nothing buffered
//   RVC   : the 16-bit instruction after one just emitted from the same word
//   HI32  : the low half of a cross-word 32-bit instruction, its follow fetch
//           (the next word) wanted or in flight
//   RDY32 : the follow arrived; the instruction waits for the scheduler
// An aligned 32-bit instruction of a warp with nothing buffered passes straight
// to decode (the fast path). Every other emit goes through stage 0 into the
// stage-1 register and reaches decode a cycle later. A buffered instruction is
// emitted when the scheduler presents its warp at its PC, without an icache
// fetch; a warp with anything buffered fetches nothing. A follow fetch goes
// ahead of the scheduler's, for the lowest warp that waits for one and has no
// fetch in flight. The core's fetch slice drives it once a cycle: it reads the
// registered state first (s1, buffered, follow_pick, fast_path), then lets
// stage 1 and stage 0 advance.
class Decompressor : public SimObject<Decompressor> {
public:
    Decompressor(const SimContext& ctx, const char* name, uint32_t num_warps);
    ~Decompressor();

    // The icache response at the slice's input: the aligned word fetched for
    // warp `wid`, and the fetch it answers, none for a speculative follow.
    struct Response {
        instr_trace_t* trace;
        uint32_t       wid;
        uint32_t       word;
    };

    // What stage 0 consumed this cycle.
    struct Stage0 {
        bool sched_taken;
        bool rsp_taken;
    };

    // The instruction in the stage-1 register, if any.
    instr_trace_t* s1() const { return s1_; }

    // The warp has a word buffered, so the scheduler's fetch for it waits.
    bool buffered(uint32_t wid) const { return slots_.at(wid).state != Buf::EMPTY; }

    // The warp whose follow fetch goes next, or -1, and the word it fetches.
    int follow_pick() const;
    Word follow_addr(uint32_t wid) const;

    // The response passes straight to decode.
    bool fast_path(const Response& rsp, Word pc) const;

    // Decode took the stage-1 instruction.
    void s1_taken() { s1_ = nullptr; }

    // Stage 0, when stage 1 has room: the scheduler's fetch `sched` and the
    // response `rsp` (either may be null), with the PC `rsp_pc` the response's
    // fetch was for.
    Stage0 stage0(instr_trace_t* sched, const Response* rsp, Word rsp_pc);

    // A fetch for the warp left for the icache / its response was taken.
    void fetch_sent(uint32_t wid) { slots_.at(wid).inflight = true; }
    void fetch_done(uint32_t wid) { slots_.at(wid).inflight = false; }

protected:
    void on_reset();
    friend class SimObject<Decompressor>;

private:
    enum class Buf : uint8_t { EMPTY, RVC, HI32, RDY32 };

    struct Slot {
        Buf            state    = Buf::EMPTY;
        Word           pc       = 0;     // the buffered instruction's PC
        uint16_t       lo       = 0;     // the RVC, or the cross-word low half
        uint16_t       hi       = 0;     // the cross-word high half (RDY32)
        bool           spec     = false; // HI32 trails an RVC emitted from its word
        bool           drain    = false; // a redirect squashed HI32: drop the follow
        bool           inflight = false; // a fetch is out for the warp
        instr_trace_t* trace    = nullptr; // a non-speculative HI32's fetch
    };

    std::vector<Slot> slots_;
    instr_trace_t*    s1_;
};

} // namespace vortex
