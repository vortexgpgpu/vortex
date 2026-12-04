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

#include <mempool.h>
#include "types.h"
#include "instr.h"

namespace vortex {

// Stateless ISA decoder.
class Decoder : public SimObject<Decoder> {
public:
  Decoder(const SimContext& ctx, const char* name, PoolAllocator<Instr, 64>& instr_pool);
  ~Decoder();

  // Decode an instruction word into an Instr. `code` carries either a
  // 32-bit RV32I encoding (low2 == 0b11) or a 16-bit RVC in the low half
  // (low2 != 0b11); the decoder detects RVC, calls rvc_decompress, and
  // stamps IntrBrArgs.is_rvc accordingly.
  // With VX_CFG_EXT_U_ENABLE, low2 of 0b10 and 0b01 are 32-bit instructions
  // with uniform operands instead. An illegal encoding, or an F/D instruction
  // while fs_off (mstatus.FS is Off), decodes to an illegal-instruction trap.
  // `rwin` holds the register windows (RWIN_BITS per field) this instruction
  // decodes under.
  Instr::Ptr decode(uint32_t code, uint64_t uuid, bool fs_off, uint32_t rwin = 0);

  // A vx_rwin and the windows it sets, or (prefix) a vx_rpfx: the windows of
  // the next instruction only, a study model of 64-bit encodings.
  struct RwinOp {
    bool     valid;
    bool     prefix;
    uint32_t win;
  };
  static RwinOp decode_rwin(uint32_t code);

private:
  Instr::Ptr illegal(uint64_t uuid, bool is_rvc);
  Instr::Ptr decode_code(uint32_t code, uint64_t uuid, bool fs_off);
#ifdef VX_CFG_EXT_U_ENABLE
  Instr::Ptr decode_uniform(uint32_t code, uint64_t uuid, bool fs_off, uint8_t umode);
#endif

  PoolAllocator<Instr, 64>& instr_pool_;
};

}
