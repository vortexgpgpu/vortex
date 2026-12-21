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

`ifndef VX_CACHE_DEFINE_VH
`define VX_CACHE_DEFINE_VH

`include "VX_define.vh"

`define CS_REQ_SEL_BITS         `CLOG2(NUM_REQS)

`define CS_WORD_WIDTH           (8 * WORD_SIZE)
`define CS_LINE_WIDTH           (8 * LINE_SIZE)
`define CS_BANK_SIZE            (CACHE_SIZE / NUM_BANKS)
`define CS_WAY_SEL_BITS         `CLOG2(NUM_WAYS)
`define CS_WAY_SEL_WIDTH        `UP(`CS_WAY_SEL_BITS)

`define CS_LINES_PER_BANK       (`CS_BANK_SIZE / (LINE_SIZE * NUM_WAYS))
`define CS_WORDS_PER_LINE       (LINE_SIZE / WORD_SIZE)

`define CS_WORD_ADDR_WIDTH      (`VX_CFG_MEM_ADDR_WIDTH-`CLOG2(WORD_SIZE))
`define CS_MEM_ADDR_WIDTH       (`VX_CFG_MEM_ADDR_WIDTH-`CLOG2(LINE_SIZE))
`define CS_LINE_ADDR_WIDTH      (`CS_MEM_ADDR_WIDTH-`CLOG2(NUM_BANKS))

// Sectoring: a line splits into CS_SECTORS_PER_LINE sectors of SECTOR_SIZE bytes,
// each with its own valid/dirty bit; the sector is the fill / eviction / mem-request
// granule. SECTOR_SIZE defaults to LINE_SIZE (=> 1 sector => unsectored cache). The
// sector index is the high part of the in-line word offset.
`define CS_SECTORS_PER_LINE     (LINE_SIZE / SECTOR_SIZE)
`define CS_WORDS_PER_SECTOR     (SECTOR_SIZE / WORD_SIZE)
`define CS_SECTOR_SEL_BITS      `CLOG2(`CS_SECTORS_PER_LINE)
`define CS_SECTOR_WIDTH         (8 * SECTOR_SIZE)

// Memory-side (sector-granular) address widths. The cache tracks lines, but the
// memory interface transacts in sectors, so the mem address carries an extra
// CS_SECTOR_SEL_BITS below the line address. SECTOR_SIZE==LINE_SIZE (1 sector)
// collapses these to the line-granular widths.
`define CS_MEM_SECTOR_ADDR_WIDTH  (`VX_CFG_MEM_ADDR_WIDTH-`CLOG2(SECTOR_SIZE))
`define CS_LINE_SECTOR_ADDR_WIDTH (`CS_MEM_SECTOR_ADDR_WIDTH-`CLOG2(NUM_BANKS))

// Word select
`define CS_WORD_SEL_BITS        `CLOG2(`CS_WORDS_PER_LINE)
`define CS_WORD_SEL_ADDR_START  0
`define CS_WORD_SEL_ADDR_END    (`CS_WORD_SEL_ADDR_START+`CS_WORD_SEL_BITS-1)
// Sector index = top CS_SECTOR_SEL_BITS of the in-line word offset.
`define CS_SECTOR_SEL_ADDR_END  (`CS_WORD_SEL_ADDR_END)
`define CS_SECTOR_SEL_ADDR_START (`CS_WORD_SEL_ADDR_END-`CS_SECTOR_SEL_BITS+1)

// Bank select
`define CS_BANK_SEL_BITS        `CLOG2(NUM_BANKS)
`define CS_BANK_SEL_ADDR_START  (1+`CS_WORD_SEL_ADDR_END)
`define CS_BANK_SEL_ADDR_END    (`CS_BANK_SEL_ADDR_START+`CS_BANK_SEL_BITS-1)

// Line select
`define CS_LINE_SEL_BITS        `CLOG2(`CS_LINES_PER_BANK)
`define CS_LINE_SEL_ADDR_START  (1+`CS_BANK_SEL_ADDR_END)
`define CS_LINE_SEL_ADDR_END    (`CS_LINE_SEL_ADDR_START+`CS_LINE_SEL_BITS-1)

// Tag select
`define CS_TAG_SEL_BITS         (`CS_WORD_ADDR_WIDTH-1-`CS_LINE_SEL_ADDR_END)
`define CS_TAG_SEL_ADDR_START   (1+`CS_LINE_SEL_ADDR_END)
`define CS_TAG_SEL_ADDR_END     (`CS_WORD_ADDR_WIDTH-1)

`define CS_LINE_ADDR_TAG(x)     x[`CS_LINE_ADDR_WIDTH-1 : `CS_LINE_SEL_BITS]

///////////////////////////////////////////////////////////////////////////////

// With SET_HASH a bank's line address carries the raw set bits XOR the fold of
// its tag; the same XOR maps a raw line address to the bank's and back.
`define CS_LINE_SET_HASH(x)     ($bits(x))'((x) ^ ((SET_HASH != 0 && `CS_LINE_SEL_BITS != 0) ? ($bits(x))'(cache_set_hash(32'((x) >> `CS_LINE_SEL_BITS), `CS_LINE_SEL_BITS)) : ($bits(x))'(0)))

// x is a bank's line address, b the bank id; with BANK_HASH the raw bank bits
// are b XOR the raw line's hash
`define CS_BANK_TO_FULL_ADDR(x, b) (SLICE_BIND ? `VX_CFG_XLEN'(l2_slice_physical_addr(64'(x) << `CLOG2(LINE_SIZE), 64'(b), `CLOG2(SLICE_GRANULE), `CS_BANK_SEL_BITS)) : {`CS_LINE_SET_HASH(x), (`VX_CFG_XLEN-$bits(x))'((int'(b) ^ (BANK_HASH ? int'(cache_bank_hash(32'(`CS_LINE_SET_HASH(x)), `CS_BANK_SEL_BITS)) : 0)) << (`VX_CFG_XLEN-$bits(x)-`CS_BANK_SEL_BITS))})
`define CS_MEM_TO_FULL_ADDR(x)     {x, (`VX_CFG_XLEN-$bits(x))'(0)}

///////////////////////////////////////////////////////////////////////////////

`define PERF_CACHE_ADD(dst, src, count) \
    `PERF_COUNTER_ADD (dst, src, reads, PERF_CTR_BITS, count, (count > 1)) \
    `PERF_COUNTER_ADD (dst, src, writes, PERF_CTR_BITS, count, (count > 1)) \
    `PERF_COUNTER_ADD (dst, src, read_misses, PERF_CTR_BITS, count, (count > 1)) \
    `PERF_COUNTER_ADD (dst, src, write_misses, PERF_CTR_BITS, count, (count > 1)) \
    `PERF_COUNTER_ADD (dst, src, evictions, PERF_CTR_BITS, count, (count > 1)) \
    `PERF_COUNTER_ADD (dst, src, bank_stalls, PERF_CTR_BITS, count, (count > 1)) \
    `PERF_COUNTER_ADD (dst, src, mshr_stalls, PERF_CTR_BITS, count, (count > 1)) \
    `PERF_COUNTER_ADD (dst, src, mem_stalls, PERF_CTR_BITS, count, (count > 1)) \
    `PERF_COUNTER_ADD (dst, src, crsp_stalls, PERF_CTR_BITS, count, (count > 1))

///////////////////////////////////////////////////////////////////////////////

`define CS_REPL_RANDOM  0
`define CS_REPL_FIFO    1
`define CS_REPL_PLRU    2

`endif // VX_CACHE_DEFINE_VH
