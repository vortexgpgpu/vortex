#!/usr/bin/env python3

# Copyright 2019-2023
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import subprocess
import struct
import sys
import re

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vx_regpack

# Sections a position-independent link emits for its dynamic relocations. The
# linker scripts place them after _end; they never load onto the device.
DYNAMIC_SECTIONS = ('.rela.dyn', '.dynamic', '.dynsym', '.dynstr', '.hash', '.gnu.hash')

# Relocation tables the loader does not apply: none may carry an entry.
UNSUPPORTED_RELOC_SECTIONS = ('.rela.plt', '.rel.dyn', '.rel.plt', '.relr.dyn')

# Header of a .vxbin: 'VXBIN', a NUL and a u16 format version, then min_vma and
# max_vma. Read as the 16-byte header of the format before it, the magic is a
# min_vma above any max_vma, so a loader that predates it refuses the image.
VXBIN_MAGIC = b'VXBIN\0'
VXBIN_VERSION = 1
# An image with a VXREGS trailer is version 2. A version-1 loader takes the
# outermost trailer it does not know for payload, which would load the trailers
# into the kernel's bss; reading version 2, it refuses the image instead.
VXBIN_VERSION_REGS = 2

# The registers a kernel needs, from the compiler's ELF note: owner "Vortex",
# type NT_VORTEX_REGS, desc [version : u32][named : u32][built_for : u32]. named
# is 32 x (highest register window the code names + 1), built_for the
# -riscv-vortex-max-regs the code was compiled for. Each object carries its own
# note and the link concatenates them; no note means 32.
VORTEX_NOTE_OWNER = b'Vortex'
NT_VORTEX_REGS = 1
VORTEX_NOTE_VERSION = 1
SHT_NOTE = 7

def run_readelf(args, elf_file):
    return subprocess.check_output(['readelf'] + args + ['-W', elf_file], universal_newlines=True)

def read_image_sections(elf_file):
    # (name, addr, size, align) of every allocated section the device loads.
    # Uninitialized TLS (.tbss) takes no space in the image: the sections after
    # it overlay it, and its size reaches the loader as __tls_block_size.
    regex = re.compile(r'\s*\[\s*\d+\]\s+(\S+)\s+(\S+)\s+([0-9a-f]+)\s+[0-9a-f]+\s+([0-9a-f]+)'
                       r'\s+[0-9a-f]+\s+(\S*)\s+\d+\s+\d+\s+(\d+)\s*$')
    sections = []
    for line in run_readelf(['-S'], elf_file).splitlines():
        match = regex.match(line)
        if not match or 'A' not in match.group(5):
            continue
        name = match.group(1)
        if name in DYNAMIC_SECTIONS:
            continue
        if match.group(2) == 'NOBITS' and 'T' in match.group(5):
            continue
        sections.append((name, int(match.group(3), 16), int(match.group(4), 16), int(match.group(6))))
    return sections

def read_elf_header(elf_file):
    # (position independent, ELF64) from the ELF header.
    fields = {}
    for line in run_readelf(['-h'], elf_file).splitlines():
        key, _, value = line.partition(':')
        fields[key.strip()] = value.split()
    if 'Type' not in fields or 'Class' not in fields:
        print("Error: {} has no ELF header".format(elf_file))
        sys.exit(-1)
    return fields['Type'][0] == 'DYN', fields['Class'][0] == 'ELF64'

def read_relative_relocs(elf_file):
    # (address, addend) of each dynamic relocation. A static position-independent
    # image may only carry R_RISCV_RELATIVE: a word that holds an address inside
    # the image. Anything else needs a symbol the device has no loader to resolve.
    relocs = []
    regex = re.compile(r'\s*([0-9a-f]+)\s+[0-9a-f]+\s+(R_RISCV_\w+)\s*(.*)$')
    in_dyn = False
    for line in run_readelf(['-r'], elf_file).splitlines():
        if line.startswith('Relocation section'):
            for name in UNSUPPORTED_RELOC_SECTIONS:
                if "'{}'".format(name) in line:
                    print("Error: {} has relocations in {}; a device image may only carry .rela.dyn"
                          .format(elf_file, name))
                    sys.exit(-1)
            in_dyn = "'.rela.dyn'" in line
            continue
        match = regex.match(line)
        if not in_dyn or not match:
            continue
        if match.group(2) != 'R_RISCV_RELATIVE':
            print("Error: {} has a {} relocation at 0x{}; a device image may only carry R_RISCV_RELATIVE"
                  .format(elf_file, match.group(2), match.group(1)))
            sys.exit(-1)
        rest = match.group(3).split()
        addend = int(rest[-1].replace('+', ''), 16) if rest else 0
        relocs.append((int(match.group(1), 16), addend))
    return relocs

def read_symbols(elf_file, with_ndx=False):
    # (value, name) -- or (value, section index, name) -- for each
    # `readelf -s -W` row. Split columns rather than pattern-match them:
    # readelf prints a Size of 100000 or more in hex.
    output = run_readelf(['-s'], elf_file)
    symbols = []
    for line in output.splitlines():
        cols = line.split()
        if len(cols) == 8 and cols[0][:-1].isdigit() and cols[0].endswith(':'):
            if with_ndx:
                symbols.append((int(cols[1], 16), cols[6], cols[7]))
            else:
                symbols.append((int(cols[1], 16), cols[7]))
    return symbols

def check_no_absolute_image_symbols(elf_file, min_vma, end):
    # The linker treats a symbol computed by a linker-script function (MIN,
    # MAX, ...) as absolute, so an absolute reference to it -- lui %hi(sym),
    # .word sym -- links without a relocation and keeps its link-time value
    # after the image moves. No symbol may name an image address that way;
    # STARTUP_ADDR is the link base itself.
    for value, ndx, name in read_symbols(elf_file, with_ndx=True):
        if ndx == 'ABS' and min_vma <= value < end and name != 'STARTUP_ADDR':
            print("Error: {} defines {} = 0x{:x} as an absolute address inside the image; "
                  "a relocatable image cannot rebase it".format(elf_file, name, value))
            sys.exit(-1)

def get_symbol(elf_file, name):
    # Read a symbol value from the ELF. We use _edata as the start of BSS and
    # _end as the end of BSS so runtime_size covers the full RW region (the
    # linker's DATA_SEGMENT_ALIGN can push _edata/_end past the end of the last
    # LOAD segment when the kernel has little/no data or BSS).
    for value, sym in read_symbols(elf_file):
        if sym == name:
            return value
    print("Error: {} symbol not found in {}".format(name, elf_file))
    sys.exit(-1)

def get_kernel_entries(elf_file):
    # Collect kernel entries by name -> address. The toolchain emits one
    # "__vx_kentry_<kernel>" alias per vortex.kernel function; the runtime's
    # vx_module_get_kernel(<kernel>) resolves to its address. The conventional
    # single-kernel entry "kernel_main" is exposed under the public name "main".
    entries = []
    seen = set()
    for value, sym in read_symbols(elf_file):
        if not sym.startswith('__vx_kentry_'):
            continue
        name = sym[len('__vx_kentry_'):]
        if name == 'kernel_main':
            name = 'main'
        if name in seen:
            continue
        seen.add(name)
        entries.append((name, value))
    return entries

def read_vortex_regs(elf_file):
    # (named, built_for), the maxima over every NT_VORTEX_REGS note of the ELF,
    # or None when it has none.
    with open(elf_file, 'rb') as f:
        elf = f.read()
    if elf[:4] != b'\x7fELF':
        print("Error: {} is not an ELF file".format(elf_file))
        sys.exit(-1)
    elf64 = elf[4] == 2
    end = '<' if elf[5] == 1 else '>'
    if elf64:
        shoff, = struct.unpack_from(end + 'Q', elf, 0x28)
        shentsize, shnum = struct.unpack_from(end + 'HH', elf, 0x3a)
        sh_fmt = end + 'IIQQQQIIQQ'
    else:
        shoff, = struct.unpack_from(end + 'I', elf, 0x20)
        shentsize, shnum = struct.unpack_from(end + 'HH', elf, 0x2e)
        sh_fmt = end + 'IIIIIIIIII'
    named = None
    built_for = None
    for i in range(shnum):
        sh = struct.unpack_from(sh_fmt, elf, shoff + i * shentsize)
        sh_type, sh_offset, sh_size, sh_addralign = sh[1], sh[4], sh[5], sh[8]
        if sh_type != SHT_NOTE:
            continue
        align = 8 if sh_addralign == 8 else 4
        pad = lambda n: (n + align - 1) & ~(align - 1)
        pos, stop = sh_offset, sh_offset + sh_size
        while pos + 12 <= stop:
            namesz, descsz, ntype = struct.unpack_from(end + 'III', elf, pos)
            name = elf[pos + 12:pos + 12 + namesz].rstrip(b'\0')
            desc = pos + 12 + pad(namesz)
            pos = desc + pad(descsz)
            if name != VORTEX_NOTE_OWNER or ntype != NT_VORTEX_REGS:
                continue
            if descsz < 12:
                print("Error: {} has a truncated Vortex register note".format(elf_file))
                sys.exit(-1)
            version, n, b = struct.unpack_from(end + 'III', elf, desc)
            if version != VORTEX_NOTE_VERSION:
                print("Error: {} has a Vortex register note of version {}, expected {}"
                      .format(elf_file, version, VORTEX_NOTE_VERSION))
                sys.exit(-1)
            named = n if named is None else max(named, n)
            built_for = b if built_for is None else max(built_for, b)
    if named is None:
        return None
    return named, built_for

def build_regs_trailer(named, built_for):
    # VXREGS trailer consumed by sw/common/vxbin.h:
    #   [named     : u32  registers per thread the code names]
    #   [built_for : u32  registers per thread it was compiled for]
    #   [version   : u32  1]
    #   [magic     : 8 bytes 'VXREGS\0\0']
    return struct.pack('<III', named, built_for, VORTEX_NOTE_VERSION) + b'VXREGS\0\0'

def get_reg_counts(elf_file, pcs):
    # Each entry's {Ru:4, Rx:6} in units of 4 registers for its pad field,
    # 0 when the kernel runs with every register (vx_regpack.py), as it does
    # when a count does not fit (256 registers through register windows).
    with open(elf_file, 'rb') as f:
        data = f.read()
    try:
        counts = vx_regpack.kernel_counts(data, pcs)
    except vx_regpack.DecodeError as e:
        print("vxbin: warning: {}: {}; the kernel runs with every register".format(elf_file, e),
              file=sys.stderr)
        return [0] * len(pcs)
    def field(r):
        if r is None or r[0] > 252 or r[1] > 60:
            return 0
        return (r[1] // 4) << 6 | (r[0] // 4)
    return [field(r) for r in counts]

def build_symtab_footer(entries, reg_counts):
    # VXSYMTAB footer layout, parsed by sw/common/vxbin.h:
    #   [string blob: names back-to-back]
    #   [entries: N x { name_off:u32, name_len:u16, regs:u16, pc:u64 }]
    #   [n_symbols : u32]
    #   [magic     : 8 bytes 'VXSYMTAB']
    string_blob = b''
    offsets = []
    for name, _pc in entries:
        offsets.append(len(string_blob))
        string_blob += name.encode('utf-8')
    footer = bytearray(string_blob)
    for (name, pc), off, regs in zip(entries, offsets, reg_counts):
        footer += struct.pack('<IHHQ', off, len(name.encode('utf-8')), regs, pc)
    footer += struct.pack('<I', len(entries))
    footer += b'VXSYMTAB'
    return bytes(footer)

def build_layout_trailer(relocatable, elf64, align, tls_block_size, reloc_offsets):
    # VXLAYOUT trailer consumed by sw/common/vxbin.h:
    #   [relocs   : N x u32 image offset of an address-sized word to rebase]
    #   [n_relocs : u32]
    #   [tls_size : u32  per-hart TLS block, placed from the image's end]
    #   [align    : u32  base alignment the image needs]
    #   [flags    : u32  bit0 relocatable, bit1 relocated words are 8 bytes]
    #   [magic    : 8 bytes 'VXLAYOUT']
    flags = (1 if relocatable else 0) | (2 if elf64 else 0)
    trailer = b''.join(struct.pack('<I', off) for off in reloc_offsets)
    trailer += struct.pack('<IIII', len(reloc_offsets), tls_block_size, align, flags)
    trailer += b'VXLAYOUT'
    return trailer

def create_vxbin_binary(input_elf, output_bin, objcopy_path):
    sections = read_image_sections(input_elf)
    if not sections:
        print("Error: {} has no loadable sections".format(input_elf))
        sys.exit(-1)
    min_vma = min(addr for _, addr, _, _ in sections)
    max_vma = max(addr + size for _, addr, size, _ in sections)
    edata = get_symbol(input_elf, '_edata')
    end = get_symbol(input_elf, '_end')
    # Each hart's TLS block sits at _end + hartid * __tls_block_size, so the
    # image must end at _end for the loader to place those blocks after it.
    if max_vma > end:
        print("Error: {} has sections past _end (0x{:x} > 0x{:x})".format(input_elf, max_vma, end))
        sys.exit(-1)
    max_vma = end
    tls_block_size = 0
    for value, sym in read_symbols(input_elf):
        if sym == '__tls_block_size':
            tls_block_size = value
    align = max([64] + [a for _, _, _, a in sections])

    # Use a per-call unique tempfile so parallel builds don't race on a shared path.
    import tempfile
    fd, temp_bin_path = tempfile.mkstemp(prefix='vxbin_', suffix='.bin')
    os.close(fd)
    strip = []
    for name in DYNAMIC_SECTIONS:
        strip += ['-R', name]
    subprocess.check_call([objcopy_path, '-O', 'binary'] + strip + [input_elf, temp_bin_path])

    with open(temp_bin_path, 'rb') as temp_file:
        binary_data = temp_file.read()

    # Pad the payload up to _edata so that bin_size reflects the kernel's
    # boundary between data and BSS (and inherits _edata's cache alignment).
    expected_bin_size = edata - min_vma
    if len(binary_data) < expected_bin_size:
        binary_data += b'\x00' * (expected_bin_size - len(binary_data))

    # A position-independent (ET_DYN) image is linked with
    # --apply-dynamic-relocs, so each relocated word already holds its
    # link-time address: the image runs unchanged at min_vma, and the loader
    # only adds (load base - min_vma) to these words when it places it elsewhere.
    relocatable, elf64 = read_elf_header(input_elf)
    word = 8 if elf64 else 4
    reloc_offsets = []
    if relocatable:
        check_no_absolute_image_symbols(input_elf, min_vma, max_vma)
        for addr, addend in read_relative_relocs(input_elf):
            off = addr - min_vma
            if off < 0 or off + word > len(binary_data):
                print("Error: {} relocates 0x{:x}, outside the image's initialized data"
                      .format(input_elf, addr))
                sys.exit(-1)
            value = int.from_bytes(binary_data[off:off + word], 'little')
            if value != addend % (1 << (8 * word)):
                print("Error: {} word at 0x{:x} holds 0x{:x}, not its link-time address 0x{:x}; "
                      "link with --apply-dynamic-relocs".format(input_elf, addr, value, addend))
                sys.exit(-1)
            reloc_offsets.append(off)

    regs = read_vortex_regs(input_elf)
    version = VXBIN_VERSION if regs is None else VXBIN_VERSION_REGS
    header = VXBIN_MAGIC + struct.pack('<HQQ', version, min_vma, max_vma)

    layout = build_layout_trailer(relocatable, elf64, align, tls_block_size, reloc_offsets)

    # Symbol-table footer mapping each kernel name to its entry address.
    footer = b''
    entries = get_kernel_entries(input_elf)
    if entries:
        footer = build_symtab_footer(entries, get_reg_counts(input_elf, [pc for _, pc in entries]))

    with open(output_bin, 'wb') as bin_file:
        bin_file.write(header)
        bin_file.write(binary_data)
        bin_file.write(layout)
        bin_file.write(footer)
        if regs is not None:
            bin_file.write(build_regs_trailer(*regs))

    os.remove(temp_bin_path)

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("Usage: vxbin.py <input>.elf <output>.vxbin")
        sys.exit(-1)

    objcopy_path = os.getenv('OBJCOPY', 'objcopy')

    create_vxbin_binary(sys.argv[1], sys.argv[2], objcopy_path)
