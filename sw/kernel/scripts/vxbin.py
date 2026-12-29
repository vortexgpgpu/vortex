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

# Sections a position-independent link emits for its dynamic relocations. The
# linker scripts place them after _end; they never load onto the device.
DYNAMIC_SECTIONS = ('.rela.dyn', '.dynamic', '.dynsym', '.dynstr', '.hash', '.gnu.hash')

# Relocation tables the loader does not apply: none may carry an entry.
UNSUPPORTED_RELOC_SECTIONS = ('.rela.plt', '.rel.dyn', '.rel.plt', '.relr.dyn')

# Header of a .vxbin: 'VXBIN', a NUL and a u16 format version, then min_vma and
# max_vma. Read as the 16-byte header of the format before it, the magic is a
# min_vma above any max_vma, so a loader that predates it refuses the image.
VXBIN_MAGIC = b'VXBIN\0'
VXBIN_VERSION = 2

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

def build_symtab_footer(entries):
    # VXSYMTAB footer layout, parsed by sw/common/vxbin.h:
    #   [string blob: names back-to-back]
    #   [entries: N x { name_off:u32, name_len:u16, _pad:u16, pc:u64 }]
    #   [n_symbols : u32]
    #   [magic     : 8 bytes 'VXSYMTAB']
    string_blob = b''
    offsets = []
    for name, _pc in entries:
        offsets.append(len(string_blob))
        string_blob += name.encode('utf-8')
    footer = bytearray(string_blob)
    for (name, pc), off in zip(entries, offsets):
        footer += struct.pack('<IHHQ', off, len(name.encode('utf-8')), 0, pc)
    footer += struct.pack('<I', len(entries))
    footer += b'VXSYMTAB'
    return bytes(footer)

def build_layout_trailer(relocatable, elf64, align, tls_block_size, tdata, reloc_offsets, init_off, kmu):
    # VXLAYOUT trailer consumed by sw/common/vxbin.h:
    #   [relocs   : N x u32 image offset of an address-sized word to rebase]
    #   [init_off : u32  image offset of __vx_module_init]  with flags bit2
    #   [tdata_off, tdata_size : u32  the TLS template]     with a tls_size
    #   [n_relocs : u32]
    #   [tls_size : u32  per-hart TLS block, placed after the image]
    #   [align    : u32  base alignment the image needs]
    #   [flags    : u32  bit0 relocatable, bit1 relocated words are 8 bytes,
    #                    bit2 the module needs its init launch,
    #                    bit3 the loader fills the TLS blocks (a KMU image)]
    #   [magic    : 8 bytes 'VXLAYOUT']
    flags = (1 if relocatable else 0) | (2 if elf64 else 0) | (4 if init_off is not None else 0) \
          | (8 if kmu and tls_block_size != 0 else 0)
    trailer = b''.join(struct.pack('<I', off) for off in reloc_offsets)
    if init_off is not None:
        trailer += struct.pack('<I', init_off)
    if tls_block_size != 0:
        trailer += struct.pack('<II', tdata[0], tdata[1])
    trailer += struct.pack('<IIII', len(reloc_offsets), tls_block_size, align, flags)
    trailer += b'VXLAYOUT'
    return trailer

def get_module_init(elf_file, sections, min_vma, symbols):
    # Image offset of __vx_module_init when a KMU image has constructors, else
    # None: the runtime then skips the init launch. A legacy image runs its
    # own constructors.
    has_ctors = any(size != 0 for name, _, size, _ in sections if name in ('.preinit_array', '.init_array'))
    if not has_ctors or '__vx_cta_entry' not in symbols:
        return None
    if '__vx_module_init' not in symbols:
        print("Error: {} has constructors but no __vx_module_init".format(elf_file))
        sys.exit(-1)
    return symbols['__vx_module_init'] - min_vma

def get_tls_template(sections, min_vma):
    # (image offset, size) of the initialized thread-locals, which start every
    # hart's TLS block; the rest of the block is zeros.
    for name, addr, size, _ in sections:
        if name == '.tdata':
            return (addr - min_vma, size)
    return (0, 0)

def create_vxbin_binary(input_elf, output_bin, objcopy_path):
    sections = read_image_sections(input_elf)
    if not sections:
        print("Error: {} has no loadable sections".format(input_elf))
        sys.exit(-1)
    min_vma = min(addr for _, addr, _, _ in sections)
    max_vma = max(addr + size for _, addr, size, _ in sections)
    edata = get_symbol(input_elf, '_edata')
    end = get_symbol(input_elf, '_end')
    # The loader places the harts' TLS blocks after the image, so the image
    # must end at _end.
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

    header = VXBIN_MAGIC + struct.pack('<HQQ', VXBIN_VERSION, min_vma, max_vma)

    # A KMU image (its launches enter at __vx_cta_entry) takes its constructors
    # and TLS blocks from the loader; a legacy image initializes both itself.
    symbols = {sym: value for value, sym in read_symbols(input_elf)}
    kmu = '__vx_cta_entry' in symbols
    init_off = get_module_init(input_elf, sections, min_vma, symbols)
    tdata = get_tls_template(sections, min_vma)
    layout = build_layout_trailer(relocatable, elf64, align, tls_block_size, tdata, reloc_offsets, init_off,
                                  kmu)

    # Symbol-table footer mapping each kernel name to its entry address.
    footer = b''
    entries = get_kernel_entries(input_elf)
    if entries:
        footer = build_symtab_footer(entries)

    with open(output_bin, 'wb') as bin_file:
        bin_file.write(header)
        bin_file.write(binary_data)
        bin_file.write(layout)
        bin_file.write(footer)

    os.remove(temp_bin_path)

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("Usage: vxbin.py <input>.elf <output>.vxbin")
        sys.exit(-1)

    objcopy_path = os.getenv('OBJCOPY', 'objcopy')

    create_vxbin_binary(sys.argv[1], sys.argv[2], objcopy_path)
