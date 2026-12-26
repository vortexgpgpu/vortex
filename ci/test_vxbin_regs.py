#!/usr/bin/env python3
"""sw/kernel/scripts/vxbin.py: the register record from the compiler's ELF notes.

Builds small ELF files in memory (no toolchain): the notes of several linked
objects, which the link concatenates into one .note.vortex section, give the
maxima; other owners' notes are skipped; no note gives no record.
"""
import os
import re
import struct
import sys


def _source_root():
    """The source tree: this file's parent in the source tree, else the
    VORTEX_HOME a configured build tree records (configure copies ci/*.py
    into the build tree, but not sw/kernel/scripts)."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if os.path.isfile(os.path.join(here, 'sw', 'kernel', 'scripts', 'vxbin.py')):
        return here
    try:
        with open(os.path.join(here, 'config.mk')) as fh:
            for line in fh:
                m = re.match(r"\s*VORTEX_HOME\s*[?:]?=\s*(\S+)", line)
                if m:
                    return m.group(1)
    except OSError:
        pass
    return here


sys.path.insert(0, os.path.join(_source_root(), 'sw', 'kernel', 'scripts'))
import vxbin  # noqa: E402


def note(owner, ntype, desc):
    name = owner + b'\0'
    pad = lambda b: b + b'\0' * (-len(b) % 4)
    return struct.pack('<III', len(name), len(desc), ntype) + pad(name) + pad(desc)


def regs_note(named, built_for, version=1):
    return note(b'Vortex', 1, struct.pack('<III', version, named, built_for))


def make_elf(sections, elf64):
    # sections: [(name, sh_type, data)]; returns the bytes of an ELF with a
    # section header table and a .shstrtab.
    names = b'\0'
    offs = []
    for name, _, _ in sections + [('.shstrtab', 3, b'')]:
        offs.append(len(names))
        names += name.encode() + b'\0'
    ehsize, shentsize = (64, 64) if elf64 else (52, 40)
    body = b''
    placed = []
    for (name, sh_type, data), name_off in zip(sections + [('.shstrtab', 3, names)], offs):
        placed.append((name_off, sh_type, ehsize + len(body), len(data)))
        body += data + b'\0' * (-len(data) % 8)
    shoff = ehsize + len(body)
    shnum = len(placed) + 1
    ident = b'\x7fELF' + bytes([2 if elf64 else 1, 1, 1]) + b'\0' * 9
    if elf64:
        hdr = ident + struct.pack('<HHIQQQIHHHHHH', 2, 243, 1, 0, 0, shoff, 0, ehsize, 0, 0,
                                  shentsize, shnum, shnum - 1)
        sh_fmt = '<IIQQQQIIQQ'
    else:
        hdr = ident + struct.pack('<HHIIIIIHHHHHH', 2, 243, 1, 0, 0, shoff, 0, ehsize, 0, 0,
                                  shentsize, shnum, shnum - 1)
        sh_fmt = '<IIIIIIIIII'
    shdrs = struct.pack(sh_fmt, *([0] * 10))
    for name_off, sh_type, off, size in placed:
        shdrs += struct.pack(sh_fmt, name_off, sh_type, 0, 0, off, size, 0, 0, 4, 0)
    return hdr + body + shdrs


def regs_of(tmp_path, sections, elf64=False):
    path = tmp_path / 'kernel.elf'
    path.write_bytes(make_elf(sections, elf64))
    return vxbin.read_vortex_regs(str(path))


def test_two_objects_take_the_maxima(tmp_path):
    notes = regs_note(64, 256) + regs_note(256, 128)
    assert regs_of(tmp_path, [('.note.vortex', 7, notes)]) == (256, 256)
    assert regs_of(tmp_path, [('.note.vortex', 7, notes)], elf64=True) == (256, 256)


def test_other_owners_are_skipped(tmp_path):
    notes = note(b'GNU', 1, b'\1\2\3\4') + regs_note(64, 64) + note(b'Vortex', 2, b'\0' * 12)
    assert regs_of(tmp_path, [('.note.vortex', 7, notes)]) == (64, 64)


def test_no_note_means_no_record(tmp_path):
    assert regs_of(tmp_path, [('.text', 1, b'\x13\0\0\0')]) is None
    assert regs_of(tmp_path, [('.note.gnu', 7, note(b'GNU', 1, b'\0' * 4))]) is None


def test_trailer_layout():
    t = vxbin.build_regs_trailer(224, 256)
    assert len(t) == 20 and t.endswith(b'VXREGS\0\0')
    assert struct.unpack('<III', t[:12]) == (224, 256, 1)


def test_symtab_regs_field():
    # {Rx:6} in units of 4 from the image's named count; 0 = every register.
    assert vxbin.symtab_regs_field(None) == 0
    assert vxbin.symtab_regs_field((32, 32)) == 8
    assert vxbin.symtab_regs_field((33, 64)) == 9
    assert vxbin.symtab_regs_field((252, 256)) == 63
    assert vxbin.symtab_regs_field((256, 256)) == 0
    assert vxbin.symtab_regs_field((0, 32)) == 0


def test_symtab_footer_carries_regs():
    entries = [('main', 0x80000000), ('k2', 0x80000100)]
    f = vxbin.build_symtab_footer(entries, [8, 0])
    assert f.endswith(b'VXSYMTAB')
    assert struct.unpack('<I', f[-12:-8]) == (2,)
    recs = f[len('main') + len('k2'):-12]
    assert [struct.unpack('<IHHQ', recs[i:i + 16])[2] for i in (0, 16)] == [8, 0]
