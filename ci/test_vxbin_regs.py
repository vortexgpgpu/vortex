#!/usr/bin/env python3
"""sw/kernel/scripts/vxbin.py: the register record from the compiler's ELF notes,
and the FP register model from the ELF's RISC-V attributes.

Builds small ELF files in memory (no toolchain): the notes of several linked
objects, which the link concatenates into one .note.vortex section, give the
maxima; other owners' notes are skipped; no note gives no record. Tag_RISCV_arch
gives Zfinx (x registers), F/D (f registers) or no FP; without it a hard-float
ABI in e_flags means F/D, and a soft-float one no record. A version-2 note
(an exact count) reads like version 1; another version is an error.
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


def make_elf(sections, elf64, e_flags=0):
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
        hdr = ident + struct.pack('<HHIQQQIHHHHHH', 2, 243, 1, 0, 0, shoff, e_flags, ehsize, 0, 0,
                                  shentsize, shnum, shnum - 1)
        sh_fmt = '<IIQQQQIIQQ'
    else:
        hdr = ident + struct.pack('<HHIIIIIHHHHHH', 2, 243, 1, 0, 0, shoff, e_flags, ehsize, 0, 0,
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


def test_version_2_counts_are_exact(tmp_path):
    # A version-2 note carries the exact count, any value from 32 up; a link of
    # version-1 and version-2 objects takes the maxima as before.
    assert regs_of(tmp_path, [('.note.vortex', 7, regs_note(40, 40, version=2))]) == (40, 40)
    notes = regs_note(44, 64, version=2) + regs_note(64, 64)
    assert regs_of(tmp_path, [('.note.vortex', 7, notes)]) == (64, 64)
    notes = regs_note(32, 32) + regs_note(36, 44, version=2)
    assert regs_of(tmp_path, [('.note.vortex', 7, notes)], elf64=True) == (36, 44)


def test_unknown_version_and_short_counts_are_errors(tmp_path):
    import pytest
    # regs_note(28, 32) is version 1, which master accepted: it fails on a tree
    # without the count check whatever the version handling.
    for bad in (regs_note(64, 64, version=3), regs_note(28, 32, version=2),
                regs_note(32, 0, version=2), regs_note(28, 32)):
        with pytest.raises(SystemExit):
            regs_of(tmp_path, [('.note.vortex', 7, bad)])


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
    # a regression pin on the trailer's own version (build_regs_trailer takes
    # none, so the decoupling holds by construction)
    assert struct.unpack('<III', vxbin.build_regs_trailer(40, 44)[:12]) == (40, 44, 1)


def test_symtab_regs_field():
    # {Rx:6} in units of 4 from the image's named count; 0 = every register.
    assert vxbin.symtab_regs_field(None) == 0
    assert vxbin.symtab_regs_field((32, 32)) == 8
    assert vxbin.symtab_regs_field((33, 64)) == 9
    assert vxbin.symtab_regs_field((40, 40)) == 10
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


def riscv_attributes(arch):
    # .riscv.attributes as the linker writes it: 'A', one "riscv" subsection
    # with a Tag_File block of Tag_RISCV_stack_align (4, uleb128) and
    # Tag_RISCV_arch (5, NTBS).
    attrs = bytes([4, 16, 5]) + arch.encode() + b'\0'
    block = bytes([1]) + struct.pack('<I', 5 + len(attrs)) + attrs
    sub = b'riscv\0' + block
    return b'A' + struct.pack('<I', 4 + len(sub)) + sub


def model_of(tmp_path, sections, elf64=False, e_flags=0):
    path = tmp_path / 'kernel.elf'
    path.write_bytes(make_elf(sections, elf64, e_flags))
    return vxbin.read_fp_regs_model(str(path))


def test_arch_attribute_gives_the_fp_model(tmp_path):
    def model(arch, **kw):
        return model_of(tmp_path, [('.riscv.attributes', 0x70000003, riscv_attributes(arch))], **kw)
    assert model('rv32i2p1_m2p0_a2p1_zicsr2p0_zfinx1p0_xvortex1p0') == vxbin.FP_REGS_X
    assert model('rv64i2p1_m2p0_zdinx1p0_zfinx1p0', elf64=True) == vxbin.FP_REGS_X
    assert model('rv32i2p1_m2p0_a2p1_f2p2_zicsr2p0_xvortex1p0') == vxbin.FP_REGS_F
    assert model('rv64i2p1_m2p0_a2p1_f2p2_d2p2_c2p0', elf64=True) == vxbin.FP_REGS_F
    assert model('rv32imafc') == vxbin.FP_REGS_F
    assert model('rv32i2p1_m2p0_zicsr2p0_zfinx1p0', e_flags=0x2) == vxbin.FP_REGS_X
    assert model('rv32i2p1_m2p0_a2p1_zicsr2p0') == vxbin.FP_REGS_NONE


def test_no_attribute_falls_back_to_the_float_abi(tmp_path):
    text = [('.text', 1, b'\x13\0\0\0')]
    assert model_of(tmp_path, text, e_flags=0x2) == vxbin.FP_REGS_F   # single-float ABI
    assert model_of(tmp_path, text, e_flags=0x4) == vxbin.FP_REGS_F   # double-float ABI
    assert model_of(tmp_path, text, e_flags=0x1) == vxbin.FP_REGS_UNKNOWN  # soft-float, RVC


def test_both_models_are_an_error(tmp_path):
    import pytest
    with pytest.raises(SystemExit):
        model_of(tmp_path, [('.riscv.attributes', 0x70000003,
                             riscv_attributes('rv32i2p1_f2p2_zfinx1p0'))])


def test_layout_flags_carry_the_model():
    for model in (vxbin.FP_REGS_UNKNOWN, vxbin.FP_REGS_NONE, vxbin.FP_REGS_F, vxbin.FP_REGS_X):
        t = vxbin.build_layout_trailer(True, False, 64, 0, None, [], None, False, model)
        assert t.endswith(b'VXLAYOUT')
        flags, = struct.unpack('<I', t[-12:-8])
        # bits 0-3 relocatable, 8-byte words, module init and host TLS; 4-5 the model
        assert flags & 0xf == 1 and (flags >> vxbin.FP_REGS_SHIFT) & 3 == model
