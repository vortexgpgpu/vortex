#!/usr/bin/env python3
"""The CONFIGS a simulator or runtime build compiles with, and keys its build on.

A test case's CONFIGS mixes configuration knobs (-DVX_CFG_*), switches the RTL
and the simulators read (-DSIMULATION, -DPERF_ENABLE, -DVX_DBG_*, ...) and
defines only its own kernel reads (-DITYPE=fp16, -DWGMMA_NRC=32, ...). The
simulator and runtime builds key their config stamps and their per-configuration
directory (tests/config_dir.mk) on the flags they compile with, so a
kernel-only define, or the same flags in another order, would rebuild an
identical model. build_configs() is those flags, the one form both the builds
(vx_sim_configs, config.mk) and the CI planner's build count
(testcase.sim_signature) use:

  - every VX_CFG_* knob (gen_config.py rejects a name VX_config.toml does not
    define, so each one names configuration);
  - every other -D, unless only kernel and test sources name it (kernel_only);
  - every flag that is not a -D, as written;

the -D flags last-wins per name and sorted, so that flag lists naming one
configuration give one string.

A name that only a kernel or a test reads is dropped. One that any simulator,
runtime or RTL source spells is kept even where the spelling is not the macro,
and so is one no source of the tree spells (a library's switch, VL_DEBUG,
_GLIBCXX_ASSERTIONS): each costs a rebuild and never builds a model other than
the one asked for.
"""

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import sys

HOME = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# Every tree a simulator or runtime build compiles or includes: the kernel
# headers through the graphics models, hw/syn through the FPGA-shell
# simulators (foldsim, opae), the ASIC cell models and the AFU headers.
SOURCE_ROOTS = ("hw/rtl", "hw/dpi", "hw/syn", "sim", "sw/runtime", "sw/common", "sw/kernel/include",
                "tests/unittest", "third_party/cvfpu/src")
# hw/'s own files, without descending into hw/syn or hw/unittest.
SHALLOW_ROOTS = ("hw",)
# The generators of the RTL configure writes into the build tree (hw/geom): the
# directives and macro uses in the text they emit.
GENERATOR_ROOTS = ("hw/scripts",)
# The kernel and test sources: a name only they spell is a kernel's own define.
KERNEL_ROOTS = ("tests", "sw/kernel")
VERILOG_EXTS = (".sv", ".svh", ".v", ".vh", ".vi")
C_EXTS = (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".inc")
# Build outputs a source tree can hold, the FPGA flows' included.
SKIP_DIRS = re.compile(r"^(\..*|obj|.*\.obj_dir|.*_fsim_obj|build.*|cfg|_x|.*_(hw|hw_emu|sw_emu))$")

_V_COMMENT_OR_STRING = re.compile(r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\\n])*\"", re.S)
_V_DIRECTIVE = re.compile(r"`(?:ifdef|ifndef|elsif|undef)\s+([A-Za-z_]\w*)")
_V_USE = re.compile(r"`([A-Za-z_]\w*)")
_V_KNOB_VALUE = re.compile(r"\s*`define\s+(VX_CFG_\w+)\s+([A-Za-z_]\w*)\s*$")
_C_COMMENT_OR_STRING = re.compile(r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'", re.S)
_C_KNOB_VALUE = re.compile(r"\s*#\s*define\s+(VX_CFG_\w+)\s+([A-Za-z_]\w*)\s*$")
_C_TEST = re.compile(r"\s*#\s*(?:ifdef|ifndef|undef)\s+([A-Za-z_]\w*)")
_C_DEFINED = re.compile(r"\bdefined\s*\(?\s*([A-Za-z_]\w*)\s*\)?")
_C_DIRECTIVE_TEXT = re.compile(r"#\s*(?:ifdef|ifndef|undef)\s+([A-Za-z_]\w*)|\bdefined\s*\(\s*([A-Za-z_]\w*)")
_IDENT = re.compile(r"[A-Za-z_]\w*")
_MK_DEFINE = re.compile(r"-D([A-Za-z_]\w*)")
_MK_FILE = re.compile(r"^(Makefile|.*\.mk|.*\.mk\.in)$")


def _walk(home, roots):
    for root in roots:
        for d, dirs, files in os.walk(os.path.join(home, root)):
            dirs[:] = [x for x in dirs if not SKIP_DIRS.match(x)]
            yield from (os.path.join(d, f) for f in files)


def _read(path):
    try:
        with open(path, errors="ignore") as fh:
            return fh.read()
    except OSError:
        return ""


def generated_headers(home):
    """[(extension, text)] of the headers configure generates from each
    <home>/*.toml (hw/<name>.vh, sw/<name>.h), as gen_config.py writes them.
    for both XLENs. The names they test do not depend on the profile."""
    sys.path.insert(0, os.path.join(home, "ci"))
    try:
        import gen_config
    finally:
        sys.path.pop(0)
    headers = []
    saved = os.environ.get("XLEN")
    try:
        for xlen in ("32", "64"):
            os.environ["XLEN"] = xlen
            for name in sorted(os.listdir(home)):
                if not name.endswith(".toml"):
                    continue
                for fmt, ext in (("verilog", ".vh"), ("cpp", ".h")):
                    buf = io.StringIO()
                    argv = ["--config", os.path.join(home, name), "--format", fmt]
                    argv += ["--resolved"] if name == "VX_types.toml" else []
                    with contextlib.redirect_stdout(buf):
                        if gen_config.main(argv) != 0:
                            raise RuntimeError("gen_config.py failed on " + name)
                    headers.append((ext, buf.getvalue()))
    finally:
        if saved is None:
            os.environ.pop("XLEN", None)
        else:
            os.environ["XLEN"] = saved
    return headers


def referenced_names(home=HOME):
    """Every name the simulator and runtime sources of `home`, and the headers
    and RTL configure generates from them, can read as a macro: each name a
    directive tests (`ifdef, #ifndef, defined()) and each name expanded.

    One definition is read lazily: a knob defined as one name (VX_CFG_TCU_TYPE
    UMMA, the generated headers' form of an enum knob) adds that name only if
    some source expands the knob, not if it only tests it. No source builds a
    VX_CFG_ name by token pasting, so a knob nobody spells is never expanded.
    Every other definition's body counts as written."""
    tested, expanded, knob_values = set(), set(), {}

    def scan_c(text):
        for line in _C_COMMENT_OR_STRING.sub(" ", text).replace("\\\n", " ").split("\n"):
            m = _C_KNOB_VALUE.match(line)
            if m:
                knob_values.setdefault(m.group(1), set()).add(m.group(2))
                continue
            m = _C_TEST.match(line)
            if m:
                tested.add(m.group(1))
                continue
            tested.update(_C_DEFINED.findall(line))
            expanded.update(_IDENT.findall(_C_DEFINED.sub(" ", line)))

    def scan_v(text):
        for line in _V_COMMENT_OR_STRING.sub(" ", text).replace("\\\n", " ").split("\n"):
            m = _V_KNOB_VALUE.match(line)
            if m:
                knob_values.setdefault(m.group(1), set()).add(m.group(2))
                continue
            tested.update(_V_DIRECTIVE.findall(line))
            expanded.update(_V_USE.findall(_V_DIRECTIVE.sub(" ", line)))

    files = list(_walk(home, SOURCE_ROOTS))
    for root in SHALLOW_ROOTS:
        top = os.path.join(home, root)
        files += [p for p in (os.path.join(top, f) for f in os.listdir(top)) if os.path.isfile(p)]
    for path in files:
        ext = os.path.splitext(path)[1]
        if ext in VERILOG_EXTS:
            scan_v(_read(path))
        elif ext in C_EXTS:
            scan_c(_read(path))
        elif _MK_FILE.match(os.path.basename(path)):
            tested.update(_MK_DEFINE.findall(_read(path)))
    for ext, text in generated_headers(home):
        (scan_v if ext == ".vh" else scan_c)(text)
    for path in _walk(home, GENERATOR_ROOTS):
        text = _read(path)
        tested.update(_V_DIRECTIVE.findall(text))
        expanded.update(_V_USE.findall(_V_DIRECTIVE.sub(" ", text)))
        tested.update(a or b for a, b in _C_DIRECTIVE_TEXT.findall(text))
    for knob, values in knob_values.items():
        if knob in expanded:
            expanded.update(values)
    return tested | expanded


def kernel_only(home=HOME):
    """The names a kernel or test source of `home` spells (any identifier, or a
    -D in a Makefile) and no simulator, runtime or RTL source reads
    (referenced_names): the defines a simulator or runtime build ignores."""
    spelled = set()
    for path in _walk(home, KERNEL_ROOTS):
        name = os.path.basename(path)
        if os.path.splitext(name)[1] in VERILOG_EXTS + C_EXTS:
            spelled.update(_IDENT.findall(_read(path)))
        elif _MK_FILE.match(name):
            spelled.update(_MK_DEFINE.findall(_read(path)))
    return spelled - referenced_names(home)


def _fingerprint(home):
    """A digest of every file kernel_only() reads (path, size, mtime), the
    .toml files and gen_config.py it generates headers with, and itself."""
    paths = list(_walk(home, SOURCE_ROOTS + GENERATOR_ROOTS + KERNEL_ROOTS))
    for root in SHALLOW_ROOTS:
        top = os.path.join(home, root)
        paths += [os.path.join(top, f) for f in os.listdir(top)]
    paths += [os.path.join(home, f) for f in os.listdir(home) if f.endswith(".toml")]
    paths += [os.path.join(home, "ci", "gen_config.py"), os.path.abspath(__file__)]
    h = hashlib.sha1()
    for p in sorted(paths):
        try:
            st = os.stat(p)
        except OSError:
            continue
        h.update(("%s %d %d\n" % (p, st.st_size, st.st_mtime_ns)).encode())
    return h.hexdigest()


_NAMES = {}


def _names(home, cache=None):
    """kernel_only(home), read from the JSON file `cache` while no file it
    depends on has changed, and written there when computed."""
    home = os.path.abspath(home)
    if home in _NAMES:
        return _NAMES[home]
    key = _fingerprint(home) if cache else None
    if cache:
        try:
            with open(cache) as fh:
                saved = json.load(fh)
            if saved.get("home") == home and saved.get("key") == key:
                _NAMES[home] = set(saved["names"])
                return _NAMES[home]
        except (OSError, ValueError, KeyError):
            pass
    _NAMES[home] = kernel_only(home)
    if cache:
        tmp = "%s.%d" % (cache, os.getpid())
        try:
            with open(tmp, "w") as fh:
                json.dump({"home": home, "key": key, "names": sorted(_NAMES[home])}, fh)
            os.replace(tmp, cache)
        except OSError:
            pass
    return _NAMES[home]


def define_name(flag):
    """NAME of a -DNAME or -DNAME=value flag, else None."""
    m = re.match(r"-D([A-Za-z_]\w*)", flag)
    return m.group(1) if m else None


def needs_scan(cflags):
    """Whether `cflags` holds a -D the VX_CFG_ prefix alone does not keep."""
    return any(not (define_name(f) or "VX_CFG_").startswith("VX_CFG_") for f in cflags.split())


def sim_cflags(cflags, dropped):
    """The flags of `cflags` without the -D flags whose names are in `dropped`
    (kernel_only), in order. The flags are make words: each is kept verbatim,
    as make passes it on."""
    return " ".join(f for f in cflags.split()
                    if (define_name(f) or "VX_CFG_").startswith("VX_CFG_") or define_name(f) not in dropped)


def canonical(cflags):
    """`cflags` with its -D flags last-wins per name and sorted by name, after
    the other flags in their order. Flags with a -U keep their order, which the
    -U depends on."""
    flags = cflags.split()
    if any(f.startswith("-U") for f in flags):
        return " ".join(flags)
    defines = {}
    for f in flags:
        name = define_name(f)
        if name:
            defines.pop(name, None)
            defines[name] = f
    return " ".join([f for f in flags if not define_name(f)] + [defines[n] for n in sorted(defines)])


def build_configs(cflags, home=HOME, cache=None):
    """The CONFIGS a simulator or runtime build of `home` compiles with, for a
    case whose CONFIGS are `cflags` (merged, as the test Makefiles merge them).
    `cache` is a file to keep the kernel-only names in (_names)."""
    return canonical(sim_cflags(cflags, _names(home, cache)) if needs_scan(cflags) else cflags)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--home", default=HOME, help="the Vortex source tree (default: this script's)")
    ap.add_argument("--cflags", default="", help="the CONFIGS flags")
    ap.add_argument("--cache", default=None, help="a file to keep the kernel-only names in")
    ap.add_argument("--dropped", action="store_true", help="print the -D flags dropped instead")
    args = ap.parse_args(argv)
    kept = build_configs(args.cflags, args.home, args.cache)
    if args.dropped:
        print(" ".join(f for f in args.cflags.split() if f not in set(kept.split())))
    else:
        print(kept)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
