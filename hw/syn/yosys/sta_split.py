#!/usr/bin/env python3
"""Time a hierarchical mapped netlist one unique module at a time.

Whole-design STA holds every instance of every cell: core_simt's netlist peaks
at 16.7 GB in OpenSTA. Each module the synthesis kept is timed here once,
however many instances share it, bottom-up:

    level   netlist it reads                         times
    unit    its own cells + its children's ILMs      every path that starts and
                                                     ends at its own registers
    top     its own cells + its children's ILMs      the rest: every path through
                                                     a unit's ports

A unit's interface logic model (ILM) is the part of it a path through its
ports can reach: the logic from its inputs to the first registers, from the
last registers to its outputs, from its output nets into the unit, every clock
gate, and every cell that loads a net those drive. The ILM keeps the real
cells and loads, so the level above times a boundary path exactly as the flat
netlist would (no slew-blind abstract: OpenSTA's write_timing_model tables
ignore the input slew, and a toy design read 39 ps optimistic through them).
OpenSTA carries the worst slew over a cell's inputs to its output, so the
slew on an ILM cell's side input matters too: where the model left out that
pin's driver, or kept it only as a load with part of its own load gone, the
unit's own run measures the pin's slew and the level above assigns it
(set_assigned_transition). Unannotated, core_simt read 3 ps optimistic
(2026-12).

The levels combine. Worst slack is the minimum over them, which is the flat
netlist's: every flat path is timed whole, with its real cells and loads, at
the lowest level that holds both its registers. (A unit's own run misses the
outside load on its output nets, but every path through those nets is in its
ILM and timed again one level up.) TNS counts each violated endpoint once, at
its worst slack over the levels that time it. Power adds each level's own
cells once per instance, at a fixed toggle rate on every pin (POWER_ACTIVITY,
0.1 unless set), which unlike propagated activity does not depend on where the
boundaries fall; a unit's output nets miss their outside load there too, which
two toy designs put at 2 %.

usage: sta_split.py --netlist N --top T --sta STA --yosys YOSYS --tcl run_sta.tcl
                    --rpt-dir D [--peak-time GNU_TIME]
       with run_sta.tcl's environment (LIB_TGT, LIB_ROOT, SDC_FILE, ...).
Exit status: 0, else the first failing step's.
"""
import argparse
import collections
import glob
import os
import re
import resource
import shutil
import subprocess
import sys

from rtlil_names import require_readable

MODULE = re.compile(r"^module\s+(\\\S+|[A-Za-z_][\w$]*)\s*\(")
INST = re.compile(r"^\s+(\\\S+|[A-Za-z_][\w$]*)\s+(\\\S+|[A-Za-z_][\w$]*)\s*\(\s*$")
# The clock port names project.sdc looks for.
CLOCKS = ("clk", "clock", "clk_i", "clock_i", "clk_in", "clock_in")


def split_modules(path):
    """{name: [lines]} in file order, and the lines outside any module."""
    mods, outside, cur, name = collections.OrderedDict(), [], None, None
    with open(path) as fh:
        for ln in fh:
            if cur is None:
                m = MODULE.match(ln)
                if m:
                    name, cur = m.group(1), [ln]
                else:
                    outside.append(ln)
            else:
                cur.append(ln)
                if ln.startswith("endmodule"):
                    mods[name] = cur
                    cur = None
    return mods, outside


def rename_modules(mods, top):
    """The modules under plain names. yosys-slang names a kept module after
    its first instance's path, and OpenSTA cannot link a top whose escaped
    name holds brackets (it reads them as a bus index)."""
    names, used = {}, {top}
    for i, m in enumerate(mods):
        if m == top:
            names[m] = top
            continue
        base = re.sub(r"\W", "_", m.lstrip("\\").split("$", 1)[0])
        names[m] = base if base not in used else "%s_%d" % (base, i)
        used.add(names[m])
    out = collections.OrderedDict()
    for m, lines in mods.items():
        body = [lines[0].replace(m, names[m], 1)]
        for ln in lines[1:]:
            i = INST.match(ln)
            if i and i.group(1) in names:
                ln = ln.replace(i.group(1), names[i.group(1)], 1)
            body.append(ln)
        out[names[m]] = body
    return out


def plan(mods, top):
    """Children per module, the modules bottom-up, and each one's instance
    count in the whole design."""
    children = {}
    for name, lines in mods.items():
        kids = collections.Counter()
        for ln in lines[1:]:
            m = INST.match(ln)
            if m and m.group(1) in mods:
                kids[m.group(1)] += 1
        children[name] = kids
    order, seen = [], set()

    def visit(m):
        if m in seen:
            return
        seen.add(m)
        for k in children[m]:
            visit(k)
        order.append(m)
    visit(top)
    count = collections.Counter({top: 1})
    for m in reversed(order):          # parents before children
        for k, n in children[m].items():
            count[k] += count[m] * n
    return children, order, count


def liberty_files(env):
    libs = []
    root = env.get("LIB_ROOT", "")
    if root and os.path.isdir(root):
        libs += sorted(set(glob.glob(os.path.join(root, "**", "*.lib"), recursive=True)))
    tgt = env.get("LIB_TGT", "")
    if tgt and os.path.isfile(tgt) and tgt not in libs:
        libs.append(tgt)
    return libs


def register_cells(libs):
    """Flip-flop and clock-gate cell types, with their input and output pins.
    A latch is transparent, so a cone goes through it."""
    flops, gates, ins, outs = set(), set(), set(), set()
    for path in libs:
        with open(path, errors="replace") as fh:
            text = fh.read()
        for body in re.split(r"\n\s*cell\s*\(", text)[1:]:
            name = body.split(")", 1)[0].strip().strip('"')
            gate = "clock_gating_integrated_cell" in body
            if not gate and not re.search(r"\bff\s*\(", body):
                continue
            (gates if gate else flops).add(name)
            for m in re.finditer(r"(?<![\w])pin\s*\(\s*\"?(\w+)\"?\s*\)", body):
                d = re.search(r"direction\s*:\s*\"?(\w+)", body[m.end():])
                if d:
                    (ins if d.group(1) == "input" else outs).add(m.group(1))
    return flops, gates, ins, outs


def pin_directions(libs):
    """{cell type: {scalar pin: direction}} of every Liberty cell."""
    dirs = {}
    for path in libs:
        with open(path, errors="replace") as fh:
            text = fh.read()
        for body in re.split(r"\n\s*cell\s*\(", text)[1:]:
            name = body.split(")", 1)[0].strip().strip('"')
            pins = dirs.setdefault(name, {})
            for m in re.finditer(r"(?<![\w])pin\s*\(\s*\"?(\w+)\"?\s*\)", body):
                d = re.search(r"direction\s*:\s*\"?(\w+)", body[m.end():])
                if d:
                    pins.setdefault(m.group(1), d.group(1))
    return dirs


UNSIGN = re.compile(r"^(\s*(?:wire|reg|input|output|inout))\s+signed\s+", re.M)
CELL_TEXT = re.compile(r"\n\s+(\\\S+|[A-Za-z_][\w$]*)\s+(\\\S+|[A-Za-z_][\w$]*)\s*\((.*?)\);", re.S)
CONN = re.compile(r"\.(\w+)\(([^()]*)\)")
# A net reference: a name (an escaped one ends at its space), then an optional
# [bit] or [msb:lsb].
NET_REF = re.compile(r"(\\\S+|[A-Za-z_][\w$]*)\s*(?:\[(\d+)(?::(\d+))?\])?")
CONST = re.compile(r"\d*'[sS]?[bodhBODH][0-9a-fA-FxXzZ_?]+|\d+")


def net_bits(expr):
    """The bits a Verilog expression names, MSB first: (net, bit), (net, None)
    for a whole net, or None for a constant bit."""
    expr = expr.strip()
    if expr.startswith("{") and expr.endswith("}"):
        expr = expr[1:-1]
    out = []
    for part in re.split(r",(?![^\[]*\])", expr):
        part = part.strip()
        if not part:
            continue
        if CONST.fullmatch(part):
            out.append(None)
            continue
        m = NET_REF.fullmatch(part)
        if not m:
            out.append(None)
        elif m.group(3) is None:
            out.append((m.group(1), None if m.group(2) is None else int(m.group(2))))
        else:
            hi, lo = int(m.group(2)), int(m.group(3))
            step = -1 if hi >= lo else 1
            out += [(m.group(1), i) for i in range(hi, lo + step, step)]
    return out


def side_pins(path, dirs):
    """The input pins of an ILM's cells whose drivers stayed out of the model,
    or are in it only as a load of a kept net, with the rest of their own load
    left out. [(cell, pin)], names unescaped."""
    with open(path) as fh:
        text = fh.read()
    with open(path + ".loads") as fh:
        loads = {ln.strip().split("/", 1)[-1].lstrip("\\") for ln in fh if "/" in ln}
    # Driven from outside: the input and inout ports, every bit of them.
    whole = {m.group(1) for m in re.finditer(
        r"^\s*(?:input|inout)\s+(?:signed\s+)?(?:\[[^\]]*\]\s*)?(\\\S+|\w+)\s*;", text, re.M)}
    driven, alias, ins = set(), {}, []

    def drive(b):
        if b[1] is None:
            whole.add(b[0])
        else:
            driven.add(b)
    for lhs, rhs in re.findall(r"^\s*assign\s+(.+?)\s*=\s*(.+?)\s*;", text, re.M):
        lb, rb = net_bits(lhs), net_bits(rhs)
        for i, b in enumerate(lb):
            if b is None:
                continue
            r = rb[i] if len(lb) == len(rb) else None
            if r is None or r[1] is None or b[1] is None:
                drive(b)
            else:
                alias[b] = r
    for m in CELL_TEXT.finditer(text):
        typ, inst, body = m.groups()
        pdir = dirs.get(typ, {})
        for pin, expr in CONN.findall(body):
            if pdir.get(pin) == "output" and inst.lstrip("\\") not in loads:
                for b in net_bits(expr):
                    if b is not None:
                        drive(b)
            elif pdir.get(pin) == "input":
                ins.append((inst, pin, expr))

    def has_driver(b):
        for _ in range(64):
            if b[0] in whole or b in driven:
                return True
            if b not in alias:
                return False
            b = alias[b]
        return True

    out = []
    for inst, pin, expr in ins:
        bits = net_bits(expr)
        if len(bits) != 1 or bits[0] is None or has_driver(bits[0]):
            continue
        out.append((inst.lstrip("\\"), pin))
    return out


def split_rtlil(path, names, out_dir):
    """Write each module of an RTLIL netlist to <out_dir>/<name>.mod.il under
    the plain names of `names`, streamed, so that the netlist is never held
    whole; return the text of the black boxes (library cells, SRAM macros)
    every unit needs."""
    require_readable(path)
    boxes, attrs = set(), []
    with open(path) as fh:                 # the black boxes, wherever they are
        for ln in fh:
            if ln.startswith("attribute "):
                attrs.append(ln)
            elif ln.startswith("module "):
                if any(a.startswith("attribute \\blackbox ") for a in attrs):
                    boxes.add(ln.split()[1])
                attrs = []
            elif not ln.startswith(" ") and ln.strip():
                attrs = []
    box_text, attrs, write, done, in_box = [], [], None, None, False
    with open(path) as fh:
        for ln in fh:
            if write is not None:
                m = re.match(r"^(\s*cell )(\S+)( .*)$", ln, re.S)
                if m:
                    in_box = m.group(2) in boxes
                    key = m.group(2).lstrip("\\")
                    if key in names:
                        ln = "%s\\%s%s" % (m.group(1), names[key], m.group(3))
                elif in_box and ln.lstrip().startswith("parameter "):
                    # As run_synth.sh strips them from the Verilog netlist:
                    # OpenSTA's reader rejects a black box's parameters.
                    continue
                elif ln.strip() == "end":
                    in_box = False
                write(ln)
                if ln.rstrip("\n") == "end":
                    done()
                    write = None
            elif ln.startswith("attribute "):
                attrs.append(ln)
            elif ln.startswith("module "):
                name = ln.split()[1]
                key = name.lstrip("\\")
                head = "module \\%s\n" % names.get(key, key)
                if name in boxes:
                    box_text.append(attrs + [head])
                    write, done = box_text[-1].append, (lambda: None)
                else:
                    # Not its attributes: keep_hierarchy would stop flatten.
                    fh_out = open(os.path.join(out_dir, names.get(key, key) + ".mod.il"), "w")
                    fh_out.write(head)
                    write, done = fh_out.write, fh_out.close
                attrs = []
            elif ln.startswith("autoidx"):
                box_text.insert(0, [ln])
    return "".join("".join(b) for b in box_text)


def ilm_script(libs, files, unit, out, regs, rtlil=None):
    """Yosys commands that flatten <unit> over its children's ILMs and keep
    its own interface logic, written to <out> as module <unit> (and to
    <out>.il when the units come as RTLIL: [unit file, children's ILMs])."""
    flops, gates, ins, outs = regs
    seq = ",".join(sorted(flops | gates))
    stop_out = "-%s[%s]" % (seq, ",".join(sorted(outs)))
    stop_in = "-%s[%s]" % (seq, ",".join(sorted(ins)))
    clocks = " ".join("w:%s" % c for c in CLOCKS)
    if rtlil:
        # RTLIL reads in a fraction of the Verilog frontend's time and memory
        # (core_simt's compute slice: 247 s and most of a 14.2 GB peak).
        lines = ["read_rtlil %s" % f for f in rtlil]
    else:
        lines = ["read_liberty -lib %s" % l for l in libs]
        lines += ["read_verilog %s" % f for f in files]
    lines += [
        "hierarchy -top %s" % unit,
        "flatten",
        # flatten joins a child's port wires to the parent's nets by aliases,
        # which the cone selections below do not follow: merge them, keeping
        # every cell (a side-load cell drives nothing, and must stay).
        "setattr -set keep 1 t:*",
        "opt_clean",
        "setattr -unset keep t:*",
        # From the inputs (not the clocks) to the first registers.
        "select -set clocks %s" % clocks,
        "select -set fwd i:* @clocks %%d %%co*:%s" % stop_out,
        # From the last registers to the outputs.
        "select -set bwd o:* %%ci*:%s" % stop_in,
        # From the output nets into the unit: their load outside it slows them.
        "select -set onet o:* %%co*:%s" % stop_out,
        "select -set keep @fwd @bwd @onet %s" %
        " ".join("t:%s" % g for g in sorted(gates)),
        # Every cell that loads a net a kept cell drives.
        "select -set side @keep t:* %i %co2",
        # The cells kept only as loads: what they drive is not all there.
        "tee -q -o %s.loads select -list @side @keep %%d" % out,
        "delete t:* @side %d",
        "hierarchy -top %s" % unit,
        "write_verilog -noattr -noexpr %s" % out,
    ]
    if rtlil:
        lines += ["select %s" % unit, "write_rtlil -readable -selected %s.il" % out]
    return "\n".join(lines) + "\n"


def number(path, kind):
    """The value of a '<kind> max <value>' report line, else None."""
    try:
        with open(path) as fh:
            m = re.search(r"^\s*%s\s+max\s+(-?[\d.eE+]+)" % kind, fh.read(), re.M)
        return float(m.group(1)) if m else None
    except OSError:
        return None


def own_power(path):
    try:
        with open(path) as fh:
            return [float(v) for v in fh.read().split()]
    except (OSError, ValueError):
        return None


def peak_kb(path):
    try:
        with open(path) as fh:
            words = fh.read().split()
        return int(words[-1]) if words and words[-1].isdigit() else 0
    except OSError:
        return 0


def instance_paths(mods, order, top):
    """{module: the hierarchical name prefix of each of its instances}."""
    paths = {top: [""]}
    for m in reversed(order):          # parents before children
        for ln in mods[m][1:]:
            i = INST.match(ln)
            if i and i.group(1) in mods:
                inst = i.group(2).lstrip("\\")
                paths.setdefault(i.group(1), []).extend(p + inst + "." for p in paths[m])
    return paths


def merged_tns(mods, order, top, children, ilm_cells, levels):
    """The design's TNS from each level's violated endpoints. An endpoint is
    timed at every level whose netlist holds its register: its own unit's, and
    each level above whose ILM kept it. It counts once, at its worst slack.
    A unit's endpoint outside its ILM is seen by its own level alone, so it
    counts once per instance without being expanded to each instance's name."""
    paths = instance_paths(mods, order, top)
    direct, worst = 0.0, {}
    for m, _, n, rdir in levels:
        try:
            fh = open(os.path.join(rdir, "violated_endpoints.rpt"))
        except OSError:
            continue
        with fh:
            for ln in fh:
                pin, _, s = ln.rstrip("\n").rpartition(" ")
                pin, s = pin.replace("\\", ""), float(s)
                parts = pin.split("/")
                if m != top and len(parts) == 2 and parts[0] not in ilm_cells.get(m, ()):
                    direct += n * s
                    continue
                rel = pin.replace("/", ".")
                for p in paths[m]:
                    k = p + rel
                    if s < worst.get(k, 0.0):
                        worst[k] = s
    return direct + sum(worst.values())


def run(cmd, log, env, peak_time, peak_file):
    if peak_time:
        cmd = [peak_time, "-f", "%M", "-o", peak_file] + cmd
    with open(log, "w") as fh:
        return subprocess.call(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--netlist", required=True)
    ap.add_argument("--top", required=True)
    ap.add_argument("--sta", required=True)
    ap.add_argument("--yosys", required=True)
    ap.add_argument("--tcl", required=True, help="run_sta.tcl")
    ap.add_argument("--rpt-dir", required=True)
    ap.add_argument("--rtlil", default="",
                    help="the same netlist as RTLIL, which the ILMs are cut from")
    ap.add_argument("--peak-time", default="",
                    help="GNU time, to record each step's peak (KB)")
    args = ap.parse_args(argv)

    mods, outside = split_modules(args.netlist)
    top = next((m for m in mods if m.lstrip("\\") == args.top), None)
    if top is None:
        print("sta_split: top %s not in %s" % (args.top, args.netlist))
        return 1
    plain = {m.lstrip("\\"): n.lstrip("\\") for m, n in zip(mods, rename_modules(mods, top))}
    mods = rename_modules(mods, top)
    children, order, count = plan(mods, top)
    libs = liberty_files(os.environ)
    regs = register_cells(libs)
    work = os.path.join(args.rpt_dir, "sta_split")
    os.makedirs(work, exist_ok=True)
    il_boxes = split_rtlil(args.rtlil, plain, work) if args.rtlil else ""
    fname = {m: m.lstrip("\\") for m in order}
    dirs = pin_directions(libs)
    ilm, ilm_cells, slews = {}, {}, {}
    levels, peak = [], 0
    for m in order:
        name = fname[m]
        is_top = m == top
        rdir = args.rpt_dir if is_top else os.path.join(work, name)
        os.makedirs(rdir, exist_ok=True)
        vfile = os.path.join(work, name + ".v")
        with open(vfile, "w") as fh:
            fh.writelines(outside)
            fh.writelines(mods[m])
        files = [vfile] + [ilm[k] for k in children[m]]
        print("sta_split: %s, %d instance%s" % (name, count[m], "" if count[m] == 1 else "s"),
              flush=True)
        env = dict(os.environ, TOP=m.lstrip("\\"), NETLIST=" ".join(files), RPT_DIR=rdir,
                   POWER_ACTIVITY=os.environ.get("POWER_ACTIVITY") or "0.1",
                   STA_UNIT="0" if is_top else "1",
                   OWN_POWER=os.path.join(rdir, "own_power.rpt"),
                   ENDPOINTS_OUT=os.path.join(rdir, "violated_endpoints.rpt"))
        insts = [(i.group(1), i.group(2).lstrip("\\"))
                 for i in map(INST.match, mods[m][1:]) if i and i.group(1) in mods]
        # The children's side-input slews, on each instance of them.
        if any(slews.get(k) for k, _ in insts):
            env["SLEW_ANNOTATE"] = os.path.join(rdir, "slew_annotate.txt")
            with open(env["SLEW_ANNOTATE"], "w") as fh:
                for k, inst in insts:
                    for pin, r, f in slews.get(k, ()):
                        fh.write("{%s/%s} %s %s\n" % (inst, pin, r, f))
        if not is_top:
            # This unit's ILM, for the level above; built first, so that this
            # unit's run can measure the slews its side inputs need.
            ilm[m] = os.path.join(work, name + ".ilm.v")
            ys = os.path.join(work, name + ".ilm.ys")
            rtlil = None
            if args.rtlil:
                rtlil = [os.path.join(work, name + ".il")]
                with open(rtlil[0], "w") as fh, \
                        open(os.path.join(work, name + ".mod.il")) as body:
                    fh.write(il_boxes)
                    shutil.copyfileobj(body, fh)
                rtlil += [ilm[k] + ".il" for k in children[m]]
            with open(ys, "w") as fh:
                fh.write(ilm_script(libs, files, m, ilm[m], regs, rtlil))
            ylog = os.path.join(work, name + ".ilm.log")
            pk = os.path.join(work, name + ".ilm_peak_kb.rpt")
            rc = run([args.yosys, "-q", "-l", ylog, "-s", ys], ylog + ".out", os.environ,
                     args.peak_time, pk)
            peak = max(peak, peak_kb(pk))
            if rc != 0:
                sys.stdout.write(open(ylog, errors="replace").read()[-4000:])
                print("sta_split: ILM of %s failed (exit %d); see %s" % (name, rc, ylog))
                return rc
            # As run_synth.sh does to the Verilog netlist: OpenSTA's reader
            # has no `signed`, which an ILM cut from the RTLIL one still has.
            with open(ilm[m]) as fh:
                text = UNSIGN.sub(r"\1 ", fh.read())
            with open(ilm[m], "w") as fh:
                fh.write(text)
            ilm_cells[m] = {i.group(2).lstrip("\\") for i in map(INST.match, text.splitlines()) if i}
            # A side pin's name in this unit's run: a cell the ILM took from a
            # child's ILM is named <instance>.<cell> once flattened.
            kids = sorted((inst for _, inst in insts), key=len, reverse=True)
            side = side_pins(ilm[m], dirs)
            names = []
            for cell, pin in side:
                inst = next((k for k in kids if cell.startswith(k + ".")), None)
                path = cell if inst is None else inst + "/" + cell[len(inst) + 1:]
                names.append(path + "/" + pin)
            env["SLEW_PINS"] = os.path.join(rdir, "slew_pins.txt")
            env["SLEW_OUT"] = os.path.join(rdir, "slews.txt")
            with open(env["SLEW_PINS"], "w") as fh:
                fh.writelines("%s\n" % n for n in names)
        log = os.path.join(rdir, "sta_top.log" if is_top else "sta.log")
        pk = os.path.join(rdir, "sta_level_peak_kb.rpt")
        rc = run([args.sta, args.tcl], log, env, args.peak_time, pk)
        peak = max(peak, peak_kb(pk))
        if rc != 0:
            sys.stdout.write(open(log, errors="replace").read()[-4000:])
            print("sta_split: STA of %s failed (exit %d); see %s" % (name, rc, log))
            return rc
        levels.append((m, name, count[m], rdir))
        if not is_top:
            with open(env["SLEW_OUT"]) as fh:
                measured = [ln.rsplit(None, 2) for ln in fh]
            slews[m] = [("%s/%s" % cp, r, f.strip()) for cp, (_, r, f) in zip(side, measured)]

    # Combine; the top's own reports are overwritten with the design's.
    rows, worst, aux, pwr = [], None, None, [0.0] * 4
    tns = merged_tns(mods, order, top, children, ilm_cells, levels)
    for _, name, n, rdir in levels:
        s = number(os.path.join(rdir, "worst_slack.rpt"), "worst slack")
        a = number(os.path.join(rdir, "aux_slack.rpt"), "worst slack")
        t = number(os.path.join(rdir, "tns.rpt"), "tns") or 0.0
        p = own_power(os.path.join(rdir, "own_power.rpt"))
        rows.append((name, n, s, t, p[3] if p else None))
        if s is not None and (worst is None or s < worst[0]):
            worst = (s, name, rdir)
        if a is not None and (aux is None or a < aux):
            aux = a
        if p and len(p) == 4:
            pwr = [x + n * y for x, y in zip(pwr, p)]
    rpt = args.rpt_dir
    if worst is None:
        print("sta_split: no level reported a worst slack")
        return 1
    with open(os.path.join(rpt, "worst_slack.rpt"), "w") as fh:
        fh.write("worst slack max %.4f\n" % worst[0])
    with open(os.path.join(rpt, "wns.rpt"), "w") as fh:
        fh.write("wns max %.4f\n" % min(0.0, worst[0]))
    with open(os.path.join(rpt, "tns.rpt"), "w") as fh:
        fh.write("tns max %.4f\n" % tns)
    if aux is not None:
        with open(os.path.join(rpt, "aux_slack.rpt"), "w") as fh:
            fh.write("worst slack max %.4f\n" % aux)
    with open(os.path.join(rpt, "power.rpt"), "w") as fh:
        fh.write("Vectorless; each level's own cells once per instance (sta_split.py)\n")
        fh.write("Group Internal Switching Leakage Total\n")
        fh.write("Total %.6e %.6e %.6e %.6e\n" % tuple(pwr))
    if worst[2] != rpt:
        with open(os.path.join(worst[2], "setup.rpt")) as src, \
                open(os.path.join(rpt, "setup.rpt"), "w") as dst:
            dst.write("Worst path: inside unit %s, timed once for its instances\n\n" % worst[1])
            dst.write(src.read())
    if args.peak_time:
        # This script stays resident under each step, with its own peak.
        own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        with open(os.path.join(rpt, "sta_peak_kb.rpt"), "w") as fh:
            fh.write("%d\n" % (peak + own))
    with open(os.path.join(rpt, "sta_split.rpt"), "w") as fh:
        fh.write("%-40s %9s %10s %12s %12s\n" %
                 ("level", "instances", "slack_ns", "tns_ns", "power_mw"))
        for name, n, s, t, p in rows:
            fh.write("%-40s %9d %10s %12.4f %12s\n" % (
                name, n, "-" if s is None else "%.4f" % s, t,
                "-" if p is None else "%.3f" % (p * 1000)))
        fh.write("worst slack %.4f in %s\n" % (worst[0], worst[1]))
    print(open(os.path.join(rpt, "sta_split.rpt")).read(), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
