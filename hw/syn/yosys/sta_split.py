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
import subprocess
import sys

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


def ilm_script(libs, files, unit, out, regs):
    """Yosys commands that flatten <unit> over its children's ILMs and keep
    its own interface logic, written to <out> as module <unit>."""
    flops, gates, ins, outs = regs
    seq = ",".join(sorted(flops | gates))
    stop_out = "-%s[%s]" % (seq, ",".join(sorted(outs)))
    stop_in = "-%s[%s]" % (seq, ",".join(sorted(ins)))
    clocks = " ".join("w:%s" % c for c in CLOCKS)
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
        "delete t:* @side %d",
        "hierarchy -top %s" % unit,
        "write_verilog -noattr -noexpr %s" % out,
    ]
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
    ap.add_argument("--peak-time", default="",
                    help="GNU time, to record each step's peak (KB)")
    args = ap.parse_args(argv)

    mods, outside = split_modules(args.netlist)
    top = next((m for m in mods if m.lstrip("\\") == args.top), None)
    if top is None:
        print("sta_split: top %s not in %s" % (args.top, args.netlist))
        return 1
    mods = rename_modules(mods, top)
    children, order, count = plan(mods, top)
    libs = liberty_files(os.environ)
    regs = register_cells(libs)
    work = os.path.join(args.rpt_dir, "sta_split")
    os.makedirs(work, exist_ok=True)
    fname = {m: m.lstrip("\\") for m in order}
    ilm, ilm_cells = {}, {}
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
        log = os.path.join(rdir, "sta_top.log" if is_top else "sta.log")
        pk = os.path.join(rdir, "sta_level_peak_kb.rpt")
        rc = run([args.sta, args.tcl], log, env, args.peak_time, pk)
        peak = max(peak, peak_kb(pk))
        if rc != 0:
            sys.stdout.write(open(log, errors="replace").read()[-4000:])
            print("sta_split: STA of %s failed (exit %d); see %s" % (name, rc, log))
            return rc
        levels.append((m, name, count[m], rdir))
        if is_top:
            continue
        # This unit's ILM, for the level above.
        ilm[m] = os.path.join(work, name + ".ilm.v")
        ys = os.path.join(work, name + ".ilm.ys")
        with open(ys, "w") as fh:
            fh.write(ilm_script(libs, files, m, ilm[m], regs))
        ylog = os.path.join(work, name + ".ilm.log")
        pk = os.path.join(work, name + ".ilm_peak_kb.rpt")
        rc = run([args.yosys, "-q", "-l", ylog, "-s", ys], ylog + ".out", os.environ,
                 args.peak_time, pk)
        peak = max(peak, peak_kb(pk))
        if rc != 0:
            sys.stdout.write(open(ylog, errors="replace").read()[-4000:])
            print("sta_split: ILM of %s failed (exit %d); see %s" % (name, rc, ylog))
            return rc
        with open(ilm[m]) as fh:
            ilm_cells[m] = {i.group(2).lstrip("\\") for i in map(INST.match, fh) if i}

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
        with open(os.path.join(rpt, "sta_peak_kb.rpt"), "w") as fh:
            fh.write("%d\n" % peak)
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
