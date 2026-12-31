#!/usr/bin/env python3
"""fpga_image_gate -- fpga_gate's card half: the u55c profile built as the
native XRT image (direct mode), held to its kernel clock, and run on the card.

ci/fpga_gate.py measures the components out of context. The image is the
whole GPU at the profile sized for the card, so it is measured the way it
ships: the XRT flow (hw/syn/xilinx/xrt) builds the AFU, the command processor
and the processor, and the image's workloads run on the U55C.

  Spec      : ci/testcases/fpga_gate.yaml `image:`
  Baselines : ci/baselines/fpga_image/u55c.json  (card cycles per workload)
  Builds    : build<xlen>_fpga_image/hw/syn/xilinx/xrt/fpga_image_<profile>_<xsa>_hw
  Verdicts  : BUILD-FAIL  the image did not build (exit 2)
              TIMING      the kernel clock check fails at the image's clock with
                          no downscaling (FREQ_SCALING=0): a setup or hold miss,
                          a clock constrained at another period, or a kernel
                          missing from the clock's endpoints
              RUN-FAIL    a workload failed on the card
              FAIL        a workload's card cycles left the baseline's band
                          slower, or a workload has no recorded cycles
              IMPROVED    faster beyond the band only: passes, to be recorded
              STALE       the baseline was recorded at another configuration
              NO-BASELINE measured, nothing recorded to compare with yet; the
                          build, clock and run checks still gate
              PASS

One card run at a time: the gate refuses to start while another xrt run holds
the card. An interrupted build is never restarted, since a plain make deletes
the checkpoints a resume needs: the gate continues it in place from the vpl
step after the last one its Vivado runs finished, after copying its prj.runs
aside (the newest copy only); --resume-from <vpl step> names the step instead.
A build records the commit and RTL inputs it started from in its stamp, and
the gate reports and records its verdict against that commit: a build resumed
nights later still measures the netlist it began, never restarted for an RTL
change that landed since. A SIGINT (the
workflow's deadline, a Ctrl-C) reaches make, v++ and Vivado together: the gate
waits for them to stop rather than killing make, and reports the build as
interrupted, to be resumed by the next run.

Profile mode (a Foldsim image of a reference part on the U55C) is off until a
Foldsim U55C image has run on the card; --profile-mode errors.

Usage (from a source checkout, Xilinx env sourced, the card idle):
  source ~/dev/xilinx_setup.sh
  ci/fpga_image_gate.py --list
  ci/fpga_image_gate.py                       # build, time, run
  ci/fpga_image_gate.py --run-only            # rerun the workloads on the built image
  ci/fpga_image_gate.py --resume-from vpl.impl.route_design
  ci/fpga_image_gate.py --update-baseline     # record card cycles (human-reviewed)

See docs/designs/continuous_integration.md 3.5.
"""

import argparse
import glob
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SPEC = os.path.join(ROOT, "ci", "testcases", "fpga_gate.yaml")
TARGET = "hw"
FLOW = os.path.join("hw", "syn", "xilinx", "xrt")
PREFIX = "fpga_image"
BASELINES = os.path.join("ci", "baselines", "fpga_image")
# The XRT flow's Vivado runs: the synthesis runs, and the implementation run
# whose checkpoints an interrupted build resumes from.
PRJ_RUNS = os.path.join("_x", "link", "vivado", "vpl", "prj", "prj.runs")
IMPL_RUNS = os.path.join(PRJ_RUNS, "impl_1")
TIMING_REPORT = os.path.join("bin", "impl_1_hw_bb_locked_timing_summary_routed.rpt")
XCLBIN = os.path.join("bin", "vortex_afu.xclbin")
STAMP = ".fpga_image_config"
# What the image's netlist is built from, hashed into the stamp's RTL identity.
RTL_INPUTS = ("hw", "VX_config.toml", "VX_types.toml")
PERF = re.compile(r"^PERF: instrs=(\d+), cycles=(\d+), IPC=", re.M)
# The vpl steps a build resumes from (v++ --from_step).
RESUME_STEPS = ("vpl.synth", "vpl.impl", "vpl.impl.opt_design", "vpl.impl.place_design",
                "vpl.impl.phys_opt_design", "vpl.impl.route_design")
# The step to resume from after each implementation step, latest first. Vivado
# writes <run>/.<step>.end.rst once the step's checkpoint is on disk, so a step
# interrupted midway runs again and its half-written checkpoint is never read.
# Past routing the build routes again: route_design is the latest step above.
IMPL_RESUME = (("route_design", "vpl.impl.route_design"),
               ("phys_opt_design", "vpl.impl.route_design"),
               ("place_design", "vpl.impl.phys_opt_design"),
               ("opt_design", "vpl.impl.place_design"),
               ("init_design", "vpl.impl.opt_design"))
# How long an interrupted build's tools get to stop: fpga_gate.yml's timeout
# sends SIGKILL 2 minutes after its SIGINT.
STOP_WAIT_S = 90
# What holds the card: another workload on it, or another image gate.
CARD_USERS = ("blackbox.sh --driver=xrt", "fpga_image_gate")

IMAGE_KEYS = {"profile", "platform", "clock_mhz", "tolerance", "run_timeout_s", "workloads"}
WORKLOAD_KEYS = {"id", "app", "args"}

EXIT_PASS, EXIT_FAIL, EXIT_BUILD = 0, 1, 2
FAILING = ("TIMING", "RUN-FAIL", "FAIL", "STALE")


# --------------------------------------------------------------------------- #
# What to build and run
# --------------------------------------------------------------------------- #

def spec_errors(image):
    """What is wrong with the `image:` block (none: it is usable)."""
    if not isinstance(image, dict):
        return ["no `image:` block"]
    errors = ["unknown key %r" % k for k in sorted(set(image) - IMAGE_KEYS)]
    errors += ["missing %r" % k for k in sorted(IMAGE_KEYS - {"run_timeout_s"} - set(image))]
    if image.get("profile") and not os.path.exists(
            os.path.join(ROOT, "profiles", image["profile"] + ".json")):
        errors.append("no profile %r (profiles/%s.json)" % (image["profile"], image["profile"]))
    seen = set()
    for w in image.get("workloads") or []:
        if not isinstance(w, dict) or not w.get("id") or not w.get("app"):
            errors.append("workload %r: needs an id and an app" % (w,))
            continue
        errors += ["workload %s: unknown key %r" % (w["id"], k)
                   for k in sorted(set(w) - WORKLOAD_KEYS)]
        if w["id"] in seen:
            errors.append("workload %s: listed twice" % w["id"])
        seen.add(w["id"])
    if not image.get("workloads"):
        errors.append("no workloads")
    return errors


def load_image(spec=SPEC):
    """The `image:` block of fpga_gate.yaml, checked."""
    with open(spec) as fh:
        image = (yaml.safe_load(fh) or {}).get("image")
    errors = spec_errors(image)
    if errors:
        sys.exit("ERROR: %s image: %s" % (spec, "; ".join(errors)))
    return dict(image, run_timeout_s=image.get("run_timeout_s", 1800))


def _gen_config(*args):
    out = subprocess.run([sys.executable, os.path.join(ROOT, "ci", "gen_config.py"),
                          "--config=" + os.path.join(ROOT, "VX_config.toml")] + list(args),
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


def profile_xlen(profile):
    """The xlen the profile models (configure takes it from there too)."""
    return int(_gen_config("--profile=" + profile, "--profile-xlen") or 32)


def resolved_configs(profile, xlen):
    """The -D list the build tree's config.mk resolves the profile to."""
    return " ".join(_gen_config("--profile=" + profile, "--xlen=%d" % xlen,
                                "--merge-configs", "--cflags=").split())


def toolchain_rev():
    spec = importlib.util.spec_from_file_location("sim_baseline", os.path.join(HERE, "sim_baseline.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.toolchain_rev(ROOT)


def config_hash(image, configs, xlen, rev):
    """The image's identity: what it is built from besides the RTL, which is
    what the gate measures, and the toolchain its workloads compile with."""
    text = "\n".join([image["platform"], TARGET, str(image["clock_mhz"]), image["profile"],
                      str(xlen), " ".join(configs.split()), rev])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def workload_hash(image_hash, workload):
    text = "\n".join([image_hash, workload["app"], workload.get("args", "")])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def build_dir(tree, image):
    """The XRT flow's <PREFIX>_<XSA>_<TARGET>; the U55C platform's XSA is its name."""
    return os.path.join(tree, FLOW, "%s_%s_%s_%s" % (PREFIX, image["profile"],
                                                    image["platform"], TARGET))


# --------------------------------------------------------------------------- #
# Build and time
# --------------------------------------------------------------------------- #

def configure_tree(tree, profile, xlen):
    """The gate's own build tree at the image's profile: configured when new,
    refreshed with its own settings when it exists (so a VX_config.toml edit
    regenerates its headers). A tree configured at another profile is not
    the image's and is refused, never reconfigured."""
    cfg = os.path.join(tree, "config.mk")
    if os.path.exists(cfg):
        with open(cfg) as fh:
            m = re.search(r"^PROFILE \?= *(\S*)", fh.read(), re.M)
        have = m.group(1) if m else ""
        if have != profile:
            sys.exit("ERROR: %s is configured at profile %r, not %r: use another --build-dir"
                     % (tree, have, profile))
        env = {k: v for k, v in os.environ.items()
               if k not in ("TOOLDIR", "XLEN", "OSVERSION", "PREFIX", "PROFILE")}
        subprocess.run([os.path.join(ROOT, "configure")], cwd=tree, env=env, check=True,
                       stdout=subprocess.DEVNULL)
        return
    sys.path.insert(0, HERE)
    import synth_gate
    os.makedirs(tree, exist_ok=True)
    subprocess.run([os.path.join(ROOT, "configure"), "--tooldir=" + synth_gate.toolchain_dir(),
                    "--xlen=%d" % xlen, "--profile=" + profile], cwd=tree, check=True)


def resume_step(bdir):
    """The vpl step an interrupted build resumes from: the one after the last
    implementation step it finished, vpl.impl or vpl.synth for a run that
    began and finished none, None when no Vivado run began."""
    impl = os.path.join(bdir, IMPL_RUNS)
    for step, resume in IMPL_RESUME:
        if os.path.exists(os.path.join(impl, ".%s.end.rst" % step)):
            return resume
    if os.path.exists(os.path.join(impl, ".vivado.begin.rst")):
        return "vpl.impl"
    if glob.glob(os.path.join(bdir, PRJ_RUNS, "*_synth_1", ".vivado.begin.rst")):
        return "vpl.synth"
    return None


def _git(*args):
    return subprocess.run(["git", "-C", ROOT] + list(args), capture_output=True, text=True,
                          check=True).stdout.strip()


def source_identity():
    """(commit, RTL-input hash) of the source tree a build starts from; the
    hash is of RTL_INPUTS at the commit, marked -dirty when they have local
    edits."""
    rtl = hashlib.sha256(_git("rev-parse", *("HEAD:" + p for p in RTL_INPUTS)).encode()).hexdigest()[:16]
    if _git("status", "--porcelain", "--", *RTL_INPUTS):
        rtl += "-dirty"
    return _git("rev-parse", "HEAD"), rtl


def write_stamp(bdir, image_hash, sha, rtl):
    with open(os.path.join(bdir, STAMP), "w") as fh:
        fh.write("%s\nsha %s\nrtl %s\n" % (image_hash, sha, rtl))


def read_stamp(bdir):
    """{config, sha, rtl} of a build tree's stamp, '' for what it does not
    name, or None without one."""
    try:
        with open(os.path.join(bdir, STAMP)) as fh:
            lines = fh.read().split("\n")
    except OSError:
        return None
    out = {"config": lines[0].strip(), "sha": "", "rtl": ""}
    for line in lines[1:]:
        key, _, value = line.partition(" ")
        if key in ("sha", "rtl"):
            out[key] = value.strip()
    return out


def copy_runs_aside(runs):
    """Copy a build's Vivado runs aside before it resumes, as the one restore
    point: the copy is complete before the older ones are removed."""
    new = "%s.%d" % (runs, int(time.time()))
    for partial in glob.glob(runs + ".*.partial"):
        shutil.rmtree(partial)
    shutil.copytree(runs, new + ".partial")
    os.rename(new + ".partial", new)
    for old in glob.glob(runs + ".*"):
        if old != new and re.fullmatch(r"\d+", old[len(runs) + 1:]):
            shutil.rmtree(old)
    return new


def build_state(bdir, image_hash):
    """`built` (a bitstream of this configuration), `interrupted` (Vivado runs
    of a build of it that never finished), `stale` (another configuration's
    tree) or `absent`."""
    if not os.path.isdir(bdir):
        return "absent"
    stamp = read_stamp(bdir)
    if stamp is None or stamp["config"] != image_hash:
        return "stale"
    if os.path.exists(os.path.join(bdir, XCLBIN)):
        return "built"
    runs = os.path.join(bdir, IMPL_RUNS)
    if resume_step(bdir) or (os.path.isdir(runs) and any(f.endswith(".dcp") for f in os.listdir(runs))):
        return "interrupted"
    return "absent"


def build_error(state, resume_from, run_only, bdir):
    """Why the gate does not build (or reuse) the image, or '' to go on."""
    if state == "built" and not resume_from:
        return ""
    if run_only:
        return "no built image of this configuration (--run-only builds nothing)"
    if state == "stale":
        return ("%s holds another configuration's build: remove it, the gate never "
                "deletes a build tree" % bdir)
    if state == "interrupted" and not resume_from:
        return ("%s holds an interrupted build whose last finished step is unknown: resume "
                "it with --resume-from <vpl step> (%s), a plain make would delete its "
                "checkpoints" % (bdir, ", ".join(RESUME_STEPS)))
    if resume_from and state != "interrupted":
        return "--resume-from needs an interrupted build of this configuration (%s is %s)" \
            % (bdir, state)
    return ""


def build_env(image, resume_from):
    env = dict(os.environ, PREFIX="%s_%s" % (PREFIX, image["profile"]), TARGET=TARGET,
               PLATFORM=image["platform"], KERNEL_FREQ=str(image["clock_mhz"]),
               FREQ_SCALING="0")
    env.pop("VPP_FLAGS", None)
    if resume_from:
        env["VPP_FLAGS"] = "--from_step " + resume_from
    return env


def build(tree, image, image_hash, args):
    """Build the image (or reuse it); return (error or '', log path, the vpl
    step it resumed from or None)."""
    bdir = build_dir(tree, image)
    log = bdir + ".log"
    state = build_state(bdir, image_hash)
    resume = args.resume_from or (resume_step(bdir) if state == "interrupted" else None)
    error = build_error(state, resume, args.run_only, bdir)
    if error or (os.path.exists(os.path.join(bdir, XCLBIN)) and not resume):
        return error, log, None
    if resume:
        # The checkpoints the resume reads, kept should it fail. The stamp
        # keeps the commit the build started from.
        copy_runs_aside(os.path.join(bdir, PRJ_RUNS))
    else:
        os.makedirs(bdir, exist_ok=True)
        write_stamp(bdir, image_hash, *source_identity())
    print("building %s%s (log %s)" % (bdir, " from " + resume if resume else "", log), flush=True)
    with open(log, "a") as fh:
        proc = subprocess.Popen(["make", "-C", os.path.join(tree, FLOW), "all"],
                                stdout=fh, stderr=subprocess.STDOUT, env=build_env(image, resume))
        try:
            rc = proc.wait()
        except KeyboardInterrupt:
            return interrupted(proc, bdir), log, resume
    # With FREQ_SCALING=0 a kernel clock miss fails make after the bitstream
    # is written; clock_check() then gives the TIMING verdict.
    if rc and not os.path.exists(os.path.join(bdir, XCLBIN)):
        return "the image build failed (exit %d); see %s" % (rc, log), log, resume
    return "", log, resume


def interrupted(proc, bdir):
    """Wait for an interrupted build's tools to stop, and say where the next
    run resumes it. The SIGINT reached make, v++ and Vivado in one process
    group; killing make (what subprocess.call does) would leave Vivado writing
    a checkpoint until the group's SIGKILL."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        proc.wait(timeout=STOP_WAIT_S)
    except subprocess.TimeoutExpired:
        pass
    step = resume_step(bdir)
    if not step:
        return "the image build was interrupted before a Vivado run began"
    return "the image build was interrupted; the next run resumes it from %s" % step


def clock_check(bdir, clock_mhz):
    """The flow's kernel clock check, run here so a reused image is held to it
    too: the kernel clock constrained at `clock_mhz`, meeting setup and hold
    there with no downscaling, and holding the kernel's endpoints. Returns its
    failures (none: it passed)."""
    report = os.path.join(bdir, TIMING_REPORT)
    if not os.path.exists(report):
        return ["no routed timing summary (%s)" % report]
    script = os.path.join(ROOT, "hw", "scripts", "xilinx_check_kernel_clock.py")
    out = subprocess.run([sys.executable, script, "--freq", str(clock_mhz), "--report", report,
                          "--no-scaling"], capture_output=True, text=True)
    if out.returncode == 0:
        return []
    failures = [line.strip()[2:] for line in out.stdout.splitlines()
                if line.strip().startswith("- ")]
    return failures or ["the kernel clock check failed: " + (out.stdout + out.stderr).strip()]


# --------------------------------------------------------------------------- #
# Run on the card
# --------------------------------------------------------------------------- #

def card_busy(own=None):
    """The processes holding the card, other than this gate: never two runs
    at once."""
    own = own or {os.getpid(), os.getppid()}
    busy = []
    for pattern in CARD_USERS:
        out = subprocess.run(["pgrep", "-af", pattern], capture_output=True, text=True)
        for line in out.stdout.splitlines():
            pid = int(line.split()[0])
            if pid not in own and line not in busy:
                busy.append(line)
    return busy


def parse_run(rc, text):
    """{passed, cycles, instrs, error} of one workload's output."""
    perf = PERF.findall(text)
    passed = rc == 0 and "PASSED" in text
    last = (text.strip().splitlines() or [""])[-1]
    result = {"passed": passed, "error": "" if passed else "exit %d: %s" % (rc, last)}
    if perf:
        result["instrs"], result["cycles"] = int(perf[-1][0]), int(perf[-1][1])
    elif passed:
        result.update(passed=False, error="no PERF summary in the output")
    return result


def run_workload(tree, bdir, workload, timeout):
    """Run one workload on the card through the xrt driver."""
    argv = [os.path.join(tree, "ci", "blackbox.sh"), "--driver=xrt", "--app=" + workload["app"]]
    if workload.get("args"):
        argv.append("--args=" + workload["args"])
    env = dict(os.environ, FPGA_BIN_DIR=os.path.join(bdir, "bin"), TARGET=TARGET)
    try:
        out = subprocess.run(argv, cwd=tree, env=env, capture_output=True, text=True,
                             timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"passed": False, "error": "timed out after %d s" % timeout}
    return parse_run(out.returncode, out.stdout + out.stderr)


# --------------------------------------------------------------------------- #
# Verdicts and baselines
# --------------------------------------------------------------------------- #

def judge(entry, baseline, tolerance):
    """(verdict, reasons) of the measured `entry` against `baseline` (the
    recorded entry, or None)."""
    if entry.get("error"):
        return "BUILD-FAIL", [entry["error"]]
    if entry.get("clock_check"):
        return "TIMING", entry["clock_check"]
    failed = [w for w in entry["workloads"] if not w["passed"]]
    if failed:
        return "RUN-FAIL", ["%s: %s" % (w["id"], w["error"]) for w in failed]
    if not baseline:
        return "NO-BASELINE", ["no recorded card cycles (run --update-baseline)"]
    if baseline.get("config_hash") != entry["config_hash"]:
        return "STALE", ["the configuration or toolchain changed since the baseline was recorded"]
    reasons, slower = [], False
    recorded = baseline.get("workloads", {})
    for w in entry["workloads"]:
        ref = recorded.get(w["id"], {})
        if ref.get("hash") != w["hash"] or not ref.get("cycles"):
            reasons.append("%s: no recorded cycles for this workload" % w["id"])
            slower = True
            continue
        delta = (w["cycles"] - ref["cycles"]) / ref["cycles"]
        if abs(delta) > tolerance:
            slower = slower or delta > 0
            reasons.append("%s: cycles %d -> %d (%+.1f%%, band %.0f%%) -- %s" % (
                w["id"], ref["cycles"], w["cycles"], 100 * delta, 100 * tolerance,
                "SLOWER" if delta > 0 else "faster, update the baseline to lock it in"))
    if not reasons:
        return "PASS", []
    return ("FAIL" if slower else "IMPROVED"), reasons


def baseline_path(root, profile):
    return os.path.join(root, BASELINES, profile + ".json")


def load_baseline(root, profile):
    path = baseline_path(root, profile)
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def save_baseline(root, image, entry):
    """Record the measured image (human-reviewed, never in CI); a failed one
    records nothing."""
    if entry["verdict"] in ("BUILD-FAIL", "TIMING", "RUN-FAIL"):
        sys.exit("ERROR: %s: nothing recorded" % entry["verdict"])
    path = baseline_path(root, image["profile"])
    data = {"config_hash": entry["config_hash"], "sha": entry["built_sha"],
            "rtl_hash": entry["rtl_hash"], "profile": image["profile"],
            "platform": image["platform"], "clock_mhz": image["clock_mhz"],
            "configs": entry["configs"], "timing": entry["timing"],
            "workloads": {w["id"]: {"hash": w["hash"], "cycles": w["cycles"],
                                    "instrs": w["instrs"]} for w in entry["workloads"]}}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print("recorded %s" % path)


def provenance(entry):
    """Which commit the image was built from, and where it resumed."""
    sha = entry.get("built_sha") or "an unrecorded commit"
    text = "image built from %s" % sha
    if entry.get("resumed_at"):
        text += ", resumed at %s" % entry["resumed_at"]
    if entry.get("built_sha") and entry.get("head_sha") and entry["head_sha"] != entry["built_sha"]:
        text += " (master at %s)" % entry["head_sha"]
    return text


def render(report):
    """The report as the workflow summary's markdown."""
    e = report["image"]
    timing = "%.3f / %.3f" % tuple(e["timing"]) if e.get("timing") else "-"
    lines = ["## fpga_gate: %s image (%s)" % (e["profile"], report["platform"]), "",
             provenance(e), "",
             "| verdict | kernel WNS / WHS (ns) | time |", "|---|---|---|",
             "| %s | %s | %dm |" % (e["verdict"], timing, e.get("time_s", 0) // 60), "",
             "| workload | cycles | instrs |", "|---|---|---|"]
    for w in e["workloads"]:
        lines.append("| %s | %s | %s |" % (w["id"], w.get("cycles", "FAILED"), w.get("instrs", "-")))
    lines += ["- %s" % r for r in e["reasons"]]
    return "\n".join(lines) + "\n"


def kernel_timing(bdir):
    """(setup WNS, hold WHS) of the kernel clock from the routed timing
    summary, or None. Design-wide WNS on an Alveo image is the shell's and
    the HBM's, not the kernel's."""
    report = os.path.join(bdir, TIMING_REPORT)
    if not os.path.exists(report):
        return None
    path = os.path.join(ROOT, "hw", "scripts", "xilinx_check_kernel_clock.py")
    spec = importlib.util.spec_from_file_location("xilinx_check_kernel_clock", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with open(report) as fh:
        intra = mod.parse_intra_clock(fh.read().splitlines())
    return None if intra is None else [intra[0], intra[2]]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", action="store_true",
                    help="print the image, its resolved configuration and workloads")
    ap.add_argument("--build-dir", metavar="DIR",
                    help="the gate's build tree, configured at the image's profile "
                         "(default: <source>/build<xlen>_fpga_image)")
    ap.add_argument("--run-only", action="store_true",
                    help="run the workloads on the image already built; build nothing")
    ap.add_argument("--resume-from", metavar="STEP", choices=RESUME_STEPS,
                    help="continue an interrupted build from a vpl step (%s)"
                         % ", ".join(RESUME_STEPS))
    ap.add_argument("--threshold", type=float, metavar="F",
                    help="card cycles band, as a fraction (default: the image's tolerance)")
    ap.add_argument("--update-baseline", action="store_true",
                    help="record the measured card cycles (human-reviewed, never in CI)")
    ap.add_argument("--report", metavar="JSON", help="write the results here")
    ap.add_argument("--render", metavar="JSON",
                    help="print a --report as markdown (the workflow summary) and exit")
    ap.add_argument("--profile-mode", metavar="PART",
                    help="a Foldsim image of a reference part on the card: not enabled yet")
    args = ap.parse_args(argv)

    if args.render:
        with open(args.render) as fh:
            sys.stdout.write(render(json.load(fh)))
        return EXIT_PASS
    if args.profile_mode:
        sys.exit("ERROR: profile mode is off until a Foldsim U55C image has run on the card "
                 "(a Foldsim U55C image has not run on a card yet)")

    image = load_image()
    xlen = profile_xlen(image["profile"])
    configs = resolved_configs(image["profile"], xlen)
    image_hash = config_hash(image, configs, xlen, toolchain_rev())
    tolerance = image["tolerance"] if args.threshold is None else args.threshold
    baseline = load_baseline(ROOT, image["profile"])

    if args.list:
        print("image %s: %s at %d MHz, xlen %d, config_hash %s (%s)" % (
            image["profile"], image["platform"], image["clock_mhz"], xlen, image_hash,
            "baseline " + baseline["config_hash"] if baseline else "no baseline"))
        for flag in configs.split():
            print("  " + flag)
        for w in image["workloads"]:
            print("  workload %-14s %s %s" % (w["id"], w["app"], w.get("args", "")))
        return EXIT_PASS

    if not os.environ.get("XILINX_VITIS"):
        sys.exit("ERROR: XILINX_VITIS is unset: source ~/dev/xilinx_setup.sh")
    busy = card_busy()
    if busy:
        sys.exit("ERROR: the card is in use:\n  " + "\n  ".join(busy))
    tree = os.path.abspath(args.build_dir or os.path.join(ROOT, "build%d_fpga_image" % xlen))
    configure_tree(tree, image["profile"], xlen)

    start = time.time()
    error, log, resumed = build(tree, image, image_hash, args)
    bdir = build_dir(tree, image)
    # The verdict is the commit's the build started from, which a resumed
    # build keeps in its stamp.
    stamp = read_stamp(bdir) or {}
    if stamp.get("config") != image_hash:
        stamp = {}
    entry = {"profile": image["profile"], "config_hash": image_hash, "configs": configs,
             "built_sha": stamp.get("sha", ""), "rtl_hash": stamp.get("rtl", ""),
             "head_sha": _git("rev-parse", "HEAD"), "resumed_at": resumed,
             "log": log, "error": error, "timing": None, "clock_check": [], "workloads": []}
    if not error:
        entry["timing"] = kernel_timing(bdir)
        entry["clock_check"] = clock_check(bdir, image["clock_mhz"])
        if not entry["clock_check"]:
            for w in image["workloads"]:
                print("running %s on the card" % w["id"], flush=True)
                entry["workloads"].append(dict(run_workload(tree, bdir, w, image["run_timeout_s"]),
                                               id=w["id"], hash=workload_hash(image_hash, w)))
    entry["time_s"] = int(time.time() - start)
    entry["verdict"], entry["reasons"] = judge(entry, baseline, tolerance)
    print("%s: %s (%s)%s" % (image["profile"], entry["verdict"], provenance(entry),
                             "".join("\n    " + r for r in entry["reasons"])), flush=True)

    if args.report:
        with open(args.report, "w") as fh:
            json.dump({"tool": "fpga_image", "platform": image["platform"],
                       "tolerance": tolerance, "image": entry}, fh, indent=2)
    if args.update_baseline:
        save_baseline(ROOT, image, entry)
        return EXIT_PASS
    if entry["verdict"] == "BUILD-FAIL":
        return EXIT_BUILD
    return EXIT_FAIL if entry["verdict"] in FAILING else EXIT_PASS


def run(argv=None):
    """main() with every refusal and error at exit 2: 1 is a verdict, which
    the workflow records as the gated commit's result."""
    try:
        return main(argv)
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
            return EXIT_BUILD
        raise
    except (OSError, subprocess.CalledProcessError) as e:
        print("ERROR: %s" % e, file=sys.stderr)
        return EXIT_BUILD


if __name__ == "__main__":
    sys.exit(run())
