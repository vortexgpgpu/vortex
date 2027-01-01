#!/usr/bin/env python3
"""fpga_image_gate -- fpga_gate: two whole GPUs built as Alveo U55C images,
each held to its kernel clock and run on the card with the same kernel set.

  fold  the folded image: Foldsim (hw/syn/foldsim) threads every instance of a
        class through one physical copy, so the every-feature machine at 4
        cores fits the card
  flat  the flat image: the native XRT flow (hw/syn/xilinx/xrt), fold 0

Both images build at once (each is a day of Vivado and needs no card); their
workloads then run on the card one image after the other.

  Spec      : ci/testcases/fpga_gate.yaml `images:` and `workloads:`
  Baselines : ci/baselines/fpga_image/<image>.json  (card cycles per workload)
  Trees     : <build root>/<image> (default ~/.cache/vortex/fpga_image), each
              configured at its image's profile (its `configs` on top), outside any checkout so a
              checkout's clean cannot delete an interrupted build
  Verdicts  : BUILD-FAIL  the image did not build
              TIMING      the kernel clock check fails at the image's clock with
                          no downscaling: a setup or hold miss, a clock
                          constrained at another period, or a kernel missing
                          from the clock's endpoints
              RUN-FAIL    a workload failed on the card
              FAIL        a workload's card cycles left the baseline's band
                          slower, or a workload has no recorded cycles
              IMPROVED    faster beyond the band only: passes, to be recorded
              STALE       the baseline was recorded at another configuration
              NO-BASELINE measured, nothing recorded to compare with yet; the
                          build, clock and run checks still gate
              PASS

One card run at a time: the gate refuses to start while another run holds the
card. An image's build is stamped with its configuration (build_hash), the
commit it started from, the hash of its RTL inputs (hw/ but the ASIC flows
and the unit testbenches, VX_config.toml, VX_types.toml), the toolchain, and
its source: <tree>.src, a clone of this checkout pinned at that commit. A
finished image is reused while its RTL and toolchain match HEAD's (and runs
its workloads first if it never did); one whose RTL, toolchain or
configuration changed is moved aside (the one previous tree kept) and built
again from HEAD's pinned source. An interrupted
build (Vivado runs begun, no finish) is never restarted, since a fresh build
deletes the checkpoints a resume needs, nor rebuilt for an RTL change that
landed since: the gate continues it in place from the vpl step after the last
one its Vivado runs finished, after copying its prj.runs aside (the newest
copy only), and reports and records its verdict against the commit it
started from; --resume <image>=<vpl step> names the step instead. A SIGINT
(the workflow's deadline, a Ctrl-C) reaches make, v++ and Vivado together:
the gate waits for them to stop rather than killing make, and reports the
build as interrupted, to be resumed by the next run.

Usage (from a source checkout, Xilinx env sourced, the card idle):
  source ~/dev/xilinx_setup.sh
  ci/fpga_image_gate.py --list
  ci/fpga_image_gate.py                       # build both, time, run
  ci/fpga_image_gate.py --image flat          # one image
  ci/fpga_image_gate.py --run-only            # rerun the workloads on the built images
  ci/fpga_image_gate.py --resume fold=vpl.impl.route_design
  ci/fpga_image_gate.py --pending             # images a run must still finish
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
PREFIX = "fpga_image"
BASELINES = os.path.join("ci", "baselines", "fpga_image")
BUILD_ROOT = os.path.join(os.path.expanduser("~"), ".cache", "vortex", "fpga_image")
STAMP = ".fpga_image_config"
# Written when make returns with the image, or with no implementation
# checkpoint to resume from: a build without it was interrupted, or failed with
# its checkpoints kept.
DONE = ".fpga_image_done"
# How many times a build failed with checkpoints kept, each failure resumed by
# the next run; past MAX_FAILED_RESUMES its runs are moved aside and it stands.
FAILURES = ".fpga_image_failures"
MAX_FAILED_RESUMES = 2
# Written once the image has a verdict: a built image without it still owes
# its workloads (the run that built it stopped before them).
GATED = ".fpga_image_gated"
# A finished build moved aside for a new one: the one previous tree kept.
PREVIOUS = ".prev"
# What an image's netlist is built from, hashed into its stamp: hw/ but what
# reaches neither image (the ASIC flows and the unit testbenches), and the
# configuration TOMLs. ci/fpga_gate_dispatch.sh reads the same RTL change.
RTL_INPUTS = ("hw", "VX_config.toml", "VX_types.toml")
RTL_EXCLUDED = ("hw/syn/yosys/", "hw/syn/synopsys/", "hw/unittest/")
# What resolves an image's configuration (resolved_configs), with its
# profile's chain of files (config_inputs).
CONFIG_TOOL = os.path.join("ci", "gen_config.py")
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
# How often the gate looks for a finished build while both run.
POLL_S = 10
# What holds the card: another workload on it, or another image gate.
CARD_USERS = ("blackbox.sh --driver=xrt", "blackbox.sh --driver=foldsim", "fpga_image_gate")

# Each flow: where it builds, what it leaves, and how its image runs. Both link
# with v++, so both resume from the same vpl steps.
VPL_RUNS = os.path.join("_x", "link", "vivado", "vpl", "prj", "prj.runs", "impl_1")
TIMING_NAME = "impl_1_hw_bb_locked_timing_summary_routed.rpt"
FLOWS = {
    "xrt": {"dir": os.path.join("hw", "syn", "xilinx", "xrt"),
            "build": "{prefix}_{platform}_hw",
            "image": os.path.join("bin", "vortex_afu.xclbin"),
            "timing": os.path.join("bin", TIMING_NAME),
            "runs": VPL_RUNS,
            "driver": ["--driver=xrt"]},
    "foldsim": {"dir": os.path.join("hw", "syn", "foldsim"),
                "build": "{prefix}_foldsim_{platform}_hw",
                "image": os.path.join("bin", "foldsim.xclbin"),
                "timing": os.path.join("link", "_x", "reports", "link", "imp", TIMING_NAME),
                "runs": os.path.join("link", VPL_RUNS),
                "driver": ["--driver=foldsim", "--target=hw"]},
}

# `configs` (optional): -D flags over the profile, for an image with no
# profile of its own; they reach the build and the workloads as CONFIGS.
# `slr_floorplan` (optional, xrt flow): place each socket in one SLR
# (USE_SLR_PBLOCKS, hw/scripts/xilinx_slr_pblocks.tcl).
# `foldsim_flags` (optional, foldsim flow): driver options added to
# hw/syn/foldsim's default set (FOLDSIM_EXTRA_FLAGS).
IMAGE_KEYS = {"id", "profile", "configs", "flow", "platform", "clock_mhz", "tolerance",
              "run_timeout_s", "slr_floorplan", "foldsim_flags"}
OPTIONAL_KEYS = {"configs", "run_timeout_s", "slr_floorplan", "foldsim_flags"}
# `images` (optional): the images a workload runs on (default: every image).
# `configs` (optional): -D flags the workload's kernel is built with, on top
# of its image's CONFIGS (a kernel variant, such as a sparse operand).
WORKLOAD_KEYS = {"id", "app", "args", "configs", "images"}

EXIT_PASS, EXIT_FAIL, EXIT_BUILD = 0, 1, 2
FAILING = ("TIMING", "RUN-FAIL", "FAIL", "STALE")


# --------------------------------------------------------------------------- #
# What to build and run
# --------------------------------------------------------------------------- #

def spec_errors(doc):
    """What is wrong with the `images:` and `workloads:` blocks (none: they
    are usable)."""
    if not isinstance(doc, dict) or not doc.get("images"):
        return ["no `images:` block"]
    errors, ids = [], set()
    for image in doc["images"]:
        name = image.get("id", "?") if isinstance(image, dict) else "?"
        if not isinstance(image, dict):
            errors.append("image %r: not a mapping" % (image,))
            continue
        errors += ["image %s: unknown key %r" % (name, k) for k in sorted(set(image) - IMAGE_KEYS)]
        errors += ["image %s: missing %r" % (name, k)
                   for k in sorted(IMAGE_KEYS - OPTIONAL_KEYS - set(image))]
        if name in ids:
            errors.append("image %s: listed twice" % name)
        ids.add(name)
        if image.get("flow") and image["flow"] not in FLOWS:
            errors.append("image %s: flow %r is not one of %s" % (name, image["flow"], sorted(FLOWS)))
        if image.get("slr_floorplan") not in (None, True, False):
            errors.append("image %s: slr_floorplan is true or false" % name)
        elif image.get("slr_floorplan") and image.get("flow") != "xrt":
            errors.append("image %s: slr_floorplan needs the xrt flow" % name)
        if "foldsim_flags" in image and not isinstance(image["foldsim_flags"], str):
            errors.append("image %s: foldsim_flags is a string" % name)
        elif image.get("foldsim_flags") and image.get("flow") != "foldsim":
            errors.append("image %s: foldsim_flags needs the foldsim flow" % name)
        if image.get("profile") and not os.path.exists(
                os.path.join(ROOT, "profiles", image["profile"] + ".json")):
            errors.append("image %s: no profile %r (profiles/%s.json)"
                          % (name, image["profile"], image["profile"]))
    seen = set()
    for w in doc.get("workloads") or []:
        if not isinstance(w, dict) or not w.get("id") or not w.get("app"):
            errors.append("workload %r: needs an id and an app" % (w,))
            continue
        errors += ["workload %s: unknown key %r" % (w["id"], k)
                   for k in sorted(set(w) - WORKLOAD_KEYS)]
        if w["id"] in seen:
            errors.append("workload %s: listed twice" % w["id"])
        seen.add(w["id"])
        errors += ["workload %s: no image %r" % (w["id"], name)
                   for name in w.get("images") or [] if name not in ids]
    if not doc.get("workloads"):
        errors.append("no workloads")
    return errors


def image_workloads(workloads, image):
    """The workloads that run on the image."""
    return [w for w in workloads if image["id"] in (w.get("images") or [image["id"]])]


def load_spec(spec=SPEC):
    """(images, workloads) of fpga_gate.yaml, checked."""
    with open(spec) as fh:
        doc = yaml.safe_load(fh) or {}
    errors = spec_errors(doc)
    if errors:
        sys.exit("ERROR: %s: %s" % (spec, "; ".join(errors)))
    images = [dict(i, run_timeout_s=i.get("run_timeout_s", 1800),
                   configs=" ".join(str(i.get("configs") or "").split())) for i in doc["images"]]
    return images, doc["workloads"]


def _gen_config(*args):
    out = subprocess.run([sys.executable, os.path.join(ROOT, CONFIG_TOOL),
                          "--config=" + os.path.join(ROOT, "VX_config.toml")] + list(args),
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


def profile_xlen(profile):
    """The xlen the profile models (configure takes it from there too)."""
    return int(_gen_config("--profile=" + profile, "--profile-xlen") or 32)


def resolved_configs(profile, xlen, configs=""):
    """The -D list the build tree's config.mk resolves the profile and the
    image's CONFIGS to (explicit flags win)."""
    return " ".join(_gen_config("--profile=" + profile, "--xlen=%d" % xlen,
                                "--merge-configs", "--cflags=" + configs).split())


def toolchain_rev():
    spec = importlib.util.spec_from_file_location("sim_baseline", os.path.join(HERE, "sim_baseline.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.toolchain_rev(ROOT)


def _git(*args, strip=True):
    out = subprocess.run(["git", "-C", ROOT] + list(args), capture_output=True, text=True,
                         check=True).stdout
    return out.strip() if strip else out


def rtl_input(path):
    """Whether a changed path can change an image's netlist."""
    return (any(path == p or path.startswith(p + "/") for p in RTL_INPUTS)
            and not path.startswith(RTL_EXCLUDED))


def config_inputs(images):
    """The files resolved_configs reads for the images, besides
    VX_config.toml: the configuration tool and each profile's chain."""
    sys.path.insert(0, HERE)
    import gen_config
    profiles = os.path.join(ROOT, "profiles")
    chains = {n for i in images for n in gen_config.load_profile(i["profile"], profiles).chain}
    return [CONFIG_TOOL] + sorted(os.path.join("profiles", n + ".json") for n in chains)


def source_identity(images):
    """(commit, RTL-input hash, toolchain rev) of the source tree a build
    starts from: the hash of RTL_INPUTS' blobs at HEAD (RTL_EXCLUDED left
    out), marked -dirty when they or the images' configuration inputs have
    local edits, which a build pinned at HEAD would not see. A committed
    configuration change moves the image's build_hash instead."""
    listing = [line for line in _git("ls-tree", "-r", "HEAD", "--", *RTL_INPUTS).splitlines()
               if rtl_input(line.split("\t", 1)[1])]
    rtl = hashlib.sha256("\n".join(listing).encode()).hexdigest()[:16]
    inputs = config_inputs(images)
    # Unstripped: a porcelain line starts with its two status columns.
    status = _git("status", "--porcelain", "--", *RTL_INPUTS, *inputs, strip=False)
    dirty = [line for line in status.splitlines()
             if rtl_input(line[3:].split(" -> ")[-1]) or line[3:] in inputs]
    if dirty:
        rtl += "-dirty"
    return _git("rev-parse", "HEAD"), rtl, toolchain_rev()


def write_stamp(bdir, build_hash, sha, rtl, tool, src):
    with open(os.path.join(bdir, STAMP), "w") as fh:
        fh.write("%s\nsha %s\nrtl %s\ntool %s\nsrc %s\n" % (build_hash, sha, rtl, tool, src))


def read_stamp(bdir):
    """{config, sha, rtl, tool, src} of a build tree's stamp, '' for what it
    does not name, or None without one."""
    try:
        with open(os.path.join(bdir, STAMP)) as fh:
            lines = fh.read().split("\n")
    except OSError:
        return None
    out = {"config": lines[0].strip(), "sha": "", "rtl": "", "tool": "", "src": ""}
    for line in lines[1:]:
        key, _, value = line.partition(" ")
        if key in out and key != "config":
            out[key] = value.strip()
    return out


def _identity(image, configs, xlen):
    fields = [image["flow"], image["platform"], TARGET, str(image["clock_mhz"]),
              image["profile"], str(xlen), " ".join(configs.split())]
    if image.get("slr_floorplan"):
        fields.append("slr_floorplan")
    if image.get("foldsim_flags"):
        fields.append("foldsim_flags " + " ".join(image["foldsim_flags"].split()))
    return fields


def build_hash(image, configs, xlen):
    """What the image's netlist is built from besides the RTL and the tools:
    a build tree of another one is not this image's."""
    text = "\n".join(_identity(image, configs, xlen))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def config_hash(image, configs, xlen, rev):
    """The image's identity for its baseline: what it is built from besides
    the RTL, which is what the gate measures, and the toolchain its workloads
    compile with."""
    text = "\n".join(_identity(image, configs, xlen) + [rev])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def workload_configs(image, workload):
    """The CONFIGS the workload builds and runs with: its image's, then its own."""
    return " ".join((str(image.get("configs") or "") + " " + str(workload.get("configs") or "")).split())


def workload_hash(image_hash, workload):
    fields = [image_hash, workload["app"], workload.get("args", "")]
    if workload.get("configs"):
        fields.append(" ".join(str(workload["configs"]).split()))
    text = "\n".join(fields)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def build_dir(tree, image):
    """The flow's build directory for the image, in its tree."""
    flow = FLOWS[image["flow"]]
    return os.path.join(tree, flow["dir"], flow["build"].format(
        prefix="%s_%s" % (PREFIX, image["id"]), platform=image["platform"]))


# --------------------------------------------------------------------------- #
# Build and time
# --------------------------------------------------------------------------- #

def configure_tree(tree, profile, xlen, src=ROOT):
    """The image's own build tree at its profile, from the source `src`:
    configured when new, refreshed with its own settings when it exists (so a
    VX_config.toml edit regenerates its headers). A tree configured at another
    profile is not the image's and is refused, never reconfigured."""
    cfg = os.path.join(tree, "config.mk")
    if os.path.exists(cfg):
        with open(cfg) as fh:
            m = re.search(r"^PROFILE \?= *(\S*)", fh.read(), re.M)
        have = m.group(1) if m else ""
        if have != profile:
            sys.exit("ERROR: %s is configured at profile %r, not %r: use another --build-root"
                     % (tree, have, profile))
        env = {k: v for k, v in os.environ.items()
               if k not in ("TOOLDIR", "XLEN", "OSVERSION", "PREFIX", "PROFILE")}
        subprocess.run([os.path.join(src, "configure")], cwd=tree, env=env, check=True,
                       stdout=subprocess.DEVNULL)
        return
    sys.path.insert(0, HERE)
    import synth_gate
    os.makedirs(tree, exist_ok=True)
    subprocess.run([os.path.join(src, "configure"), "--tooldir=" + synth_gate.toolchain_dir(),
                    "--xlen=%d" % xlen, "--profile=" + profile], cwd=tree, check=True)


def pin_source(tree, sha):
    """The image's own source, <tree>.src: a clone of this checkout at `sha`
    (its HEAD), so a build resumed nights later still reads the RTL, scripts
    and runtime it began with, whatever the checkout has moved to. Its
    submodules link to the checkout's, built there once."""
    src = tree + ".src"
    if not os.path.exists(os.path.join(src, ".git")):
        if os.path.exists(src):
            shutil.rmtree(src)
        subprocess.run(["git", "clone", "--quiet", "--local", "--no-checkout", ROOT, src], check=True)
    subprocess.run(["git", "-C", src, "fetch", "--quiet", ROOT, "HEAD"], check=True)
    subprocess.run(["git", "-C", src, "checkout", "--quiet", "--force", "--detach", sha], check=True)
    out = subprocess.run(["git", "-C", ROOT, "config", "-f", ".gitmodules", "--get-regexp", r"\.path$"],
                         capture_output=True, text=True).stdout
    for sub in (line.split()[1] for line in out.splitlines()):
        link = os.path.join(src, sub)
        if os.path.islink(link):
            continue
        if os.path.isdir(link):
            shutil.rmtree(link)
        os.symlink(os.path.join(ROOT, sub), link)
    return src


def resume_step(bdir, image):
    """The vpl step an interrupted build resumes from: the one after the last
    implementation step it finished, vpl.impl or vpl.synth for a run that
    began and finished none, None when no Vivado run began."""
    impl = os.path.join(bdir, FLOWS[image["flow"]]["runs"])
    for step, resume in IMPL_RESUME:
        if os.path.exists(os.path.join(impl, ".%s.end.rst" % step)):
            return resume
    if os.path.exists(os.path.join(impl, ".vivado.begin.rst")):
        return "vpl.impl"
    if glob.glob(os.path.join(os.path.dirname(impl), "*_synth_1", ".vivado.begin.rst")):
        return "vpl.synth"
    return None


def has_checkpoints(path):
    """Whether any design checkpoint lies under `path`."""
    return any(f.endswith(".dcp") for _, _, files in os.walk(path) for f in files)


def finished(bdir, image):
    """Whether the tree's build is over: DONE, and either its image or no
    implementation checkpoint to resume from, whatever DONE says."""
    if not os.path.exists(os.path.join(bdir, DONE)):
        return False
    return (os.path.exists(os.path.join(bdir, FLOWS[image["flow"]]["image"]))
            or not has_checkpoints(os.path.join(bdir, FLOWS[image["flow"]]["runs"])))


def unfinished(bdir, image):
    """Whether the tree holds a build that did not finish and left something to
    resume: Vivado runs begun, or implementation checkpoints."""
    if finished(bdir, image):
        return False
    runs = os.path.join(bdir, FLOWS[image["flow"]]["runs"])
    return bool(resume_step(bdir, image)) or has_checkpoints(runs)


def build_state(bdir, image, image_hash, rtl, tool=""):
    """`built` (an image of this configuration to reuse: of HEAD's RTL and
    tools, or one whose workloads never ran, which runs at its own commit
    before it is replaced), `outdated` (a gated image of this configuration at
    other RTL or tools), `interrupted` (an unfinished build of this
    configuration, whatever its RTL), `foreign` (an unfinished build of
    another configuration), `stale` (any other tree: another configuration's
    image, a failed build, or one stopped before a Vivado run began; nothing
    in it to resume) or `absent`. A build that failed with checkpoints is
    `interrupted` until it fails past MAX_FAILED_RESUMES (finish_build)."""
    if not os.path.isdir(bdir):
        return "absent"
    stamp = read_stamp(bdir) or {"config": "", "sha": "", "rtl": "", "tool": ""}
    mine = stamp["config"] == image_hash
    if unfinished(bdir, image):
        return "interrupted" if mine else "foreign"
    if mine and os.path.exists(os.path.join(bdir, FLOWS[image["flow"]]["image"])):
        current = stamp["rtl"] == rtl and (not tool or stamp["tool"] in ("", tool))
        return "built" if current or not gated(bdir) else "outdated"
    return "stale"


def gated(bdir):
    """Whether the image in the tree has a verdict: its GATED names the commit
    its stamp does."""
    stamp = read_stamp(bdir) or {}
    try:
        with open(os.path.join(bdir, GATED)) as fh:
            mark = fh.read().strip()
    except OSError:
        return False
    return bool(mark) and mark == stamp.get("sha", "")


def build_error(state, resume, run_only, bdir):
    """Why the gate does not build (or reuse) the image, or '' to go on.
    `resume` is the step an interrupted build continues from, if known."""
    if run_only:
        if state in ("built", "outdated"):
            return ""
        return "no built image of this configuration (--run-only builds nothing)"
    if state == "built" and not resume:
        return ""
    if state == "foreign":
        return ("%s holds an unfinished build of another configuration: remove it, the gate "
                "never deletes checkpoints" % bdir)
    if state == "interrupted" and not resume:
        return ("%s holds an interrupted build whose last finished step is unknown: resume "
                "it with --resume <image>=<vpl step> (%s), a fresh build would delete its "
                "checkpoints" % (bdir, ", ".join(RESUME_STEPS)))
    if resume and state != "interrupted":
        return "a resume needs an interrupted build of this configuration (%s is %s)" \
            % (bdir, state)
    return ""


def dated(path):
    """`path` with the time appended, for something moved aside to keep."""
    return "%s.%s" % (path, time.strftime("%Y%m%d-%H%M%S"))


def remove_tree(path, image):
    """Delete a build tree whose image finished; move any other aside to a
    dated directory, so no checkpoint of an unfinished image is deleted."""
    if os.path.exists(os.path.join(path, FLOWS[image["flow"]]["image"])):
        shutil.rmtree(path)
    else:
        os.rename(path, dated(path))


def set_aside(bdir, image):
    """Move a finished tree aside for a new build, as the one previous tree
    (with its log): the RTL or the configuration it was built from changed."""
    for old, new in ((bdir, bdir + PREVIOUS), (bdir + ".log", bdir + PREVIOUS + ".log")):
        if os.path.isdir(new):
            remove_tree(new, image)
        elif os.path.exists(new):
            os.remove(new)
        if os.path.exists(old):
            os.rename(old, new)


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


def build_env(image, xlen, resume_from):
    env = dict(os.environ, PREFIX="%s_%s" % (PREFIX, image["id"]), TARGET=TARGET,
               PLATFORM=image["platform"], XLEN=str(xlen))
    if image["flow"] == "xrt":
        env.update(KERNEL_FREQ=str(image["clock_mhz"]), FREQ_SCALING="0")
    else:
        env.update(FOLDSIM_FREQ=str(image["clock_mhz"]))
    env.pop("VPP_FLAGS", None)
    env.pop("CONFIGS", None)
    env.pop("USE_SLR_PBLOCKS", None)
    env.pop("FOLDSIM_EXTRA_FLAGS", None)
    if image.get("slr_floorplan"):
        env["USE_SLR_PBLOCKS"] = "1"
    if image.get("foldsim_flags"):
        env["FOLDSIM_EXTRA_FLAGS"] = " ".join(image["foldsim_flags"].split())
    if image.get("configs"):
        env["CONFIGS"] = image["configs"]
    if resume_from:
        env["VPP_FLAGS"] = "--from_step " + resume_from
    return env


def start_build(tree, image, xlen, image_hash, source, resume_from, run_only):
    """Start the image's build, or decide it needs none. `source` is HEAD's
    (commit, RTL hash, toolchain rev). The tree is configured from the source
    the image's build began from: a fresh build pins HEAD's (or builds this
    checkout as it is, with local RTL edits). Returns (error or '', log path,
    process or None, the vpl step it resumes from or None)."""
    sha, rtl, tool = source
    bdir = build_dir(tree, image)
    log = bdir + ".log"
    state = build_state(bdir, image, image_hash, rtl, tool)
    resume = resume_from or (resume_step(bdir, image) if state == "interrupted" else None)
    error = build_error(state, resume, run_only, bdir)
    if error:
        return error, log, None, None
    if run_only or state == "built" or resume:
        src = (read_stamp(bdir) or {}).get("src") or ROOT
        configure_tree(tree, image["profile"], xlen, src if os.path.isdir(src) else ROOT)
        if run_only or state == "built":
            return "", log, None, None
        # The checkpoints the resume reads, kept should it fail. The stamp
        # keeps the commit the build started from.
        copy_runs_aside(os.path.dirname(os.path.join(bdir, FLOWS[image["flow"]]["runs"])))
    else:
        if state in ("outdated", "stale"):
            # Nothing in it to resume, and not this RTL's or configuration's image.
            set_aside(bdir, image)
        src = ROOT if rtl.endswith("-dirty") else pin_source(tree, sha)
        configure_tree(tree, image["profile"], xlen, src)
        os.makedirs(bdir, exist_ok=True)
        write_stamp(bdir, image_hash, sha, rtl, tool, src)
    print("building %s%s (log %s)" % (bdir, " from " + resume if resume else "", log), flush=True)
    fh = open(log, "a")
    proc = subprocess.Popen(["make", "-C", os.path.join(tree, FLOWS[image["flow"]]["dir"]), "all"],
                            stdout=fh, stderr=subprocess.STDOUT,
                            env=build_env(image, xlen, resume))
    proc.log_handle = fh
    return "", log, proc, resume


def finish_build(image, bdir, log, proc):
    """Wait for the build; the error, or '' when it left an image. A SIGINT
    while it waits reaches the caller (KeyboardInterrupt) before DONE is
    written, so the build stays resumable. A build that fails with
    implementation checkpoints stays resumable too (a tool crash loses the step
    it ran, not the ones before it), and so does one that fails after
    init_design, which writes none (a resume re-runs it from the synthesis it
    reads), up to MAX_FAILED_RESUMES times; then its runs are moved aside,
    kept, and the failure stands."""
    rc = proc.wait()
    proc.log_handle.close()
    # With the clock held, a kernel clock miss can fail make after the image is
    # written; clock_check() then gives the TIMING verdict.
    imaged = os.path.exists(os.path.join(bdir, FLOWS[image["flow"]]["image"]))
    impl = os.path.join(bdir, FLOWS[image["flow"]]["runs"])
    error = "" if not rc or imaged else "the image build failed (exit %d); see %s" % (rc, log)
    if error and (has_checkpoints(impl) or resume_step(bdir, image) == IMPL_RESUME[-1][1]):
        failures = read_failures(bdir) + 1
        with open(os.path.join(bdir, FAILURES), "w") as fh:
            fh.write("%d\n" % failures)
        if failures <= MAX_FAILED_RESUMES:
            return error + "; the next run resumes it from %s" % (
                resume_step(bdir, image) or "the step given with --resume")
        kept = dated(bdir + ".failed")
        os.rename(os.path.dirname(impl), kept)
        error += "; failed %d times with checkpoints, its runs are kept in %s" % (failures, kept)
    with open(os.path.join(bdir, DONE), "w") as fh:
        fh.write("%d\n" % rc)
    return error


def read_failures(bdir):
    """How many times the tree's build failed with its checkpoints kept."""
    try:
        with open(os.path.join(bdir, FAILURES)) as fh:
            return int(fh.read().strip() or 0)
    except (OSError, ValueError):
        return 0


def stop_builds(running):
    """Wait for the interrupted builds' tools to stop: {image id: error}. The
    SIGINT reached make, v++ and Vivado in one process group; killing make
    would leave Vivado writing a checkpoint until the group's SIGKILL. A make
    the signal killed leaves no DONE and resumes in the next run; one that had
    returned on its own (exit status >= 0) is finished: its image owes its
    workloads, or its failure stands."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    deadline = time.time() + STOP_WAIT_S
    errors = {}
    for image, bdir, log, proc in running:
        try:
            proc.wait(timeout=max(1, deadline - time.time()))
        except subprocess.TimeoutExpired:
            pass
        if proc.returncode is not None and proc.returncode >= 0:
            errors[image["id"]] = finish_build(image, bdir, log, proc)
            continue
        proc.log_handle.close()
        step = resume_step(bdir, image)
        errors[image["id"]] = ("the image build was interrupted before a Vivado run began"
                               if not step else
                               "the image build was interrupted; the next run resumes it from %s"
                               % step)
    return errors


def wait_builds(running):
    """Finish each build as its make returns, in whatever order: {image id:
    error}. A SIGINT (the run's deadline) stops the ones still running."""
    errors = {}
    try:
        while len(errors) < len(running):
            for image, bdir, log, proc in running:
                if image["id"] not in errors and proc.poll() is not None:
                    errors[image["id"]] = finish_build(image, bdir, log, proc)
            if len(errors) < len(running):
                time.sleep(POLL_S)
    except KeyboardInterrupt:
        errors.update(stop_builds([r for r in running if r[0]["id"] not in errors]))
        return errors, True
    return errors, False


def pending(build_root, images):
    """[(image id, why)] of the images a run must still finish: an interrupted
    build to resume, or a built image whose workloads never ran (no GATED for
    its commit). The nightly dispatcher dispatches for these with no new RTL."""
    out = []
    for image in images:
        bdir = build_dir(os.path.join(build_root, image["id"]), image)
        if not os.path.isdir(bdir):
            continue
        if unfinished(bdir, image):
            out.append((image["id"], "an interrupted build, resumes from %s"
                        % (resume_step(bdir, image) or "an unknown step")))
        elif os.path.exists(os.path.join(bdir, FLOWS[image["flow"]]["image"])) and not gated(bdir):
            out.append((image["id"], "a built image with no verdict"))
    return out


def clock_check(bdir, image):
    """The flow's kernel clock check, run here so a reused image is held to it
    too: the kernel clock constrained at the image's clock, meeting setup and
    hold there with no downscaling, and holding the kernel's endpoints.
    Returns its failures (none: it passed)."""
    report = os.path.join(bdir, FLOWS[image["flow"]]["timing"])
    if not os.path.exists(report):
        return ["no routed timing summary (%s)" % report]
    script = os.path.join(ROOT, "hw", "scripts", "xilinx_check_kernel_clock.py")
    out = subprocess.run([sys.executable, script, "--freq", str(image["clock_mhz"]),
                          "--report", report, "--no-scaling"], capture_output=True, text=True)
    if out.returncode == 0:
        return []
    failures = [line.strip()[2:] for line in out.stdout.splitlines()
                if line.strip().startswith("- ")]
    return failures or ["the kernel clock check failed: " + (out.stdout + out.stderr).strip()]


def kernel_timing(bdir, image):
    """(setup WNS, hold WHS) of the kernel clock from the routed timing
    summary, or None. Design-wide WNS on an Alveo image is the shell's and
    the HBM's, not the kernel's."""
    report = os.path.join(bdir, FLOWS[image["flow"]]["timing"])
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


def run_workload(tree, bdir, image, workload, timeout):
    """Run one workload on the card through the image's driver."""
    argv = [os.path.join(tree, "ci", "blackbox.sh")] + FLOWS[image["flow"]]["driver"] + \
        ["--app=" + workload["app"]]
    if workload.get("args"):
        argv.append("--args=" + workload["args"])
    env = dict(os.environ, FPGA_BIN_DIR=os.path.join(bdir, "bin"), TARGET=TARGET)
    env.pop("CONFIGS", None)
    configs = workload_configs(image, workload)
    if configs:
        env["CONFIGS"] = configs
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


def baseline_path(root, image_id):
    return os.path.join(root, BASELINES, image_id + ".json")


def load_baseline(root, image_id):
    path = baseline_path(root, image_id)
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def save_baseline(root, image, entry):
    """Record the measured image (human-reviewed, never in CI); a failed one
    records nothing."""
    if entry["verdict"] in ("BUILD-FAIL", "TIMING", "RUN-FAIL"):
        sys.exit("ERROR: %s %s: nothing recorded" % (image["id"], entry["verdict"]))
    path = baseline_path(root, image["id"])
    data = {"config_hash": entry["config_hash"], "sha": entry["built_sha"],
            "rtl_hash": entry["rtl_hash"], "image": image["id"],
            "profile": image["profile"], "flow": image["flow"], "platform": image["platform"],
            "clock_mhz": image["clock_mhz"], "configs": entry["configs"], "timing": entry["timing"],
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


def gated_sha(entries):
    """The commit a run's verdicts gate: the oldest its images stand for. An
    image of HEAD's RTL stands for HEAD; one built (or resumed) from other RTL
    keeps its own commit, so the RTL changes since are still ungated and
    dispatch the next run."""
    shas = sorted({(e.get("head_sha") if e.get("covers_head") else e.get("built_sha"))
                   or e.get("head_sha") or "" for e in entries} - {""})
    if len(shas) <= 1:
        return shas[0] if shas else ""
    return _git("merge-base", "--octopus", *shas)


def render(report):
    """The report as the workflow summary's markdown."""
    lines = ["## fpga_gate: U55C images", "",
             "| image | flow | verdict | kernel WNS / WHS (ns) | time |", "|---|---|---|---|---|"]
    for e in report["images"]:
        timing = "%.3f / %.3f" % tuple(e["timing"]) if e.get("timing") else "-"
        lines.append("| %s | %s | %s | %s | %dm |" % (e["image"], e["flow"], e["verdict"], timing,
                                                     e.get("time_s", 0) // 60))
    for e in report["images"]:
        lines += ["", "### %s (%s)" % (e["image"], e["profile"]), "", provenance(e), "",
                  "| workload | cycles | instrs |", "|---|---|---|"]
        for w in e["workloads"]:
            lines.append("| %s | %s | %s |" % (w["id"], w.get("cycles", "FAILED"), w.get("instrs", "-")))
        lines += ["- %s" % r for r in e["reasons"]]
    return "\n".join(lines) + "\n"


def exit_code(entries):
    """BUILD-FAIL of any image is 2 (the workflow does not record the commit,
    so the next dispatch retries it); a failing verdict is 1; else 0."""
    verdicts = [e["verdict"] for e in entries]
    if "BUILD-FAIL" in verdicts:
        return EXIT_BUILD
    return EXIT_FAIL if any(v in FAILING for v in verdicts) else EXIT_PASS


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_resume(values, ids):
    """{image: vpl step} of the --resume arguments."""
    out = {}
    for value in values or []:
        name, _, step = value.partition("=")
        if name not in ids:
            sys.exit("ERROR: --resume %s: no image %r (%s)" % (value, name, ", ".join(sorted(ids))))
        if step not in RESUME_STEPS:
            sys.exit("ERROR: --resume %s: the step is one of %s" % (value, ", ".join(RESUME_STEPS)))
        out[name] = step
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", action="store_true",
                    help="print each image, its resolved configuration, and the workloads")
    ap.add_argument("--image", action="append", metavar="ID",
                    help="the images to build and run (repeatable; default: all)")
    ap.add_argument("--build-root", metavar="DIR", default=BUILD_ROOT,
                    help="where each image's build tree lives, as <DIR>/<image> (default: %(default)s)")
    ap.add_argument("--run-only", action="store_true",
                    help="run the workloads on the images already built; build nothing")
    ap.add_argument("--resume", action="append", metavar="IMAGE=STEP",
                    help="the vpl step an image's interrupted build continues from (%s; default: "
                         "the one after its last finished step)" % ", ".join(RESUME_STEPS))
    ap.add_argument("--pending", action="store_true",
                    help="print the images a run must still finish (an interrupted build, a built "
                         "image with no verdict) and exit")
    ap.add_argument("--threshold", type=float, metavar="F",
                    help="card cycles band, as a fraction (default: each image's tolerance)")
    ap.add_argument("--update-baseline", action="store_true",
                    help="record the measured card cycles (human-reviewed, never in CI)")
    ap.add_argument("--report", metavar="JSON", help="write the results here")
    ap.add_argument("--render", metavar="JSON",
                    help="print a --report as markdown (the workflow summary) and exit")
    ap.add_argument("--gated-sha", metavar="JSON",
                    help="print the commit a --report's verdicts gate and exit")
    args = ap.parse_args(argv)

    if args.render or args.gated_sha:
        with open(args.render or args.gated_sha) as fh:
            report = json.load(fh)
        print(render(report) if args.render else gated_sha(report["images"]), end="" if args.render else "\n")
        return EXIT_PASS

    images, workloads = load_spec()
    ids = {i["id"] for i in images}
    for name in args.image or []:
        if name not in ids:
            sys.exit("ERROR: --image %s: no such image (%s)" % (name, ", ".join(sorted(ids))))
    images = [i for i in images if not args.image or i["id"] in args.image]
    if args.pending:
        for name, why in pending(os.path.abspath(args.build_root), images):
            print("%s: %s" % (name, why))
        return EXIT_PASS
    resume = parse_resume(args.resume, {i["id"] for i in images})
    rev = toolchain_rev()
    for image in images:
        image["xlen"] = profile_xlen(image["profile"])
        image["resolved"] = resolved_configs(image["profile"], image["xlen"], image["configs"])
        image["hash"] = config_hash(image, image["resolved"], image["xlen"], rev)
        image["build_hash"] = build_hash(image, image["resolved"], image["xlen"])

    if args.list:
        for image in images:
            baseline = load_baseline(ROOT, image["id"])
            print("image %s: %s flow, %s at %d MHz, xlen %d, config_hash %s (%s)" % (
                image["id"], image["flow"], image["platform"], image["clock_mhz"], image["xlen"],
                image["hash"], "baseline " + baseline["config_hash"] if baseline else "no baseline"))
            for flag in image["resolved"].split():
                print("  " + flag)
        for w in workloads:
            print("workload %-16s %s %s%s%s" % (w["id"], w["app"], w.get("args", ""),
                                               " CONFIGS+=%s" % w["configs"] if w.get("configs") else "",
                                               " (images: %s)" % ", ".join(w["images"])
                                               if w.get("images") else ""))
        return EXIT_PASS

    if not os.environ.get("XILINX_VITIS"):
        sys.exit("ERROR: XILINX_VITIS is unset: source ~/dev/xilinx_setup.sh")
    busy = card_busy()
    if busy:
        sys.exit("ERROR: the card is in use:\n  " + "\n  ".join(busy))

    start = time.time()
    source = source_identity(images)
    builds = []
    for image in images:
        tree = os.path.abspath(os.path.join(args.build_root, image["id"]))
        error, log, proc, resumed = start_build(tree, image, image["xlen"], image["build_hash"],
                                                source, resume.get(image["id"]), args.run_only)
        builds.append((image, tree, error, log, proc, resumed))
    errors, stopped = wait_builds([(i, build_dir(t, i), log, p) for i, t, _, log, p, _ in builds
                                   if p is not None])

    entries = []
    for image, tree, error, log, proc, resumed in builds:
        bdir = build_dir(tree, image)
        error = errors.get(image["id"], error)
        # The verdict is the commit's the build started from, which a resumed
        # build keeps in its stamp; an image of HEAD's RTL and tools stands
        # for HEAD too.
        stamp = read_stamp(bdir) or {}
        if stamp.get("config") != image["build_hash"]:
            stamp = {}
        entries.append({"image": image["id"], "profile": image["profile"], "flow": image["flow"],
                        "config_hash": image["hash"], "configs": image["resolved"],
                        "built_sha": stamp.get("sha", ""), "rtl_hash": stamp.get("rtl", ""),
                        "head_sha": source[0], "resumed_at": resumed,
                        "covers_head": bool(stamp) and stamp["rtl"] == source[1]
                                       and stamp.get("tool") in ("", source[2]),
                        "log": log, "error": error, "timing": None, "clock_check": [],
                        "workloads": [], "time_s": int(time.time() - start)})

    # The card: one image's workloads after the other's. A SIGINT here leaves
    # the rest unrun; their images stay built, owing a verdict (--pending).
    for (image, tree, _, _, _, _), entry in zip(builds, entries):
        bdir = build_dir(tree, image)
        if not entry["error"] and stopped:
            entry["error"] = "interrupted before its workloads ran; the next run runs them"
        if not entry["error"]:
            try:
                entry["timing"] = kernel_timing(bdir, image)
                entry["clock_check"] = clock_check(bdir, image)
                if not entry["clock_check"]:
                    for w in image_workloads(workloads, image):
                        print("running %s on the %s image" % (w["id"], image["id"]), flush=True)
                        entry["workloads"].append(dict(
                            run_workload(tree, bdir, image, w, image["run_timeout_s"]),
                            id=w["id"], hash=workload_hash(image["hash"], w)))
            except KeyboardInterrupt:
                signal.signal(signal.SIGINT, signal.SIG_IGN)
                stopped = True
                entry.update(error="interrupted during its workloads; the next run runs them",
                             workloads=[])
        tolerance = image["tolerance"] if args.threshold is None else args.threshold
        entry["verdict"], entry["reasons"] = judge(entry, load_baseline(ROOT, image["id"]), tolerance)
        if entry["verdict"] != "BUILD-FAIL" and entry["built_sha"]:
            with open(os.path.join(bdir, GATED), "w") as fh:
                fh.write(entry["built_sha"] + "\n")
        print("%s: %s (%s)%s" % (image["id"], entry["verdict"], provenance(entry),
                                 "".join("\n    " + r for r in entry["reasons"])), flush=True)

    if args.report:
        with open(args.report, "w") as fh:
            json.dump({"tool": "fpga_image", "images": entries}, fh, indent=2)
    if args.update_baseline:
        for image, entry in zip(images, entries):
            save_baseline(ROOT, image, entry)
        return EXIT_PASS
    return exit_code(entries)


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
