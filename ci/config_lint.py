#!/usr/bin/env python3
"""config_lint -- the configuration rules of the CI gates: completeness is
linted, not generated.

`ci/testcase.py lint` calls errors(root); each check returns its errors as
strings, [] when it passes:

  completeness  every feature knob of VX_config.toml, and every integer knob
                that switches one (FEATURE_VALUES), is on in fullgpu64 (and
                in fullgpu32 at XLEN 32), or sits in EXCLUDED with its reason
  layers        a platform `shape` sets shape knobs only; a build's variant
                sets one side of one exclusive choice and what that side needs
  split         a synthesis build (yosys) turns a unit off, or narrows
                its lanes, only if another build on the platform measures it
  research      a research feature (EXCLUDED) is on in no profile and no
                synthesis build
  stale pins    the PINNED_PROFILES pin no value their toml derivation
                would produce anyway
  builds        logic_gate.yaml's manifest and builds (synth_gate.py
                platform_errors), every -D flag a known knob, every build's
                configuration one gen_config.py accepts on each platform, the
                TEX knobs of every TEX build equal to the tex build's, and no
                layer setting a knob the toml derives from the target

  python3 ci/config_lint.py           # the same errors, from the command line
"""

import json
import os
import re
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_config  # noqa: E402
import synth_gate  # noqa: E402

# The every-feature profile of each XLEN.
EVERY_FEATURE = {64: "fullgpu64", 32: "fullgpu32"}

# Profiles whose pins are held to the toml's derivations. fullgpu64 and
# fullgpu32 are not: they are the sim_gate image its suites are recorded at,
# and a pin removed there is a re-record of every suite.
PINNED_PROFILES = ("u55c_gate",)

# A feature knob the every-feature profile leaves off, by category, each with
# its reason; `xlen` limits an entry to one width; `measured_by` names the
# build or variant that measures the other side of an exclusive choice, or a
# feature the sim_gate image leaves off (category `image`).
EXCLUDED = {
    "VX_CFG_EXT_D_ENABLE": {
        "category": "xlen", "xlen": 32,
        "reason": "D follows XLEN 64; a 32-bit hart has no FP64 registers"},
    "VX_CFG_EXT_AMO64_ENABLE": {
        "category": "xlen", "xlen": 64,
        "reason": "the .D atomics of a 32-bit hart; at XLEN 64 they are the base AMOs"},
    "VX_CFG_IMUL_DPI_ENABLE": {
        "category": "simulation",
        "reason": "a DPI C model of the multiplier, not hardware; synthesis ignores it"},
    "VX_CFG_IDIV_DPI_ENABLE": {
        "category": "simulation",
        "reason": "a DPI C model of the divider, not hardware; synthesis ignores it"},
    "VX_CFG_TCU_UMMA_ENABLE": {
        "category": "exclusive",
        "reason": "TCU_TYPE=UMMA, the other side of fullgpu64's WGMMA",
        "measured_by": "the sim_variants umma cases and the tcu_umma build"},
    "VX_CFG_LMEM_MULTI_REQ_ENABLE": {
        "category": "exclusive",
        "reason": "the multi-request engine excludes the row engines and "
                  "byte merging, the every-feature side the lmem build measures",
        "measured_by": "the lmem_multi build"},
    "VX_CFG_LMEM_WR_ROW_ENABLE": {
        "category": "image",
        "reason": "the row write engine needs byte store merging (LMEM_STORE_MERGE_UNIT=1) "
                  "beside fullgpu64's LMEM_STORE_MERGE_ENABLE; it turns on with that unit "
                  "in the fullgpu feature-completion change, landed with the next re-record "
                  "of the four sim_gate suites",
        "measured_by": "the lmem build, the h200 profile builds and cases, the sim_variants "
                       "lmem-rows case and the core, dxa and tensor_wg cases"},
    "VX_CFG_LMEM_RD_ROW_ENABLE": {
        "category": "image",
        "reason": "the row read engine needs the row write engine; it turns on with it",
        "measured_by": "the lmem build, the h200 profile builds and cases, the sim_variants "
                       "lmem-rows case and the core and dxa cases"},
    "VX_CFG_BAR_ARRIVE_TX_ENABLE": {
        "category": "image",
        "reason": "arrive.expect_tx barriers; no rule keeps them off, and they turn on in "
                  "the fullgpu feature-completion change",
        "measured_by": "the dxa build and the dxa and tensor_wg cases"},
    "VX_CFG_BAR_DRAIN_SCOPE": {
        "category": "image",
        "reason": "a blocking barrier passing other warps' load responses; it turns on "
                  "after the barrier store-ordering fix lands, which it needs",
        "measured_by": "the core, regression and vm cases"},
    "VX_CFG_CACHE_LAZY_FAIR": {
        "category": "image",
        "reason": "fair arbitration of lazy refetches and fills; it turns on in the "
                  "fullgpu feature-completion change",
        "measured_by": "the h200 profile builds and cases, the only ones that set it"},
    "VX_CFG_DXA_PREFER_IDLE": {
        "category": "image",
        "reason": "DXA transfers to idle workers first; it turns on in the fullgpu "
                  "feature-completion change",
        "measured_by": "the dxa and unittest cases and the h200 profile builds and cases"},
    "VX_CFG_DXA_LMEM_ROW": {
        "category": "image",
        "reason": "DXA beats packed into one local-memory row; it turns on in the "
                  "fullgpu feature-completion change",
        "measured_by": "the dxa, unittest and vm cases, the sim_variants dxa-ports-noc case "
                       "and the h200 profile builds and cases"},
    "VX_CFG_LMEM_STORE_MERGE_UNIT": {
        "category": "image",
        "reason": "byte store merging, which the row engines need; it turns on with them",
        "measured_by": "the lmem build, the h200 profile builds and cases, the sim_variants "
                       "lmem-rows case and the core cases"},
    "VX_CFG_NOC_GROUP_SIZE": {
        "category": "exclusive",
        "reason": "a socket switch excludes the cluster graphics caches (OM, raster), "
                  "which fullgpu64 has",
        "measured_by": "the core and dxa cases, the sim_variants dxa-ports-noc case, the noc "
                       "build and the h200g2 profile builds and case"},
    "VX_CFG_L2_SLICE_BIND": {
        "category": "topology",
        "reason": "binding L2 banks to DRAM channels needs one cluster; fullgpu64 has four",
        "measured_by": "the core case, the sim_variants dxa-ports-noc case and the h200g2 "
                       "profile builds and case"},
    "VX_CFG_RTU_CTX_POOL_ENABLE": {
        "category": "image",
        "reason": "the RTU's ray-context pool and fused walk; it turns on in the fullgpu "
                  "feature-completion change, which re-records the sim_gate suites and "
                  "every fullgpu RTU entry",
        "measured_by": "the gpu_rtx5080 build (rtx5080 profile) and the rt_prune_pool_fused, "
                       "rt_prune_pool_diet and rt_nested_shared_reserve cases"},
    "VX_CFG_RTU_PASS_DIET_ENABLE": {
        "category": "image",
        "reason": "the fused walk's pass diet, which needs the context pool; it turns on "
                  "with it",
        "measured_by": "the gpu_rtx5080 build (rtx5080 profile) and the rt_prune_pool_diet case"},
    "VX_CFG_RTU_MERGE_DEPTH": {
        "category": "no RTL",
        "reason": "node-fetch merging is not built: the RTL and SimX reject any depth but "
                  "0, and the fullgpu feature-completion change erases the knob"},
    "VX_CFG_TCU_ZERO_GATE_ENABLE": {
        "category": "research",
        "reason": "the FEDP zero gate, a dynamic-energy study no product GPU builds; "
                  "the tensor_wg sgemm_tcu_wg-fedp2k-zero-gate case tests it"},
    "VX_CFG_CLOCK_GATING_ENABLE": {
        "category": "target",
        "reason": "ASIC flows only (integrated clock-gating cells); every other flow refuses it"},
    "VX_CFG_L3_ENABLE": {
        "category": "topology",
        "reason": "the cluster L2s are the last level; an L3 is a topology choice, not a feature"},
}
# Integer knobs that switch a feature, with the value that leaves it off; any
# other value turns it on.
FEATURE_VALUES = {
    "VX_CFG_BAR_DRAIN_SCOPE": 0,
    "VX_CFG_CACHE_LAZY_FAIR": 0,
    "VX_CFG_DXA_PREFER_IDLE": 0,
    "VX_CFG_DXA_LMEM_ROW": 0,
    "VX_CFG_LMEM_STORE_MERGE_UNIT": 4,
    "VX_CFG_NOC_GROUP_SIZE": 0,
    "VX_CFG_L2_SLICE_BIND": 0,
    "VX_CFG_RTU_MERGE_DEPTH": 0,
}
# `research`: a feature kept for studies that no product GPU builds; no
# profile turns it on and no gate measures it.
CATEGORIES = {"xlen", "simulation", "exclusive", "image", "debug", "target", "topology",
              "no RTL", "research"}
# The categories whose entries name the build that measures the feature.
MEASURED = {"exclusive", "image"}

# The DUTs that measure a feature a synthesis build turns off, by knob (the
# first pattern that matches); any other feature is the core's.
MEASURED_BY = (
    (r"VX_CFG_(EXT_TCU|TCU_\w+)_ENABLE", {"tcu", "tcu_umma", "tcu_fedp"}),
    (r"VX_CFG_EXT_TFU_ENABLE", {"tfu"}),
    (r"VX_CFG_LMEM(_\w+)?_ENABLE", {"lmem"}),
    (r"VX_CFG_(EXT_DXA|BAR_ARRIVE_TX)_ENABLE", {"dxa"}),
    (r"VX_CFG_(EXT_TEX|TEX)(_\w+)?_ENABLE", {"tex"}),
    (r"VX_CFG_EXT_GEOM_ENABLE", {"geom", "raster"}),
    (r"VX_CFG_(EXT_RASTER|RASTER)(_\w+)?_ENABLE", {"raster"}),
    (r"VX_CFG_EXT_OM(_\w+)?_ENABLE", {"om"}),
    (r"VX_CFG_EXT_RTU_ENABLE", {"rtu"}),
    (r"VX_CFG_DISPLAY_ENABLE", {"display"}),
    (r"VX_CFG_VM_ENABLE", {"vm"}),
    (r"VX_CFG_L2_ENABLE", {"llc"}),
    (r"VX_CFG_EXT_(F|D|ZFHMIN)_ENABLE", {"fpu_unit", "core"}),
)
CORE_DUTS = {"core"}
# A unit's lanes, which a synthesis build may narrow if a build of the unit's
# DUT keeps the every-feature width.
LANES = {"VX_CFG_NUM_FPU_LANES": {"fpu_unit"}}
# Turned off by a split build with no build of its own: its only measurement
# is Beacon's full core (logic_gate's core build).
SPLIT_EXCEPTIONS = {
    "VX_CFG_EXT_M_ENABLE": "the integer multiplier and divider have no build of their "
                           "own; Beacon's full core (build core) measures them",
}
# The platforms whose builds are split to fit.
SYNTHESIS_PLATFORMS = ("yosys",)

# The TEX build knobs every TEX build of one platform builds alike, the tex
# build's; a knob the toml derives from the flow's target (a layer that set it
# would build another target's unit than the flow ships).
TEX_KNOBS = ("VX_CFG_TEX_DEC_STAGES", "VX_CFG_TEX_WIDE_STAGES")
TARGET_KNOBS = ("VX_CFG_TEX_XCUTS",)

SPEC = "logic_gate"


class _Ctx:
    """VX_config.toml and logic_gate.yaml, loaded once."""

    def __init__(self, root):
        self.root = root
        self.toml = os.path.join(root, "VX_config.toml")
        self.cfg = gen_config._load_config(self.toml)
        with open(synth_gate.spec_path(root, SPEC)) as fh:
            self.doc = yaml.safe_load(fh)
        self._resolved = {}

    def resolve(self, flags, xlen, profile=""):
        """Every public knob's value; ValueError if gen_config.py rejects it."""
        key = (flags, xlen, profile)
        if key not in self._resolved:
            self._resolved[key] = gen_config.resolve_config(self.toml, flags, xlen, profile).values
        return self._resolved[key]

    def feature_knobs(self):
        """The public knobs that switch a feature: *_ENABLE or boolean ones,
        and those [[part_of]] names."""
        out = {k for k, v in self.cfg.toml_defs.items()
               if k.startswith("VX_CFG_") and gen_config._has_public_scope(k)
               and (k.endswith("_ENABLE") or isinstance(v, bool))}
        return sorted(out | set(self.cfg.part_of))

    def knob(self, token):
        """The knob a -D token sets (X_DISABLE -> X_ENABLE, X_<v> -> X), or None."""
        return gen_config._canonical_define(token, self.cfg.enums)


def completeness_errors(ctx):
    errors = []
    knobs = ctx.feature_knobs()
    for name, off in FEATURE_VALUES.items():
        if ctx.cfg.toml_defs.get(name) != off:
            errors.append("config_lint FEATURE_VALUES: %s is not a knob of VX_config.toml "
                          "defaulting to %r" % (name, off))
    knobs = knobs + sorted(set(FEATURE_VALUES) - set(knobs))
    for name in EXCLUDED:
        if name not in knobs:
            errors.append("config_lint EXCLUDED: %s is not a feature knob of VX_config.toml" % name)
    for name, entry in EXCLUDED.items():
        if entry.get("category") not in CATEGORIES:
            errors.append("config_lint EXCLUDED: %s: category %r is not one of %s"
                          % (name, entry.get("category"), ", ".join(sorted(CATEGORIES))))
        if entry.get("category") in MEASURED and not entry.get("measured_by"):
            errors.append("config_lint EXCLUDED: %s: a %s exclusion names what "
                          "measures it (measured_by)" % (name, entry["category"]))
    for xlen, profile in sorted(EVERY_FEATURE.items()):
        try:
            values = ctx.resolve("", xlen, profile)
        except ValueError as e:
            errors.append("profiles/%s.json: %s" % (profile, e))
            continue
        for k in knobs:
            entry = EXCLUDED.get(k)
            excluded = entry is not None and entry.get("xlen", xlen) == xlen
            on = values.get(k) != FEATURE_VALUES[k] if k in FEATURE_VALUES else values.get(k)
            if not on and not excluded:
                errors.append("profiles/%s.json: feature %s is off; turn it on, or add it "
                              "to EXCLUDED in ci/config_lint.py with its reason" % (profile, k))
            elif on and excluded:
                errors.append("profiles/%s.json: %s is on, but ci/config_lint.py EXCLUDED "
                              "says %s; remove the exclusion" % (profile, k, entry["reason"]))
    return errors


def _requires_of(ctx, enum):
    """The knobs whose [[require]] names a knob the toml derives from `enum`
    (one side of the choice needs them, e.g. the swizzle needs WGMMA or UMMA)."""
    derived = {k for k, v in ctx.cfg.toml_defs.items()
               if isinstance(v, str) and re.search(r"\$%s(_\w+)?\b" % re.escape(enum), v)}
    return {name for name, deps in ctx.cfg.requires if set(deps) & derived}


def layer_errors(ctx):
    errors = []
    knobs = set(ctx.feature_knobs())
    for name, p in (ctx.doc.get("platforms") or {}).items():
        for tok in str((p or {}).get("shape") or "").split():
            k = ctx.knob(tok)
            if k in knobs or k in ctx.cfg.enums:
                errors.append("%s: platform %s: shape sets %s, not a shape knob (core "
                              "count, cache and memory sizes)" % (SPEC, name, k))
    for b in ctx.doc.get("builds") or ():
        for vname, value in (b.get("variants") or {}).items():
            flags, _ = synth_gate.variant_spec(value)
            set_knobs = {ctx.knob(t) for t in str(flags or "").split()} - {None}
            enums = sorted(set_knobs & set(ctx.cfg.enums))
            where = "%s: build %s variant %s" % (SPEC, b.get("id"), vname)
            if len(enums) != 1:
                errors.append("%s: a variant takes one side of one exclusive choice "
                              "(an enum knob); it sets %s"
                              % (where, ", ".join(enums) or "none"))
                continue
            extra = set_knobs - {enums[0]} - _requires_of(ctx, enums[0])
            if extra:
                errors.append("%s: sets %s besides its choice %s; they belong in the "
                              "build's configs" % (where, ", ".join(sorted(extra)), enums[0]))
    return errors


def _platform_builds(ctx, tool):
    """The builds of a platform, resolved (synth_gate.load_catalog's), without
    their baselines; [] and errors if one does not resolve."""
    errors, builds = [], []
    defaults = ctx.doc.get("defaults") or {}
    for entry in ctx.doc.get("builds") or ():
        if tool.platform not in (entry.get("platforms") or ()):
            continue
        entry = dict(entry, **(entry.get(tool.platform) or {}))
        variants = entry.get("variants") or {"": ""}
        for vname, value in variants.items():
            flags, over = synth_gate.variant_spec(value)
            b = dict(entry, **(over.get(tool.platform) or {}))
            b.update(id="%s_%s" % (entry["id"], vname) if vname else entry["id"],
                     base=entry["id"], variant=vname, variant_configs=flags or "",
                     configs=" ".join(str(entry.get("configs") or "").split()),
                     xlen=entry.get("xlen", (defaults.get("xlen") or [32])[0]),
                     profile=entry.get("profile", ""))
            where = "%s: build %s on %s" % (SPEC, b["id"], tool.platform)
            try:
                b["layers"] = synth_gate.config_layers(ctx.root, tool, b)
                b["make_configs"], b["resolved_configs"] = synth_gate.resolve_layers(
                    ctx.root, tool, b, b["layers"])
                b["values"] = ctx.resolve(b["resolved_configs"] + " " + tool.flow_defines,
                                          b["xlen"])
            except ValueError as e:
                errors.append("%s: %s" % (where, e))
                continue
            builds.append(b)
    return builds, errors


def build_errors(ctx, platform_builds):
    errors = []
    # Every -D flag of a layer the spec writes names a knob.
    for b in ctx.doc.get("builds") or ():
        sources = [("configs", b.get("configs") or "")]
        sources += [("variant " + v, synth_gate.variant_spec(f)[0] or "")
                    for v, f in (b.get("variants") or {}).items()]
        for layer, flags in sources:
            defs = gen_config._parse_defines(str(flags).split())
            for knob in gen_config.unknown_knobs(ctx.cfg, defs):
                errors.append("%s: build %s %s sets %s, which VX_config.toml does not "
                              "define (renamed or removed?)" % (SPEC, b.get("id"), layer, knob))
            for d in defs:
                if gen_config._define_knob(d, ctx.cfg.enums) in TARGET_KNOBS:
                    errors.append("%s: build %s %s sets %s, which the toml derives from "
                                  "the target" % (SPEC, b.get("id"), layer, d.name))
    for name, p in (ctx.doc.get("platforms") or {}).items():
        defs = gen_config._parse_defines(str((p or {}).get("shape") or "").split())
        for knob in gen_config.unknown_knobs(ctx.cfg, defs):
            errors.append("%s: platform %s shape sets %s, which VX_config.toml does not "
                          "define" % (SPEC, name, knob))
    for platform, builds in platform_builds.items():
        tex = {b["id"]: tuple(b["values"].get(k) for k in TEX_KNOBS)
               for b in builds if b["values"].get("VX_CFG_EXT_TEX_ENABLE")}
        ref = tex.get("tex")
        for bid, kv in sorted(tex.items()):
            if ref is not None and kv != ref:
                errors.append("%s: build %s on %s: TEX knobs %s differ from the tex build's %s"
                              % (SPEC, bid, platform, dict(zip(TEX_KNOBS, kv)),
                                 dict(zip(TEX_KNOBS, ref))))
    return errors


def _measuring_duts(knob):
    for pattern, duts in MEASURED_BY:
        if re.fullmatch(pattern, knob):
            return duts
    return CORE_DUTS


def split_errors(ctx, platform_builds):
    errors = []
    knobs = ctx.feature_knobs()
    for platform in SYNTHESIS_PLATFORMS:
        builds = platform_builds.get(platform) or []
        for b in builds:
            profile = EVERY_FEATURE.get(b["xlen"])
            try:
                ref = ctx.resolve("", b["xlen"], profile)
            except ValueError:
                continue  # completeness_errors names it
            where = "%s: build %s on %s" % (SPEC, b["id"], platform)
            for k in knobs:
                if not ref.get(k) or b["values"].get(k) or k in SPLIT_EXCEPTIONS:
                    continue
                duts = _measuring_duts(k)
                if not any(o is not b and o["dut"] in duts and o["values"].get(k)
                           for o in builds):
                    errors.append("%s: turns %s off, and no other build on %s measures it "
                                  "(a build of %s with it on)"
                                  % (where, k, platform, " or ".join(sorted(duts))))
            for k, duts in LANES.items():
                want = ref.get(k)
                if want is None or (b["values"].get(k) or 0) >= want:
                    continue
                if not any(o is not b and o["dut"] in duts and (o["values"].get(k) or 0) >= want
                           for o in builds):
                    errors.append("%s: narrows %s to %s, and no build of %s on %s keeps "
                                  "fullgpu's %s" % (where, k, b["values"].get(k),
                                                     " or ".join(sorted(duts)), platform, want))
    return errors


def research_errors(ctx, platform_builds):
    """A research feature is on in no profile and in no synthesis build."""
    errors = []
    knobs = sorted(k for k, e in EXCLUDED.items() if e.get("category") == "research")
    pdir = os.path.join(ctx.root, "profiles")
    for fname in sorted(os.listdir(pdir)):
        if not fname.endswith(".json"):
            continue
        prof = gen_config.load_profile(fname[:-len(".json")], pdir)
        for k in knobs:
            if prof.values.get(k):
                errors.append("profiles/%s: turns on %s, a research feature no profile "
                              "builds (ci/config_lint.py EXCLUDED)" % (fname, k))
    for platform, builds in sorted(platform_builds.items()):
        for b in builds:
            for k in knobs:
                if b["values"].get(k):
                    errors.append("%s: build %s on %s turns on %s, a research feature no "
                                  "gate measures" % (SPEC, b["id"], platform, k))
    return errors


def stale_pin_errors(ctx):
    errors = []
    pdir = os.path.join(ctx.root, "profiles")
    for name in PINNED_PROFILES:
        path = os.path.join(pdir, name + ".json")
        if not os.path.exists(path):
            continue
        try:
            prof = gen_config._load_checked_profile(ctx.cfg, ctx.toml, name, None)
        except ValueError as e:
            errors.append("profiles/%s.json: %s" % (name, e))
            continue
        with open(path) as fh:
            data = json.load(fh)
        base = gen_config.load_profile(data["extends"], pdir) if data.get("extends") else None
        xlen = prof.xlen or 32
        try:
            full = ctx.resolve(" ".join(gen_config.profile_defines(prof, ctx.cfg.enums)), xlen)
        except ValueError:
            continue  # completeness_errors names it
        for sec in gen_config.PROFILE_SECTIONS:
            for k in sorted(data.get(sec) or {}):
                values = dict(prof.values)
                if base is not None and k in base.values:
                    values[k] = base.values[k]
                else:
                    del values[k]
                without = gen_config.Profile(name=prof.name, chain=prof.chain, values=values,
                                             sections=prof.sections, reference=prof.reference,
                                             sources=prof.sources, xlen=prof.xlen)
                try:
                    alt = ctx.resolve(" ".join(gen_config.profile_defines(without, ctx.cfg.enums)),
                                      xlen)
                except ValueError:
                    continue  # the pin is needed to satisfy a rule
                if alt == full:
                    errors.append("profiles/%s.json: pins %s = %r, which %s anyway; remove "
                                  "the pin so an override of what it derives from reaches it"
                                  % (name, k, data[sec][k],
                                     "%s.json sets" % data["extends"]
                                     if base is not None and k in base.values
                                     else "VX_config.toml derives"))
    return errors


def errors(root):
    """Every configuration-rule error of the tree at `root`."""
    ctx = _Ctx(root)
    out = completeness_errors(ctx) + layer_errors(ctx) + stale_pin_errors(ctx)
    platform_errors = synth_gate.platform_errors(ctx.doc)
    if platform_errors:
        return out + ["%s: %s" % (SPEC, e) for e in platform_errors]
    for name, p in ctx.doc["platforms"].items():
        synth_gate.TOOLS[p["tool"]].configure(p)
        synth_gate.TOOLS[p["tool"]].shape = " ".join(str(p.get("shape") or "").split())
    platform_builds = {}
    for name, p in ctx.doc["platforms"].items():
        builds, errs = _platform_builds(ctx, synth_gate.TOOLS[p["tool"]])
        platform_builds[name] = builds
        out += errs
    return (out + build_errors(ctx, platform_builds) + split_errors(ctx, platform_builds)
            + research_errors(ctx, platform_builds))


if __name__ == "__main__":
    found = errors(synth_gate.source_root())
    for e in found:
        print(e)
    sys.exit(1 if found else 0)
