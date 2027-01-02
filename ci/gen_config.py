#!/usr/bin/env python3

# Copyright © 2019-2023
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
gen_config.py

Generates configuration macros for:
  - Verilog header (-f verilog)
  - C/C++ header (-f cpp)
  - compiler flags (-f cflags)

Key features:
  - Reads defaults from TOML (ordered, sectioned).
  - Applies overrides from --cflags and trailing -D... args.
  - Supports [[enum]] blocks in TOML to declare enum-typed parameters.
  - Supports [[builtin]] blocks in TOML to declare environment-sourced variables used only in expr evaluation.
  - Supports [[param]] blocks in TOML to declare parameter variables used only in expr evaluation / unresolved RHS.
  - Supports [[extern]] blocks in TOML to declare macros the consumer defines (e.g. a VX_config knob a
    VX_types address depends on); in resolved mode a key that depends on one stays a macro expression over it.
  - builtin/param/extern variables are NOT emitted to outputs.
  - Supports "expr:" values in TOML, with $NAME references.
  - supports local/private variables as lowercase definitions to use with expressions.
  - Supports [[part_of]] KNOB = "FEATURE_ENABLE": a knob with no effect while the feature
    is off, whose name does not say so; ci/sim_baseline.py reads it (resolve_config).
  - Auto-generates an integer `X_ENABLED` (1/0) mirror for every boolean
    `X_ENABLE` knob (do not hand-author `_ENABLED`); the resolver also derives it
    so expressions may reference `$..._ENABLED`. Derived/internal macros that are
    NOT config knobs belong in hw/rtl/VX_define.vh (bare, no VX_CFG_ prefix), or
    as lowercase private locals here when consumed only inside the TOML.
  - Unresolved header mode (default for cpp/verilog): emits preprocessor-friendly
    definitions that can be overridden from -D flags.
  - Resolved mode (-r/--resolved): fully evaluates expressions and emits
    resolved constants (always enabled for cflags).
  - Hardware profiles (--profile): a named machine in profiles/<name>.json layered
    between the TOML defaults and explicit -D flags. --merge-configs prints the
    caller's CONFIGS with the profile folded in, one -D per macro.
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import re
import shlex
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

# -----------------------------
# Tiny TOML Parser
# -----------------------------

class TinyTOML:
  def parse(self, content: str) -> Dict[str, Any]:
    root: Dict[str, Any] = {}
    cursor: Dict[str, Any] = root

    for lineno, raw in enumerate(content.splitlines(), 1):
      # Strip comments (works for your configs; none have '#' inside strings)
      line = raw.split("#", 1)[0].strip()
      if not line:
        continue

      if line.startswith("[[") and line.endswith("]]"):
        key = line[2:-2].strip()
        arr = root.get(key)
        if arr is None:
          arr = []
          root[key] = arr
        if not isinstance(arr, list):
          raise ValueError(f"TOML key {key!r} used as both table and array-of-tables")
        tbl: Dict[str, Any] = {}
        arr.append(tbl)
        cursor = tbl
        continue

      if line.startswith("[") and line.endswith("]"):
        key = line[1:-1].strip()
        tbl = root.get(key)
        if tbl is None:
          tbl = {}
          root[key] = tbl
        if not isinstance(tbl, dict):
          raise ValueError(f"TOML key {key!r} used as both scalar and table")
        cursor = tbl
        continue

      if "=" in line:
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip()
        # TOML forbids defining a key twice in a table; keeping the last value
        # would leave the first definition as dead, misleading text.
        if key in cursor:
          raise ValueError(f"TOML line {lineno}: duplicate key {key!r}")
        cursor[key] = self._parse_value(val)
        continue

      raise ValueError(f"Unrecognized TOML line: {raw!r}")
    return root

  def _parse_value(self, val: str) -> Any:
    if val == "true": return True
    if val == "false": return False
    try:
      return ast.literal_eval(val)
    except (ValueError, SyntaxError):
      return val

def _load_toml(path: str) -> Dict[str, Any]:
  with open(path, "r", encoding="utf-8") as f:
    return TinyTOML().parse(f.read())

# -----------------------------
# Basics
# -----------------------------

_PUBLIC_SCOPE_RE = re.compile(r"^[A-Z0-9_]+$")
_DOLLAR_IDENT_RE = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")
_DOLLAR_BRACE_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_BACKTICK_EXPR_RE = re.compile(r"^`(.+)`$")
_INT_RE = re.compile(r"^[+-]?\d+$")
_HEX_TOKEN_RE = re.compile(r"^\s*0[xX]([0-9A-Fa-f_]+)\s*$")
_HEX_ASSIGN_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(0[xX][0-9A-Fa-f_]+)\s*(?:#.*)?$")


def _has_public_scope(name: str) -> bool:
  return _PUBLIC_SCOPE_RE.fullmatch(name) is not None


def _preprocess_expr(expr: str) -> str:
  expr = _DOLLAR_BRACE_RE.sub(r"\1", expr)
  expr = _DOLLAR_IDENT_RE.sub(r"\1", expr)
  return expr


def _is_expr_string(v: Any) -> bool:
  if not isinstance(v, str):
    return False
  s = v.strip()
  return s.startswith("expr:") or (_BACKTICK_EXPR_RE.fullmatch(s) is not None)


def _extract_expr(v: str) -> Optional[str]:
  s = v.strip()
  if s.startswith("expr:"):
    return s[len("expr:"):].strip()
  m = _BACKTICK_EXPR_RE.fullmatch(s)
  if m:
    return m.group(1).strip()
  return None


def _scalar(s: str) -> Any:
  ss = s.strip()
  if ss.lower() in ("true", "false"):
    return (ss.lower() == "true")
  if _INT_RE.fullmatch(ss):
    return int(ss, 10)
  if (ss.startswith('"') and ss.endswith('"')) or (ss.startswith("'") and ss.endswith("'")):
    return ss[1:-1]
  return ss


def _truthy(v: Any) -> bool:
  if isinstance(v, bool):
    return v
  if isinstance(v, int):
    return v != 0
  if isinstance(v, str):
    s = v.strip().lower()
    if s in ("0", "false", "no", "off", ""):
      return False
    if s in ("1", "true", "yes", "on"):
      return True
    return True
  return bool(v)


def _cpp_quote(s: str) -> str:
  return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


# -----------------------------
# Hex metadata (TOML source scan)
# -----------------------------

@dataclass(frozen=True)
class HexMeta:
  digits: str
  width: int  # exact nibble width in bits = 4 * len(digits)


def _scan_hex_literals(toml_path: str) -> Dict[str, HexMeta]:
  out: Dict[str, HexMeta] = {}
  in_enum = False
  in_builtin = False
  in_param = False
  in_extern = False
  with open(toml_path, "r", encoding="utf-8") as f:
    for raw_line in f:
      line = raw_line.rstrip("\n")
      s = line.strip()
      if not s:
        continue
      if s.startswith("[[") and s.endswith("]]"):
        in_enum = (s == "[[enum]]")
        in_builtin = (s == "[[builtin]]")
        in_param = (s == "[[param]]")
        in_extern = (s == "[[extern]]")
        continue
      if s.startswith("[") and s.endswith("]"):
        in_enum = False
        in_builtin = False
        in_param = False
        in_extern = False
        continue
      if in_enum or in_builtin or in_param or in_extern:
        continue
      if "=" in line:
        rhs = line.split("=", 1)[1].lstrip()
        if rhs.startswith('"') or rhs.startswith("'"):
          continue
      m = _HEX_ASSIGN_RE.match(line)
      if not m:
        continue
      key = m.group(1)
      lit = m.group(2)
      digits = lit[2:].replace("_", "")
      width = 4 * len(digits)
      out[key] = HexMeta(digits=digits.upper(), width=width)
  return out


def _format_int_literal(dkind: str, key: str, value: int, hex_meta: Dict[str, HexMeta]) -> str:
  hm = hex_meta.get(key)
  if hm is None:
    # A bare decimal literal is implicitly 32-bit in Verilog; a value
    # outside the signed-32-bit range is silently truncated by strict
    # tools (e.g. Vivado synthesis). Emit a sized hex literal instead so
    # the full value survives — address/size constants can exceed 2**31.
    if dkind == "sv" and value >= 2**31:
      digits = f"{value:X}"
      return f"{4 * len(digits)}'h{digits}"
    return str(value)
  if dkind == "sv":  # verilog-style literal
    return f"{hm.width}'h{hm.digits}"
  return "0x" + hm.digits


def _format_int_from_expr_source(dkind: str, value_node: ast.AST, value: int, expr_src: str) -> str:
  seg = ast.get_source_segment(expr_src, value_node) or ""
  m = _HEX_TOKEN_RE.match(seg)
  if not m:
    return str(value)
  digits = m.group(1).replace("_", "").upper()
  width = 4 * len(digits)
  if dkind == "sv":
    return f"{width}'h{digits}"
  return "0x" + digits


# -----------------------------
# TOML layout (ordered + sections)
# -----------------------------

@dataclass
class Layout:
  sections: List[Tuple[Optional[str], List[str]]]
  ordered_keys: List[str]
  key_to_section: Dict[str, Optional[str]]

# The MPM counter classes share one CSR range by design (VX_DCR_MPM_CLASS picks
# the class), so their names alias each other, but nothing else.
_MPM_CLASS_SECTIONS = frozenset((
  "csr_mpm_core", "csr_mpm_icache", "csr_mpm_dcache", "csr_mpm_l2cache", "csr_mpm_l3cache",
  "csr_mpm_mem", "csr_mpm_dxa", "csr_mpm_tcu", "csr_mpm_tex", "csr_mpm_raster", "csr_mpm_om",
  "csr_mpm_rtu"))


def _check_csr_address(csrs: Dict[int, str], mpm: Dict[int, Dict[str, str]], sec: str, key: str,
                       v: Any) -> None:
  # The [csr_*] sections are one address space: the RTL decodes each address
  # with its own compare, so two names on one address would OR their reads.
  # The MPM classes share one address window, the class selecting which
  # counters it reads, so only distinct classes may alias each other.
  # mstatus's field positions (VX_CSR_MSTATUS_<field>) are not addresses.
  if isinstance(v, bool) or not isinstance(v, int) or key.startswith("VX_CSR_MSTATUS_"):
    return
  classes = mpm.get(v, {})
  if sec in _MPM_CLASS_SECTIONS:
    other = csrs.get(v) or classes.get(sec)
  else:
    other = csrs.get(v) or next(iter(classes.values()), None)
  if other:
    raise ValueError(f"[{sec}] {key} = {v:#x} is the address of {other}")
  if sec in _MPM_CLASS_SECTIONS:
    mpm.setdefault(v, {})[sec] = f"[{sec}] {key}"
  else:
    csrs[v] = f"[{sec}] {key}"


def _flatten_with_layout(toml_data: Dict[str, Any]) -> Tuple[Dict[str, Any], Layout]:
  flat: Dict[str, Any] = {}
  sections: List[Tuple[Optional[str], List[str]]] = []
  ordered: List[str] = []
  k2s: Dict[str, Optional[str]] = {}
  csrs: Dict[int, str] = {}
  mpm: Dict[int, Dict[str, str]] = {}

  root_keys: List[str] = []
  for top_k, top_v in toml_data.items():
    if top_k in ("enum", "builtin", "param", "extern", "require", "check", "part_of"):
      continue
    if isinstance(top_v, dict):
      sec_keys: List[str] = []
      for k, v in top_v.items():
        if k in flat:
          raise ValueError(f"TOML key {k!r} is defined in [{k2s.get(k)}] and [{top_k}]")
        if top_k.startswith("csr_"):
          _check_csr_address(csrs, mpm, top_k, k, v)
        flat[k] = v
        sec_keys.append(k)
        ordered.append(k)
        k2s[k] = top_k
      sections.append((top_k, sec_keys))
    else:
      flat[top_k] = top_v
      root_keys.append(top_k)
      ordered.append(top_k)
      k2s[top_k] = None

  if root_keys:
    sections.insert(0, (None, root_keys))

  return flat, Layout(sections=sections, ordered_keys=ordered, key_to_section=k2s)


# -----------------------------
# Enums (declared in TOML with [[enum]])
# -----------------------------

@dataclass(frozen=True)
class EnumSpec:
  values: List[Any]


def _enum_of_flag(name: str, enums: Dict[str, EnumSpec]) -> Optional[str]:
  # The enum a bare -D<ENUM>_<value> flag selects. A value may itself contain
  # '_', so the enum name is matched as a prefix instead of splitting the flag.
  owners = [e for e in enums if name.startswith(e + "_")]
  return max(owners, key=len) if owners else None


def _load_enums(toml_data: Dict[str, Any]) -> Dict[str, EnumSpec]:
  enums = toml_data.get("enum", None)
  if enums is None:
    return {}
  if not isinstance(enums, list):
    raise ValueError("TOML 'enum' must be an array of tables (use [[enum]])")

  out: Dict[str, EnumSpec] = {}
  for i, item in enumerate(enums):
    if not isinstance(item, dict) or len(item) == 0:
      raise ValueError(f"enum[{i}] must be a non-empty table like: [[enum]] XLEN=[32,64]")
    for name, values in item.items():
      if not isinstance(values, list) or len(values) == 0:
        raise ValueError(f"enum[{i}].{name} must be a non-empty list")
      if name in out:
        raise ValueError(f"Duplicate enum name: {name}")
      norm: List[Any] = []
      for v in values:
        if isinstance(v, str):
          norm.append(_scalar(v))
        else:
          norm.append(v)
      out[name] = EnumSpec(values=norm)
  return out


# -----------------------------
# Builtins / Params (declared in TOML with [[builtin]] / [[param]])
# -----------------------------

@dataclass(frozen=True)
class VarSpec:
  typ: str  # "bool" | "int" | "string"


def _load_var_table(toml_data: Dict[str, Any], key: str) -> Dict[str, VarSpec]:
  arr = toml_data.get(key, None)
  if arr is None:
    return {}
  if not isinstance(arr, list):
    raise ValueError(f"TOML '{key}' must be an array of tables (use [[{key}]])")

  out: Dict[str, VarSpec] = {}
  for i, item in enumerate(arr):
    if not isinstance(item, dict) or len(item) == 0:
      raise ValueError(f"Each [[{key}]] must be a non-empty table, e.g. [[{key}]] FOO=\"bool\"")
    for name, typ in item.items():
      if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError(f"Invalid {key} name: {name!r}")
      if name in out:
        raise ValueError(f"Duplicate {key} name: {name}")
      if not isinstance(typ, str):
        raise ValueError(
          f"{key} type for {name} must be a string (TOML requires quotes), e.g. {name}=\"int\""
        )
      t = typ.strip().lower()
      if t not in ("bool", "int", "string"):
        raise ValueError(f"Unsupported {key} type for {name}: {typ!r} (use \"bool\"|\"int\"|\"string\")")
      out[name] = VarSpec(typ=t)
  return out


# -----------------------------
# Requirements (declared in TOML with [[require]])
# -----------------------------
# [[require]] KEY = "DEP [DEP ...]": an enabled boolean KEY needs every DEP enabled.
# A real dependency between knobs (the feature cannot work, or its build breaks,
# without the other) is enforced rather than left to a comment: an unresolved
# header stops the compile (#error in C, an undefined macro in Verilog) when the
# -D overrides it is compiled with break one, and resolved mode raises.

def _load_requires(toml_data: Dict[str, Any]) -> List[Tuple[str, List[str]]]:
  arr = toml_data.get("require", None)
  if arr is None:
    return []
  if not isinstance(arr, list):
    raise ValueError("TOML 'require' must be an array of tables (use [[require]])")
  out: List[Tuple[str, List[str]]] = []
  for i, item in enumerate(arr):
    if not isinstance(item, dict) or len(item) == 0:
      raise ValueError(f"require[{i}] must be a non-empty table like: [[require]] FOO_ENABLE=\"BAR_ENABLE\"")
    for name, deps in item.items():
      if not isinstance(deps, str) or not deps.split():
        raise ValueError(f"require[{i}].{name} must name its prerequisite knob(s) in a string")
      out.append((name, deps.split()))
  return out


def _validate_requires(requires: List[Tuple[str, List[str]]], toml_defs: Dict[str, Any]) -> None:
  for key, deps in requires:
    for k in [key] + deps:
      if k not in toml_defs or not k.endswith("_ENABLE"):
        raise ValueError(f"[[require]] names {k!r}, which is not a boolean *_ENABLE knob of the config")


def _check_requires_resolved(cfg: Dict[str, Any], requires: List[Tuple[str, List[str]]]) -> None:
  for key, deps in requires:
    if not _truthy(cfg.get(key, False)):
      continue
    missing = [dep for dep in deps if not _truthy(cfg.get(dep, False))]
    if missing:
      raise ValueError(f"{key} requires {' and '.join(missing)} (VX_config.toml [[require]])")


# -----------------------------
# Rules (declared in TOML with [[check]])
# -----------------------------
# [[check]] with rule = "expr: COND" and error = "MESSAGE", one table per rule:
# a constraint between knob values that [[require]] cannot state. A resolved
# configuration (cflags, --resolved headers, profiles) that breaks COND exits
# non-zero with MESSAGE; the vx_xconfigs helper in config.mk stops make on it.
# An unresolved header cannot evaluate COND under the -D flags it is compiled
# with, so the RTL that depends on the rule also asserts it. COND names only
# knobs the config resolves: one that reaches an [[extern]] macro is an error.

@dataclass(frozen=True)
class Check:
  rule: str
  error: str


def _load_checks(toml_data: Dict[str, Any]) -> List[Check]:
  arr = toml_data.get("check", None)
  if arr is None:
    return []
  if not isinstance(arr, list):
    raise ValueError("TOML 'check' must be an array of tables (use [[check]])")
  out: List[Check] = []
  for i, item in enumerate(arr):
    if (not isinstance(item, dict) or set(item.keys()) != {"rule", "error"}
        or not _is_expr_string(item["rule"]) or not isinstance(item["error"], str)):
      raise ValueError(f"check[{i}] must hold rule = \"expr: ...\" and error = \"...\"")
    out.append(Check(rule=item["rule"], error=item["error"]))
  return out


def _check_rules_resolved(r: "Resolver", checks: List[Check]) -> None:
  for chk in checks:
    try:
      ok = r._resolve_value(chk.rule)
    except _Deferred as e:
      raise ValueError(f"[[check]] {chk.rule!r} depends on the [[extern]] macro {e}, "
                       "which has no value at configuration time") from None
    if not _truthy(ok):
      raise ValueError(f"{chk.error} (VX_config.toml [[check]])")


# [[part_of]] KEY = "FEATURE_ENABLE": KEY is a parameter of FEATURE and has no
# effect while FEATURE is off, though its name does not say so. A knob named
# after a feature (FEATURE_*) is part of it without an entry. The perf
# fingerprint (ci/sim_baseline.py) leaves a disabled feature's parameters out.

def _load_part_of(toml_data: Dict[str, Any]) -> Dict[str, str]:
  arr = toml_data.get("part_of", None)
  if arr is None:
    return {}
  if not isinstance(arr, list):
    raise ValueError("TOML 'part_of' must be an array of tables (use [[part_of]])")
  out: Dict[str, str] = {}
  for i, item in enumerate(arr):
    if not isinstance(item, dict) or len(item) == 0:
      raise ValueError(f"part_of[{i}] must be a non-empty table like: [[part_of]] FOO_SIZE=\"BAR_ENABLE\"")
    for name, feature in item.items():
      if not isinstance(feature, str) or len(feature.split()) != 1:
        raise ValueError(f"part_of[{i}].{name} must name one feature knob in a string")
      out[name] = feature
  return out


def _validate_part_of(part_of: Dict[str, str], toml_defs: Dict[str, Any]) -> None:
  for key, feature in part_of.items():
    if key not in toml_defs:
      raise ValueError(f"[[part_of]] names {key!r}, which is not a knob of the config")
    if feature not in toml_defs or not feature.endswith("_ENABLE"):
      raise ValueError(f"[[part_of]] {key} names {feature!r}, which is not a boolean *_ENABLE knob of the config")


def _emit_requires_unresolved(lines: List[str], d: "Dialect", requires: List[Tuple[str, List[str]]]) -> None:
  if not requires:
    return
  lines.append("")
  lines.append("// --- requirements ([[require]]) ---")
  for key, deps in requires:
    for dep in deps:
      lines.append(f"{d.ifdef()} {key}")
      lines.append(f"{d.ifndef()} {dep}")
      if d.kind == "c":
        lines.append(f'#error "{key} requires {dep} (VX_config.toml [[require]])"')
      else:
        # Verilog has no #error: an undefined macro stops the preprocessor, and
        # its name is the message.
        lines.append(f"`{key}__requires__{dep}")
      lines.append(d.endif())
      lines.append(d.endif())


def _var_default(spec: VarSpec) -> Any:
  if spec.typ == "bool":
    return False
  if spec.typ == "int":
    return 0
  return ""


def _coerce_env(raw: str, spec: VarSpec) -> Any:
  """Cast an environment-variable string to a [[builtin]]'s declared type."""
  if spec.typ == "bool":
    return _truthy(raw)
  if spec.typ == "int":
    try:
      return int(raw.strip(), 0)
    except ValueError:
      return _var_default(spec)
  return raw


# -----------------------------
# -D parsing + overrides
# -----------------------------

@dataclass
class Define:
  name: str
  value: Optional[str]


def _parse_defines(tokens: List[str]) -> List[Define]:
  out: List[Define] = []
  for tok in tokens:
    if not tok.startswith("-D"):
      continue
    item = tok[2:]
    if not item:
      continue
    if "=" in item:
      n, v = item.split("=", 1)
      out.append(Define(name=n.strip(), value=v.strip()))
    else:
      out.append(Define(name=item.strip(), value=None))
  return out


def _parse_defines_from_cflags(cflags: str) -> List[Define]:
  if not cflags:
    return []
  return _parse_defines(shlex.split(cflags))


def _apply_overrides(defs: List[Define], enums: Dict[str, EnumSpec]) -> Tuple[Dict[str, Any], Set[str]]:
  overrides: Dict[str, Any] = {}
  explicit: Set[str] = set()

  def set_enum(name: str, val: Any) -> None:
    spec = enums[name]
    if val not in spec.values:
      raise ValueError(f"Invalid value for {name}: {val} (allowed: {spec.values})")
    overrides[name] = val
    explicit.add(name)

  for d in defs:
    if d.name.endswith("_DISABLE"):
      base = d.name[:-8]
      en = f"{base}_ENABLE"
      dis = True if d.value is None else _truthy(_scalar(d.value))
      if dis:
        overrides[en] = False
        explicit.add(en)
      continue

    if d.name in enums:
      if d.value is None:
        raise ValueError(f"Enum override requires value: -D{d.name}=<value> or -D{d.name}_<value>")
      set_enum(d.name, _scalar(d.value))
      continue

    if d.value is None:
      base = _enum_of_flag(d.name, enums)
      if base is not None:
        set_enum(base, _scalar(d.name[len(base) + 1:]))
        overrides[d.name] = True
        explicit.add(d.name)
        continue

    if d.value is None:
      overrides[d.name] = True
      explicit.add(d.name)
    else:
      overrides[d.name] = _scalar(d.value)
      explicit.add(d.name)

  return overrides, explicit


# -----------------------------
# Hardware profiles
# -----------------------------

PROFILE_SECTIONS = ("core", "chip", "platform")
PROFILE_FIELDS = {"name", "extends", "description", "xlen", "reference", "sources"} | set(PROFILE_SECTIONS)


@dataclass
class Profile:
  name: str
  chain: List[str]                 # base first
  values: Dict[str, Any]           # VX_CFG_* knob -> literal value
  sections: Dict[str, Set[str]]    # section -> knobs it sets
  reference: Dict[str, Any]
  sources: Any
  xlen: Optional[int]              # ISA width the machine needs (None: any)


def _profile_path(name: str, profiles_dir: str) -> str:
  if name.endswith(".json") and os.path.isfile(name):
    return name
  return os.path.join(profiles_dir, f"{name}.json")


def load_profile(name: str, profiles_dir: str, _seen: Tuple[str, ...] = ()) -> Profile:
  if name in _seen:
    raise ValueError(f"Profile inheritance cycle: {' -> '.join(_seen + (name,))}")
  path = _profile_path(name, profiles_dir)
  if not os.path.isfile(path):
    raise ValueError(f"Unknown profile '{name}' (no {path})")
  with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)
  unknown = set(data.keys()) - PROFILE_FIELDS
  if unknown:
    raise ValueError(f"Profile '{name}': unknown field(s) {sorted(unknown)} (allowed: {sorted(PROFILE_FIELDS)})")

  if "extends" in data:
    base = load_profile(data["extends"], profiles_dir, _seen + (name,))
  else:
    base = Profile(name="", chain=[], values={}, sections={s: set() for s in PROFILE_SECTIONS},
                   reference={}, sources=None, xlen=None)

  values = dict(base.values)
  sections = {s: set(base.sections[s]) for s in PROFILE_SECTIONS}
  for sec in PROFILE_SECTIONS:
    for k, v in data.get(sec, {}).items():
      for other in PROFILE_SECTIONS:
        sections[other].discard(k)
      values[k] = v
      sections[sec].add(k)
  reference = dict(base.reference)
  reference.update(data.get("reference", {}))
  sources = data.get("sources", base.sources)
  xlen = data.get("xlen", base.xlen)
  if xlen not in (None, 32, 64):
    raise ValueError(f"Profile '{name}': xlen must be 32 or 64")
  return Profile(name=data.get("name", name), chain=base.chain + [name], values=values,
                 sections=sections, reference=reference, sources=sources, xlen=xlen)


def validate_profile(prof: Profile, toml_defs: Dict[str, Any], enums: Dict[str, EnumSpec],
                     read_only: Set[str]) -> None:
  if not prof.sources:
    raise ValueError(f"Profile '{prof.name}': 'sources' is required (where every value comes from)")
  for k, v in prof.values.items():
    if k in read_only:
      raise ValueError(f"Profile '{prof.name}': {k} is a read-only [[param]]/[[builtin]] symbol")
    if k not in toml_defs and k not in enums:
      raise ValueError(f"Profile '{prof.name}': unknown knob {k} (not in VX_config.toml)")
    if not _has_public_scope(k):
      raise ValueError(f"Profile '{prof.name}': {k} is a private TOML local")
    if k in enums:
      if v not in enums[k].values:
        raise ValueError(f"Profile '{prof.name}': invalid {k}={v!r} (allowed: {enums[k].values})")
    elif k.endswith("_ENABLE"):
      if not isinstance(v, bool):
        raise ValueError(f"Profile '{prof.name}': {k} must be true or false")
    elif isinstance(v, bool) or not isinstance(v, (int, str)):
      raise ValueError(f"Profile '{prof.name}': {k} must be an integer or a string literal")
    elif isinstance(v, str) and _is_expr_string(v):
      raise ValueError(f"Profile '{prof.name}': {k} must be a literal; expressions belong in VX_config.toml")


def profile_defines(prof: Profile, enums: Dict[str, EnumSpec]) -> List[str]:
  toks: List[str] = [f"-DVX_PROFILE={prof.name}"]
  for k in sorted(prof.values):
    v = prof.values[k]
    if isinstance(v, bool):
      toks.append(f"-D{k}" if v else f"-D{k[:-len('_ENABLE')]}_DISABLE")
    elif k in enums:
      # Both forms: code given raw flags reads the value, and the generated
      # headers derive -D<ENUM>=<value> from the selector, never the reverse.
      toks.append(f"-D{k}={v}")
      toks.append(f"-D{k}_{v}")
    else:
      toks.append(f"-D{k}={v}")
  return toks


def _canonical_define(tok: str, enums: Dict[str, EnumSpec]) -> Optional[str]:
  # The knob a -D token sets, so X_DISABLE and X_ENABLE, or X_<v> and X=<v>,
  # are recognised as the same macro.
  defs = _parse_defines([tok])
  if not defs:
    return None
  return _define_knob(defs[0], enums)


def _define_knob(d: Define, enums: Dict[str, EnumSpec]) -> str:
  if d.name.endswith("_DISABLE"):
    return d.name[:-len("_DISABLE")] + "_ENABLE"
  if d.name in enums:
    return d.name
  if d.value is None:
    base = _enum_of_flag(d.name, enums)
    if base is not None:
      return base
  return d.name


def bool_knobs(c: "_Config", prof: Optional[Profile] = None) -> Dict[str, bool]:
  """Every boolean knob and whether it is on before any flag: the X_ENABLE knobs
  (literal or derived) and the knobs whose default is a literal boolean, with
  the profile's settings over the TOML defaults. A knob the profile turns on is
  on by default for the flags merged under it: a flow that merges the profile
  again would restore it after a dropped flag."""
  out: Dict[str, bool] = {}
  for k, raw in c.toml_defs.items():
    if not _has_public_scope(k):
      continue
    if isinstance(raw, bool):
      out[k] = raw
    elif k.endswith("_ENABLE"):
      out[k] = _truthy(_scalar(raw)) if not _is_expr_string(raw) else False
  if prof is not None:
    for k, v in prof.values.items():
      if k in out:
        out[k] = _truthy(v)
  return out


def _bool_define(tok: str, bools: Dict[str, bool]) -> Optional[str]:
  """A boolean knob turned off, in the one form the HDL reads right: X_DISABLE
  for an X_ENABLE knob, nothing for a knob off by default. A raw -DX=0 would
  define X, and `ifdef X` would read it as on. Any other flag comes back
  unchanged."""
  defs = _parse_defines([tok])
  if not defs:
    return tok
  d = defs[0]
  if d.name.endswith("_DISABLE") and (d.name[:-len("_DISABLE")] + "_ENABLE") in bools:
    off = d.value is None or _truthy(_scalar(d.value))
    return f"-D{d.name}" if off else ""
  if d.name not in bools or d.value is None or _truthy(_scalar(d.value)):
    return tok
  if d.name.endswith("_ENABLE"):
    return f"-D{d.name[:-len('_ENABLE')]}_DISABLE"
  if bools[d.name]:
    raise ValueError(f"-D{d.name}={d.value}: {d.name} is on by default or in the profile and has no "
                     f"_DISABLE form, so a flag cannot turn it off for `ifdef {d.name}`")
  return ""


def merge_configs(prof: Optional[Profile], cflags: str, enums: Dict[str, EnumSpec],
                  bools: Optional[Dict[str, bool]] = None) -> str:
  explicit = shlex.split(cflags) if cflags else []
  knobs = [_canonical_define(t, enums) for t in explicit]
  given = set(knobs)
  given.discard(None)
  merged = [t for t in profile_defines(prof, enums) if _canonical_define(t, enums) not in given] if prof else []
  # A later flag for a knob replaces an earlier one, as on a compiler command
  # line: a Makefile appends its own flags after an already merged profile.
  last = {k: i for i, k in enumerate(knobs) if k is not None}
  kept = [t for i, (t, k) in enumerate(zip(explicit, knobs)) if k is None or last[k] == i]
  # A boolean turned off takes the form the HDL reads right (_bool_define).
  if bools:
    norm = [_bool_define(t, bools) for t in kept]
    if norm != kept:
      kept = [t for t in norm if t]
      explicit = None
  if explicit is not None and len(kept) == len(explicit):
    # Nothing replaced: the caller's flags pass through verbatim, quoting included.
    caller = [cflags.strip()] if cflags.strip() else []
  else:
    caller = [shlex.join(kept)] if kept else []
  return " ".join(merged + caller)


# -----------------------------
# Dialect helpers
# -----------------------------

@dataclass(frozen=True)
class Dialect:
  kind: str  # "c" or "sv"

  def ifndef(self) -> str:
    return "#ifndef" if self.kind == "c" else "`ifndef"

  def ifdef(self) -> str:
    return "#ifdef" if self.kind == "c" else "`ifdef"

  def else_(self) -> str:
    return "#else" if self.kind == "c" else "`else"

  def endif(self) -> str:
    return "#endif" if self.kind == "c" else "`endif"

  def define(self) -> str:
    return "#define" if self.kind == "c" else "`define"

  def undef(self) -> str:
    return "#undef" if self.kind == "c" else "`undef"

  def ref(self, name: str) -> str:
    return name if self.kind == "c" else f"`{name}"


def _make_guard_macro(output_path: Optional[str], fallback: str) -> str:
  if not output_path:
    return fallback
  base = os.path.basename(output_path)
  base = re.sub(r"[^A-Za-z0-9]", "_", base).upper()
  if not base:
    return fallback
  if base[0].isdigit():
    base = "_" + base
  return base


# -----------------------------
# Builtin helpers in unresolved mode
# -----------------------------

class HelperSpec:
  fn: str
  macro: str

  def emit(self, d: Dialect) -> List[str]:
    raise NotImplementedError

  def translate_call(self, d: Dialect, args: List[str]) -> str:
    raise NotImplementedError


def _guarded_macro(d: Dialect, name: str, body: str) -> List[str]:
  return [
    f"{d.ifndef()} {name}",
    f"{d.define()} {name}{body}",
    f"{d.endif()}",
    "",
  ]


def _fold_binary(macro_call: str, args: List[str]) -> str:
  if len(args) == 0:
    return "0"
  if len(args) == 1:
    return args[0]
  s = f"{macro_call}({args[0]}, {args[1]})"
  for x in args[2:]:
    s = f"{macro_call}({s}, {x})"
  return s


class MinHelper(HelperSpec):
  fn = "min"
  macro = "__MIN"

  def emit(self, d: Dialect) -> List[str]:
    return _guarded_macro(d, self.macro, "(a,b) (((a) < (b)) ? (a) : (b))")

  def translate_call(self, d: Dialect, args: List[str]) -> str:
    return _fold_binary(d.ref(self.macro), args)


class MaxHelper(HelperSpec):
  fn = "max"
  macro = "__MAX"

  def emit(self, d: Dialect) -> List[str]:
    return _guarded_macro(d, self.macro, "(a,b) (((a) > (b)) ? (a) : (b))")

  def translate_call(self, d: Dialect, args: List[str]) -> str:
    return _fold_binary(d.ref(self.macro), args)


class UpHelper(HelperSpec):
  fn = "up"
  macro = "__UP"

  def emit(self, d: Dialect) -> List[str]:
    return _guarded_macro(d, self.macro, "(x) (((x) != 0) ? (x) : 1)")

  def translate_call(self, d: Dialect, args: List[str]) -> str:
    if len(args) != 1:
      return "0"
    return f"{d.ref(self.macro)}({args[0]})"


class ClampHelper(HelperSpec):
  fn = "clamp"
  macro = "__CLAMP"

  def emit(self, d: Dialect) -> List[str]:
    return _guarded_macro(
      d,
      self.macro,
      "(x,lo,hi) (((x) > (hi)) ? (hi) : (((x) < (lo)) ? (lo) : (x)))",
    )

  def translate_call(self, d: Dialect, args: List[str]) -> str:
    if len(args) != 3:
      return "0"
    return f"{d.ref(self.macro)}({args[0]}, {args[1]}, {args[2]})"


class PowHelper(HelperSpec):
  fn = "pow"
  macro = "__POW"

  def emit(self, d: Dialect) -> List[str]:
    if d.kind == "sv":
      return _guarded_macro(d, self.macro, "(x,y) ((x) ** (y))")
    # constexpr-compatible recursive inline function — usable in constexpr contexts.
    return [
      f"{d.ifndef()} {self.macro}",
      f"{d.define()} {self.macro}(x, y) __vx_cfg_pow((x), (y))",
      "static inline constexpr long long __vx_cfg_pow(long long b, long long e) {",
      "  return (e <= 0) ? 1 : b * __vx_cfg_pow(b, e - 1);",
      "}",
      f"{d.endif()}",
      "",
    ]

  def translate_call(self, d: Dialect, args: List[str]) -> str:
    if len(args) != 2:
      return "0"
    return f"{d.ref(self.macro)}({args[0]}, {args[1]})"


class Clog2Helper(HelperSpec):
  fn = "clog2"
  macro = "__CLOG2"

  def emit(self, d: Dialect) -> List[str]:
    if d.kind == "sv":
      return _guarded_macro(d, self.macro, "(x) ($clog2(x))")
    # constexpr-compatible recursive inline function — usable in constexpr contexts.
    return [
      f"{d.ifndef()} {self.macro}",
      f"{d.define()} {self.macro}(x) __vx_cfg_clog2((long long)(x))",
      "static inline constexpr int __vx_cfg_clog2_impl(long long v, int acc) {",
      "  return (v <= 1) ? acc : __vx_cfg_clog2_impl((v + 1) / 2, acc + 1);",
      "}",
      "static inline constexpr int __vx_cfg_clog2(long long x) {",
      "  return (x <= 1) ? 0 : __vx_cfg_clog2_impl(x, 0);",
      "}",
      f"{d.endif()}",
      "",
    ]

  def translate_call(self, d: Dialect, args: List[str]) -> str:
    if len(args) != 1:
      return "0"
    return f"{d.ref(self.macro)}({args[0]})"

HELPERS: Dict[str, HelperSpec] = {
  "min": MinHelper(),
  "max": MaxHelper(),
  "up": UpHelper(),
  "clamp": ClampHelper(),
  "pow": PowHelper(),
  "clog2": Clog2Helper(),
}


def _helpers_used(expr: str) -> Set[str]:
  expr2 = _preprocess_expr(expr)
  tree = ast.parse(expr2, mode="eval")
  used: Set[str] = set()
  for n in ast.walk(tree):
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
      if n.func.id in HELPERS:
        used.add(n.func.id)
  return used


# -----------------------------
# Lowercase-local inlining
# -----------------------------
# Lowercase keys (failing _has_public_scope) are private symbols used only at
# expression-evaluation time. They are never emitted as macros, so any reference
# to one in unresolved output must be substituted with the local's expression.

def _stamp_locations(subtree: ast.AST, src: ast.AST) -> ast.AST:
  ln = getattr(src, "lineno", 1)
  co = getattr(src, "col_offset", 0)
  end_ln = getattr(src, "end_lineno", None)
  end_co = getattr(src, "end_col_offset", None)
  for n in ast.walk(subtree):
    n.lineno = ln
    n.col_offset = co
    if end_ln is not None:
      n.end_lineno = end_ln
      n.end_col_offset = end_co
  return subtree


def _build_local_asts(toml_defs: Dict[str, Any]) -> Dict[str, ast.AST]:
  raw_locals: Dict[str, Any] = {k: v for k, v in toml_defs.items() if not _has_public_scope(k)}
  cache: Dict[str, ast.AST] = {}
  visiting: Set[str] = set()

  def parse_raw(raw: Any) -> ast.AST:
    if _is_expr_string(raw):
      expr = _extract_expr(str(raw))
      if expr is None:
        raise ValueError(f"Bad expr syntax in local: {raw}")
      expr2 = _preprocess_expr(expr)
      return ast.parse(expr2, mode="eval").body
    v = _scalar(raw) if isinstance(raw, str) else raw
    return ast.parse(repr(v), mode="eval").body

  def resolve(key: str) -> ast.AST:
    if key in cache:
      return cache[key]
    if key in visiting:
      raise ValueError(f"Cycle in lowercase-local references involving '{key}'")
    visiting.add(key)

    class T(ast.NodeTransformer):
      def visit_Name(self, n: ast.Name) -> ast.AST:
        if n.id in raw_locals:
          return _stamp_locations(copy.deepcopy(resolve(n.id)), n)
        return n

    node = T().visit(parse_raw(raw_locals[key]))
    cache[key] = node
    visiting.remove(key)
    return node

  for k in raw_locals:
    resolve(k)
  return cache


def _inline_locals_into(node: ast.AST, locals_ast: Dict[str, ast.AST]) -> ast.AST:
  if not locals_ast:
    return node

  class T(ast.NodeTransformer):
    def visit_Name(self, n: ast.Name) -> ast.AST:
      if n.id in locals_ast:
        return _stamp_locations(copy.deepcopy(locals_ast[n.id]), n)
      return n

  return T().visit(node)


# -----------------------------
# Unresolved macro expression translator
# -----------------------------

class MacroExprTranslator:
  def __init__(self, d: Dialect, params: Set[str], expr_src: Optional[str] = None,
               sv_lit_width: Optional[int] = None) -> None:
    self.d = d
    self.params = params
    self.expr_src = expr_src
    self.sv_lit_width = sv_lit_width

  def translate(self, expr: str, current_key: Optional[str], enums: Dict[str, EnumSpec]) -> str:
    expr2 = _preprocess_expr(expr)
    tree = ast.parse(expr2, mode="eval")
    self.expr_src = expr2
    return self._emit(tree.body, current_key=current_key, enums=enums)

  def translate_node(self, node: ast.AST, current_key: Optional[str], enums: Dict[str, EnumSpec]) -> str:
    self.expr_src = None
    return self._emit(node, current_key=current_key, enums=enums)

  def _name_ref(self, name: str) -> str:
    if self.d.kind == "sv" and name in self.params:
      # [[param]] symbols are RTL-provided localparams. The SV side uses the
      # short, un-prefixed name (VX_gpu_pkg localparam convention); the
      # C side keeps VX_CFG_* (no package scoping there).
      return name[len("VX_CFG_"):] if name.startswith("VX_CFG_") else name
    return self.d.ref(name)

  def _emit(self, node: ast.AST, current_key: Optional[str], enums: Dict[str, EnumSpec]) -> str:
    if isinstance(node, ast.Constant):
      if isinstance(node.value, bool):
        return "1" if node.value else "0"
      if node.value is None:
        return "0"
      if isinstance(node.value, int):
        if self.expr_src is not None:
          return _format_int_from_expr_source(self.d.kind, node, node.value, self.expr_src)
        if self.d.kind == "sv" and self.sv_lit_width is not None and node.value >= 2**31:
          return f"{self.sv_lit_width}'h{node.value:X}"
        return _format_int_literal(self.d.kind, "", node.value, {})
      if isinstance(node.value, str):
        if current_key is not None and current_key in enums:
          if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", node.value):
            return node.value
        return _cpp_quote(node.value)
      return str(node.value)

    if isinstance(node, ast.Name):
      return self._name_ref(node.id)

    if isinstance(node, ast.BoolOp):
      join = " && " if isinstance(node.op, ast.And) else " || "
      parts = [self._emit(v, current_key, enums) for v in node.values]
      return "(" + join.join(f"({p})" for p in parts) + ")"

    if isinstance(node, ast.UnaryOp):
      if isinstance(node.op, ast.USub):
        return f"(-({self._emit(node.operand, current_key, enums)}))"
      if isinstance(node.op, ast.Not):
        return f"(!({self._emit(node.operand, current_key, enums)}))"
      return f"({self._emit(node.operand, current_key, enums)})"

    if isinstance(node, ast.BinOp):
      a = self._emit(node.left, current_key, enums)
      b = self._emit(node.right, current_key, enums)
      op = node.op
      if isinstance(op, (ast.Div, ast.FloorDiv)):
        return f"(({a}) / ({b}))"
      if isinstance(op, ast.Mult):
        return f"(({a}) * ({b}))"
      if isinstance(op, ast.Add):
        return f"(({a}) + ({b}))"
      if isinstance(op, ast.Sub):
        return f"(({a}) - ({b}))"
      if isinstance(op, ast.LShift):
        return f"(({a}) << ({b}))"
      if isinstance(op, ast.RShift):
        return f"(({a}) >> ({b}))"
      if isinstance(op, ast.BitOr):
        return f"(({a}) | ({b}))"
      if isinstance(op, ast.BitAnd):
        return f"(({a}) & ({b}))"
      if isinstance(op, ast.BitXor):
        return f"(({a}) ^ ({b}))"
      if isinstance(op, ast.Mod):
        return f"(({a}) % ({b}))"
      raise ValueError(f"Unsupported BinOp: {type(op).__name__}")

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
      fn = node.func.id
      args = [self._emit(a, current_key, enums) for a in node.args]
      h = HELPERS.get(fn)
      if h is not None:
        return h.translate_call(self.d, args)
      if fn == "int" and len(args) == 1:
        return f"({args[0]})"
      if fn == "bool" and len(args) == 1:
        return f"(({args[0]}) ? 1 : 0)"
      raise ValueError(f"Unsupported function '{fn}' in unresolved macro expr")

    if isinstance(node, ast.Compare):
      # Simple two-operand comparison -> C/SV relational expression (0/1). Lets
      # numeric-conditional defaults (e.g. a coherence guard on NUM_CORES) emit
      # as a value macro rather than an `ifdef flag tree.
      if len(node.ops) != 1 or len(node.comparators) != 1:
        raise ValueError("Only two-operand comparisons are supported in unresolved macro expr")
      cmp_ops = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}
      op = cmp_ops.get(type(node.ops[0]))
      if op is None:
        raise ValueError(f"Unsupported comparison op: {type(node.ops[0]).__name__}")
      a = self._emit(node.left, current_key, enums)
      b = self._emit(node.comparators[0], current_key, enums)
      return f"(({a}) {op} ({b}))"

    if isinstance(node, ast.IfExp):
      raise ValueError("Conditional expressions must be emitted via `ifdef trees, not as RHS")

    raise ValueError(f"Unsupported AST node in unresolved macro expr: {type(node).__name__}")


# -----------------------------
# Unresolved conditional emission
# -----------------------------

def _emit_test_tree(lines: List[str], d: Dialect, test: ast.AST, emit_true, emit_false) -> None:
  if isinstance(test, ast.Name):
    lines.append(f"{d.ifdef()} {test.id}")
    emit_true()
    lines.append(d.else_())
    emit_false()
    lines.append(d.endif())
    return

  if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not) and isinstance(test.operand, ast.Name):
    lines.append(f"{d.ifndef()} {test.operand.id}")
    emit_true()
    lines.append(d.else_())
    emit_false()
    lines.append(d.endif())
    return

  if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
    vals = list(test.values)

    def emit_and(idx: int) -> None:
      if idx >= len(vals):
        emit_true()
        return
      t = vals[idx]

      def t_true():
        emit_and(idx + 1)

      def t_false():
        emit_false()

      _emit_test_tree(lines, d, t, t_true, t_false)

    emit_and(0)
    return

  if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
    vals = list(test.values)

    def emit_or(idx: int) -> None:
      if idx >= len(vals):
        emit_false()
        return
      t = vals[idx]

      def t_true():
        emit_true()

      def t_false():
        emit_or(idx + 1)

      _emit_test_tree(lines, d, t, t_true, t_false)

    emit_or(0)
    return

  raise ValueError("Unresolved boolean/conditional test must use only $FLAG / not $FLAG / ($A and $B) / ($A or $B)")


def _is_pure_flag_test(node: ast.AST) -> bool:
  if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not) and isinstance(node.operand, ast.Name):
    return True
  if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
    def _leaf_ok(n: ast.AST) -> bool:
      if isinstance(n, ast.Name):
        return True
      if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not) and isinstance(n.operand, ast.Name):
        return True
      if isinstance(n, ast.BoolOp) and isinstance(n.op, (ast.And, ast.Or)):
        return all(_leaf_ok(v) for v in n.values)
      return False
    return _leaf_ok(node)
  return False


def _emit_unresolved_define_value(lines: List[str], d: Dialect, key: str, value_node: ast.AST,
                                 enums: Dict[str, EnumSpec], expr_src: str, params: Set[str]) -> None:
  if key in enums:
    if isinstance(value_node, ast.Constant) and isinstance(value_node.value, str):
      v = value_node.value
      if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", v):
        raise ValueError(f"Enum {key} value must be identifier-like, got: {v!r}")
      lines.append(f"{d.define()} {key} {v}")
      lines.append(f"{d.define()} {key}_{v}")
      return
    if isinstance(value_node, ast.Constant) and isinstance(value_node.value, int):
      v = value_node.value
      lines.append(f"{d.define()} {key} {v}")
      lines.append(f"{d.define()} {key}_{v}")
      return
    raise ValueError(f"Enum {key} unresolved branch must yield a string/int literal")

  if isinstance(value_node, ast.Constant) and isinstance(value_node.value, int):
    rhs = _format_int_from_expr_source(d.kind, value_node, value_node.value, expr_src)
    lines.append(f"{d.define()} {key} {rhs}".rstrip())
    return

  tr = MacroExprTranslator(d, params=params, expr_src=expr_src)
  rhs = tr._emit(value_node, current_key=None, enums=enums)
  lines.append(f"{d.define()} {key} {rhs}".rstrip())


def _emit_unresolved_conditional(lines: List[str], d: Dialect, key: str, node: ast.IfExp,
                                enums: Dict[str, EnumSpec], expr_src: str, params: Set[str]) -> None:
  def emit_true():
    if isinstance(node.body, ast.IfExp):
      _emit_unresolved_conditional(lines, d, key, node.body, enums, expr_src, params)
    else:
      _emit_unresolved_define_value(lines, d, key, node.body, enums, expr_src, params)

  def emit_false():
    if isinstance(node.orelse, ast.IfExp):
      _emit_unresolved_conditional(lines, d, key, node.orelse, enums, expr_src, params)
    else:
      _emit_unresolved_define_value(lines, d, key, node.orelse, enums, expr_src, params)

  _emit_test_tree(lines, d, node.test, emit_true, emit_false)


def _emit_unresolved_boolean_define(lines: List[str], d: Dialect, key: str, test: ast.AST, add_blank: bool = True) -> None:
  lines.append(f"{d.ifndef()} {key}")

  def t_true():
    lines.append(f"{d.define()} {key}")

  def t_false():
    return

  _emit_test_tree(lines, d, test, t_true, t_false)
  lines.append(d.endif())
  if add_blank:
    lines.append("")


def _emit_unresolved_key(lines: List[str], d: Dialect, key: str, raw: Any,
                         enums: Dict[str, EnumSpec], hex_meta: Dict[str, HexMeta],
                         params: Set[str], locals_ast: Dict[str, ast.AST]) -> None:
  if not _has_public_scope(key):
    return

  # enum handling unchanged...
  if key in enums:
    for v in enums[key].values:
      flag = f"{key}_{v}"
      lines.append(f"{d.ifdef()} {flag}")
      lines.append(f"{d.undef()} {key}")
      lines.append(f"{d.define()} {key} {v}")
      lines.append(d.endif())
    lines.append("")

    for v in enums[key].values:
      lines.append(f"{d.ifndef()} {key}_{v}")
    lines.append(f"{d.ifndef()} {key}")

    if _is_expr_string(raw):
      expr = _extract_expr(str(raw))
      if expr is None:
        raise ValueError(f"Bad expr syntax for {key}: {raw}")
      expr2 = _preprocess_expr(expr)
      tree = ast.parse(expr2, mode="eval")
      tree.body = _inline_locals_into(tree.body, locals_ast)
      if isinstance(tree.body, ast.IfExp):
        _emit_unresolved_conditional(lines, d, key, tree.body, enums, expr2, params)
      elif isinstance(tree.body, ast.Constant) and isinstance(tree.body.value, (str, int)):
        _emit_unresolved_define_value(lines, d, key, tree.body, enums, expr2, params)
      else:
        raise ValueError(f"Enum {key} default expr must be conditional or string/int literal")
    else:
      v0 = raw
      if isinstance(v0, str):
        v0 = _scalar(v0)
      if v0 not in enums[key].values:
        raise ValueError(f"Enum {key} default {v0!r} not in allowed {enums[key].values}")
      lines.append(f"{d.define()} {key} {v0}")
      lines.append(f"{d.define()} {key}_{v0}")

    lines.append(d.endif())
    for _ in enums[key].values:
      lines.append(d.endif())
    lines.append("")
    return

  disable_guard = None
  if key.endswith("_ENABLE"):
    disable_guard = key[:-7] + "_DISABLE"

  # bool default (non-expr)
  if key.endswith("_ENABLE") and not _is_expr_string(raw):
    v = raw
    if isinstance(v, str):
      v = _scalar(v)
    if _truthy(v):
      # keep existing behavior: default true => guarded by DISABLE
      lines.append(f"{d.ifndef()} {disable_guard}")
      # avoid macro redefinition warnings when KEY is also provided via -DKEY
      lines.append(f"{d.ifndef()} {key}")
      lines.append(f"{d.define()} {key}")
      lines.append(d.endif())
      lines.append(d.endif())
      lines.append("")
    return

  if _is_expr_string(raw):
    expr = _extract_expr(str(raw))
    if expr is None:
      raise ValueError(f"Bad expr syntax for {key}: {raw}")
    expr2 = _preprocess_expr(expr)
    tree = ast.parse(expr2, mode="eval")
    tree.body = _inline_locals_into(tree.body, locals_ast)

    # SPECIAL CASE: X_ENABLE = "expr: $FLAG"
    if key.endswith("_ENABLE") and isinstance(tree.body, ast.Name):
      flag = tree.body.id
      lines.append(f"{d.ifndef()} {disable_guard}")
      lines.append(f"{d.ifndef()} {key}")
      lines.append(f"{d.ifdef()} {flag}")
      lines.append(f"{d.define()} {key}")
      lines.append(d.endif())
      lines.append(d.endif())
      lines.append(d.endif())
      lines.append("")
      return

    # SPECIAL CASE: KEY = "expr: $OTHER" (non-enable)
    if isinstance(tree.body, ast.Name):
      nm = tree.body.id
      rhs = nm if (d.kind == "sv" and nm in params) else d.ref(nm)
      lines.append(f"{d.ifndef()} {key}")
      lines.append(f"{d.define()} {key} {rhs}")
      lines.append(d.endif())
      lines.append("")
      return

    # PURE FLAG BOOLEAN EXPR => emit nested ifdefs
    if _is_pure_flag_test(tree.body):
      if key.endswith("_ENABLE"):
        lines.append(f"{d.ifndef()} {disable_guard}")
        _emit_unresolved_boolean_define(lines, d, key, tree.body, add_blank=False)
        lines.append(d.endif())
        lines.append("")
      else:
        _emit_unresolved_boolean_define(lines, d, key, tree.body, add_blank=True)
      return

    # Conditional expression => `ifdef tree
    if isinstance(tree.body, ast.IfExp):
      if key.endswith("_ENABLE"):
        lines.append(f"{d.ifndef()} {disable_guard}")
      lines.append(f"{d.ifndef()} {key}")
      _emit_unresolved_conditional(lines, d, key, tree.body, enums, expr2, params)
      lines.append(d.endif())
      if key.endswith("_ENABLE"):
        lines.append(d.endif())
      lines.append("")
      return

    # Generic expression
    tr = MacroExprTranslator(d, params=params, expr_src=expr2)
    rhs = tr._emit(tree.body, current_key=key if key in enums else None, enums=enums)
    if key.endswith("_ENABLE"):
      lines.append(f"{d.ifndef()} {disable_guard}")
    lines.append(f"{d.ifndef()} {key}")
    lines.append(f"{d.define()} {key} {rhs}".rstrip())
    lines.append(d.endif())
    if key.endswith("_ENABLE"):
      lines.append(d.endif())
    lines.append("")
    return

  # non-expr literal
  v = _scalar(raw) if isinstance(raw, str) else raw
  if isinstance(v, bool):
    if v:
      lines.append(f"{d.ifndef()} {key}")
      lines.append(f"{d.define()} {key}")
      lines.append(d.endif())
      lines.append("")
    return

  lines.append(f"{d.ifndef()} {key}")
  if isinstance(v, int):
    lit = _format_int_literal(d.kind, key, v, hex_meta)
    lines.append(f"{d.define()} {key} {lit}")
  elif isinstance(v, str):
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", v):
      lines.append(f"{d.define()} {key} {v}")
    else:
      lines.append(f"{d.define()} {key} {_cpp_quote(v)}")
  else:
    lines.append(f"{d.define()} {key} {v}")
  lines.append(d.endif())
  lines.append("")


def _emit_enabled_companion_unresolved(lines: List[str], d: Dialect, key: str) -> None:
  # X_ENABLED integer mirror, derived from the (possibly -D-overridden) X_ENABLE
  # presence so it tracks overrides. Guarded so it stays -D-overridable too.
  enabled = key + "D"  # X_ENABLE -> X_ENABLED
  lines.append(f"{d.ifndef()} {enabled}")
  lines.append(f"{d.ifdef()} {key}")
  lines.append(f"{d.define()} {enabled} 1")
  lines.append(d.else_())
  lines.append(f"{d.define()} {enabled} 0")
  lines.append(d.endif())
  lines.append(d.endif())
  lines.append("")


def emit_unresolved_header(toml_defs: Dict[str, Any], layout: Layout, enums: Dict[str, EnumSpec],
                           fmt: str, output_path: Optional[str], hex_meta: Dict[str, HexMeta],
                           params: Set[str],
                           requires: Optional[List[Tuple[str, List[str]]]] = None) -> str:
  d = Dialect("c" if fmt == "cpp" else "sv")
  tool = os.path.basename(sys.argv[0])

  locals_ast = _build_local_asts(toml_defs)

  # Helpers used by lowercase locals must still be emitted, since locals are
  # inlined into public-key expressions.
  used: Set[str] = set()
  for k in layout.ordered_keys:
    raw = toml_defs.get(k)
    if raw is None or not _is_expr_string(raw):
      continue
    expr = _extract_expr(str(raw)) or ""
    used |= _helpers_used(expr)

  guard = _make_guard_macro(output_path, "GEN_CONFIG")
  lines: List[str] = []
  lines.append(f"// Auto-generated by {tool}")
  lines.append("")
  lines.append(f"{d.ifndef()} {guard}")
  lines.append(f"{d.define()} {guard}")
  lines.append("")

  for fn in sorted(used):
    h = HELPERS.get(fn)
    if h is not None:
      lines.extend(h.emit(d))

  for sec, keys in layout.sections:
    sec_lines: List[str] = []
    for k in keys:
      if k not in toml_defs:
        continue
      if not _has_public_scope(k):
        continue
      _emit_unresolved_key(sec_lines, d, k, toml_defs[k], enums, hex_meta, params, locals_ast)
      if k.endswith("_ENABLE") and k not in enums:
        _emit_enabled_companion_unresolved(sec_lines, d, k)

    while sec_lines and sec_lines[-1] == "":
      sec_lines.pop()
    if not sec_lines:
      continue

    lines.append("")
    if sec is not None:
      lines.append(f"// --- {sec} ---")
    lines.extend(sec_lines)

  _emit_requires_unresolved(lines, d, requires or [])

  lines.append("")
  lines.append(f"{d.endif()}  // {guard}")
  return "\n".join(lines).rstrip() + "\n"


# -----------------------------
# Resolved evaluation
# -----------------------------

def _py_up(x: Any) -> Any:
  return x if x != 0 else 1


class _IntDivXform(ast.NodeTransformer):
  """Rewrite '/' as integer (floor) division for config-expr evaluation.

  Hardware config values are integers and the generated C/Verilog emits '/'
  as integer (truncating) division. The Python evaluator must match, or
  resolved --cflags values diverge from the headers (e.g. up(4/16) would be
  up(0.25)=0.25 instead of up(0)=1). All operands are non-negative, so floor
  division equals C truncation."""

  def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
    self.generic_visit(node)
    if isinstance(node.op, ast.Div):
      node.op = ast.FloorDiv()
    return node


def _py_clamp(x: Any, lo: Any, hi: Any) -> Any:
  return hi if x > hi else (lo if x < lo else x)


def _py_pow(x: Any, y: Any) -> Any:
  xi = int(x)
  yi = int(y)
  if yi < 0:
    raise ValueError("pow(x, y) with negative y is not supported for config evaluation")
  return xi ** yi


def _py_clog2(x: Any) -> Any:
  xi = int(x)
  if xi <= 1:
    return 0
  return (xi - 1).bit_length()


class _Deferred(Exception):
  """A key depends on an [[extern]] macro, so it has no value until the consumer defines it."""


class Resolver:
  def __init__(self, base: Dict[str, Any], overrides: Dict[str, Any],
               enums: Dict[str, EnumSpec], builtins: Dict[str, VarSpec], params: Dict[str, VarSpec],
               externs: Optional[Set[str]] = None) -> None:
    self.base = base
    self.overrides = overrides
    self.enums = enums
    self.builtins = builtins
    self.params = params
    self.externs = externs or set()
    self.cache: Dict[str, Any] = {}
    self.visiting: Set[str] = set()

  def resolve(self, key: str) -> Any:
    if key in self.cache:
      return self.cache[key]
    if key in self.visiting:
      raise ValueError(f"Cycle detected while resolving '{key}'")
    if key in self.externs:
      raise _Deferred(key)

    if key in self.builtins:
      # [[builtin]] variables are sourced from the environment, so a TOML can
      # declare an explicit, typed dependency on a build axis (e.g. XLEN).
      # They fall back to the type default when the variable is unset.
      spec = self.builtins[key]
      env = os.environ.get(key)
      v = _coerce_env(env, spec) if env is not None else _var_default(spec)
      self.cache[key] = v
      return v

    if key in self.params:
      v = _var_default(self.params[key])
      self.cache[key] = v
      return v

    if key in self.overrides:
      self.cache[key] = self.overrides[key]
      return self.cache[key]

    if "_" in key:
      base, suffix = key.rsplit("_", 1)
      if base in self.enums:
        cur = self.resolve(base)
        val = _scalar(suffix)
        self.cache[key] = (cur == val)
        return self.cache[key]

    # Auto-derived companion: X_ENABLED = 1 if X_ENABLE else 0. The integer
    # mirror of every boolean X_ENABLE knob is generated, never hand-authored,
    # so exprs (e.g. MISA) can reference it without a redundant TOML entry.
    if key.endswith("_ENABLED") and key not in self.base:
      enable_key = key[:-1]  # X_ENABLED -> X_ENABLE
      if enable_key in self.base or enable_key in self.overrides:
        v = 1 if _truthy(self.resolve(enable_key)) else 0
        self.cache[key] = v
        return v

    if key not in self.base:
      raise ValueError(f"Undefined key '{key}'")

    raw = self.base[key]
    v = self._resolve_value(raw)

    if key in self.enums:
      spec = self.enums[key]
      if v not in spec.values:
        raise ValueError(f"Invalid value for {key}: {v} (allowed: {spec.values})")

    if key.endswith("_ENABLE"):
      v = _truthy(v)

    self.cache[key] = v
    return v

  def _resolve_value(self, raw: Any) -> Any:
    if _is_expr_string(raw):
      expr = _extract_expr(str(raw))
      if expr is None:
        raise ValueError(f"Bad expr syntax: {raw}")
      return self._eval(expr)
    if isinstance(raw, str):
      return _scalar(raw)
    return raw

  def _eval(self, expr: str) -> Any:
    expr2 = _preprocess_expr(expr)
    scope = EvalScope(self)
    try:
      tree = ast.parse(expr2, mode="eval")
      tree = _IntDivXform().visit(tree)
      ast.fix_missing_locations(tree)
      return eval(compile(tree, "<cfg-expr>", "eval"), {"__builtins__": {}}, scope)  # noqa: S307
    except _Deferred:
      raise
    except Exception as e:
      raise ValueError(f"Failed to eval expr '{expr}': {e}") from e


class EvalScope(dict):
  def __init__(self, r: Resolver) -> None:
    super().__init__()
    self.r = r

  def __missing__(self, k: str) -> Any:
    if k == "min":
      return min
    if k == "max":
      return max
    if k == "up":
      return _py_up
    if k == "clamp":
      return _py_clamp
    if k == "pow":
      return _py_pow
    if k == "clog2":
      return _py_clog2
    if k == "int":
      return int
    if k == "bool":
      return bool
    if k in ("True", "true"):
      return True
    if k in ("False", "false"):
      return False
    if k == "None":
      return None
    return self.r.resolve(k)


def _fold_deferred(raw: Any, r: Resolver, symbolic: Set[str], locals_ast: Dict[str, ast.AST]) -> ast.AST:
  """Evaluate every subexpression of a deferred key that does not reference a
  symbolic name ([[extern]] or another deferred key), leaving an expression
  over those names alone."""
  expr = _extract_expr(str(raw))
  if expr is None:
    raise ValueError(f"Bad expr syntax: {raw}")
  tree = _inline_locals_into(ast.parse(_preprocess_expr(expr), mode="eval").body, locals_ast)

  def is_symbolic(n: ast.AST) -> bool:
    return any(isinstance(x, ast.Name) and x.id in symbolic for x in ast.walk(n))

  class Fold(ast.NodeTransformer):
    def visit(self, node: ast.AST) -> ast.AST:
      if isinstance(node, ast.expr) and not is_symbolic(node):
        e = _IntDivXform().visit(ast.Expression(body=copy.deepcopy(node)))
        ast.fix_missing_locations(e)
        v = eval(compile(e, "<cfg-expr>", "eval"), {"__builtins__": {}}, EvalScope(r))  # noqa: S307
        return ast.copy_location(ast.Constant(value=v), node)
      if isinstance(node, ast.IfExp):
        test = self.visit(node.test)
        if isinstance(test, ast.Constant):
          return self.visit(node.body if test.value else node.orelse)
      return self.generic_visit(node)

  return Fold().visit(tree)


def emit_resolved_header(cfg: Dict[str, Any], layout: Layout, enums: Dict[str, EnumSpec],
                         fmt: str, output_path: Optional[str], hex_meta: Dict[str, HexMeta],
                         deferred: Optional[Dict[str, ast.AST]] = None) -> str:
  d = Dialect("c" if fmt == "cpp" else "sv")
  tool = os.path.basename(sys.argv[0])
  guard = _make_guard_macro(output_path, "GEN_CONFIG")
  deferred = deferred or {}

  lines: List[str] = []
  lines.append(f"// Auto-generated by {tool}")
  lines.append("")
  lines.append(f"{d.ifndef()} {guard}")
  lines.append(f"{d.define()} {guard}")
  lines.append("")

  helpers: Set[str] = set()
  for node in deferred.values():
    for n in ast.walk(node):
      if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in HELPERS:
        helpers.add(n.func.id)
  for fn in sorted(helpers):
    lines.extend(HELPERS[fn].emit(d))

  def emit_define(sec_lines: List[str], k: str, v: Any) -> None:
    if not _has_public_scope(k):
      return
    if isinstance(v, bool):
      if v:
        sec_lines.append(f"{d.define()} {k}")
      if k.endswith("_ENABLE"):
        sec_lines.append(f"{d.define()} {k}D {1 if v else 0}")  # X_ENABLE -> X_ENABLED mirror
      return
    if isinstance(v, int):
      sec_lines.append(f"{d.define()} {k} {_format_int_literal(d.kind, k, v, hex_meta)}")
      return
    if isinstance(v, str):
      if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", v):
        sec_lines.append(f"{d.define()} {k} {v}")
      else:
        sec_lines.append(f"{d.define()} {k} {_cpp_quote(v)}")
      return
    sec_lines.append(f"{d.define()} {k} {v}")

  for sec, keys in layout.sections:
    sec_lines: List[str] = []
    for k in keys:
      if k in deferred and _has_public_scope(k):
        # Its operators widen to the use site's context, which may be any
        # address width: a 64-bit literal keeps every operand at least as wide.
        tr = MacroExprTranslator(d, params=set(), sv_lit_width=64)
        sec_lines.append(f"{d.define()} {k} {tr.translate_node(deferred[k], current_key=k, enums=enums)}")
        continue
      if k not in cfg:
        continue
      emit_define(sec_lines, k, cfg[k])
      if k in enums:
        sec_lines.append(f"{d.define()} {k}_{cfg[k]}")

    if not sec_lines:
      continue

    lines.append("")
    if sec is not None:
      lines.append(f"// --- {sec} ---")
    lines.extend(sec_lines)

  lines.append("")
  lines.append(f"{d.endif()}  // {guard}")
  return "\n".join(lines).rstrip() + "\n"


def emit_cflags(cfg: Dict[str, Any], layout: Layout, enums: Dict[str, EnumSpec],
               hex_meta: Dict[str, HexMeta]) -> str:
  toks: List[str] = []
  for k in enums.keys():
    v = cfg[k]
    toks.append(f"-D{k}={v}")
    toks.append(f"-D{k}_{v}")

  for sec, keys in layout.sections:
    for k in keys:
      if not _has_public_scope(k):
        continue
      if k not in cfg:
        continue
      v = cfg[k]
      if isinstance(v, bool):
        if v:
          toks.append(f"-D{k}")
        if k.endswith("_ENABLE"):
          toks.append(f"-D{k}D={1 if v else 0}")  # X_ENABLE -> X_ENABLED mirror
      elif isinstance(v, int):
        lit = _format_int_literal("c", k, v, hex_meta)
        toks.append(f"-D{k}={lit}")
      elif isinstance(v, str):
        if v != "":
          toks.append(f"-D{k}={v}")
      else:
        toks.append(f"-D{k}={v}")
  return " ".join(toks) + "\n"


@dataclass
class _Config:
  """A config toml, loaded and checked."""
  enums: Dict[str, EnumSpec]
  builtins: Dict[str, VarSpec]
  params_tbl: Dict[str, VarSpec]
  params_set: Set[str]
  externs_set: Set[str]
  toml_defs: Dict[str, Any]
  layout: Layout
  requires: List[Tuple[str, List[str]]]
  checks: List[Check]
  part_of: Dict[str, str]


def _load_config(path: str) -> _Config:
  toml_data = _load_toml(path)
  params_tbl = _load_var_table(toml_data, "param")
  toml_defs, layout = _flatten_with_layout(toml_data)
  requires = _load_requires(toml_data)
  _validate_requires(requires, toml_defs)
  part_of = _load_part_of(toml_data)
  _validate_part_of(part_of, toml_defs)
  return _Config(enums=_load_enums(toml_data), builtins=_load_var_table(toml_data, "builtin"),
                 params_tbl=params_tbl, params_set=set(params_tbl.keys()),
                 externs_set=set(_load_var_table(toml_data, "extern").keys()),
                 toml_defs=toml_defs, layout=layout, requires=requires, checks=_load_checks(toml_data),
                 part_of=part_of)


def _load_checked_profile(c: _Config, config_path: str, name: str,
                          profiles_dir: Optional[str]) -> Optional[Profile]:
  if not name or name == "none":
    return None
  profiles_dir = profiles_dir or os.path.join(os.path.dirname(os.path.abspath(config_path)), "profiles")
  prof = load_profile(name, profiles_dir)
  validate_profile(prof, c.toml_defs, c.enums, c.params_set | set(c.builtins.keys()))
  return prof


def unknown_knobs(c: _Config, defs: List[Define]) -> List[str]:
  """The VX_CFG_* knobs these -D flags set that the config does not define.

  Only a config that defines VX_CFG_* knobs owns the namespace (VX_types.toml
  reads them as externs). A flag is read as _apply_overrides reads it: X_DISABLE
  sets X_ENABLE, <ENUM>_<value> sets <ENUM>. Read-only symbols have their own error.
  """
  knobs = {k for k in c.toml_defs if _has_public_scope(k)} | set(c.enums)
  if not any(k.startswith("VX_CFG_") for k in knobs):
    return []
  ro = c.params_set | set(c.builtins.keys()) | c.externs_set
  unknown: List[str] = []
  for d in defs:
    knob = _define_knob(d, c.enums)
    if re.fullmatch(r"VX_CFG_XLEN(_\d+)?", knob):
      continue  # the build passes XLEN, declared or not
    if knob.startswith("VX_CFG_") and knob not in knobs and knob not in ro and knob not in unknown:
      unknown.append(knob)
  return unknown


def unprefixed_knobs(c: _Config, defs: List[Define]) -> List[str]:
  """The -D names that are a VX_CFG_* knob without its prefix, such as
  DCACHE_DISABLE for VX_CFG_DCACHE_DISABLE. Nothing reads them, so the build
  would keep the knob's default."""
  knobs = {k for k in c.toml_defs if _has_public_scope(k)} | set(c.enums)
  if not any(k.startswith("VX_CFG_") for k in knobs):
    return []
  bare: List[str] = []
  for d in defs:
    if d.name.startswith("VX_CFG_") or d.name in bare:
      continue
    if _define_knob(Define(f"VX_CFG_{d.name}", d.value), c.enums) in knobs:
      bare.append(d.name)
  return bare


def valued_bool_flags(c: _Config, defs: List[Define], bools: Optional[Dict[str, bool]] = None) -> List[str]:
  """The flags that turn a boolean knob, or its X_DISABLE form, off with a
  value, each with the flag to use instead. -DX=0 defines X, which `ifdef X`
  (the RTL's and the generated header's test) reads as set, so the HDL would
  build the opposite of what is resolved here. --merge-configs rewrites them
  (_bool_define) before a flow that uses it gets here. `bools` is bool_knobs()
  with the build's profile: a knob on by default or in the profile with no
  _DISABLE form has no flag that turns it off."""
  bools = bool_knobs(c) if bools is None else bools
  bad = []
  for d in defs:
    if d.value is None or _truthy(_scalar(d.value)):
      continue
    enable = d.name[:-len("_DISABLE")] + "_ENABLE" if d.name.endswith("_DISABLE") else None
    if enable in bools:
      bad.append(f"-D{d.name}={d.value} (use -D{enable}, or drop the flag for the default)")
    elif d.name in bools and d.name.endswith("_ENABLE"):
      bad.append(f"-D{d.name}={d.value} (use -D{d.name[:-len('_ENABLE')]}_DISABLE)")
    elif d.name in bools and bools[d.name]:
      bad.append(f"-D{d.name}={d.value} ({d.name} is on by default or in the profile and has no "
                 f"_DISABLE form: no flag turns it off)")
    elif d.name in bools:
      bad.append(f"-D{d.name}={d.value} (drop the flag)")
  return bad


def _checked_overrides(c: _Config, defs: List[Define],
                       bools: Optional[Dict[str, bool]] = None) -> Dict[str, Any]:
  # Nothing reads a -D for a renamed or removed knob: the build would get the
  # default without a word.
  unknown = unknown_knobs(c, defs)
  if unknown:
    raise ValueError(f"-D for knob(s) the config does not define: {', '.join(unknown)} "
                     "(renamed or removed?)")
  bare = unprefixed_knobs(c, defs)
  if bare:
    raise ValueError(f"-D flag(s) that name a knob without its VX_CFG_ prefix: {', '.join(bare)} "
                     f"(use {', '.join('-DVX_CFG_' + n for n in bare)})")
  valued = valued_bool_flags(c, defs, bools)
  if valued:
    raise ValueError(f"-D flag(s) that `ifdef` reads the other way: {', '.join(valued)}")
  overrides, _explicit = _apply_overrides(defs, c.enums)
  # - A name declared under [[param]] / [[builtin]] / [[extern]] is a read-only symbol used only for expression evaluation.
  ro = c.params_set | set(c.builtins.keys()) | c.externs_set
  assigned = set(c.toml_defs.keys()) & ro
  if assigned:
    names = ", ".join(sorted(assigned))
    raise ValueError(
      f"Read-only symbol(s) assigned in config tables: {names}. "
      "Names declared in [[param]]/[[builtin]] must not appear as regular config keys."
    )

  illegal = set(overrides.keys()) & ro
  if illegal:
    names = ", ".join(sorted(illegal))
    raise ValueError(
      f"Illegal -D override(s) for read-only symbol(s): {names}. "
      "Remove these -D flags; [[param]]/[[builtin]] values are read-only."
    )
  return overrides


def _resolve_all(c: _Config, overrides: Dict[str, Any]) -> Tuple[Resolver, Dict[str, Any], List[str]]:
  """Every key's resolved value, in layout order then the enums; the keys that
  depend on an [[extern]] are returned unresolved, by name."""
  r = Resolver(base=c.toml_defs, overrides=overrides, enums=c.enums, builtins=c.builtins, params=c.params_tbl,
               externs=c.externs_set)
  cfg: Dict[str, Any] = {}
  deferred_keys: List[str] = []
  for k in c.layout.ordered_keys:
    try:
      cfg[k] = r.resolve(k)
    except _Deferred:
      deferred_keys.append(k)
  for k in c.enums.keys():
    if k not in cfg:
      cfg[k] = r.resolve(k)
  return r, cfg, deferred_keys


@dataclass
class ResolvedConfig:
  """What resolve_config returns: the public knobs' values, the [[part_of]]
  table, and the enum knobs (a -D<ENUM>_<value> flag sets one)."""
  values: Dict[str, Any]
  part_of: Dict[str, str]
  enums: List[str]


def resolve_config(config_path: str, cflags: str = "", xlen: Optional[int] = None,
                   profile: str = "") -> ResolvedConfig:
  """The configuration a build with these CONFIGS gets, as the -f cflags output
  resolves it: the public knobs' values (booleans as bool), the profile under
  the -D flags. Keys that depend on an [[extern]] are left out."""
  c = _load_config(config_path)
  prof = _load_checked_profile(c, config_path, profile, None)
  if prof is not None:
    cflags = merge_configs(prof, cflags, c.enums, bool_knobs(c, prof))
  if xlen is not None:
    cflags = f"{cflags} -DVX_CFG_XLEN={xlen} -DVX_CFG_XLEN_{xlen}"
  r, cfg, _deferred = _resolve_all(c, _checked_overrides(c, _parse_defines_from_cflags(cflags),
                                                        bool_knobs(c, prof)))
  _check_requires_resolved(cfg, c.requires)
  _check_rules_resolved(r, c.checks)
  return ResolvedConfig(values={k: v for k, v in cfg.items() if _has_public_scope(k)}, part_of=c.part_of,
                        enums=list(c.enums.keys()))


# -----------------------------
# Main
# -----------------------------

def main(argv: List[str]) -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--config", "-c", required=True, help="path to VX_config.toml")
  ap.add_argument("--cflags", default="", help="existing flags containing -D overrides")
  ap.add_argument("--format", "-f", choices=["cflags", "cpp", "verilog"], default="cflags")
  ap.add_argument("--output", "-o", default=None)
  ap.add_argument("--resolved", "-r", action="store_true",
                  help="Emit resolved constants for cpp/verilog (cflags is always resolved)")
  ap.add_argument("--profile", default="",
                  help="hardware profile: profiles/<name>.json next to the config, or a .json path")
  ap.add_argument("--profiles-dir", default=None, help="profile directory (default: <config dir>/profiles)")
  ap.add_argument("--xlen", type=int, default=None,
                  help="the build's XLEN; a profile that names another xlen is rejected")
  ap.add_argument("--profile-xlen", action="store_true",
                  help="print the profile's xlen (empty if it names none) and exit")
  ap.add_argument("--merge-configs", action="store_true",
                  help="print --cflags with the profile folded in (explicit -D flags win) and exit")
  args, unknown = ap.parse_known_args(argv)

  hex_meta = _scan_hex_literals(args.config)

  c = _load_config(args.config)
  enums, builtins, params_tbl = c.enums, c.builtins, c.params_tbl
  params_set, externs_set = c.params_set, c.externs_set
  toml_defs, layout, requires = c.toml_defs, c.layout, c.requires

  prof = _load_checked_profile(c, args.config, args.profile, args.profiles_dir)

  if args.profile_xlen:
    sys.stdout.write(f"{prof.xlen if prof and prof.xlen else ''}\n")
    return 0
  if prof is not None and prof.xlen is not None and args.xlen is not None and args.xlen != prof.xlen:
    raise ValueError(f"Profile '{prof.name}' models a {prof.xlen}-bit machine but this build is XLEN={args.xlen}: "
                     f"use a build{prof.xlen} tree (configure --xlen={prof.xlen})")

  if args.merge_configs:
    out = merge_configs(prof, args.cflags, enums, bool_knobs(c, prof))
    sys.stdout.write(out.strip() + "\n")
    return 0

  if prof is not None:
    if args.format == "cflags" or args.resolved:
      # Resolved outputs see the profile as the lowest-priority overrides.
      args.cflags = merge_configs(prof, args.cflags, enums)
    else:
      # Unresolved headers carry the profile as their overridable defaults.
      for k, v in prof.values.items():
        toml_defs[k] = v

  overrides = _checked_overrides(c, _parse_defines_from_cflags(args.cflags) + _parse_defines(unknown),
                                 bool_knobs(c, prof))

  resolved = True if args.format == "cflags" else args.resolved

  if resolved:
    r, cfg, deferred_keys = _resolve_all(c, overrides)
    deferred: Dict[str, ast.AST] = {}
    if deferred_keys:
      locals_ast = _build_local_asts(toml_defs)
      symbolic = externs_set | set(deferred_keys)
      for k in deferred_keys:
        deferred[k] = _fold_deferred(toml_defs[k], r, symbolic, locals_ast)

    _check_requires_resolved(cfg, requires)
    _check_rules_resolved(r, c.checks)
    if args.format == "cflags":
      out = emit_cflags(cfg, layout, enums, hex_meta)
    elif args.format == "cpp":
      out = emit_resolved_header(cfg, layout, enums, "cpp", args.output, hex_meta, deferred)
    else:
      out = emit_resolved_header(cfg, layout, enums, "verilog", args.output, hex_meta, deferred)
  else:
    if args.format == "cflags":
      raise ValueError("Internal: cflags output is always resolved")
    out = emit_unresolved_header(toml_defs, layout, enums, args.format, args.output, hex_meta, params_set,
                                 requires)

  if args.output:
    with open(args.output, "w", encoding="utf-8") as f:
      f.write(out)
  else:
    sys.stdout.write(out)
  return 0


if __name__ == "__main__":
  try:
    raise SystemExit(main(sys.argv[1:]))
  except ValueError as e:
    # A configuration error is one line for the make log, not a traceback.
    sys.stderr.write(f"gen_config.py: error: {e}\n")
    raise SystemExit(1) from None
