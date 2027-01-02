#!/usr/bin/env python3

# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").

"""The build stores CI shares across cells: fsim's class store, one per XLEN,
and the SimX ccache. Each is one GitHub cache entry, merged once per
default-branch run.

  tools-id the setup job: the digest of the files of an install (fsim's,
           tools/foldsim), which the fsim store is keyed on. A toolchain
           release that leaves fsim's files as they were keeps the store

  pack     a cell: every file the cell wrote into the store since `--since`
           (what it compiled, and the entries it used), as a tar the merge
           job reads from the run's artifacts
  merge    the merge job: the tars of one store into the restored store, newer
           file first, then trimmed to `--max`; exits 3 when the store stays
           over it, so the job saves nothing
  entries  the merge job: delete the cache entries the save superseded, those
           of other tools or another branch, and the legacy per-cell entries
  prune    the merge job, once per run: delete the toolchain and Beacon
           reference entries nothing can restore any more (see stale())
  plan-builds
           the setup job: "warm" when every fsim store the cells will restore
           was saved at a commit whose RTL inputs are HEAD's, else "cold"
           (testcase.PLAN_BUILDS): a changed module compiles its classes anew

Every tar carries its store's identity (kind, tools, xlen); merge skips a tar
of another identity. fsim checks every entry against the tools that read it in
any case, so a stale entry costs a rebuild, never a wrong model. ccache keys
an object on its compiler and the contents of what it read, so its store has
no tools identity (blank).

  ci/cache_store.py tools-id tools/foldsim
  ci/cache_store.py pack --kind fsim --store .fsim_classes --since STAMP \\
      --tools T --xlen 64 --out new.tar
  ci/cache_store.py merge --kind fsim --store .fsim_classes --tools T \\
      --xlen 64 --max 2.5G new/*/*.tar
  ci/cache_store.py entries --ref refs/heads/master --family fsim-store-Linux- \\
      --current fsim-store-Linux-T- --keep fsim-store-Linux-T-x86-64-v3-64- \\
      --tag=-x86-64-v3-64- --drop fsim-classes-
  ci/cache_store.py plan-builds --head SHA --key K32 --key K64
"""

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile

MANIFEST = ".cache_store.json"
# Files a store writes for itself while it runs; never shared.
SKIP = re.compile(r"(^|/)(lock|tmp|[^/]*\.lock|[^/]*\.tmp[^/]*)(/|$)")


def parse_size(text):
    units = {"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([KMG]?)", text.strip().upper())
    if not m:
        raise argparse.ArgumentTypeError("not a size: %r" % text)
    return int(float(m.group(1)) * units[m.group(2)])


def identity(a):
    return {"kind": a.kind, "tools": a.tools, "xlen": a.xlen}


def tools_id(a):
    """The first 16 hex digits of a digest over every file of `a.dir`: its
    path, and its contents (a link: its target). Python's byte-code caches are
    left out: the interpreter writes them where the install runs. An install
    that is not there, or holds no file, has no identity: exit 1."""
    h = hashlib.sha256()
    found = 0
    for root, dirs, files in os.walk(a.dir):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for f in sorted(files):
            path = os.path.join(root, f)
            h.update(os.path.relpath(path, a.dir).encode() + b"\0")
            if os.path.islink(path):
                h.update(b"link:" + os.readlink(path).encode())
            else:
                with open(path, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(chunk)
            h.update(b"\0")
            found += 1
    if not found:
        print("::error::%s: no install to identify" % a.dir, file=sys.stderr)
        return 1
    print(h.hexdigest()[:16])
    return 0


def store_size(store):
    total = 0
    for root, _, files in os.walk(store):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def changed_files(store, since):
    """The store's files modified after `since` (seconds since the epoch)."""
    found = []
    for root, _, files in os.walk(store):
        for f in files:
            path = os.path.join(root, f)
            rel = os.path.relpath(path, store)
            if SKIP.search(rel) or rel == MANIFEST:
                continue
            try:
                if os.lstat(path).st_mtime > since:
                    found.append(rel)
            except OSError:
                pass
    return sorted(found)


def pack(a):
    since = os.stat(a.since).st_mtime
    files = changed_files(a.store, since) if os.path.isdir(a.store) else []
    if not files:
        print("%s store: nothing new since the restore" % a.kind)
        return 0
    with tarfile.open(a.out, "w") as tar:
        blob = json.dumps(identity(a)).encode()
        info = tarfile.TarInfo(MANIFEST)
        info.size = len(blob)
        tar.addfile(info, io.BytesIO(blob))
        for rel in files:
            tar.add(os.path.join(a.store, rel), arcname=rel, recursive=False)
    print("%s store: %d files, %d MB new since the restore"
          % (a.kind, len(files), os.path.getsize(a.out) >> 20))
    return 0


def _fsim_entry(rel):
    """The fsim entry directory (o/<kk>/<key>) a store path lies in, or None."""
    parts = os.path.normpath(rel).split(os.sep)
    return "/".join(parts[:3]) if len(parts) > 3 and parts[0] == "o" else None


def _read(tar, want):
    """A tar's files of identity `want`, as (files, entries): the files outside
    an fsim entry, [(rel, member)], and each entry's, {entry: {rel: member}};
    None for a tar of another identity."""
    try:
        got = json.load(tar.extractfile(MANIFEST))
    except (KeyError, ValueError):
        got = None
    if got != want:
        return None
    files, entries = [], {}
    for m in tar.getmembers():
        if not m.isfile() or m.name == MANIFEST:
            continue
        rel = os.path.normpath(m.name)
        if rel.startswith("..") or os.path.isabs(rel) or SKIP.search(rel):
            continue
        entry = _fsim_entry(rel) if want["kind"] == "fsim" else None
        if entry:
            entries.setdefault(entry, {})[rel] = m
        else:
            files.append((rel, m))
    return files, entries


def _built(entry, members):
    """The entry's meta.json member if `members` hold a build of it (its
    meta.json and its files), else None."""
    meta = members.get(os.path.join(entry, "meta.json"))
    return meta if meta is not None and len(members) > 1 else None


def entry_owners(paths, want):
    """{entry: tar path}: of the tars that carry a build of an fsim entry, the
    one whose copy the merge writes: the newest meta.json, then the last path."""
    best = {}
    for path in paths:
        with tarfile.open(path) as tar:
            read = _read(tar, want)
        for entry, members in (read[1] if read else {}).items():
            meta = _built(entry, members)
            if meta is not None:
                best[entry] = max(best.get(entry, (meta.mtime, path)), (meta.mtime, path))
    return {entry: path for entry, (_, path) in best.items()}


def merge_tar(path, store, want, owners=None):
    """Extract one cell's tar into `store` if it is of the identity `want`.
    Returns the files written, or None for a tar of another identity.

    A file the store holds is replaced only by a newer one, except inside an
    fsim entry (o/<kk>/<key>/), which is taken whole from one build or not at
    all: its objects carry the unit index its build gave it, which its
    meta.json records, and two cells that built one key may differ in it, so
    files of two builds in one entry break the rename on fetch. An entry the
    store lacks is written from the tar `owners` names for it (entry_owners;
    this tar when None). One the store holds keeps its files, and a newer
    meta.json (a hit, or another build) only refreshes its last use. A
    meta.json without its files is dropped: fsim misses on it and never stores
    that entry again."""
    with tarfile.open(path) as tar:
        read = _read(tar, want)
        if read is None:
            return None
        files, entries = read
        written = 0
        for rel, m in files:
            dest = os.path.join(store, rel)
            if os.path.exists(dest) and os.lstat(dest).st_mtime >= m.mtime:
                continue
            _extract(tar, m, dest)
            written += 1
        for entry, members in entries.items():
            meta = os.path.join(entry, "meta.json")
            dest = os.path.join(store, meta)
            if os.path.exists(dest):
                if meta in members and os.lstat(dest).st_mtime < members[meta].mtime:
                    os.utime(dest, (members[meta].mtime, members[meta].mtime))
                    written += 1
                continue
            if _built(entry, members) is None or (owners is not None and owners.get(entry) != path):
                continue
            for rel, m in sorted(members.items(), key=lambda kv: kv[0] == meta):
                _extract(tar, m, os.path.join(store, rel))
                written += 1
        return written


def _extract(tar, m, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with tar.extractfile(m) as src, open(dest + ".merge", "wb") as dst:
        dst.write(src.read())
    os.utime(dest + ".merge", (m.mtime, m.mtime))
    os.replace(dest + ".merge", dest)


def trim(kind, store, limit):
    """Trim `store` to `limit` bytes with the tool that owns its layout: fsim
    least recently used first, by size alone; ccache by its own cleanup."""
    if kind == "fsim":
        if not os.path.isdir(os.path.join(store, "o")):
            return 0                       # no entry yet: nothing to trim
        fsim = os.path.join(os.environ.get("TOOLDIR", "tools"), "foldsim", "bin", "fsim")
        cmd = [fsim, "cache", "prune", store, "--max", "%dM" % (limit >> 20)]
    else:
        cmd = ["ccache", "--dir", store, "--max-size", "%dM" % (limit >> 20), "--cleanup"]
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def merge(a):
    os.makedirs(a.store, exist_ok=True)
    want = identity(a)
    owners = entry_owners(a.tars, want)
    merged = 0
    for path in a.tars:
        n = merge_tar(path, a.store, want, owners)
        if n is None:
            print("::warning::%s: not a %s store of %s/%s; skipped" % (path, a.kind, a.tools, a.xlen))
        else:
            merged += n
    print("%s store: %d files merged from %d tars" % (a.kind, merged, len(a.tars)))
    if trim(a.kind, a.store, a.max) != 0:
        print("::error::the %s store could not be trimmed; nothing is saved" % a.kind)
        return 3
    size = store_size(a.store)
    print("%s store: %d MB (limit %d MB)" % (a.kind, size >> 20, a.max >> 20))
    # The tools size their stores by entries; files beside them (aliases,
    # stamps) may add a few percent.
    if size > a.max * 1.1:
        print("::error::the %s store is over its limit after the trim; nothing is saved" % a.kind)
        return 3
    if a.output:
        with open(a.output, "a") as fh:
            fh.write("save=%s\n" % ("true" if merged else ""))
    return 0


def select(entries, ref, family, current, keep, drop, tag=""):
    """The cache entries to delete, each with its reason, from GitHub's list
    (id, key, ref, created_at). An entry of other tools goes only if its key
    holds `tag`, the store's own part of the family (an fsim store's XLEN):
    another store's leg may still have to restore it as its base."""
    doomed, newest = [], None
    for e in entries:
        k = e["key"]
        if any(k.startswith(d) for d in drop):
            doomed.append((e, "legacy"))
        elif not k.startswith(family):
            continue
        elif e["ref"] != ref:
            doomed.append((e, "not on " + ref))
        elif not k.startswith(current):
            if tag in k:
                doomed.append((e, "other tools"))
        elif k.startswith(keep):
            if newest is None or (e["created_at"], e["id"]) > (newest["created_at"], newest["id"]):
                if newest is not None:
                    doomed.append((newest, "superseded"))
                newest = e
            else:
                doomed.append((e, "superseded"))
    return doomed


# The families prune keeps clean. The build stores are entries' (above).
TOOLCHAIN = "Linux-toolchain-"
BEACON_REF = "beacon-ref-"
PULL_REF = re.compile(r"refs/pull/(\d+)/merge$")


def stale(entries, ref, toolchain, open_pulls, pinned=""):
    """The toolchain and Beacon reference entries no run can use any more,
    each with its reason, from GitHub's list (id, key, ref):
      - a toolchain on `ref` (the default branch) of another release than
        `toolchain`, the current key prefix, once `ref` holds the current one:
        no run of `ref` names it again, and a pull request's run checks out
        its merge into `ref`;
      - an entry of another branch that `ref` holds under the same key: every
        branch restores `ref`'s;
      - an entry of a pull request that is no longer open (`open_pulls`).
    Another branch's own entries otherwise stay: a pull request bringing a new
    toolchain restores its own until it merges. The toolchain `ref`'s head pins
    (`pinned`, a key prefix) stays whatever `toolchain` says: a run of an
    older commit still names the release the head replaced."""
    on_ref = {e["key"] for e in entries if e["ref"] == ref}
    released = any(k.startswith(toolchain) for k in on_ref)
    doomed = []
    for e in entries:
        k = e["key"]
        if not k.startswith((TOOLCHAIN, BEACON_REF)):
            continue
        pull = PULL_REF.match(e["ref"])
        if e["ref"] == ref:
            if pinned and k.startswith(pinned):
                continue
            if released and k.startswith(TOOLCHAIN) and not k.startswith(toolchain):
                doomed.append((e, "another toolchain"))
        elif k in on_ref:
            doomed.append((e, "held by " + ref))
        elif pull and int(pull.group(1)) not in open_pulls:
            doomed.append((e, "pull request closed"))
    return doomed


def gh(*args):
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def listed(a):
    """The repository's cache entries, or None when GitHub does not list them."""
    try:
        out = gh("api", "--paginate", "repos/%s/actions/caches?per_page=100" % a.repo,
                 "--jq", ".actions_caches[]")
    except subprocess.CalledProcessError as exc:
        print("::warning::could not list the cache entries: %s" % exc.stderr.strip())
        return None
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def delete(a, doomed):
    for e, why in doomed:
        print("delete %s (%d MB, %s): %s" % (e["key"], e["size_in_bytes"] >> 20, e["ref"], why))
        if a.dry_run:
            continue
        try:
            gh("api", "-X", "DELETE", "repos/%s/actions/caches/%d" % (a.repo, e["id"]))
        except subprocess.CalledProcessError as exc:
            print("::warning::could not delete %s: %s" % (e["key"], exc.stderr.strip()))
    return 0


def entries(a):
    got = listed(a)
    return delete(a, select(got, a.ref, a.family, a.current, a.keep, a.drop, a.tag)) if got is not None else 0


def head_pin(repo, ref):
    """(sha, toolchain key prefix) of `ref`'s head, the prefix from the VERSION
    it checks in (TOOLCHAIN_REV), or None when GitHub cannot tell."""
    try:
        branch = ref[len("refs/heads/"):] if ref.startswith("refs/heads/") else ref
        sha = gh("api", "repos/%s/commits/%s" % (repo, branch), "--jq", ".sha").strip()
        version = gh("api", "-H", "Accept: application/vnd.github.raw",
                     "repos/%s/contents/VERSION?ref=%s" % (repo, sha))
    except subprocess.CalledProcessError as exc:
        print("::warning::could not read the head of %s: %s" % (ref, exc.stderr.strip()))
        return None
    rev = re.search(r"^TOOLCHAIN_REV=(\S+)", version, re.M)
    if not sha or not rev:
        print("::warning::no TOOLCHAIN_REV in the VERSION of %s at %s" % (ref, sha))
        return None
    return sha, "%s%s-" % (TOOLCHAIN, rev.group(1))


def prune(a):
    # Only the run of the ref's head prunes: a run of an older commit names the
    # toolchain the head replaced, and would delete the head's as "another".
    pin = head_pin(a.repo, a.ref)
    if pin is None:
        return 0
    if pin[0] != a.head:
        print("prune skipped: %s is at %s, not this run's %s" % (a.ref, pin[0][:12], a.head[:12]))
        return 0
    got = listed(a)
    if got is None:
        return 0
    try:
        out = gh("api", "--paginate", "repos/%s/pulls?state=open&per_page=100" % a.repo, "--jq", ".[].number")
    except subprocess.CalledProcessError as exc:
        print("::warning::could not list the open pull requests: %s" % exc.stderr.strip())
        return 0
    return delete(a, stale(got, a.ref, a.toolchain, {int(n) for n in out.split()}, pin[1]))


# What fsim compiles a sim's classes from: the RTL, the configuration that
# generates its headers, and the profiles that set a build's defines.
RTL_INPUTS = ("hw/", "VX_config.toml", "VX_types.toml", "profiles/")
# GitHub's compare lists at most this many files.
COMPARE_FILES_MAX = 300


def store_commit(repo, key):
    """The commit of the run that saved the store entry `key` (its key ends
    in -<run id>-<attempt>), or None."""
    m = re.search(r"-(\d+)-\d+$", key)
    if not m:
        return None
    try:
        return json.loads(gh("api", "repos/%s/actions/runs/%s" % (repo, m.group(1))))["head_sha"]
    except (subprocess.CalledProcessError, ValueError, KeyError):
        return None


def rtl_changed(repo, base, head):
    """Whether an RTL input differs between `base` and `head`; True when the
    comparison cannot tell: `head` not ahead of `base`, a file list GitHub
    cut short, or no answer."""
    if base == head:
        return False
    try:
        cmp = json.loads(gh("api", "repos/%s/compare/%s...%s" % (repo, base, head)))
    except (subprocess.CalledProcessError, ValueError):
        return True
    files = [f.get("filename", "") for f in cmp.get("files", [])]
    if cmp.get("status") not in ("ahead", "identical") or len(files) >= COMPARE_FILES_MAX:
        return True
    return any(f.startswith(RTL_INPUTS) for f in files)


def plan_builds(a):
    """Print warm or cold: cold when a store is missing, the commit that
    saved it cannot be resolved, or an RTL input changed since."""
    why = None
    for key in a.key:
        base = store_commit(a.repo, key) if key else None
        if not key:
            why = "no fsim store on these tools"
        elif not base:
            why = "the commit that saved %s is unknown" % key
        elif rtl_changed(a.repo, base, a.head):
            why = "RTL changed since %s (%s)" % (key, base[:9])
        if why:
            break
    print("cold" if why else "warm")
    print("sim builds: %s" % ("cold: " + why if why else "warm: " + ", ".join(a.key)), file=sys.stderr)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pack", "merge"):
        p = sub.add_parser(name)
        p.add_argument("--kind", choices=["fsim", "ccache"], required=True)
        p.add_argument("--store", required=True)
        p.add_argument("--tools", default="", help="fsim: the tools-id of tools/foldsim; blank for ccache")
        p.add_argument("--xlen", default="", help="fsim: the XLEN of the store; blank for ccache")
    p = sub.choices["pack"]
    p.add_argument("--since", required=True, help="a file stamped after the restore")
    p.add_argument("--out", required=True)
    p = sub.choices["merge"]
    p.add_argument("--max", type=parse_size, required=True)
    p.add_argument("--output", default=os.environ.get("GITHUB_OUTPUT"),
                   help="where save=true goes when anything was merged")
    p.add_argument("tars", nargs="*")
    p = sub.add_parser("entries")
    p.add_argument("--ref", required=True)
    p.add_argument("--family", required=True, help="the store's key family, e.g. fsim-store-Linux-")
    p.add_argument("--current", required=True, help="the family on these tools")
    p.add_argument("--keep", required=True, help="the store's key prefix: its newest entry stays")
    p.add_argument("--drop", action="append", default=[], help="a legacy key prefix to delete")
    p.add_argument("--tag", default="",
                   help="the store's own part of its keys (fsim: -x86-64-v3-<xlen>-): an entry of other "
                        "tools without it is another store's, left for that store's leg")
    p.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "vortexgpgpu/vortex"))
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("prune")
    p.add_argument("--ref", required=True, help="the default branch, e.g. refs/heads/master")
    p.add_argument("--toolchain", required=True, help="the current toolchain's key prefix, e.g. Linux-toolchain-v3.0.15-<sha>-")
    p.add_argument("--head", required=True, help="the commit the run tests (GITHUB_SHA)")
    p.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "vortexgpgpu/vortex"))
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("tools-id")
    p.add_argument("dir", help="the install, e.g. tools/foldsim")
    p = sub.add_parser("plan-builds")
    p.add_argument("--head", required=True, help="the commit the run tests")
    p.add_argument("--key", action="append", default=[],
                   help="the fsim store entry a cell will restore, one per XLEN; blank for none")
    p.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "vortexgpgpu/vortex"))
    a = ap.parse_args(argv)
    if a.cmd in ("pack", "merge") and a.kind == "fsim" and not a.tools:
        ap.error("an fsim store needs --tools")
    return {"pack": pack, "merge": merge, "entries": entries, "prune": prune, "tools-id": tools_id,
            "plan-builds": plan_builds}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
