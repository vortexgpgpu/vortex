#!/usr/bin/env python3

# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").

"""The build stores CI shares across cells: fsim's class store, one per XLEN,
and the SimX ccache. Each is one GitHub cache entry, merged once per
default-branch run.

  pack     a cell: every file the cell wrote into the store since `--since`
           (what it compiled, and the entries it used), as a tar the merge
           job reads from the run's artifacts
  merge    the merge job: the tars of one store into the restored store, newer
           file first, then trimmed to `--max`; exits 3 when the store stays
           over it, so the job saves nothing
  entries  the merge job: delete the cache entries the save superseded, those
           of another toolchain or branch, and the legacy per-cell entries

Every tar carries its store's identity (kind, toolchain, xlen); merge skips a
tar of another identity. fsim checks every entry against the tools that read
it in any case, so a stale entry costs a rebuild, never a wrong model.

  ci/cache_store.py pack --kind fsim --store .fsim_classes --since STAMP \\
      --toolchain T --xlen 64 --out new.tar
  ci/cache_store.py merge --kind fsim --store .fsim_classes --toolchain T \\
      --xlen 64 --max 2.5G new/*/*.tar
  ci/cache_store.py entries --ref refs/heads/master --family fsim-store-Linux- \\
      --current fsim-store-Linux-T- --keep fsim-store-Linux-T-x86-64-v3-64- \\
      --drop fsim-classes-
"""

import argparse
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
    return {"kind": a.kind, "toolchain": a.toolchain, "xlen": a.xlen}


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


def merge_tar(path, store, want):
    """Extract one cell's tar into `store` if it is of the identity `want`:
    a file the store holds is replaced only by a newer one. Returns the files
    written, or None for a tar of another identity.

    An fsim hit touches only the entry's meta.json (its last use), so a tar
    that carries no other file of an entry records a use, not a build: it
    refreshes the last use of an entry the store holds and is dropped for one
    the store lacks, since a meta.json without its files is a miss that fsim
    never stores again."""
    with tarfile.open(path) as tar:
        try:
            got = json.load(tar.extractfile(MANIFEST))
        except (KeyError, ValueError):
            got = None
        if got != want:
            return None
        members = [m for m in tar.getmembers() if m.isfile() and m.name != MANIFEST]
        built = {_fsim_entry(m.name) for m in members if os.path.basename(m.name) != "meta.json"}
        written = 0
        for m in members:
            rel = os.path.normpath(m.name)
            if rel.startswith("..") or os.path.isabs(rel) or SKIP.search(rel):
                continue
            dest = os.path.join(store, rel)
            entry = _fsim_entry(rel) if want["kind"] == "fsim" else None
            if entry and os.path.basename(rel) == "meta.json" and entry not in built:
                if os.path.exists(dest) and os.lstat(dest).st_mtime < m.mtime:
                    os.utime(dest, (m.mtime, m.mtime))
                    written += 1
                continue
            if os.path.exists(dest) and os.lstat(dest).st_mtime >= m.mtime:
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with tar.extractfile(m) as src, open(dest + ".merge", "wb") as dst:
                dst.write(src.read())
            os.utime(dest + ".merge", (m.mtime, m.mtime))
            os.replace(dest + ".merge", dest)
            written += 1
        return written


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
    merged = 0
    for path in a.tars:
        n = merge_tar(path, a.store, want)
        if n is None:
            print("::warning::%s: not a %s store of %s/%s; skipped" % (path, a.kind, a.toolchain, a.xlen))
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


def select(entries, ref, family, current, keep, drop):
    """The cache entries to delete, each with its reason, from GitHub's list
    (id, key, ref, created_at)."""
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
            doomed.append((e, "another toolchain"))
        elif k.startswith(keep):
            if newest is None or (e["created_at"], e["id"]) > (newest["created_at"], newest["id"]):
                if newest is not None:
                    doomed.append((newest, "superseded"))
                newest = e
            else:
                doomed.append((e, "superseded"))
    return doomed


def gh(*args):
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def entries(a):
    try:
        out = gh("api", "--paginate", "repos/%s/actions/caches?per_page=100" % a.repo,
                 "--jq", ".actions_caches[]")
    except subprocess.CalledProcessError as exc:
        print("::warning::could not list the cache entries: %s" % exc.stderr.strip())
        return 0
    listed = [json.loads(line) for line in out.splitlines() if line.strip()]
    for e, why in select(listed, a.ref, a.family, a.current, a.keep, a.drop):
        print("delete %s (%d MB, %s): %s" % (e["key"], e["size_in_bytes"] >> 20, e["ref"], why))
        if a.dry_run:
            continue
        try:
            gh("api", "-X", "DELETE", "repos/%s/actions/caches/%d" % (a.repo, e["id"]))
        except subprocess.CalledProcessError as exc:
            print("::warning::could not delete %s: %s" % (e["key"], exc.stderr.strip()))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pack", "merge"):
        p = sub.add_parser(name)
        p.add_argument("--kind", choices=["fsim", "ccache"], required=True)
        p.add_argument("--store", required=True)
        p.add_argument("--toolchain", required=True)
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
    p.add_argument("--current", required=True, help="the family on this toolchain")
    p.add_argument("--keep", required=True, help="the store's key prefix: its newest entry stays")
    p.add_argument("--drop", action="append", default=[], help="a legacy key prefix to delete")
    p.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "vortexgpgpu/vortex"))
    p.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    return {"pack": pack, "merge": merge, "entries": entries}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
