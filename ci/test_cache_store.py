#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""ci/cache_store.py: what a cell packs, what the merge job keeps and saves,
and which cache entries it deletes.

  python3 -m pytest -p no:xdist ci/test_cache_store.py
"""

import io
import json
import os
import sys
import tarfile
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cache_store as cs  # noqa: E402

TC = "v3-abc"


def write(root, rel, data, mtime=None):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(data)
    if mtime is not None:
        os.utime(path, (mtime, mtime))


def run_pack(tmp_path, store, since, out, tools=TC, xlen="64"):
    return cs.main(["pack", "--kind", "fsim", "--store", str(store), "--since", str(since),
                    "--tools", tools, "--xlen", xlen, "--out", str(out)])


def run_merge(tmp_path, store, tars, limit="1M", tools=TC, xlen="64"):
    out = tmp_path / "gh_output"
    rc = cs.main(["merge", "--kind", "fsim", "--store", str(store), "--tools", tools,
                  "--xlen", xlen, "--max", limit, "--output", str(out)] + [str(t) for t in tars])
    return rc, out.read_text() if out.exists() else ""


@pytest.fixture
def no_trim(monkeypatch):
    monkeypatch.setattr(cs, "trim", lambda kind, store, limit: 0)


def test_a_cell_packs_only_what_it_wrote(tmp_path):
    store = tmp_path / "s"
    old = time.time() - 3600
    write(store, "o/00/aa/m.o", "restored", old)
    write(store, "lock", "", None)
    stamp = tmp_path / "stamp"
    stamp.write_text("")
    os.utime(stamp, (old + 10, old + 10))
    write(store, "o/01/bb/m.o", "compiled")
    write(store, "o/00/aa/meta.json", "used")
    run_pack(tmp_path, store, stamp, tmp_path / "new.tar")
    with tarfile.open(tmp_path / "new.tar") as tar:
        names = sorted(tar.getnames())
    assert names == [cs.MANIFEST, "o/00/aa/meta.json", "o/01/bb/m.o"]


def test_merge_unites_the_cells_and_saves(tmp_path, no_trim):
    store = tmp_path / "merged"
    tars = []
    for k, rel in enumerate(["o/01/bb/m.o", "o/02/cc/m.o"]):
        cell = tmp_path / ("cell%d" % k)
        stamp = tmp_path / ("stamp%d" % k)
        stamp.write_text("")
        os.utime(stamp, (time.time() - 60, time.time() - 60))
        write(cell, rel, "class %d" % k)
        write(cell, os.path.join(os.path.dirname(rel), "meta.json"), "{}")
        run_pack(tmp_path, cell, stamp, tmp_path / ("c%d.tar" % k))
        tars.append(tmp_path / ("c%d.tar" % k))
    rc, out = run_merge(tmp_path, store, tars)
    assert rc == 0 and out == "save=true\n"
    assert (store / "o/01/bb/m.o").read_text() == "class 0"
    assert (store / "o/02/cc/m.o").read_text() == "class 1"


def tar_of(tmp_path, name, files, ident):
    path = tmp_path / name
    with tarfile.open(path, "w") as tar:
        blob = json.dumps(ident).encode()
        info = tarfile.TarInfo(cs.MANIFEST)
        info.size = len(blob)
        tar.addfile(info, io.BytesIO(blob))
        for rel, (data, mtime) in files.items():
            info = tarfile.TarInfo(rel)
            info.size, info.mtime = len(data), mtime
            tar.addfile(info, io.BytesIO(data.encode()))
    return path


def test_a_store_of_other_tools_is_not_merged(tmp_path, no_trim):
    store = tmp_path / "merged"
    bad = tar_of(tmp_path, "old.tar", {"o/01/bb/m.o": ("stale", time.time())},
                 {"kind": "fsim", "tools": "v3-old", "xlen": "64"})
    other_xlen = tar_of(tmp_path, "x32.tar", {"o/02/cc/m.o": ("rv32", time.time())},
                        {"kind": "fsim", "tools": TC, "xlen": "32"})
    rc, out = run_merge(tmp_path, store, [bad, other_xlen])
    assert rc == 0 and out == "save=\n"
    assert not (store / "o").exists()


def test_a_tar_without_its_identity_is_not_merged(tmp_path, no_trim):
    path = tmp_path / "bare.tar"
    with tarfile.open(path, "w") as tar:
        info = tarfile.TarInfo("o/01/bb/m.o")
        tar.addfile(info, io.BytesIO(b""))
    rc, out = run_merge(tmp_path, tmp_path / "merged", [path])
    assert out == "save=\n"


def test_an_older_file_does_not_replace_a_newer_one(tmp_path, no_trim):
    store = tmp_path / "merged"
    now = time.time()
    write(store, "a/00/aa", "newer", now)
    ident = {"kind": "fsim", "tools": TC, "xlen": "64"}
    old = tar_of(tmp_path, "old.tar", {"a/00/aa": ("older", now - 100)}, ident)
    run_merge(tmp_path, store, [old])
    assert (store / "a/00/aa").read_text() == "newer"
    new = tar_of(tmp_path, "new.tar", {"a/00/aa": ("newest", now + 100)}, ident)
    run_merge(tmp_path, store, [new])
    assert (store / "a/00/aa").read_text() == "newest"


FSIM = {"kind": "fsim", "tools": TC, "xlen": "64"}


def test_a_use_of_an_entry_the_store_lacks_leaves_no_orphan(tmp_path, no_trim):
    # A cell's hit touches only the entry's meta.json, so its tar carries that
    # file alone; written into a store without the entry, it makes a meta.json
    # without files: every later fetch misses and fsim never stores it again.
    store = tmp_path / "merged"
    write(store, "o/00/aa/meta.json", "{}", time.time() - 100)
    write(store, "o/00/aa/m.o", "class", time.time() - 100)
    used = tar_of(tmp_path, "used.tar", {"o/01/bb/meta.json": ("{}", time.time())}, FSIM)
    rc, _ = run_merge(tmp_path, store, [used])
    assert rc == 0
    assert not (store / "o/01/bb").exists()


def test_a_use_of_an_entry_the_store_holds_refreshes_its_last_use(tmp_path, no_trim):
    store = tmp_path / "merged"
    write(store, "o/00/aa/meta.json", '{"seconds": 1}', time.time() - 100)
    write(store, "o/00/aa/m.o", "class", time.time() - 100)
    now = int(time.time())
    used = tar_of(tmp_path, "used.tar", {"o/00/aa/meta.json": ('{"seconds": 2}', now)}, FSIM)
    rc, out = run_merge(tmp_path, store, [used])
    assert rc == 0 and out == "save=true\n"
    assert (store / "o/00/aa/meta.json").read_text() == '{"seconds": 1}'
    assert int(os.path.getmtime(store / "o/00/aa/meta.json")) == now


def test_two_builds_of_one_entry_are_never_mixed(tmp_path, no_trim):
    # Two cells built entry dd with their own unit index, which its objects'
    # symbols and its meta.json carry: newest-file-wins would pair one cell's
    # meta.json with the other's object, and the rename on fetch then misses.
    t = int(time.time())
    a = tar_of(tmp_path, "a.tar", {"o/03/dd/meta.json": ('{"k": 3}', t + 1),
                                   "o/03/dd/m.o": ("fscpu_b3", t + 3)}, FSIM)
    b = tar_of(tmp_path, "b.tar", {"o/03/dd/meta.json": ('{"k": 9}', t + 2),
                                   "o/03/dd/m.o": ("fscpu_b9", t + 1)}, FSIM)
    for order in ([a, b], [b, a]):
        store = tmp_path / ("merged%d" % (order[0] == b))
        rc, _ = run_merge(tmp_path, store, order)
        assert rc == 0
        # the copy with the newest meta.json, whatever the tar order
        pair = ((store / "o/03/dd/meta.json").read_text(), (store / "o/03/dd/m.o").read_text())
        assert pair == ('{"k": 9}', "fscpu_b9")


def test_an_entry_the_store_holds_keeps_its_files(tmp_path, no_trim):
    store = tmp_path / "merged"
    t = int(time.time())
    write(store, "o/03/dd/meta.json", '{"k": 3}', t - 100)
    write(store, "o/03/dd/m.o", "fscpu_b3", t - 100)
    b = tar_of(tmp_path, "b.tar", {"o/03/dd/meta.json": ('{"k": 9}', t),
                                   "o/03/dd/m.o": ("fscpu_b9", t)}, FSIM)
    rc, out = run_merge(tmp_path, store, [b])
    assert rc == 0 and out == "save=true\n"
    assert (store / "o/03/dd/meta.json").read_text() == '{"k": 3}'
    assert (store / "o/03/dd/m.o").read_text() == "fscpu_b3"
    assert int(os.path.getmtime(store / "o/03/dd/meta.json")) == t


def test_a_built_entry_is_written_whole(tmp_path, no_trim):
    store = tmp_path / "merged"
    now = time.time()
    built = tar_of(tmp_path, "built.tar", {"o/02/cc/meta.json": ("{}", now),
                                           "o/02/cc/mt/m.o": ("class", now)}, FSIM)
    rc, _ = run_merge(tmp_path, store, [built])
    assert rc == 0
    assert (store / "o/02/cc/meta.json").read_text() == "{}"
    assert (store / "o/02/cc/mt/m.o").read_text() == "class"


def test_a_path_out_of_the_store_is_not_written(tmp_path, no_trim):
    ident = {"kind": "fsim", "tools": TC, "xlen": "64"}
    evil = tar_of(tmp_path, "evil.tar", {"../outside": ("x", time.time())}, ident)
    run_merge(tmp_path, tmp_path / "merged", [evil])
    assert not (tmp_path / "outside").exists()


def test_an_oversized_store_is_not_saved(tmp_path, no_trim):
    # the trim left the store over its limit: the job must save nothing
    store = tmp_path / "merged"
    write(store, "o/00/aa/m.o", "x" * (2 << 20), time.time() - 100)
    ident = {"kind": "fsim", "tools": TC, "xlen": "64"}
    new = tar_of(tmp_path, "new.tar", {"o/01/bb/m.o": ("class", time.time())}, ident)
    rc, out = run_merge(tmp_path, store, [new], limit="1M")
    assert rc == 3 and "save=true" not in out


def test_a_failed_trim_saves_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(cs, "trim", lambda kind, store, limit: 1)
    ident = {"kind": "fsim", "tools": TC, "xlen": "64"}
    new = tar_of(tmp_path, "new.tar", {"o/01/bb/m.o": ("class", time.time())}, ident)
    rc, out = run_merge(tmp_path, tmp_path / "merged", [new])
    assert rc == 3 and "save=true" not in out


def test_sizes_parse():
    assert cs.parse_size("2.5G") == int(2.5 * (1 << 30))
    assert cs.parse_size("512m") == 512 << 20


MASTER = "refs/heads/master"
FAM = "fsim-store-Linux-"
CUR = FAM + TC + "-"
KEEP = CUR + "x86-64-v3-64-"


def entry(i, key, ref=MASTER):
    return {"id": i, "key": key, "ref": ref, "size_in_bytes": 1 << 20,
            "created_at": "2026-12-28T%02d:00:00Z" % i}


def doomed(entries):
    return {e["id"]: why for e, why in cs.select(entries, MASTER, FAM, CUR, KEEP, ["fsim-classes-"])}


def test_the_newest_store_stays_and_the_rest_goes():
    got = doomed([entry(1, KEEP + "100-1"), entry(3, KEEP + "102-1"), entry(2, KEEP + "101-1"),
                  entry(4, CUR + "x86-64-v3-32-102-1"),
                  entry(5, FAM + "v3-old-x86-64-v3-64-90-1"),
                  entry(6, KEEP + "103-1", ref="refs/pull/9/merge"),
                  entry(7, "fsim-classes-Linux-" + TC + "-x86-64-v3-isa-rtlsim-64-100-1"),
                  entry(8, "Linux-toolchain-" + TC + "-lite")])
    assert got == {1: "superseded", 2: "superseded", 5: "other tools",
                   6: "not on " + MASTER, 7: "legacy"}


# Run 52655911876's stores legs: the x64 leg saved first and deleted the
# release-keyed x32 store the x32 leg, started later, had to restore.
BEFORE_SAVE = [entry(1, FAM + "v3.0.15-a640-x86-64-v3-64-52612202416-1"),
               entry(2, FAM + "v3.0.15-a640-x86-64-v3-32-52612202416-1"),
               entry(3, KEEP + "52655911876-1")]


def test_a_leg_leaves_the_other_xlens_base():
    got = {e["id"]: why for e, why in cs.select(BEFORE_SAVE, MASTER, FAM, CUR, KEEP, [], "-x86-64-v3-64-")}
    assert got == {1: "other tools"}


def test_a_leg_without_its_tag_deletes_the_other_xlens_base():
    # must-fail: without the tag the x64 leg takes the x32 base as well
    got = {e["id"] for e, _ in cs.select(BEFORE_SAVE, MASTER, FAM, CUR, KEEP, [])}
    assert 2 in got


def _workflow_entries_argv(env):
    """The store merge's `cache_store.py entries` command line, as bash
    expands it under `env`."""
    import shlex
    import yaml
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".github", "actions",
                        "merge-store", "action.yml")
    with open(path) as fh:
        steps = yaml.safe_load(fh)["runs"]["steps"]
    run = next(s["run"] for s in steps if "cache_store.py entries" in s.get("run", ""))
    line = run.replace("\\\n", " ").split("cache_store.py", 1)[1]
    for k, v in env.items():
        line = line.replace("$" + k, v)
    return shlex.split(line)


def test_the_workflow_passes_a_leg_its_tag(monkeypatch):
    """The fsim tag starts with a dash: passed as a separate word, argparse
    reads it as an option and the step fails before it deletes anything."""
    seen = {}
    monkeypatch.setattr(cs, "listed", lambda a: BEFORE_SAVE)
    monkeypatch.setattr(cs, "delete", lambda a, picked: seen.setdefault("ids", {e["id"] for e, _ in picked}) and 0)
    argv = _workflow_entries_argv({"REF": MASTER, "FAMILY": FAM, "CURRENT": CUR, "PREFIX": KEEP,
                                   "TAG": "-x86-64-v3-64-"})
    cs.main(argv + ["--dry-run"])
    assert seen["ids"] == {1}


def test_must_fail_a_dash_tag_as_its_own_word():
    with pytest.raises(SystemExit):
        cs.main(["entries", "--ref", MASTER, "--family", FAM, "--current", CUR, "--keep", KEEP,
                 "--tag", "-x86-64-v3-64-", "--dry-run"])


def test_the_tools_id_follows_the_files_alone(tmp_path, capsys):
    def tid(d):
        assert cs.main(["tools-id", str(d)]) == 0
        return capsys.readouterr().out.strip()
    a, b = tmp_path / "a" / "foldsim", tmp_path / "b" / "foldsim"
    for d in (a, b):
        write(d, "bin/fsim", "fsim 1")
        write(d, "libexec/foldsim_cpu/llc", "llc 20")
    write(b, "bin/__pycache__/fsim_ports.cpython-312.pyc", "byte code")
    os.utime(b / "bin/fsim", (1, 1))
    assert tid(a) == tid(b) and len(tid(a)) == 16
    write(b, "libexec/foldsim_cpu/llc", "llc 21")
    assert tid(a) != tid(b)
    write(b, "libexec/foldsim_cpu/llc", "llc 20")
    os.rename(b / "bin/fsim", b / "bin/fsim2")
    assert tid(a) != tid(b)


def test_no_install_has_no_tools_id(tmp_path, capsys):
    assert cs.main(["tools-id", str(tmp_path / "absent")]) == 1
    (tmp_path / "empty").mkdir()
    assert cs.main(["tools-id", str(tmp_path / "empty")]) == 1
    assert capsys.readouterr().out == ""


def test_an_fsim_store_needs_its_tools(tmp_path):
    with pytest.raises(SystemExit):
        run_merge(tmp_path, tmp_path / "s", [], tools="")


TOOLCHAIN_NOW = "Linux-toolchain-v3.0.15-a640-"


def cached(i, key, ref=MASTER):
    return {"id": i, "key": key, "ref": ref, "size_in_bytes": 1 << 20,
            "created_at": "2026-12-29T%02d:00:00Z" % i}


# The repository's cache after a toolchain release, as GitHub listed it.
RELEASED = [
    cached(1, "Linux-toolchain-v3.0.13-71ef-lite"),
    cached(2, TOOLCHAIN_NOW + "lite"),
    cached(3, TOOLCHAIN_NOW + "full"),
    cached(4, TOOLCHAIN_NOW + "lite", ref="refs/heads/feature/256-registers"),
    cached(5, "Linux-toolchain-v3.0.16-b777-lite", ref="refs/pull/12/merge"),
    cached(6, "Linux-toolchain-v3.0.16-b777-lite", ref="refs/pull/11/merge"),
    cached(7, "beacon-ref-8fe3-36ca-58dd", ref="refs/pull/11/merge"),
    cached(8, "beacon-ref-c39c-944c-a38a", ref="refs/pull/12/merge"),
    cached(9, "Linux-thirdparty-71c1"),
    cached(10, "runtimes-6ba1-52306392048"),
    cached(11, "fsim-store-Linux-bd43-x86-64-v3-64-52564600707-1"),
]


def test_prune_drops_what_no_run_restores_and_keeps_the_rest():
    got = {e["id"]: why for e, why in cs.stale(RELEASED, MASTER, TOOLCHAIN_NOW, open_pulls={12})}
    assert got == {1: "another toolchain", 4: "held by " + MASTER,
                   6: "pull request closed", 7: "pull request closed"}


def test_the_store_cleanup_alone_leaves_the_released_toolchain():
    # must-fail check on the cleanup before prune: the per-store `entries`
    # pass of each stores leg never deletes a toolchain or Beacon entry
    for fam, cur, keep in [("fsim-store-Linux-", "fsim-store-Linux-bd43-", "fsim-store-Linux-bd43-x86-64-v3-64-"),
                           ("ccache-Linux-", "ccache-Linux-", "ccache-Linux-")]:
        gone = {e["id"] for e, _ in cs.select(RELEASED, MASTER, fam, cur, keep, ["fsim-classes-"])}
        assert not gone & {1, 4, 6, 7}
    assert {1, 4, 6, 7} <= {e["id"] for e, _ in cs.stale(RELEASED, MASTER, TOOLCHAIN_NOW, open_pulls={12})}


def test_prune_never_drops_the_current_toolchain_or_an_open_pull_request():
    got = {e["id"] for e, _ in cs.stale(RELEASED, MASTER, TOOLCHAIN_NOW, open_pulls={11, 12})}
    assert not got & {2, 3, 5, 6, 7, 8}


def test_prune_keeps_every_toolchain_until_the_current_one_is_saved():
    unsaved = [e for e in RELEASED if e["id"] not in (2, 3)]
    assert 1 not in {e["id"] for e, _ in cs.stale(unsaved, MASTER, TOOLCHAIN_NOW, open_pulls={12})}
    blank = {e["id"] for e, _ in cs.stale(RELEASED, MASTER, "Linux-toolchain--", open_pulls={11, 12})}
    assert not blank & {1, 2, 3}


# Master just after its toolchain pin moved to v3.0.17, while the push run of an
# older commit, still on v3.0.16, reaches its prune.
BUMPED = [
    cached(1, "Linux-toolchain-v3.0.16-b777-lite"),
    cached(2, "Linux-toolchain-v3.0.17-bc29-lite"),
    cached(3, "Linux-toolchain-v3.0.17-bc29-lite", ref="refs/heads/ci/toolchain-v3.0.17"),
]
OLD_RUN = "Linux-toolchain-v3.0.16-b777-"


def test_prune_keeps_the_toolchain_the_head_pins():
    # must-fail: without the head's pin the older run deletes the head's toolchain
    assert 2 in {e["id"] for e, _ in cs.stale(BUMPED, MASTER, OLD_RUN, open_pulls=set())}
    got = {e["id"]: why for e, why in cs.stale(BUMPED, MASTER, OLD_RUN, open_pulls=set(),
                                              pinned="Linux-toolchain-v3.0.17-")}
    assert got == {3: "held by " + MASTER}


def _prune_github(monkeypatch, head):
    """cs.gh for prune: master at `head` pinning v3.0.17, the BUMPED entries,
    no open pull request; the deleted entry ids are returned in a list."""
    deleted = []
    def gh(*args):
        if args[:3] == ("api", "-X", "DELETE"):
            deleted.append(int(args[3].rsplit("/", 1)[1]))
            return ""
        path = [a for a in args if a.startswith("repos/")][0]
        if path == "repos/o/r/commits/master":
            return head + "\n"
        if path == "repos/o/r/contents/VERSION?ref=" + head:
            return "VORTEX_VERSION=3.0\nTOOLCHAIN_REV=v3.0.17\n"
        if path.startswith("repos/o/r/actions/caches"):
            return "\n".join(json.dumps(e) for e in BUMPED)
        if path.startswith("repos/o/r/pulls"):
            return ""
        raise cs.subprocess.CalledProcessError(1, args, stderr="not found")
    monkeypatch.setattr(cs, "gh", gh)
    return deleted


def _prune(run_sha, toolchain=OLD_RUN):
    return cs.main(["prune", "--repo", "o/r", "--ref", MASTER, "--head", run_sha,
                    "--toolchain", toolchain])


def test_a_push_run_of_an_older_commit_prunes_nothing(monkeypatch, capsys):
    deleted = _prune_github(monkeypatch, head="new")
    assert _prune("old") == 0
    assert deleted == []
    assert "prune skipped" in capsys.readouterr().out


def test_the_head_run_prunes_the_release_its_pin_replaced(monkeypatch):
    deleted = _prune_github(monkeypatch, head="new")
    assert _prune("new", toolchain="Linux-toolchain-v3.0.17-bc29-") == 0
    assert sorted(deleted) == [1, 3]


def _github(monkeypatch, runs, compare):
    """cs.gh answering the runs API from {run id: head sha} and the compare
    API from {(base, head): reply}; any other call fails."""
    def gh(*args):
        path = args[1]
        if path.startswith("repos/o/r/actions/runs/") and path.rsplit("/", 1)[1] in runs:
            return json.dumps({"head_sha": runs[path.rsplit("/", 1)[1]]})
        if path.startswith("repos/o/r/compare/"):
            base, head = path.rsplit("/", 1)[1].split("...")
            if (base, head) in compare:
                return json.dumps(compare[(base, head)])
        raise cs.subprocess.CalledProcessError(1, args, stderr="not found")
    monkeypatch.setattr(cs, "gh", gh)


def _plan(capsys, *keys, head="h"):
    argv = ["plan-builds", "--repo", "o/r", "--head", head]
    for k in keys:
        argv += ["--key", k]
    assert cs.main(argv) == 0
    return capsys.readouterr().out.strip()


K32, K64 = "fsim-store-Linux-T-x86-64-v3-32-11-1", "fsim-store-Linux-T-x86-64-v3-64-12-1"


def test_stores_saved_at_heads_rtl_plan_warm(monkeypatch, capsys):
    ahead = {"status": "ahead", "files": [{"filename": "ci/testcase.py"}]}
    _github(monkeypatch, {"11": "a", "12": "b"}, {("a", "h"): ahead, ("b", "h"): ahead})
    assert _plan(capsys, K32, K64) == "warm"


def test_an_rtl_change_since_a_store_plans_cold(monkeypatch, capsys):
    # must-fail of a warm plan for a push that changed RTL (master run
    # 52713590527: a warm store, image builds 25x their recorded time)
    _github(monkeypatch, {"11": "a", "12": "b"}, {
        ("a", "h"): {"status": "ahead", "files": [{"filename": "ci/testcase.py"}]},
        ("b", "h"): {"status": "ahead", "files": [{"filename": "hw/rtl/mem/VX_lmem_unit.sv"}]}})
    assert _plan(capsys, K32, K64) == "cold"


@pytest.mark.parametrize("why", ["no store", "unknown run", "diverged", "cut short", "no compare"])
def test_what_cannot_be_told_warm_plans_cold(monkeypatch, capsys, why):
    files = [{"filename": "docs/x.md"}]
    reply = {"status": "ahead", "files": files}
    if why == "diverged":
        reply = {"status": "diverged", "files": files}
    if why == "cut short":
        reply = {"status": "ahead", "files": files * cs.COMPARE_FILES_MAX}
    runs = {"11": "a", "12": "b"} if why != "unknown run" else {"11": "a"}
    compare = {} if why == "no compare" else {("a", "h"): reply, ("b", "h"): reply}
    _github(monkeypatch, runs, compare)
    assert _plan(capsys, "" if why == "no store" else K32, K64) == "cold"
