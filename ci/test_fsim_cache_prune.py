#!/usr/bin/env python3
# Copyright © 2019-2026
#
# Licensed under the Apache License, Version 2.0 (the "License").
"""ci/fsim_cache_prune.py: which fsim class cache entries a default-branch run
deletes.

  python3 -m pytest -p no:xdist ci/test_fsim_cache_prune.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fsim_cache_prune as fp  # noqa: E402

MASTER = "refs/heads/master"
PREFIX = "fsim-classes-Linux-v3-abc-x86-64-v3-"
MB = 1 << 20


def entry(i, key, ref=MASTER, mb=200, created=None, accessed=None):
    created = created or "2026-12-25T%02d:00:00Z" % i
    return {"id": i, "key": key, "ref": ref, "size_in_bytes": mb * MB,
            "created_at": created, "last_accessed_at": accessed or created}


def deleted(entries, budget=1 << 40):
    return {e["id"]: why for e, why in fp.select(entries, MASTER, PREFIX, budget)}


def test_only_the_default_branch_keeps_entries():
    got = deleted([entry(1, PREFIX + "isa-rtlsim-32-100-1"),
                   entry(2, PREFIX + "isa-rtlsim-32-101-1", ref="refs/pull/887/merge")])
    assert got == {2: "not on " + MASTER}


def test_another_toolchain_goes():
    got = deleted([entry(1, PREFIX + "isa-rtlsim-32-100-1"),
                   entry(2, "fsim-classes-Linux-v3-old-x86-64-v3-isa-rtlsim-32-90-1")])
    assert got == {2: "another toolchain or march"}


def test_the_newest_entry_of_a_cell_stays():
    # listed newest first and oldest first: the newest stays either way
    a = entry(1, PREFIX + "isa-rtlsim-32-100-1")
    b = entry(2, PREFIX + "isa-rtlsim-32-101-2")
    c = entry(3, PREFIX + "isa-rtlsim-32-1of2-101-1")  # another cell
    assert deleted([a, b, c]) == {1: "superseded"}
    assert deleted([c, b, a]) == {1: "superseded"}


def test_over_budget_drops_the_least_recently_used():
    got = deleted([entry(1, PREFIX + "a-rtlsim-32-100-1", accessed="2026-12-25T09:00:00Z"),
                   entry(2, PREFIX + "b-rtlsim-32-100-1", accessed="2026-12-25T07:00:00Z"),
                   entry(3, PREFIX + "c-rtlsim-32-100-1", accessed="2026-12-25T08:00:00Z")],
                  budget=450 * MB)
    assert got == {2: "over budget"}


def test_other_families_are_left_alone():
    assert deleted([entry(1, "runtimes-6ba1fa18ec83-100", ref="refs/pull/1/merge"),
                    entry(2, "Linux-toolchain-v3-abc-lite")]) == {}


def test_sizes_parse():
    assert fp.parse_size("4G") == 4 << 30
    assert fp.parse_size("512m") == 512 << 20
    assert fp.parse_size("100") == 100
