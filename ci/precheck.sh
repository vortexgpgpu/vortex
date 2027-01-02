#!/bin/bash
# The author's self-check before asking for review (docs/guidelines/README.md).
# Runs the mechanical checks CI runs, plus the change-impact class, and reads
# whether the gates the diff selects passed for HEAD, in seconds and without a
# build:
#
#   ci/precheck.sh [base]          # base defaults to origin/master
#
# Every check ends as pass, findings, FAIL or NOT RUN. Boundary checks fail the
# run; style and comment findings are reported. A check that cannot run (a
# missing or wrong-version tool) is NOT RUN, which also fails the run: a check
# that did not run is not a pass (X-EV-6).

set -u
BASE=${1:-origin/master}
ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT" || exit 1
npass=0; nfind=0; nfail=0; nnotrun=0

section() { printf '\n== %s\n' "$1"; }

# record <name> <exit status> <status 1 means: fail|findings>
record() {
  case "$2" in
    0) echo "pass      $1"; npass=$((npass + 1)) ;;
    2) echo "NOT RUN   $1"; nnotrun=$((nnotrun + 1)) ;;
    *) if [ "$3" = fail ]; then echo "FAIL      $1"; nfail=$((nfail + 1));
       else echo "findings  $1"; nfind=$((nfind + 1)); fi ;;
  esac
}

section "layering and model boundaries (X-CFG-6, X-LAY-1, C-SIM-4)"
for check in ci/check_config_boundary.sh ci/check_sw_sim_boundary.sh ci/check_simx_mt_boundary.sh; do
  bash "$check" > /dev/null 2>&1
  record "$check" $? fail
done
python3 ci/gen_config_doc.py --check > /dev/null 2>&1
record "ci/gen_config_doc.py --check (X-CFG-1)" $? fail
bash ci/check_geom_setup_gen.sh > /dev/null 2>&1
record ci/check_geom_setup_gen.sh $? fail

section "CHANGELOG entries on added lines (X-DOC-6)"
# A line edited in place (a hunk replacing as many lines as it removes) is held
# to 130 columns only if its old text was: entries older than the rule stay
# editable.
git diff -U0 "$(git merge-base "$BASE" HEAD)" -- CHANGELOG.md | python3 -c '
import sys
bad = 0
def check(old, new):
    global bad
    run = 0
    for i, l in enumerate(new):
        run = 1 if l.startswith("- ") else run + 1
        legacy = len(old) == len(new) and len(old[i]) > 130
        if len(l) > 130 and not legacy: print("  over 130 columns:", l[:70]); bad = 1
        if run == 4: print("  entry over 3 lines:", l[:70]); bad = 1
old, new = [], []
for l in sys.stdin:
    l = l.rstrip("\n")
    if l.startswith("@@"):
        check(old, new); old, new = [], []
    elif l.startswith("-") and not l.startswith("---"):
        old.append(l[1:])
    elif l.startswith("+") and not l.startswith("+++"):
        new.append(l[1:])
check(old, new)
sys.exit(bad)'
record "CHANGELOG entries (X-DOC-6)" $? fail

section "Verilog style on added lines (V-STY-*)"
python3 ci/check_rtl_style.py --base "$BASE" --strict
record ci/check_rtl_style.py $? findings

section "C++ layout on added lines (C-STY-1)"
bash ci/check_cpp_format.sh "$BASE" --strict
record ci/check_cpp_format.sh $? findings

section "history and process references in added comments (X-CMT-1)"
python3 ci/check_comment_history.py --base "$BASE" --strict
record ci/check_comment_history.py $? findings

section "change impact (docs/review/code-review-policy.md)"
python3 ci/change_impact.py --repo . classify --base "$(git merge-base "$BASE" HEAD)" --head HEAD
record ci/change_impact.py $? fail

section "gates the diff selects (X-EV-10)"
# The gates are not run here: the gate cases record their results in the
# checkout's gate ledger (ci/gate_ledger.py), and a selected case without a
# pass for HEAD's inputs is NOT RUN, with the command that runs it.
python3 ci/gate_ledger.py status --base "$BASE"
record ci/gate_ledger.py $? fail

section "re-recorded synthesis baselines measured on this design (X-EV-1)"
python3 ci/check_baseline_design.py --strict "$BASE"
record ci/check_baseline_design.py $? findings

section "smoke tier budget (X-EV-9)"
python3 ci/smoke_budget.py
record ci/smoke_budget.py $? fail

section "every CI plan within 3 h of wall time"
python3 ci/wall_budget.py
record ci/wall_budget.py $? fail

section "cases the diff adds to smoke (X-EV-9, report only)"
python3 ci/change_impact.py --repo . smoke --base "$(git merge-base "$BASE" HEAD)" --head HEAD

section "reminders the tools cannot check"
cat <<'EOF'
- Golden data: not edited by hand; re-recorded only by its update command, with the CI toolchain,
  and the commit says who ran it (X-EV-1).
- Cycles moved? The SimX side and a sim_gate case are in the change (X-EV-3).
- RTL depth or area can move? Beacon against the parent, knob on and off (X-EV-4, X-CFG-4).
- Shared pipeline stage touched for a feature? The V-ISO-6 justification is in the PR.
- The PR says what ran, what did not, and why (X-EV-6).
EOF


section "summary"
echo "precheck: $npass pass, $nfind with findings, $nfail fail, $nnotrun not run"
[ $((nfail + nnotrun)) -eq 0 ]
