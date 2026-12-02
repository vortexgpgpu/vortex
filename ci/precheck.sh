#!/bin/bash
# The author's self-check before asking for review (docs/guidelines/README.md).
# Runs the mechanical checks CI runs, plus the change-impact class, in seconds
# and without a build:
#
#   ci/precheck.sh [base]          # base defaults to origin/master
#
# Boundary checks fail the run; style findings and the class are reported.

set -u
BASE=${1:-origin/master}
ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT" || exit 1
status=0

section() { printf '\n== %s\n' "$1"; }

section "layering and model boundaries (X-CFG-6, X-LAY-1, C-SIM-4)"
for check in ci/check_config_boundary.sh ci/check_sw_sim_boundary.sh ci/check_simx_mt_boundary.sh; do
  bash "$check" > /dev/null 2>&1 && echo "pass  $check" || { echo "FAIL  $check"; status=1; }
done

section "Verilog style on added lines (V-STY-*)"
python3 ci/check_rtl_style.py --base "$BASE"

section "C++ layout on added lines (C-STY-1)"
bash ci/check_cpp_format.sh "$BASE"

section "change impact (docs/review/code-review-policy.md)"
python3 ci/change_impact.py --repo . classify --base "$(git merge-base "$BASE" HEAD)" --head HEAD

section "reminders the tools cannot check"
cat <<'EOF'
- Golden data: not edited by hand; re-recorded by a human with the update command (X-EV-1).
- Cycles moved? The SimX side and a model_parity case are in the change (X-EV-3).
- RTL depth or area can move? Beacon against the parent, knob on and off (X-EV-4, X-CFG-4).
- Shared pipeline stage touched for a feature? The V-ISO-6 justification is in the PR.
- The PR says what ran, what did not, and why (X-EV-6).
EOF

exit $status
