#!/bin/bash
# Report C++ layout that departs from .clang-format, on the lines a change adds
# (docs/guidelines/cpp/style.md, C-STY-1). Existing code is reported only where
# it is touched.
#
#   ci/check_cpp_format.sh [base] [--strict]
#
# Exits 0 unless --strict is given and a changed line is not formatted, and 2
# when the check cannot run (no clang-format of the pinned version): a check
# that did not run is not a pass (X-EV-6).

set -u
BASE=origin/master
STRICT=0
for arg in "$@"; do
  case "$arg" in
    --strict) STRICT=1 ;;
    *) BASE="$arg" ;;
  esac
done

# The clang-format of the TOOLCHAIN_REV prebuilt (llvm-vortex). CI installs the
# same release from PyPI (ci.yml, style job). Another major version formats
# differently, so it does not stand in for this one.
CLANG_FORMAT_MAJOR=20

not_run() {
  echo "check_cpp_format: NOT RUN ($1)"
  exit 2
}

GCF=""
for tool in ${TOOLDIR:+"$TOOLDIR/llvm-vortex/bin/git-clang-format"} git-clang-format; do
  if command -v "$tool" > /dev/null 2>&1; then
    GCF=$(command -v "$tool")
    break
  fi
done
[ -n "$GCF" ] || not_run "git-clang-format not found; set TOOLDIR or put clang-format $CLANG_FORMAT_MAJOR on PATH"

CF="$(dirname "$GCF")/clang-format"
[ -x "$CF" ] || CF=$(command -v clang-format) || not_run "clang-format not found beside $GCF"
version=$("$CF" --version | sed -n 's/.*clang-format version \([0-9]*\)\..*/\1/p')
[ "$version" = "$CLANG_FORMAT_MAJOR" ] || not_run "$CF is version ${version:-unknown}, need $CLANG_FORMAT_MAJOR"

PATHSPEC=(':(glob)sim/**/*.cpp' ':(glob)sim/**/*.h' ':(glob)sw/**/*.cpp' ':(glob)sw/**/*.h' ':(glob)hw/**/*.cpp' ':(glob)hw/**/*.h' ':(exclude)third_party')
out=$("$GCF" --binary "$CF" --diff --extensions cpp,h,hpp,cc "$BASE" -- "${PATHSPEC[@]}" 2>&1)
rc=$?
[ "$rc" -le 1 ] || not_run "git-clang-format exited $rc: $(printf '%s\n' "$out" | tail -1)"
if [ -z "$out" ] || echo "$out" | grep -q -E "^(no modified files to format|clang-format did not modify any files)"; then
  echo "check_cpp_format: changed lines follow .clang-format"
  exit 0
fi
echo "$out"
echo "check_cpp_format: changed lines depart from .clang-format (C-STY-1); apply with: $GCF --binary $CF $BASE"
[ "$STRICT" = 1 ] && exit 1
exit 0
