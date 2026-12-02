#!/bin/bash
# Report C++ layout that departs from .clang-format, on the lines a change adds
# (docs/guidelines/cpp/style.md, C-STY-1). Existing code is reported only where
# it is touched.
#
#   ci/check_cpp_format.sh [base] [--strict]
#
# Exits 0 unless --strict is given and a changed line is not formatted.

set -u
BASE=origin/master
STRICT=0
for arg in "$@"; do
  case "$arg" in
    --strict) STRICT=1 ;;
    *) BASE="$arg" ;;
  esac
done

GCF=""
for tool in git-clang-format git-clang-format-18 git-clang-format-17 git-clang-format-16 git-clang-format-15 git-clang-format-14; do
  if command -v "$tool" > /dev/null 2>&1; then
    GCF="$tool"
    break
  fi
done
if [ -z "$GCF" ]; then
  echo "check_cpp_format: git-clang-format not found; skipped"
  exit 0
fi

PATHSPEC=(':(glob)sim/**/*.cpp' ':(glob)sim/**/*.h' ':(glob)sw/**/*.cpp' ':(glob)sw/**/*.h' ':(glob)hw/**/*.cpp' ':(glob)hw/**/*.h' ':(exclude)third_party')
out=$("$GCF" --diff --extensions cpp,h,hpp,cc "$BASE" -- "${PATHSPEC[@]}" 2>&1)
if [ -z "$out" ] || echo "$out" | grep -q -E "^(no modified files to format|clang-format did not modify any files)"; then
  echo "check_cpp_format: changed lines follow .clang-format"
  exit 0
fi
echo "$out"
echo "check_cpp_format: changed lines depart from .clang-format (C-STY-1); apply with: $GCF $BASE"
[ "$STRICT" = 1 ] && exit 1
exit 0
