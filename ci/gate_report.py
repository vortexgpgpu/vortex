"""Gate verdicts: every check of a case, evaluated in full and failed once.

A gate case (perf_gate, model_parity) asserts several numbers. Stopping at the
first failed check would hide the others until it is fixed, so a case collects
one verdict per check instead, prints them, and fails once listing every failed
one. A check under a known issue still runs and is reported (XFAIL, or XPASS
once it passes) but does not fail the case. conftest writes the session's
verdicts as a Markdown table (gate_results/summary.md) that CI appends to the
job summary.
"""

import os

SUMMARY_FILE = os.path.join("gate_results", "summary.md")

# (case id, check, PASS|FAIL|XFAIL|XPASS, detail) of every case this session.
_rows = []


class Verdicts:
    """The checks of one case. Used as a context manager, it reports an
    unexpected exception as an `error` verdict and fails the case once on
    leaving."""

    def __init__(self, case_id):
        self.case_id = case_id
        self.rows = []

    def check(self, name, ok, detail, known=""):
        if known:
            verdict = "XPASS" if ok else "XFAIL"
            detail = "{} (known issue: {})".format(detail, known)
        else:
            verdict = "PASS" if ok else "FAIL"
        self.rows.append((name, verdict, detail))
        return ok

    def fail(self, name, detail):
        return self.check(name, False, detail)

    def finish(self):
        """Print every verdict, keep them for the summary, and fail once."""
        for name, verdict, detail in self.rows:
            print("VERDICT: {}: {} {}: {}".format(self.case_id, name, verdict, detail))
            _rows.append((self.case_id, name, verdict, detail))
        failed = ["{}: {}".format(name, detail)
                  for name, verdict, detail in self.rows if verdict == "FAIL"]
        assert not failed, "{}: {} of {} checks failed\n  {}".format(
            self.case_id, len(failed), len(self.rows), "\n  ".join(failed))

    def __enter__(self):
        return self

    def __exit__(self, kind, exc, tb):
        if kind is not None and not issubclass(kind, Exception):
            return False                 # pytest's own outcomes pass through
        if exc is not None:
            self.fail("error", "{}: {}".format(kind.__name__, exc))
        self.finish()
        return True


def write_summary():
    """The session's verdicts as a Markdown table, failures first."""
    if not _rows:
        return
    os.makedirs(os.path.dirname(SUMMARY_FILE), exist_ok=True)
    failed = sorted({r[0] for r in _rows if r[2] == "FAIL"})
    known = sorted({r[0] for r in _rows if r[2] in ("XFAIL", "XPASS")})
    rows = sorted(_rows, key=lambda r: (r[0] not in failed, r[0] not in known, r[0]))
    marks = {"PASS": "pass", "FAIL": "**FAIL**", "XFAIL": "known issue",
             "XPASS": "pass, known issue"}
    with open(SUMMARY_FILE, "w") as fh:
        fh.write("### Gate verdicts: {} cases, {} failed, {} with a known issue\n\n"
                 .format(len({r[0] for r in _rows}), len(failed), len(known)))
        fh.write("| case | check | verdict | detail |\n|---|---|---|---|\n")
        for cid, name, verdict, detail in rows:
            fh.write("| `{}` | {} | {} | {} |\n".format(
                cid, name, marks[verdict], detail.replace("|", "\\|")))
    del _rows[:]
