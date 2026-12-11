# Maintaining the review policy

For the maintainer. A review of a diff does not need this page; the policy is [code-review-policy.md](code-review-policy.md).

## 1. Trust boundaries

- CI classifies with the **base revision's** copy of the classifier and this
  policy, so a change to either file takes effect for the changes after it.
- The CI summary is **untrusted** for a change that touches `.github/**` or
  `.gitattributes`: such a change can alter the job that runs the classifier,
  or how git presents the diff to it. The reviewer reruns the base copy of the
  classifier locally instead:
  ```bash
  B=$(git merge-base origin/master HEAD); D=$(mktemp -d)
  git show $B:ci/change_impact.py > $D/change_impact.py
  git show $B:docs/review/change-impact.yaml > $D/change-impact.yaml
  python3 -I $D/change_impact.py --repo . --policy $D/change-impact.yaml \
    explain --base $B --head HEAD
  ```
- The classifier only reads the repository. It never posts, comments or
  approves; its CI job writes the result to the job summary, never fails, and
  no other job depends on it.
- A pull request always has a merge base. A push without a usable base (new
  branch, force push) is classified R3.

## 2. Changing the policy

Bump `policy_version` in `change-impact.yaml` on any rule change, run
`python3 ci/change_impact.py lint-policy` and
`python3 -m pytest ci/test_change_impact.py`, and report the R distribution of
`change_impact.py replay --range origin/master --max-count 300` in the commit
message. Test selection stays in `ci/testcases/*.yaml`; this policy never maps
paths to tests.

A new rule also gets a retro audit of the history since the last release, so
that the code already on master meets it too:

1. Pre-filter: `git log <release>..origin/master -- <the rule's paths>` lists the
   only commits that can violate it (a path-scoped detector's `paths`).
2. Run the detector on each of those commits alone.
3. Find what survives on master: `git blame <release>..origin/master` and
   `git grep` on the rule's paths, each hit followed to the commit that
   introduced it (`git log -S` across renames and moves). A violation removed
   later is listed as remediated.
4. Judge each surviving violation, and rate it 1-5 as a finding: 5 when the
   design decision has no justification or a weak one and breaks another rule
   too, down to 1 when it is already remediated.

The audit's table goes to the maintainer. Each fix lands as its own change.

## 3. Feedback

The rules are kept honest by the bugs they miss and the findings nobody uses.

- **Escaped bugs.** A bug found after it merged gets one line in
  [escaped_bugs.md](escaped_bugs.md): the commit that introduced it, how it was
  found, and the rule ID or check that should have caught it. "None" is a valid
  answer, and the one that matters most.
- **Pruning, once per release.** Read the log and the release's review findings.
  - Add a rule, a detector, an assertion or a test for every escape class that
    recurs with "none".
  - Demote or delete a rule that no finding cited and no logged escape needed.
  - Rewrite a rule whose findings the maintainer kept rejecting.
- **What is tracked:** findings per rule ID, escaped bugs per rule ID, findings
  the maintainer rejected, and review rounds per pull request. None of these
  has a target.
