# Escaped bugs

A bug found after the change that introduced it merged. One line each, newest first. [maintaining_the_policy.md §3](maintaining_the_policy.md#3-feedback) explains how this log feeds the rules.

- **introduced:** the commit or PR that introduced the bug.
- **found by:** a CI gate, a test, a user report or a later review.
- **should have caught it:** the rule ID or check that should have caught it at review time, or "none".
- **action:** what changed so it cannot escape again (a new rule, detector, assertion or test, or "none needed").

| date | bug | introduced | found by | should have caught it | action |
|---|---|---|---|---|---|
