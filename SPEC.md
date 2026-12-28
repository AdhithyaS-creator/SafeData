# SPEC

Stop SafeData's released CSV from leaking the original row order.

## Why

Releases keep the source row order. Mondrian deletes nobody, so row i of the CSV
is person i, and anyone holding the source list in its original order can
re-identify everyone. Deletion keeps the remaining people in sequence too.

## 1. Fix

- Add a small function in safedata/core that prepares a release for publishing:
  sort by all published columns, left to right, and drop the original index.
- The result must depend only on the published values, never on the input order.
- Do not shuffle with a fixed seed: the code is public, so it can be reversed.
- Use it for both the dashboard's CSV and its preview, so they match.
- Do NOT sort inside Mondrian, k-anonymity, l-diversity or build_release. The
  measurements use the original index to know who each record is.

## 2. Attack

- Add a function to safedata/attacks/linkage.py for an attacker who has the
  source list in order and assumes row i of the release is person i. It returns
  the share of the people meant for release who are matched correctly. Handle a
  release that is shorter than the source list.
- True identities are used only to score the attack, never to make the match.

## 3. Tests

- The attack by hand on a small table, including a shorter release.
- On Adult with Mondrian it scores 100% before the fix and under 1% after.
- Shuffling the input rows of an already built release gives an identical CSV,
  for both methods, including rows with missing values.
- Sorting changes only the order: same records, same counts.
- The dashboard CSV and preview are both in the published order.
- All existing measures are unchanged.

## 4. README

- Add a short section on the row-order leak: what it was, how it was found
  (checking the downloaded file, because the linkage attack only compared
  values), the before and after result, and why a fixed seed would not fix it.
- State the limit: the attacker needs the source list in its original order.

## Constraints

Plain English and UK spelling. No new dependencies. Do not rerun
scripts.run_utility, as no result in it should change. Leave CSV upload, entropy
l-diversity and differential privacy out of this PR.
