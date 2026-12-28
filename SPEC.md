# SPEC

Make the SafeData results page use the same attacker for every setting, so that
presets can be compared fairly.

## Why

The headline and "Follow one person" assume the attacker knows only the
protected columns. Light protects 4 columns, so it says "none" can be singled
out. An attacker who knows all 12 non-income columns singles out about 54 in
every 100 people in that same release.

## 1. The attacker

- On the headline and in "Follow one person", the attacker always knows the same
  12 facts: every column except income, whatever is protected.
- A record matches a person if every published value could be theirs: the same
  value, a range that contains it, or a list that includes it. For deletion,
  compare with the person's generalised values.
- Do not match by comparing published text between records. When income is a
  protected column, different groups can overlap on the other 12 columns.
- Missing counts as a value, as it does in the groups. The existing linkage
  attacks skip people with missing values, so do not change their results.
- Put the matching logic in safedata/attacks/linkage.py, not in the dashboard,
  and reuse existing code where it fits.

## 2. Headline

- "Of every 100 people, an attacker who knows 12 facts about them could single
  out X. In this release: Y." Y is the number of people singled out correctly,
  out of everyone before deletion.
- Under it, say how many of the 12 facts this release protects and that the
  others are published unchanged. Keep "does not mean the release is risk-free"
  and the note about guessing incomes.

## 3. Follow one person

- Both cards use the 12-fact attacker.
- When fewer than 12 facts are protected, mark each fact shown as protected or
  published unchanged. Include both kinds when choosing which facts to show.
- If the release still has exactly one match, show it in orange as exposed, just
  like the original card.
- If the person was deleted, keep the current message.
- When income is protected, still show what the matching records give away. The
  attacker is not assumed to know income, and the release still publishes it, so
  leaving it out would hide a leak.
  - Use the published income values only, never the original ones.
  - The attacker knows it for certain only if every matching record publishes the
    same single income. Show that in orange, even if the person is hidden in a
    group.
  - A record that publishes both incomes does not say. Report it plainly, such as
    "7 of 9 matching records say over $50K, and 2 could be either", with no
    percentage.
  - Add one line saying that l-diversity and t-closeness do not apply, so
    matching records can still give the income away.

## 4. Presets

- Change the Light note to say it protects 4 facts and leaves the other 8 as
  they are.
- The settings behind the presets do not change.

## 5. Labels

- The method comparison still measures income risk on the protected columns
  only. Keep those values and say so clearly next to the chart.
- In Details, label "Unique people" as counted on the protected columns only.

## 6. Tests

- By hand: a small table with ranges, lists, missing values, an unprotected
  column, and two overlapping groups that both match one person.
- On Adult, people singled out correctly: original 77.1%, Light about 53.6%,
  Balanced 0%, Strict 0%.
- Person 14 has 1 match in the original and in Light, and 15 in Balanced.
- For a sample of people, the single-person count agrees with a brute-force
  check, for both methods and for every column protected.
- The page shows the orange exposed state for person 14 on Light.
- By hand, with income protected: all matching records publish one income, a mix
  of the two, and at least one record that publishes both.
- With every column protected by Mondrian at k=5, person 14 has 9 matches, all
  over $50K, and the page says the income is certain.
- Existing linkage results and all method comparison values are unchanged.

## 7. README

- Update the dashboard description, and add one or two sentences on why every
  setting is tested against the same attacker, using the Light result.
- Add one sentence: protecting every column still gives away many incomes, because
  income is then treated as an identifier rather than a secret. Take the figure
  from a full run over everyone.
- Retake docs/dashboard.png and docs/risk_utility.png if the page has changed.

## Constraints

Plain English and UK spelling. No new dependencies. Cache slow work so changing
the person stays quick. Leave CSV upload, entropy l-diversity and differential
privacy out of this PR.
