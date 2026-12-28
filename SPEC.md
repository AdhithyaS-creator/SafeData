# SPEC

## Why

With 12 QIDs, k=5 and L=2, no income is 100% certain, but about 56% of people's
incomes can be stated with >=90% confidence, and about 42% of >50K earners can
be identified as such with >=75% confidence. Distinct l-diversity does not stop
this.

## 1. Mondrian

- Add an optional parameter t (default None, so current output is unchanged).
- Refuse a split if, in either half, the total variation distance between the
  half's sensitive distribution and that of everyone passed to fit() exceeds t.
  This is t-closeness with equal ground distance (categorical).
- It must work with or without L > 1.
- Raise ValueError if t is set without a sensitive column, if t is outside
  [0, 1], or if the sensitive column has missing values while t is set.

## 2. Measurement

- Add to attacks/inference.py, each returning 0.0 for an empty release:
  a) of the people whose true value is V, the share in a group where at least a
     given fraction has V. Groups count everyone in them.
  b) the highest fraction of V in any group.
- In run_utility.py add three columns for every release:
  - income known at >=90% confidence, divided by everyone before deletion
  - >50K earners identified at >=75%, divided by all >50K earners before
    deletion
  - highest confidence that someone earns >50K, from (b)

  Deleted people count as safe in the first two.
- Add Mondrian runs with 12 columns, k=5, L=2 and t = 0.5, 0.4, 0.3, 0.2, 0.13,
  plus one with t = 0.5 and L=1.
- Add a t column to utility.csv. Use dropna=False in the groupby, or rows where
  t is empty will disappear.
- Add one chart, docs/t_closeness.png, in the existing chart style, for the L=2
  runs including no t: highest >50K confidence, income known at >=90%, and
  model accuracy against t, with the guessing baseline.

## 3. Dashboard

- Add an optional t-closeness checkbox and slider (0.05 to 0.75, default 0.5),
  for Mondrian only. Disable it when income is a QID, as l-diversity already is.
- Pass the sensitive column to Mondrian when either l-diversity or t is on. It
  is currently passed only for l-diversity.
- If t is on and l-diversity is off, show a warning that some incomes may still
  be fully certain.
- Add all three measures to the method comparison table, and make clear that t
  applies to the Mondrian row only.

## 4. Tests

- By hand: ages 20-29, sensitive values x x x x y x y y y y, k=5, L=2. Without t
  the groups are 20-24 and 25-29. With t=0.2 there is one group, 20-29.
- On Adult, every group's distance is <= t (small float tolerance).
- t=None gives exactly the same release as before.
- Both new measures by hand, each ValueError, and the dashboard with t on, both
  with and without l-diversity.

## 5. README

- Rerun scripts.run_utility (expect more than 12 minutes) and take every number
  from the new CSV, not from this spec.
- Correct the "Mondrian makes it practical to protect every column" bullet: say
  how much can still be inferred at L=2.
- Add a short t-closeness section covering:
  - the trade-off: a loose t is cheap, a strict t destroys the income model
  - why: income is both the sensitive column and the model's target
  - t caps confidence at the overall share plus t, so "0% identified at >=75%"
    is automatic once t is about 0.5, and is not proof of safety
  - why L=2 is still needed at a loose t
  - most people known at >=90% are <=50K, which guessing gets right 76% of the
    time anyway
- Update Features and Roadmap. Entropy l-diversity stays on the roadmap.

## Constraints

Keep the existing code style, plain English and UK spelling. Add no
dependencies. Leave CSV upload, row shuffling and differential privacy out of
this PR.
