# SPEC

Make the SafeData results page intuitive for someone who has never heard of
k-anonymity, by showing what an attacker learns about one person before and
after. UI only: no anonymisation, attack or metric result may change.

## 1. Sidebar

- Heading "How much protection?" with three presets and one line on each:
  - Light: 4 basic columns, deletion, k=5, no l-diversity, no t
  - Balanced (default): all except income, Mondrian, k=5, L=2, t=0.5
  - Strict: all except income, Mondrian, k=10, L=2, t=0.3
- Put all the existing controls in a collapsed "Fine-tune" section. Choosing a
  preset sets them. Changing one shows the preset as "Custom".
- Keep Run Analysis as the primary button.
- On first load, show the Balanced results straight away instead of
  instructions.

## 2. Results page, in this order

a) One large sentence: "Of every 100 people, an attacker who knows these N facts
   could single out X. In this release: Y." Under it, say that this counts only
   the protected columns and does not mean the release is risk-free. Write
   "fewer than 1" rather than rounding a small value to 0.

b) "Follow one person": two cards side by side.
   - Original data: the person's values, one person icon per match, and the
     result. If there is one match, the attacker has found them and their
     income.
   - This release: the published ranges, the icons for their group, the number
     of matches, and the attacker's best guess at income with its likelihood.
   - Show about six protected columns, choosing those that changed first, with
     the rest in an expander. Shorten long lists, such as "Adm-clerical or 4
     others".
   - Show at most 40 icons, then "and N more".
   - "Try another person" picks a random person. Changing settings keeps the
     same person, so the effect of the settings is visible.
   - Start with a person who is unique in the original data and whose group in
     the Balanced release has 10 to 20 people.

c) "What it cost": people removed, detail lost, and the highest confidence that
   anyone is a high earner.

d) Then the existing method comparison, columns not protected, preview, CSV and
   details.

## 3. Which table to use

- "Follow one person" must use build_release, whose index still says who each
  record is. Do not use published_release or prepare_release there: they are
  sorted and the index is reset, so the wrong person would be shown.
- The preview and CSV must keep using published_release.

## 4. Honesty

- If the person was deleted, say so plainly.
- If everyone in the group has the same income, say the attacker knows it for
  certain, even though they cannot tell which record is the person.
- If the original data has several matches, do not say they were found.
- If income is a protected column, leave out the income guess.
- The person's results always come from the last run, like all other results,
  and never from unsaved sidebar changes.
- Never call a release "safe" or "anonymous", and do not use green ticks.

## 5. Look

- Orange means exposed and blue means hidden in a group, across the whole page.
  Give the comparison chart two other colours, so they do not clash.
- Never rely on colour alone: the text must say the same thing.
- Use Streamlit's own components and theming. No custom CSS or HTML.
- Keep it readable at laptop width.

## 6. Tests

- Each preset gives exactly the settings above, and changing a control shows
  "Custom".
- The match counts equal the real group sizes in the data, for both methods.
- The release card shows the same person as the original card: their exact
  values fit the published ranges.
- Every case in section 4, including a deleted person and a group with one
  income value.
- The same person is kept after a settings change.
- Keep every behaviour the current tests cover, updated for the new default,
  including the published order of the preview and CSV.

## 7. README

- Update the dashboard description and retake docs/dashboard.png and
  docs/risk_utility.png.

## Constraints

Plain English and UK spelling. No new dependencies. Leave CSV upload, entropy
l-diversity and differential privacy out of this PR.
