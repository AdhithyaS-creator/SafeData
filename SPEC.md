# SPEC

Redesign the SafeData dashboard so results are easy to find and understand.
This changes the UI only: no anonymisation, attack or metric result may change.

## 1. Fix these problems

- Run Analysis appears to do nothing, because results open in the second tab.
- Clicking Download CSV or changing any sidebar control wipes the results.
- The table heading ">50K earners identified at >=75%" loses its ">" because it
  is read as markdown. Use "High earners (over $50K)" wording everywhere.
- The method comparison is at the bottom of a very long page.

## 2. Behaviour

- Keep the settings of the last run in session state and draw results from
  those, so results survive a download or a sidebar change.
- If the sidebar no longer matches the last run, keep the old results and show
  "Settings changed. Run again to update." The CSV must always match the
  results on screen.
- Cache slow work so redrawing the page does not recompute it.
- Before the first run, show a short explanation of what to do.

## 3. Sidebar

- Group the controls: columns to protect, method, protection level.
- Use plain names instead of Mode A to D: "Basic (4 columns)", "All except
  income", "Every column (stress test)", "Custom".
- Add short help text for k, l-diversity and t-closeness.
- Show the t slider only when t-closeness is on, and offer t only for Mondrian.
- Make Run Analysis the primary button. Keep today's default settings.

## 4. Results, in this order

a) One line with the settings used, and any warnings.

b) Headline figures for the chosen release: unique people before and after,
   records deleted, information lost, and highest confidence that someone earns
   over $50K. Leave out income figures when income is a protected column.

c) Method comparison: one simple chart of the percentage measures for both
   methods, then a table with measures as rows and methods as columns.

d) The columns that were not protected, with a note that they are released
   unchanged and an attacker may know them.

e) Preview and Download CSV.

f) Collapsed details: group sizes, the generalisation-only step, TV distance,
   mean and std error, and the l-diversity report as a table instead of JSON.

- Move the dataset profile and QID analysis to a separate "Dataset" view, so
  results are visible straight after a run.
- Never call a release "safe" or "anonymous", and do not use green ticks. Keep
  the current l-diversity and t-closeness warnings.

## 5. Look

- Clean and professional, with a short title: "SafeData", and one line under it.
- Add a theme in .streamlit/config.toml. .gitignore excludes all of .streamlit/,
  so change it to ignore only .streamlit/secrets.toml.
- Use the chart colours from scripts/run_attacks.py (#257de0, #f47230, #00b894).
- Thousands separators, and percentages to one decimal place, except show
  "<0.1%" for small non-zero values so they never look like zero.
- Use Streamlit's own components and theming. No custom CSS or HTML.
- Readable at laptop width and in both light and dark mode.

## 6. Tests

- Give widgets keys and find them by key instead of by position.
- Keep every behaviour the current dashboard tests cover.
- Add tests: results survive a sidebar change, the changed-settings notice
  appears, the CSV matches the last run rather than the current sidebar, and
  income figures are hidden when income is protected.
- Regression check, with All except income, Mondrian, k=5, L=2, t=0.5:
  - Mondrian: 0% deleted, 15.84% information lost, 2,860 groups, 51.21% known at
    >=90%, 73.92% highest confidence
  - Deletion: 84.89% deleted, 85.04% information lost, 579 groups, 1.34% known at
    >=90%, 95.65% highest confidence

  Check the underlying values, not the rounded text.

## 7. README

- Update the dashboard description and the QID mode names.
- Retake docs/dashboard.png and docs/risk_utility.png if you can take browser
  screenshots. If not, leave them and tell me which settings to use.

## Constraints

Plain English and UK spelling. No new dependencies. If you use a newer Streamlit
feature, raise the minimum version in requirements.txt to match. Leave CSV
upload, entropy l-diversity and differential privacy out of this PR.
