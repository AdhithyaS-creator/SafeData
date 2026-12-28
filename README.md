# SafeData — Privacy & Utility Preserving Data Publishing Framework

[![tests](https://github.com/AdhithyaS-creator/SafeData/actions/workflows/tests.yml/badge.svg)](https://github.com/AdhithyaS-creator/SafeData/actions/workflows/tests.yml)

Removing names and IDs from a dataset is not enough to make it anonymous. Attackers can re-identify people by combining **quasi-identifiers (QIDs)** such as age, sex, education and country, and matching them against outside data. SafeData measures that risk, applies **k-anonymity**, **l-diversity** and **t-closeness** to reduce it, and reports how much analytical utility the anonymised data keeps. It was built with regulations like the GDPR and India's **Digital Personal Data Protection (DPDP) Act, 2023** in mind.

![SafeData dashboard](docs/dashboard.png)

*One person in the original data and in the Balanced release (12 columns protected, Mondrian, k = 5, L = 2, t = 0.5). They go from the only match to one of 15, but the attacker can still guess their income with 73% confidence.*

## Why this matters

- **Massachusetts GIC (1997):** Latanya Sweeney re-identified Governor William Weld's "anonymised" hospital records by matching them to voter rolls on just ZIP code, birth date and sex.
- **Netflix Prize (2008):** Narayanan and Shmatikov de-anonymised users by comparing their movie ratings with public IMDb profiles.

Both datasets had direct identifiers removed. Neither was safe. The challenge is the **privacy–utility trade-off**: over-anonymised data is useless for research, and under-anonymised data exposes people.

## Threat model

The adversary knows the QID values of a target (for example from a voter roll or social media) and tries to link them to a record in the released dataset. SafeData uses an **equivalence-class risk model**: records that share the same QID values form a class, and a class of size 1 is a uniquely re-identifiable record. Risk is measured on the raw data and again after each anonymisation step.

## Features

- **Data profiling**: row and column counts, missing values, cardinality, and heuristic QID suggestions.
- **QID risk analysis**: sorts candidate columns into *strong*, *weak* and *avoid* QIDs, and ranks them by uniqueness (re-identification risk).
- **Re-identification risk metrics**: equivalence classes, uniqueness ratio, and min/avg/max class size.
- **k-anonymity**: generalisation (age binning, country grouping) followed by optional suppression of equivalence classes smaller than *k*.
- **Mondrian k-anonymity**: adaptive ranges instead of deletion, with optional l-diversity and t-closeness built into the splits.
- **Distinct l-diversity**: removes QID groups that contain fewer than *L* distinct values of the sensitive attribute, which defends against homogeneity (attribute-disclosure) attacks.
- **t-closeness** (Mondrian only): keeps each group's mix of sensitive values within a distance *t* of everyone's, which limits how confidently a value can be inferred.
- **Utility measurement**: income-model accuracy, information loss, suppression rate, total-variation distance for categorical columns, and relative mean/std error for numeric columns.
- **Choice of columns to protect**: in the dashboard, under Fine-tune, *Basic (4 columns)*, *All except income* (the strongest setting with Mondrian and l-diversity), *Every column (stress test)* and *Custom*. The command line calls these policy, full and custom, and does not offer *All except income*.
- **Attack simulation**: linkage, row-order, homogeneity and background-knowledge attacks run against the released data, plus how confidently an attacker can infer income.
- **Interactive dashboard (Streamlit)**: pick *Light*, *Balanced* or *Strict* protection, or fine-tune every setting. *Follow one person* shows what an attacker who knows 12 facts about someone learns before and after, including what the release gives away about their income. The attacker knows the same 12 facts whatever the setting, because a release that protects fewer columns would otherwise look better only by facing a weaker attacker: *Light* protects 4 columns and nobody is unique on those, yet this attacker still singles out 54 in every 100 people. Below it are the cost, a chart and table comparing both methods, the columns left unprotected, and a preview to download as a CSV. Results stay on screen until the next run, and the CSV always matches them. The release is sorted by its own values, so it does not show the [original row order](#row-order-a-leak-outside-the-values).
- **CLI pipeline**: the same analysis from the terminal, for benchmarking.

## Design principles

1. **Transform before deleting.** Generalisation runs first, and suppression only removes the records that generalisation could not protect.
2. **Suppress selectively.** (Mondrian avoids suppression altogether.) Only equivalence classes that break the constraint are removed. There is no blanket deletion.
3. **Layer the protection.** k-anonymity addresses *identity* disclosure, and l-diversity and t-closeness address *attribute* disclosure.
4. **Let the data drive QID choice.** QIDs are suggested from statistics (cardinality, missingness), but the final choice stays a policy decision made by the user.

## Results (UCI Adult dataset, 48,842 records)

### Policy QIDs: `age, sex, education, native-country`

On the raw data, 5,380 equivalence classes make **6.65% of records unique**.

| k | Records kept | Suppressed | Equivalence classes | Avg class size | Unique records | TV distance (education) | TV distance (income) |
|---|---|---|---|---|---|---|---|
| 2 | 48,740 | 0.21% | 504 | 96.7 | 0% | 0.0012 | 0.0003 |
| 5 | 48,364 | 0.98% | 368 | 131.4 | 0% | 0.0058 | 0.0012 |
| 10 | 47,814 | 2.10% | 287 | 166.6 | 0% | 0.0119 | 0.0014 |
| 20 | 46,715 | 4.35% | 209 | 223.5 | 0% | 0.0238 | 0.0022 |

No record is unique **on these four columns** at any *k*, and the loss is small: at *k* = 10, 2.1% of records are removed and the education distribution shifts by 0.012. This says nothing about an attacker who also knows other columns; see [Attacking our own output](#attacking-our-own-output).

Missing values count as a value of their own, so a record with an unknown country is grouped with similar unknowns rather than skipped or relabelled.

**Adding distinct l-diversity** (L = 2, sensitive attribute = `income`) on top of *k* = 5 removes another 3,379 records (7.9% of the original in total). Of the 368 QID groups, 95 contained a single income value, so anyone who knew a person's group would also know their income. k-anonymity alone does not prevent this.

### Full-QID stress test (all 13 attributes)

With every attribute treated as a QID, **79.8% of records are unique** on the raw data. To reach *k* = 5, 78% of records have to be suppressed and the TV distance for education rises to 0.18. This shows why choosing QIDs is a policy decision: treating every column as identifying destroys the data's usefulness. (In this mode `income` is itself one of the QIDs, so l-diversity on income does not apply.) Protecting every column still gives many incomes away, because income is then treated as an identifier rather than a secret: with Mondrian at *k* = 5, an attacker who knows the other 12 columns learns 68% of incomes for certain.

![Both methods compared in the dashboard](docs/risk_utility.png)

*The dashboard comparing both methods with every column except income protected, at k = 5 with L = 2, and t = 0.5 for Mondrian. It anonymises all 48,842 records, so its figures differ slightly from the 70% samples used in the experiments below.*

## Attacking our own output

A *k*-anonymous table has no unique records on the chosen QIDs by construction, so checking that proves little. `scripts/run_attacks.py` attacks the release instead.

### Linkage: can named people be matched to records?

The attacker holds a register, like a voter roll, listing exact values for all 48,842 people. 70% of them are published. The attacker generalises the register the same way and looks for people with exactly one match.

![Re-identification rate by attacker knowledge](docs/attacks.png)

Published people correctly re-identified (mean of 10 random splits, standard deviation at most 0.3 points):

| Attacker knows | Raw | k = 2 | k = 5 | k = 10 | k = 20 |
|---|---|---|---|---|---|
| The 4 policy QIDs | 6.9% | 0% | 0% | 0% | 0% |
| … + marital status, occupation | 26.2% | 6.6% | 6.2% | 5.5% | 4.4% |
| … + race, hours per week | 57.7% | 32.1% | 31.6% | 30.5% | 28.5% |

- **The guarantee holds only for the columns it covers.** The other columns are released unchanged, and two extra facts are enough to re-identify 1 in 16 people at *k* = 5.
- **Raising *k* barely helps** against a better-informed attacker. Choosing the right QIDs matters more than choosing a large *k*.
- **Covering more columns works, at a price.** Adding marital status and occupation to the QIDs at *k* = 5 brings that attacker back to 0%, but suppression rises from 1.4% to 20.9%. The attacker who also knows race and hours still re-identifies 17.9%.
- **A single match is not proof.** At *k* = 5, 77% to 88% of single matches are the right person. The rest are wrong: the target was never published or was suppressed, and the record belongs to someone similar.

### Inference: can a sensitive value be learned without finding the record?

**Homogeneity.** At *k* = 5, 7.0% of people are in a group where everyone has the same income, so knowing the group reveals it. Nearly all of these are ≤50K, which 76% of the dataset earns anyway. l-diversity with L = 2 brings this to 0%.

**Background knowledge.** The attacker can also rule out some wrong values. Income has only two values, so ruling out one always gives the answer and l-diversity cannot help. Occupation has 14. This table shows the share of people with a recorded occupation for whom it is then certain, in the worst case where the attacker rules out the most useful values:

| Values ruled out | k = 5 only | L = 2 | L = 3 | L = 4 |
|---|---|---|---|---|
| 0 | 0.10% | 0% | 0% | 0% |
| 1 | 0.47% | 0.38% | 0% | 0% |
| 2 | 1.08% | 0.98% | 0.61% | 0% |
| 3 | 2.07% | 1.97% | 1.61% | 1.00% |

Each extra level of L withstands one more fact.

**What distinct l-diversity misses.** It counts values, not how common they are. Even with L = 2, an attacker can state the true income of 30.7% of people with at least 90% confidence (35.6% without it). Entropy l-diversity and t-closeness target this gap; [t-closeness](#t-closeness-limiting-how-confident-an-attacker-can-be) is built into Mondrian.

### Row order: a leak outside the values

The dashboard used to publish records in the same order as the source file. Mondrian deletes nobody, so row 1 of the CSV was person 1, row 2 was person 2, and so on. Anyone holding the source list in its original order could name every record without looking at a single value.

The linkage attack above missed this, because it only compares values. It was found by checking the downloaded file itself.

The CSV and its preview are now sorted by every published column, left to right, and the original row numbers are dropped. `row_order_attack` guesses that row *i* is person *i*. On all 48,842 records, with Mondrian at *k* = 5 and L = 2:

| Columns protected | Matched before | Matched after |
|---|---|---|
| 4 | 100% | 0.004% |
| 12 | 100% | 0.002% |

- **Deletion leaked its order too.** This simple attack scores under 1% on it even before the fix, because one deleted person shifts every later row. That is not proof of safety: the people left were still in sequence, which a cleverer attacker could use to line them up.
- **Shuffling with a fixed seed would not fix it.** The code is public, so anyone could repeat the same shuffle and undo it. The sorted order depends only on the published values, so there is nothing to undo.
- **The limit:** the attacker needs the source list in its original order, such as an export from the same system. Sorting removes only this leak; the attacks on the values work as before.

### Limits of the attacks

- The register is simulated from the Adult data itself, because no real identified list exists for it. It has no errors or outdated entries, which favours the attacker.
- Adult has no ZIP code. We did not invent one, so this is not a copy of Sweeney's ZIP, birth date and sex attack.
- People with a missing value in a column the attacker uses are counted as not re-identified.

Full results are in [`results/`](results/). To reproduce them:

```bash
python -m scripts.run_attacks
```

## What privacy costs when rare records are deleted

`scripts/run_utility.py` publishes 70% of people, trains an income model on each release, and tests it on the other 30%. The test people are the same for every release and are never suppressed. Privacy is measured on the same releases with the linkage attack above.

![Privacy against usefulness](docs/privacy_utility.png)

Means of 10 random splits, with a gradient boosting model. Always guessing ≤50K is right 75.9% of the time.

| Release | Re-identified (attacker knows 8 facts) | Records removed | Information lost | Accuracy | ROC AUC |
|---|---|---|---|---|---|
| Raw | 57.7% | 0% | 0% | 87.3% | 0.9280 |
| 4 columns, k = 5 | 31.6% | 1.4% | 2.8% | 87.2% | 0.9273 |
| 4 columns, k = 5, L = 2 | 28.0% | 9.0% | 10.3% | 87.2% | 0.9268 |
| 6 columns, k = 5 | 17.9% | 20.9% | 21.8% | 87.0% | 0.9244 |
| 8 columns, k = 2 | 0% | 36.9% | 37.7% | 86.8% | 0.9233 |
| 8 columns, k = 5 | 0% | 59.1% | 59.5% | 86.5% | 0.9163 |
| 8 columns, k = 20 | 0% | 82.0% | 82.2% | 84.2% | 0.8974 |

The 6 columns are the policy QIDs plus marital status and occupation; the 8 columns add race and hours per week. *Information lost* is Iyengar's Loss Metric, from 0 (published exactly) to 1 (nothing left), averaged over all 13 columns. Logistic regression gives the same pattern; see [`results/utility.csv`](results/utility.csv).

- **The model barely suffers.** Even with 59% of the records gone, accuracy falls by less than one point. Income follows common patterns, and enough common records survive to learn them.
- **That is a misleading measure of usefulness.** Suppression removes rare people first, and a model scored on everyone hardly shows it.

Share of each group deleted at k = 5:

| Group | 4 columns | 6 columns | 8 columns |
|---|---|---|---|
| Born in the US | 0.4% | 15.2% | 55.0% |
| Born elsewhere | 5.5% | 66.2% | 94.7% |
| White | 1.2% | 18.9% | 54.2% |
| Black | 1.6% | 27.4% | 83.5% |
| Asian or Pacific Islander | 4.5% | 47.1% | 96.5% |
| American Indian or Eskimo | 0.5% | 21.6% | 100% |

At 8 columns the release would suit a general income model but not any study of minorities or migrants.

## Mondrian: broader groups instead of deletion

The method above uses fixed 10-year age bins and US / Non-US, then deletes whoever does not fit. [`mondrian.py`](safedata/core/mondrian.py) starts with everyone in one group and keeps splitting it in two while both halves have at least *k* people. Each group is published as the range it covers, such as `36-37` or `Bachelors | Masters`. Common people get tight ranges, rare people get wide ones, and nobody is deleted.

![Information lost by group](docs/methods.png)

Both methods at *k* = 5 with L = 2, so that no group shares a single income. Same people, attacker and test set; means of 10 splits:

| Columns protected | Method | Records removed | Information lost | Re-identified (8 facts known) | Re-identified (12 facts known) | Accuracy | ROC AUC |
|---|---|---|---|---|---|---|---|
| 4 | Delete | 9.0% | 10.3% | 28.0% | 47.7% | 87.2% | 0.9268 |
| 4 | Mondrian | 0% | 0.5% | 52.4% | 70.4% | 87.2% | 0.9269 |
| 8 | Delete | 73.3% | 73.5% | 0% | 6.0% | 86.2% | 0.9119 |
| 8 | Mondrian | 0% | 6.6% | 0% | 23.6% | 86.9% | 0.9208 |
| 12 | Delete | 87.3% | 87.4% | 0% | 0% | 82.1% | 0.8512 |
| 12 | Mondrian | 0% | 14.0% | 0% | 0% | 84.5% | 0.8895 |

The 12 columns are everything except income. On raw data, an attacker who knows them re-identifies 74.0% of people.

- **Mondrian can protect every column without deleting anyone, but L = 2 still leaves a lot to infer.** With all 12 protected, nobody is singled out and nobody's income is fully certain. Even so, 56.3% of incomes can be stated with at least 90% confidence, and 41.5% of >50K earners can be identified as such with at least 75% confidence. [t-closeness](#t-closeness-limiting-how-confident-an-attacker-can-be) limits this. The price of protecting all 12 is 2.8 points of accuracy (87.3% to 84.5%, where guessing gives 75.9%).
- **It is worse when too few columns are protected.** It keeps more detail and deletes nobody, so an attacker who knows more than the protected columns re-identifies more people. With 4 columns, 52.4% are re-identified against 28.0%.
- **It needs l-diversity.** Its groups are small and similar, so without L = 2 many share one income: 48.5% of people are exposed at 8 columns, against 14.1% with deletion. Mondrian builds the L = 2 rule into its splits, so this still costs no records.
- **Rare groups still pay more,** but far less. At 8 columns without l-diversity, people born outside the US lose 4.1% of their information, against 2.1% for US-born people.

The linkage attack understands ranges: a 22-year-old matches `21-23`. Its result is checked against a brute-force match in the tests. "Nobody singled out" means every match is ambiguous, not that the attacker learns nothing: with 12 facts they can still narrow a person down to a small group. Held-out people are placed in Mondrian's groups before scoring, as an analyst using the release would have to do.

## t-closeness: limiting how confident an attacker can be

L = 2 only asks for two different incomes in a group. A group of 99 high earners and one low earner passes. t-closeness compares each group's mix of incomes with everyone's, and Mondrian refuses any split that would leave either half more than *t* away. The distance is total variation: 0 is the same mix, 1 is nothing in common.

![Attacker confidence and model accuracy against t](docs/t_closeness.png)

Mondrian with 12 columns protected at *k* = 5; means of 10 splits. Nobody is deleted or singled out in any row:

| L | t | Income fully certain | Income known at ≥90% | >50K earners identified at ≥75% | Highest confidence of >50K | Information lost | Accuracy | ROC AUC |
|---|---|---|---|---|---|---|---|---|
| 2 | none | 0% | 56.3% | 41.5% | 99.4% | 14.0% | 84.5% | 0.8895 |
| 2 | 0.5 | 0% | 50.6% | 0% | 73.9% | 17.1% | 83.6% | 0.8777 |
| 2 | 0.4 | 0% | 49.6% | 0% | 63.9% | 21.3% | 81.8% | 0.8630 |
| 2 | 0.3 | 0% | 47.8% | 0% | 53.9% | 27.1% | 78.4% | 0.8386 |
| 2 | 0.2 | 0% | 44.6% | 0% | 43.9% | 43.6% | 75.9% | 0.7693 |
| 2 | 0.13 | 0% | 0% | 0% | 36.9% | 61.9% | 75.9% | 0.6772 |
| 1 | 0.5 | 47.4% | 48.0% | 0% | 73.9% | 8.7% | 83.6% | 0.8834 |

- **A loose *t* is cheap and a strict one destroys the income model.** *t* = 0.5 costs 0.9 points of accuracy. At *t* = 0.2 the model is no more accurate than always guessing ≤50K.
- **That is because income is both the secret and the model's target.** The model learns from groups whose incomes differ from the average, and those are the groups *t* forbids. A model of some other column need not suffer in the same way.
- **The zeros are arithmetic, not proof of safety.** *t* caps confidence in any value at its overall share plus *t*. About 24% of people earn >50K, so *t* = 0.5 caps that at about 74% and "identified at ≥75%" has to be 0%. In the same way about 76% earn ≤50K, so *t* = 0.13 caps that at about 89% and "known at ≥90%" has to be 0%. An attacker can still be 73.9% sure of some high earners at *t* = 0.5.
- **L = 2 is still needed at a loose *t*.** A group where everyone earns ≤50K is only about 0.24 away from the overall mix, so *t* = 0.5 allows it. Without L = 2, 47.4% of incomes are fully certain.
- **Most people known at ≥90% earn ≤50K,** which guessing gets right 76% of the time anyway. With *t* at 0.5 or below they all do, because no group can be 90% high earners.

These figures assume the attacker knows only the protected columns. The same measures for every release are in [`results/utility.csv`](results/utility.csv).

```bash
python -m scripts.run_utility    # about 17 minutes on a 24-thread laptop
```

## Project structure

```
SafeData/
├── app/dashboard.py          # Streamlit dashboard
├── scripts/run_profiler.py   # Interactive CLI pipeline
├── scripts/run_attacks.py    # Attacks the release, writes results/ and the chart
├── scripts/run_utility.py    # Income model and information loss against privacy
├── safedata/attacks/
│   ├── linkage.py            # Re-identification by known facts, or by row order
│   └── inference.py          # Homogeneity, background-knowledge and confidence attacks
├── safedata/core/
│   ├── profiler.py           # Dataset profiling + QID suggestions
│   ├── qid_selector.py       # Strong / weak / avoid QID classification
│   ├── qid_risk.py           # Per-column uniqueness ranking
│   ├── risk.py               # Equivalence-class re-identification risk
│   ├── kanon.py              # k-anonymity (generalisation + suppression)
│   ├── ldiversity.py         # Distinct l-diversity
│   ├── mondrian.py           # Mondrian k-anonymity, with optional l-diversity and t-closeness
│   ├── publish.py            # Sorts a release so it does not show the source order
│   ├── income_model.py       # Trains on a release, tests on held-out people
│   └── utility.py            # Utility metrics, including information loss
├── tests/                    # pytest suite, run by GitHub Actions
├── tools/download_adult.py   # Fetches and cleans the UCI Adult dataset
└── data/adult.csv
```

## Getting started

```bash
git clone https://github.com/AdhithyaS-creator/SafeData.git
cd SafeData
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Dashboard**

```bash
streamlit run app/dashboard.py
```

**CLI**

```bash
python -m scripts.run_profiler
```

**Tests**

```bash
pip install -r requirements-dev.txt
pytest
```

The dataset is already in `data/adult.csv`. To download it again, run `python tools/download_adult.py`.

## Roadmap

The full SafeData design also includes components that are **not yet implemented** in this repository:

- **Generalisation lattice builder**: configurable hierarchies for any dataset (e.g. 32 → 30–35 → 30–40), with a search for the transformation that meets *k*/*L*/*t* at minimum information loss. The fixed bins and Mondrian's category order are specific to the Adult dataset.
- **Entropy l-diversity**, for skewed sensitive attributes.
- **Differential privacy engine** (Laplace/Gaussian mechanisms) with a **privacy-budget accountant** that tracks ε and δ across queries.
- **Federated analysis sandbox** with a query validator (whitelisted COUNT/SUM/AVG/GROUP BY), so researchers get only DP-protected aggregates and raw data never leaves the custodian.

## References

1. L. Sweeney, "k-Anonymity: A model for protecting privacy," *Int. J. Uncertainty, Fuzziness and Knowledge-Based Systems*, 2002.
2. A. Machanavajjhala et al., "ℓ-Diversity: Privacy beyond k-anonymity," *ACM TKDD*, 2007.
3. N. Li, T. Li, S. Venkatasubramanian, "t-Closeness: Privacy beyond k-anonymity and ℓ-diversity," *ICDE*, 2007.
4. C. Dwork, "Differential privacy," *ICALP*, 2006.
5. L. Sweeney, "Simple demographics often identify people uniquely," CMU Data Privacy Working Paper 3, 2000.
6. V. Iyengar, "Transforming data to satisfy privacy constraints," *KDD*, 2002.
7. K. LeFevre, D. DeWitt, R. Ramakrishnan, "Mondrian multidimensional k-anonymity," *ICDE*, 2006.
8. UCI Machine Learning Repository, [Adult dataset](https://archive.ics.uci.edu/ml/datasets/adult).

## Author

Adhithya Siva Shankara Bharathy, MS Cybersecurity, NYU Tandon. SafeData was originally developed as a B.Tech final-year project at Chennai Institute of Technology; the slides are in `SafeData-A-Privacy-Utility-Preserving-Data-Publishing-Framework.pdf`.
