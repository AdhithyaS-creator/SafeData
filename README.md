# SafeData — Privacy & Utility Preserving Data Publishing Framework

[![tests](https://github.com/AdhithyaS-creator/SafeData/actions/workflows/tests.yml/badge.svg)](https://github.com/AdhithyaS-creator/SafeData/actions/workflows/tests.yml)

Removing names and IDs from a dataset is not enough to make it anonymous. Attackers can re-identify people by combining **quasi-identifiers (QIDs)** such as age, sex, education and country, and matching them against outside data. SafeData measures that risk, applies **k-anonymity** and **l-diversity** to reduce it, and reports how much analytical utility the anonymised data keeps. It was built with regulations like the GDPR and India's **Digital Personal Data Protection (DPDP) Act, 2023** in mind.

![SafeData dashboard](docs/dashboard.png)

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
- **Distinct l-diversity**: removes QID groups that contain fewer than *L* distinct values of the sensitive attribute, which defends against homogeneity (attribute-disclosure) attacks.
- **Utility measurement**: income-model accuracy, information loss, suppression rate, total-variation distance for categorical columns, and relative mean/std error for numeric columns.
- **Three QID modes**: *policy* (a realistic release policy), *full* (worst-case stress test using every candidate attribute) and *custom*.
- **Attack simulation**: linkage, homogeneity and background-knowledge attacks run against the released data.
- **Interactive dashboard (Streamlit)**: choose QIDs, adjust *k*, toggle l-diversity, compare before/after metrics, and download the anonymised CSV.
- **CLI pipeline**: the same analysis from the terminal, for benchmarking.

## Design principles

1. **Transform before deleting.** Generalisation runs first, and suppression only removes the records that generalisation could not protect.
2. **Suppress selectively.** Only equivalence classes that break the constraint are removed. There is no blanket deletion.
3. **Layer the protection.** k-anonymity addresses *identity* disclosure, and l-diversity addresses *attribute* disclosure.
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

With every attribute treated as a QID, **79.8% of records are unique** on the raw data. To reach *k* = 5, 78% of records have to be suppressed and the TV distance for education rises to 0.18. This shows why choosing QIDs is a policy decision: treating every column as identifying destroys the data's usefulness. (In this mode `income` is itself one of the QIDs, so l-diversity on income does not apply.)

![Risk–utility explorer](docs/risk_utility.png)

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

**What distinct l-diversity misses.** It counts values, not how common they are. Even with L = 2, an attacker can state the true income of 30.7% of people with at least 90% confidence (35.6% without it). Entropy l-diversity and t-closeness target this gap.

### Limits of the attacks

- The register is simulated from the Adult data itself, because no real identified list exists for it. It has no errors or outdated entries, which favours the attacker.
- Adult has no ZIP code. We did not invent one, so this is not a copy of Sweeney's ZIP, birth date and sex attack.
- People with a missing value in a column the attacker uses are counted as not re-identified.

Full results are in [`results/`](results/). To reproduce them:

```bash
python -m scripts.run_attacks
```

## What privacy costs

`scripts/run_utility.py` publishes 70% of people, trains an income model on each release, and tests it on the other 30%. The test people are the same for every release and are never suppressed. Privacy is measured on the same releases with the linkage attack above.

![Privacy against usefulness](docs/privacy_utility.png)

Means of 10 random splits, with a gradient boosting model. Always guessing ≤50K is right 75.9% of the time.

| Release | Re-identified (attacker knows 8 facts) | Records removed | Information lost | Accuracy | ROC AUC |
|---|---|---|---|---|---|
| Raw | 57.7% | 0% | 0% | 87.3% | 0.9275 |
| 4 columns, k = 5 | 31.6% | 1.4% | 2.9% | 87.2% | 0.9266 |
| 4 columns, k = 5, L = 2 | 28.0% | 9.0% | 10.3% | 87.2% | 0.9265 |
| 6 columns, k = 5 | 17.9% | 20.9% | 21.8% | 87.0% | 0.9242 |
| 8 columns, k = 2 | 0% | 36.9% | 37.7% | 86.8% | 0.9224 |
| 8 columns, k = 5 | 0% | 59.1% | 59.5% | 86.5% | 0.9145 |
| 8 columns, k = 20 | 0% | 82.0% | 82.2% | 85.5% | 0.8986 |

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

At 8 columns the release would suit a general income model but not any study of minorities or migrants. Suppression is a poor tool at this level: better generalisation of hours, occupation and country, or differential privacy, would be the next thing to try.

```bash
python -m scripts.run_utility    # about 3 minutes
```

## Project structure

```
SafeData/
├── app/dashboard.py          # Streamlit dashboard
├── scripts/run_profiler.py   # Interactive CLI pipeline
├── scripts/run_attacks.py    # Attacks the release, writes results/ and the chart
├── scripts/run_utility.py    # Income model and information loss against privacy
├── safedata/attacks/
│   ├── linkage.py            # Re-identification against an outside register
│   └── inference.py          # Homogeneity and background-knowledge attacks
├── safedata/core/
│   ├── profiler.py           # Dataset profiling + QID suggestions
│   ├── qid_selector.py       # Strong / weak / avoid QID classification
│   ├── qid_risk.py           # Per-column uniqueness ranking
│   ├── risk.py               # Equivalence-class re-identification risk
│   ├── kanon.py              # k-anonymity (generalisation + suppression)
│   ├── ldiversity.py         # Distinct l-diversity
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

- **Generalisation lattice builder**: configurable hierarchies for any dataset (e.g. 32 → 30–35 → 30–40), with a search for the transformation that meets *k*/*L*/*t* at minimum information loss. Today's generalisation rules are specific to the Adult dataset.
- **t-closeness** and entropy l-diversity, for skewed sensitive attributes.
- **Differential privacy engine** (Laplace/Gaussian mechanisms) with a **privacy-budget accountant** that tracks ε and δ across queries.
- **Federated analysis sandbox** with a query validator (whitelisted COUNT/SUM/AVG/GROUP BY), so researchers get only DP-protected aggregates and raw data never leaves the custodian.

## References

1. L. Sweeney, "k-Anonymity: A model for protecting privacy," *Int. J. Uncertainty, Fuzziness and Knowledge-Based Systems*, 2002.
2. A. Machanavajjhala et al., "ℓ-Diversity: Privacy beyond k-anonymity," *ACM TKDD*, 2007.
3. N. Li, T. Li, S. Venkatasubramanian, "t-Closeness: Privacy beyond k-anonymity and ℓ-diversity," *ICDE*, 2007.
4. C. Dwork, "Differential privacy," *ICALP*, 2006.
5. L. Sweeney, "Simple demographics often identify people uniquely," CMU Data Privacy Working Paper 3, 2000.
6. V. Iyengar, "Transforming data to satisfy privacy constraints," *KDD*, 2002.
7. UCI Machine Learning Repository, [Adult dataset](https://archive.ics.uci.edu/ml/datasets/adult).

## Author

Adhithya Siva Shankara Bharathy, MS Cybersecurity, NYU Tandon. SafeData was originally developed as a B.Tech final-year project at Chennai Institute of Technology; the slides are in `SafeData-A-Privacy-Utility-Preserving-Data-Publishing-Framework.pdf`.
