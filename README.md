# Artifact: how much independent evidence a web rating carries

Code and results behind every table, figure and reported number in the paper.
Everything runs on a CPU; no GPU, no network access at run time, and no
credentials of any kind are required.

A single streaming pass reduces each corpus to per-item, per-month sufficient
statistics (count, sum and sum of squares of ratings). Every estimate in the
paper is a function of those aggregates: the nested (months within calendar
years) intraclass correlation, the effective sample size, window means and
within-year variances, the drift budget, the intervals and their controls. The
multi-gigabyte source files are read once and each later analysis takes seconds
to minutes.

## Contents

```
*.py          analysis code (run from this directory)
requirements.txt  exact package versions
run_all.sh    the full sequence of analyses, in order
results/      console logs and derived tables from our run
figures/      figure1.pdf .. figure5.pdf, as they appear in the paper
```

## Requirements

Python 3.12 (the pinned numpy has no wheels for newer versions).

```
pip install -r requirements.txt
```

`requirements.txt` pins the exact versions used for the shipped results (Python 3.12).

## Step 1: obtain the source data

Both corpora are public. Place the files under `data/` as shown.

**Amazon Reviews 2023.** Download the seven per-category raw review files (JSON
Lines) from the dataset's public repository on the Hugging Face Hub,
`McAuley-Lab/Amazon-Reviews-2023` (revision `2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e`), under
`raw/review_categories/`:

```
All_Beauty.jsonl                 (~327 MB)
Digital_Music.jsonl              (~79 MB)
Health_and_Personal_Care.jsonl   (~227 MB)
Appliances.jsonl                 (~930 MB)
Musical_Instruments.jsonl        (~1.6 GB)
Software.jsonl                   (~1.9 GB)
Video_Games.jsonl                (~2.7 GB)
```

Each line is one review; the fields read are `rating`, `parent_asin` (falling
back to `asin`) and `timestamp`. For example:

```
curl -L -o data/Video_Games.jsonl \
  https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e/raw/review_categories/Video_Games.jsonl
```

**Yelp Open Dataset.** Request the dataset from its official page
(`https://business.yelp.com/data/resources/open-dataset/`), accept the terms,
download the JSON archive, and extract `yelp_academic_dataset_review.json`
(5.3 GB, 6,990,280 reviews of 150,346 businesses). The fields read are `stars`,
`business_id` and `date`. Place it at `data/yelp_academic_dataset_review.json`.

## Step 2: build the aggregates

One pass per corpus, a few minutes in total:

```
mkdir -p agg results figures
for c in All_Beauty Digital_Music Health_and_Personal_Care Appliances \
         Musical_Instruments Software Video_Games; do
  python build_agg.py data/$c.jsonl agg/$c.parquet amazon
done
python build_agg.py data/yelp_academic_dataset_review.json agg/Yelp.parquet yelp
```

Each run prints the review count, the number of item-months and the number of
items. Output columns: `item`, `month` (year * 12 + calendar month), `cnt`,
`s1` (sum of ratings), `s2` (sum of squared ratings).

Build check: the aggregates should hold these review and item counts (Table 2).

| Corpus | Reviews | Items |
|---|---|---|
| All_Beauty | 701,528 | 112,565 |
| Digital_Music | 130,434 | 70,511 |
| Health_and_Personal_Care | 494,121 | 60,274 |
| Appliances | 2,128,605 | 94,319 |
| Musical_Instruments | 3,017,439 | 213,571 |
| Software | 4,880,181 | 89,246 |
| Video_Games | 4,624,615 | 137,249 |
| Yelp | 6,990,280 | 150,346 |

With the pinned package versions, the aggregates have these SHA-256 checksums:

```
All_Beauty.parquet                1cd4d77ed66fc155a29501818fdba8f98630bc96d0a8fc6f4a6608fe2c4739ae
Appliances.parquet                236db53dae9cce20b04b02a32bac2e7f9bc33c333f40cc5886f6fe327e9a3a95
Digital_Music.parquet             d736148762eec11fc4a529f6b33a74407243b5554095ae840b393330a26f18ca
Health_and_Personal_Care.parquet  607050795ab2e28f1c54373cf31ce5437718b7a37847908ecd18676e75ac7c97
Musical_Instruments.parquet       bac7b80bc6558c298748e92db197bf47bce69f259bb028b841e7f4521c826b81
Software.parquet                  cc4ca05ebe9fb964815dd6636ac8f0ada53556f55648d1688b162a1bcd510df7
Video_Games.parquet               a8fabd29a340b25657837c1878566cac26dabb5deac5e3a5ca612505f1320358
Yelp.parquet                      3176dcc5555f8e0bda4cff153979ee2143254e6eed9720011fb33a228d7cd2f7
```

In the shipped item-level result files (`results/*.parquet`), item identifiers
are replaced by the first 16 hexadecimal digits of their SHA-256 hash; a rerun
on your own aggregates writes the original identifiers.

## Step 3: run the analyses

```
bash run_all.sh
```

The whole sequence takes about an hour on a laptop. Three run-order
dependencies matter: `run_diag.py` reads the outputs of `run_ladder.py`,
`run_interleave.py` and `run_controls.py`; `run_rev4.py P` reads the output of
`run_diag.py`; `figs.py` reads the outputs of `run_interleave.py`, `run_ladder.py`
and `run_controls.py 2020`.

## What each script produces

| Script | Paper |
|---|---|
| `nstar.py` | shared library: window statistics with calendar-year terms, nested ICC (Eq. 8), effective sample size (Eq. 2), forecasts, drift budget (Eq. 9) |
| `build_agg.py` | the aggregates; corpus sizes in Section 4 |
| `run_law.py` | Table 2; totals and qualifying items in Section 4; whole-window estimates quoted in Section 5 |
| `run_null.py` | Gaussian null for the estimator (Section 5) |
| `run_facts.py` | Figure 1 item and effective months (Section 3.2) |
| `run_interleave.py` | drift-free interleaved-month test, Figure 3a, part of Table 3 (Section 5) |
| `run_ladder.py` | closed-form prediction of naive coverage by decile, Figure 3b (Section 6) |
| `run_controls.py` | Tables 5 and 6, per-population results (Section 6), Figure 5 data, variance-ratio spreads (Proposition 4), clipped interval scores; run for test years 2018 to 2021 |
| `run_sens.py` | item-level and era estimates (Section 5); estimator variants and eligibility (Section 7, Table 7) |
| `run_volume.py` | coverage by volume and age quintile (Section 6) |
| `run_rev2.py` | A: predictive evidence and recency-centred forecasts (Section 6, Figure 4); E: time-centroid gap (Section 5); G: mean and pooled estimators (Section 7); H: item-level Brier scores (Section 6); I: thresholds with recalibrated budgets (Table 7); J: conformalized quantile regression (Tables 5 and 6, Section 6) |
| `run_rev3.py` | K: Table 3 with interval-score intervals and the cluster-robust interval; M: era estimates with intervals; Q: variance ratio by decile and the discount gradient within volume terciles; R: budgets by volume quintile; S: the whole-window estimator in the drift-free test |
| `run_rev4.py` | T: local-level state-space baseline with and without the month effect (Table 6, Section 6); U: drift-free test with the estimate of rho halved and doubled (Section 5); V: evidence about next year's level for each test year (Section 6); W: L0, L1 and L3 under the mean and pooled estimators (Section 7); X: signed bursts and Y: platform-wide month shocks (Section 7); Z: evidence about next year under the local-level forecaster (Section 6); A: drift-free test with the mean and pooled estimators (Section 5); F: the single-month example (Section 3.2); L: half-year rating-change alerts per item-year with AR(1) month effects, uniform widening and additive terms, and power at a matched alert rate (Table 4, Section 5); G: evidence about the present with AR(1) month effects (Sections 1 and 5); P: the spread of Proposition 4 on every item eligible at the decision date (Section 6); I: drift-free test with AR(1) month effects under the median and pooled estimators (Section 5) |
| `run_neg.py` | point prediction and ranking (Section 7) |
| `run_boot.py` | closed form against resampling (Section 7) |
| `run_robust.py` | block-length rows of Table 7 |
| `run_diag.py` | derived statistics of Sections 5 and 6: decile agreement, the bound of Proposition 4, rank correlations over population-years, the four test years, population-level bootstrap, conformal comparisons, test-year overlap |
| `figs.py` | Figures 1 to 5 |

`run_diag.py` prints asymptotic p-values for the rank correlations; the exact
permutation p-values quoted in the paper come from `run_rev4.py P`.

## What varies between machines

Wall-clock times printed by `run_boot.py`, `run_law.py` and `run_ladder.py` depend on hardware and load. Everything else is
deterministic: every random draw (bootstraps, the exact null, gradient boosting)
uses a fixed seed, so a rerun on the same aggregates reproduces the shipped logs.
