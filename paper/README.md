# Evidence for the current manuscript

**Working title**　News Metadata and Equity Volatility Around FOMC Meetings

[Replication code](../scripts/reproduce_discovery.py) · [Analysis protocol](../MakkaPakka%20update/analysis_protocol_extension.md) · [Review record](../docs/STATUS.md)

## What the archived sample supports

The following estimates are exploratory. They use the original broad GKG scores for 33 meetings from March 18, 2015 through March 20, 2019. Run `make discovery` from the root of a clean checkout. No raw articles or network access are needed.

The predictor compares themes, organizations and people recorded two calendar days before each meeting with the minutes released afterward. It measures retrospective lexical alignment. Investors could not have constructed it from the eventual minutes at the time of the meeting.

We measure volatility as the sample standard deviation of the first five close-to-close S&P 500 log returns dated strictly after the meeting, multiplied by the square root of 252. The control uses the last five return dates strictly before the meeting. The original outcome averaged rolling standard deviations, so it included returns from before the meeting. Changing the outcome on the same 33 observations reduces the correlation from 0.565 to 0.366.

| Controls | Meetings | Change in volatility per SD of alignment | 95% interval | Two-sided p |
|---|---:|---:|---:|---:|
| None | 33 | +3.92 | [0.13, 7.71] | 0.043 |
| Prior volatility | 33 | −0.53 | [−4.60, 3.53] | 0.790 |
| Prior volatility and VIX | 33 | −1.12 | [−6.75, 4.51] | 0.687 |

Changes are annualized volatility percentage points. Intervals and p-values use HC3 standard errors with a t reference distribution. The conditional interval admits economically meaningful effects in either direction.

The archived search covered seven lags from −3 through +3. Comparing the absolute lag −2 correlation with the maximum absolute correlation across those lags in 20,000 re-pairings gives p = 0.125 (seed 20261114). This exploratory diagnostic assumes exchangeability. It differs from the planned time-dependent 15-lag analysis. The two p-values assess different questions.

## Scope of the extension

The prospective design changes the media filter, weighting and model fitting period. It compares direct-Fed GKG metadata with eventual minutes using domain-equal weights and a discovery-fitted TF-IDF model. The event calendar spans 88 meetings. Planned archive availability permits at most 33 discovery and 53 later observations at lag −2. A qualifying article, nonzero vector and usable market measures are required before a meeting enters a model.

The status log should identify the run, actual counts, decisions made before inspecting outcomes, and any prior exposure to pilot scores. Report the holdout before the secondary samples. Do not infer a media effect or trading strategy from an association with a later document.

## Manuscript files

The existing `main.tex`, `main.pdf`, appendix, figures and LaTeX tables are historical exports. Their rolling-window headline and 2015–2025 framing must not be copied into a new abstract. Use one dated results directory for the selected paper, and keep identifying, submission-specific drafts out of the public repository.

| Claim | Source | Check |
|---|---|---|
| Rolling outcome, original similarity and VIX | [Archived panel](../results/tables/panel_meeting.csv) | Filter to GDELT, retain 33 unique meetings |
| Strict volatility and prior controls | [Trading-date audit](../MakkaPakka%20update/handoff/gdelt_2015_2025_q1_v1/volatility_window_audit.csv) | Five separate return dates on each side |
| Seven-lag diagnostic | [Archived scores](../MakkaPakka%20update/data_reference/per_meeting.parquet) | All seven lags available for the same events |
| Calendar and candidate coverage | [Coverage](../docs/coverage.tsv) | Planned files are distinct from usable predictors |
