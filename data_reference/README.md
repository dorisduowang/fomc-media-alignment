# Research inputs and version control

GitHub main is the shared reference. Select inputs by [SHA-256](inputs.sha256), never by modification time alone. The December reconciliation retained the November 8 handoff plan and November 25 NYT snapshot. The 29 local checks cover 22 NYT files, minutes, three historical market series, the full shard plan and two SF Fed reference files. Only authorized copies belong in the paths below.

| Local path from repository root | Contents |
|---|---|
| `source_data/nyt_snapshot/` | One CSV and one JSON per year, named `nyt_federal_reserve_YYYY` for 2015–2025 |
| `source_data/reference/` | `gdelt_download_plan.csv`, `USMPD.xlsx`, `monetary-policy-surprises.zip` |
| `MakkaPakka update/data_reference/` | `fomc_minutes_raw.csv` and the three files under `market/` listed in the manifest |
| `source_data/guardian/YYYY-MM-DD/` | Optional local Guardian JSON for the cloud workflow. Verify inputs separately, including rights and dates. No Guardian snapshot was verified in this handoff |

## Local setup

1. Obtain authorized inputs and arrange them according to [inputs.sha256](inputs.sha256). Use `make verify-inputs` to detect missing or changed files. Hashes identify the snapshot and do not grant access to data.
2. Run `make prepare-inputs` once. To prepare a fresh independent copy, use `python scripts/prepare_inputs.py --output source_data/check-v2`. This command refuses to replace existing output. Use the folder with the matching version in subsequent work.
3. Compare the resulting `coverage.tsv` and `candidate_dates.tsv` against the two published tables under `docs/`. The counts reflect availability only. The script never fits a model or chooses a surprise series.
4. The prepared `nyt/YYYY-MM-DD/articles.json` files contain one JSON object per line. The local adapter compares the paired CSV and JSON exports, rejects conflicting duplicate IDs, converts timestamps to New York dates, and combines available title, abstract and snippet. It does not perform a new relevance screen. Its archives are distinct from the legacy API download.
5. The two normalized surprise files come from `mps.csv` in the recorded SF Fed archive. Both provide a row for each calendar event. Pass the chosen file and its matching definition together after a dated decision. The original Bauer–Swanson series is historical only.
6. The workflow notebook reads the recorded plan and reference files without replacing them. To independently rebuild an index for comparison, run `python scripts/rebuild_plan.py --output source_data/index-comparison`. This opt-in command downloads the public index only. Never silently substitute a refreshed plan for a frozen one.

### Reading the two public tables

- `docs/coverage.tsv` reports each meeting, its lag −2 media date, planned GKG shard count, unique NYT article count, number of feasible control dates for archive-eligible meetings, and count of those with planned media dates.
- `docs/candidate_dates.tsv` contains calendar candidates for matching. The predictor date is two calendar days before the pseudo-event. A true value in `in_plan` means the original plan lists that day, without establishing usable text. The additional media dates must never enter the original fitting corpus.
- The 11 partial days and 2 complete gaps are retained for audit. Only two dates have zero planned files. A failed file, empty valid archive and missing date must remain distinguishable.

## Version reconciliation

The frozen protocol, meeting calendar, market windows and plan metadata agree across the working snapshots. The October plan matches the November plan after normalizing line endings. The November policy workbooks differ from the October snapshot, so the recorded pair is used together. The archived article sources and manuscript tables do not supersede the versioned scripts on main. Earlier run logs, private drafts and blind review files stay outside public version control.

## Course baseline inputs

`per_meeting.parquet` and `cosine.parquet` contain derived meeting, lag and source aggregates from the earlier analysis. The checked-in result tables and figures are snapshots from that analysis. The extension's FOMC meeting calendar is at `MakkaPakka update/data_reference/meetings_all88.csv`.

Before rebuilding the baseline tables and figures, stage the inputs below locally:

| Path | Input |
| --- | --- |
| `data_reference/market/SPX_daily_2014_2025.csv` | Frozen S&P 500 daily close file |
| `data_reference/market/VIX_2014_2025.csv` | Frozen daily VIX observations |
| `data_reference/market/mps_fomc.csv` | Monetary policy surprise series used by the baseline |
| `data_reference/sentiment.parquet` | Document-level scores from the scoring stage |
| `MakkaPakka update/data_reference/fomc_minutes_raw.csv` | Frozen meeting minutes from the Federal Reserve |
| `MakkaPakka update/data_reference/market/` | Frozen market inputs for the extension notebook |

Run `make reproduce` from the repository root after supplying the baseline inputs. The extension notebook describes the official GDELT archive download plan and staging layout. Use the comparison helper above for new plans. Keep each generated plan and its checksum with the corresponding research run.

Source references: [FOMC meeting calendars and minutes](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm), [GDELT data](https://www.gdeltproject.org/data.html), [Guardian Open Platform](https://open-platform.theguardian.com/documentation/), [NYT Article Search](https://developer.nytimes.com/docs/articlesearch-product/1/overview), [FRED VIX](https://fred.stlouisfed.org/series/VIXCLS), and [US Monetary Policy Event-Study Database](https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/).
