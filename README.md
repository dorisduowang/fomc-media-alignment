# FOMC media alignment

How does the association between news metadata and subsequent equity volatility change when measurement windows and pre-meeting uncertainty are held fixed?

**Start here**　[两周论文执行表](docs/SPRINT.md) · [每日验收与交接](docs/STATUS.md) · [方法选择记录](docs/DECISIONS.md)

Use `main` for shared code, decisions and reviewed aggregates. Keep licensed news, credentials, individual coding sheets, submission materials and private runtime logs out of Git. Work on short branches from the current main, review the diff and link the merged change in the status log. An older handoff or export is a historical snapshot.

## Evidence and scope

- [Current evidence and manuscript guidance](paper/README.md). The reproducible exploratory analysis covers **33 meetings, March 2015 to March 2019**. The old headline correlation used overlapping returns. Use the corrected estimates for discussion.
- [Frozen temporal validation protocol](MakkaPakka%20update/analysis_protocol_extension.md). The 2015–2025 calendar contains 88 events. Archive availability caps the lag −2 sample at 33 discovery and 53 holdout meetings. Actual model counts require usable records, vectors and controls. This repository has no verified complete holdout result.
- [Coverage by meeting](docs/coverage.tsv) and [candidate non-meeting dates](docs/candidate_dates.tsv). Both are input checks, not realized analysis samples.
- [Versioned data preparation](data_reference/README.md) · [ingestion](ingestion/README.md) · [notebook](MakkaPakka%20update/Jerry_GDELT_2015_2025_workflow.ipynb) · [analysis](scripts/analysis/README.md).

## Offline checks

With the dependencies from `environment.yml` installed, run from the repository root:

```bash
make test
make discovery
```

The discovery command uses the existing public aggregates. It does not open external connections, retrieve news, launch cloud jobs or estimate the new holdout. Set `PYTHON=/path/to/python` when invoking make to select another interpreter.

## Historical materials

The [course documentation](COURSE_BASELINE.md), existing paper exports, legacy result tables, and the no-argument `make reproduce` and `snakemake all` workflows preserve the earlier project. They do not implement the frozen extension. Start new runs in a fresh location under `source_data/` and generate all outputs from one recorded version.
