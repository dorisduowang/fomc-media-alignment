"""Prepare versioned local inputs and audit dates offline, without fitting models."""

import argparse
import csv
import hashlib
import json
import tempfile
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

if __package__:
    from .analysis.temporal_validation import pseudo_requests, volatility_module
else:
    from analysis.temporal_validation import pseudo_requests, volatility_module


ROOT = Path(__file__).resolve().parents[1]
UPDATE = ROOT / "MakkaPakka update"
REF = UPDATE / "data_reference"
HANDOFF = UPDATE / "handoff/gdelt_2015_2025_q1_v1"
LOCAL = ROOT / "source_data"
PRIVATE_REF = LOCAL / "reference"
NY = ZoneInfo("America/New_York")


def verify_inputs():
    entries = (ROOT / "data_reference/inputs.sha256").read_text().splitlines()
    errors = []
    for line in entries:
        digest, name = line.split("  ", 1)
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            errors.append(name)
    if errors:
        raise ValueError("Missing or changed inputs:\n" + "\n".join(errors))
    print(f"Verified {len(entries)} local inputs.")


def nyt_document(row):
    stamp = datetime.fromisoformat(row["pub_date"].replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Expected a time zone in NYT pub_date")
    day = stamp.astimezone(NY).date().isoformat()
    text = " ".join((row.get(k) or "").strip() for k in ("title", "abstract", "snippet")
                    if (row.get(k) or "").strip())
    if not row["uri"] or not text:
        raise ValueError("NYT row missing identifier or text")
    return dict(source="nyt", doc_id="nyt_" + row["uri"].split("/")[-1],
                doc_date=day, text=text, url=row["web_url"])


def prepare_nyt(folder, stage):
    """Process one representation, checking its paired export and every repeated ID."""
    seen = {}
    days = defaultdict(list)
    total = 0
    fields = ("uri", "pub_date", "title", "abstract", "snippet", "web_url")
    for year in range(2015, 2026):
        path = folder / f"nyt_federal_reserve_{year}.csv"
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        counterpart = json.loads(path.with_suffix(".json").read_text(encoding="utf-8-sig"))
        for row, pair in zip(rows, counterpart, strict=True):
            if any((row[k] or "") != (pair[k] or "") for k in fields):
                raise ValueError(f"CSV and JSON disagree in {year}")
            doc = nyt_document(row)
            total += 1
            key = doc["doc_id"]
            if key in seen:
                if seen[key] != row:
                    raise ValueError(f"Conflicting NYT document ID in {year}")
                continue
            seen[key] = row
            days[doc["doc_date"]].append(doc)
    for day, documents in days.items():
        dest = stage / "nyt" / day
        dest.mkdir(parents=True)
        with (dest / "articles.json").open("w", encoding="utf-8") as out:
            for doc in documents:
                print(json.dumps(doc, ensure_ascii=False), file=out)
    print(f"NYT: {total} rows, {len(seen)} distinct articles, {len(days)} dates.")
    return {day: len(docs) for day, docs in days.items()}


def prepare_surprises(archive, calendar, stage):
    """Return both available candidates. Choice requires a dated author decision."""
    with zipfile.ZipFile(archive) as zf, zf.open("mps.csv") as handle:
        data = pd.read_csv(handle, parse_dates=["Date"]).set_index("Date", verify_integrity=True)
    for field, definition in (("STMT", "usmpd_statement"), ("ME", "usmpd_monetary_event")):
        aligned = data[field].reindex(calendar)
        out = pd.DataFrame({"meeting_date": calendar, "mps": aligned.to_numpy()})
        out.to_csv(stage / f"{definition}.csv", index=False)
        print(f"{definition}: {aligned.notna().sum()} of {len(calendar)} dates.")


def calendar_checks(calendar, shard_counts, nyt_counts, trades):
    requests = pseudo_requests(calendar)
    dates = requests["pseudo_date"].to_numpy()
    ok = ((np.searchsorted(trades, dates, side="left") >= 10)
          & (len(trades) - np.searchsorted(trades, dates, side="right") >= 10))
    requests = requests[ok].copy()
    counts = pd.Series(shard_counts, dtype="int64")
    lag2 = calendar - pd.Timedelta(days=2)
    coverage = pd.DataFrame({"meeting_date": calendar, "lag_m2_day": lag2,
                             "planned_shards": lag2.map(counts).fillna(0).astype(int),
                             "nyt_records": lag2.dt.strftime("%Y-%m-%d").map(nyt_counts).fillna(0).astype(int)})
    eligible = coverage.loc[coverage.planned_shards.gt(0), "meeting_date"]
    requests = requests[requests.anchor_meeting_date.isin(eligible)].copy()
    requests["in_plan"] = requests.predictor_date.isin(counts.index)
    groups = requests.groupby("anchor_meeting_date").in_plan
    coverage["candidate_dates"] = calendar.map(groups.size()).fillna(0).astype(int)
    coverage["in_plan_dates"] = calendar.map(groups.sum()).fillna(0).astype(int)
    return coverage, requests


def prepare(stage):
    calendar = pd.read_csv(REF / "meetings_all88.csv", parse_dates=["meeting_date"]).meeting_date
    plan_path = PRIVATE_REF / "gdelt_download_plan.csv"
    metadata = json.loads((HANDOFF / "gdelt_download_plan_metadata.json").read_text())
    plan = pd.read_csv(plan_path, usecols=["stamp", "eastern_date"], parse_dates=["eastern_date"])
    if (hashlib.sha256(plan_path.read_bytes()).hexdigest() != metadata["plan_sha256"]
            or plan.stamp.nunique() != len(plan) or len(plan) != metadata["selected_shards"]):
        raise ValueError("Archive plan differs from the recorded version")
    nyt = prepare_nyt(LOCAL / "nyt_snapshot", stage)
    prepare_surprises(PRIVATE_REF / "monetary-policy-surprises.zip", calendar, stage)
    trades = volatility_module().load_frozen_sp500(REF / "market/SPX_daily_2014_2025.csv").date.to_numpy()
    coverage, requests = calendar_checks(calendar, Counter(plan.eastern_date), nyt, trades)
    archived = pd.read_csv(HANDOFF / "meeting_archive_coverage.csv", parse_dates=["meeting_date"])
    pd.testing.assert_series_equal(coverage.set_index("meeting_date").planned_shards.gt(0),
                                   archived.set_index("meeting_date").lag_m2_available,
                                   check_names=False)
    coverage.to_csv(stage / "coverage.tsv", sep="\t", index=False)
    requests.to_csv(stage / "candidate_dates.tsv", sep="\t", index=False)
    print(f"{len(requests)} candidate dates, {sum(~requests.in_plan)} outside the meeting plan.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--output", type=Path, default=LOCAL / "prepared-v1")
    args = parser.parse_args()
    verify_inputs()
    if args.verify_only:
        return
    output = args.output.resolve()
    if not output.is_relative_to(LOCAL.resolve()) or output.exists():
        parser.error("Use a new directory inside source_data/ for private files")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "prepared"
        stage.mkdir(mode=0o700)
        prepare(stage)
        stage.rename(output)


if __name__ == "__main__":
    main()
