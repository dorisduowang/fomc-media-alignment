"""Opt-in GDELT public index download. Write a separate candidate plan only."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
PAD_DAYS = 7
MASTER_URL = "https://data.gdeltproject.org/gdeltv2/masterfilelist.txt"


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-gib", type=float, default=1100)
    args = parser.parse_args()
    folder = args.output.resolve()
    if not folder.is_relative_to((ROOT / "source_data").resolve()) or folder.exists():
        parser.error("Choose a new comparison directory under source_data/")
    folder.mkdir(parents=True)
    PLAN_FILE = folder / "gdelt_download_plan.csv"
    PLAN_META_FILE = folder / "gdelt_download_plan_metadata.json"
    MAX_DOWNLOAD_GIB = args.max_gib
    meetings = pd.read_csv(ROOT / "MakkaPakka update/data_reference/meetings_all88.csv",
                           parse_dates=["meeting_date"])
    target_days = {
        (meeting + pd.Timedelta(days=offset)).date()
        for meeting in meetings["meeting_date"]
        for offset in range(-PAD_DAYS, PAD_DAYS + 1)
    }
    eastern = ZoneInfo("America/New_York")
    master_digest = hashlib.sha256()
    rows = []

    with requests.get(MASTER_URL, stream=True, timeout=(30, 900)) as response:
        response.raise_for_status()
        for raw in response.iter_lines():
            master_digest.update(raw + b"\n")
            parts = raw.decode("ascii").split()
            if len(parts) != 3:
                continue
            match = re.search(r"/(\d{14})\.gkg\.csv\.zip$", parts[2], re.I)
            if match is None:
                continue
            stamp = match.group(1)
            instant = datetime.strptime(stamp, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            eastern_date = instant.astimezone(eastern).date()
            if eastern_date not in target_days:
                continue
            rows.append({
                "stamp": stamp,
                "eastern_date": eastern_date.isoformat(),
                "compressed_bytes": int(parts[0]),
                "md5": parts[1],
                "url": parts[2].replace("http://", "https://", 1),
            })

    plan = pd.DataFrame(rows).drop_duplicates("url").sort_values("stamp").reset_index(drop=True)
    planned_gib = plan["compressed_bytes"].sum() / 1024 ** 3
    assert not plan.empty
    assert plan["stamp"].is_unique
    assert plan["url"].str.endswith(".gkg.csv.zip").all()
    assert planned_gib <= MAX_DOWNLOAD_GIB
    plan.to_csv(PLAN_FILE, index=False, lineterminator="\r\n")
    plan_meta = {
        "master_url": MASTER_URL,
        "master_sha256": master_digest.hexdigest(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "pad_days": PAD_DAYS,
        "selected_shards": int(len(plan)),
        "planned_gib": float(planned_gib),
        "plan_sha256": sha256_file(PLAN_FILE),
    }
    with open(PLAN_META_FILE, "w", encoding="utf-8") as handle:
        json.dump(plan_meta, handle, indent=2, sort_keys=True)
    print(json.dumps(plan_meta, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
