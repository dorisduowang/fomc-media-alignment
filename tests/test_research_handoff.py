"""Offline regressions for public checks and the cloud write boundary."""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.prepare_inputs import calendar_checks, nyt_document
from scripts.reproduce_discovery import reproduce


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "MakkaPakka update/Jerry_GDELT_2015_2025_workflow.ipynb"


def test_archived_sample_estimates():
    models, r, adjusted, legacy = reproduce()
    assert models.n.tolist() == [33] * 3
    np.testing.assert_allclose(models.effect_pp, [3.918589, -0.534442, -1.120797], atol=1e-5)
    np.testing.assert_allclose([r, adjusted, legacy], [.366338, .124644, .564939], atol=1e-5)


def test_nyt_timezone_and_text():
    doc = nyt_document(dict(uri="nyt://article/abc", pub_date="2018-01-01T01:30:01Z",
                            title="Title", abstract=None, snippet="Summary", web_url="example"))
    assert doc["doc_date"] == "2017-12-31"
    assert doc["doc_id"] == "nyt_abc"
    assert doc["text"] == "Title Summary"
    with pytest.raises(ValueError, match="time zone"):
        nyt_document({"pub_date": "2020-12-01T05:30:00"})


def test_candidate_dates_and_calendar_agree():
    coverage = pd.read_csv(ROOT / "docs/coverage.tsv", sep="\t", parse_dates=["meeting_date", "lag_m2_day"])
    requests = pd.read_csv(ROOT / "docs/candidate_dates.tsv", sep="\t",
                           parse_dates=["anchor_meeting_date", "pseudo_date", "predictor_date"])
    assert coverage.meeting_date.nunique() == len(coverage) == 88
    assert (coverage.meeting_date - coverage.lag_m2_day).eq(pd.Timedelta(days=2)).all()
    active = coverage[coverage.planned_shards.gt(0)]
    assert len(active) == 86
    assert active.nyt_records.gt(0).sum() == 74
    assert active.in_plan_dates.eq(0).sum() == 27
    assert requests.predictor_date.nunique() == len(requests) == 295
    assert (~requests.in_plan).sum() == 236
    assert (requests.pseudo_date - requests.predictor_date).eq(pd.Timedelta(days=2)).all()
    assert not requests.pseudo_date.isin(coverage.meeting_date).any()
    assert requests.pseudo_date.dt.weekday.eq(requests.anchor_meeting_date.dt.weekday).all()
    assert requests.pseudo_date.dt.to_period("M").eq(requests.anchor_meeting_date.dt.to_period("M")).all()
    included = requests.groupby("anchor_meeting_date").in_plan.sum()
    assert active.meeting_date.map(included).eq(active.in_plan_dates).all()


def test_calendar_drops_unavailable_anchor_and_keeps_partial_day():
    calendar = pd.Series(pd.to_datetime(["2019-05-01", "2019-06-19"]))
    shards = {pd.Timestamp("2019-04-29"): 85, pd.Timestamp("2019-05-06"): 96}
    coverage, requests = calendar_checks(calendar, shards, {}, pd.bdate_range("2019-01-01", "2020-01-01").values)
    assert coverage.planned_shards.tolist() == [85, 0]
    assert coverage.in_plan_dates.tolist() == [1, 0]
    assert requests.anchor_meeting_date.eq(calendar[0]).all()


def test_cloud_writes_stop_before_any_external_operation():
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    operations = ("s3.put_", "s3.upload_file(", "run(pilot_cmd)", "run(full_cmd)", "emr.run_job_flow(",
                  '"s3", "sync", origin')
    blocked = []

    def refuse():
        raise RuntimeError("blocked locally")

    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        compile(source, "<workflow>", "exec")
        if any(token in source for token in operations):
            assert source.startswith("require_cloud_write()\n")
            with pytest.raises(RuntimeError, match="blocked locally"):
                exec(source, {"require_cloud_write": refuse})
            blocked.append(source)
    assert len(blocked) == 6


def test_guard_checks_run_identity_and_explicit_permission():
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    source = next("".join(c["source"]) for c in cells if "def require_cloud_write" in "".join(c["source"]))
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
                and n.name == "require_cloud_write")
    env = dict(MP_RUN_ID="check", MP_AWS_ACCOUNT_ID="123", MP_RUN_BUCKET="run")
    from types import SimpleNamespace
    scope = dict(os=SimpleNamespace(environ=env), RUN_ID="check", identity={"Account": "123", "Arn": "test"},
                 RUN_BUCKET="run", SOURCE_BUCKET="source")
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<guard>", "exec"), scope)
    guard = scope["require_cloud_write"]
    with pytest.raises(RuntimeError):
        guard()
    env["MP_ALLOW_CLOUD_WRITE"] = "1"
    guard()
    for key in ("MP_RUN_ID", "MP_AWS_ACCOUNT_ID", "MP_RUN_BUCKET"):
        old = env[key]
        env[key] = "wrong"
        with pytest.raises(RuntimeError):
            guard()
        env[key] = old
    scope["SOURCE_BUCKET"] = "run"
    with pytest.raises(RuntimeError):
        guard()
