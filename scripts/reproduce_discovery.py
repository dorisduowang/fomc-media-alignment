"""Offline replication of the archived 33 meetings. No temporal holdout estimates."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
UPDATE = ROOT / "MakkaPakka update"
AUDIT = UPDATE / "handoff/gdelt_2015_2025_q1_v1/volatility_window_audit.csv"


def reproduce():
    panel = pd.read_csv(ROOT / "results/tables/panel_meeting.csv", parse_dates=["meeting_date"])
    archived = panel.loc[panel.source.eq("gdelt"), ["meeting_date", "sim_m2", "vol_post", "vix_pre"]]
    audit = pd.read_csv(AUDIT, parse_dates=["meeting_date"])
    frame = archived.merge(audit, on="meeting_date", validate="one_to_one").sort_values("meeting_date")
    if (len(frame) != 33 or frame.isna().any().any()
            or not frame.meeting_date.between("2015-03-18", "2019-03-20").all()):
        raise ValueError("Unexpected archived discovery sample")
    for row in frame.itertuples():
        pre, post = map(lambda s: pd.to_datetime(s.split("|")), (row.pre_dates, row.strict_dates))
        if (pre.nunique() != 5 or post.nunique() != 5 or not pre.max() < row.meeting_date < post.min()):
            raise ValueError("Invalid five-return event window")
    raw = pd.read_parquet(UPDATE / "data_reference/per_meeting.parquet")
    raw["meeting_date"] = pd.to_datetime(raw.meeting_date)
    wide = raw[raw.source.eq("gdelt")].pivot(index="meeting_date", columns="lag_days", values="cosine_sim")
    scores = wide.loc[frame.meeting_date, list(range(-3, 4))]
    if not np.isfinite(scores).all().all():
        raise ValueError("Incomplete seven-lag sample")
    np.testing.assert_allclose(scores[-2], frame.sim_m2)
    y = frame.vol_post_strict_5
    stats = []
    for controls in ([], ["vol_pre_5"], ["vol_pre_5", "vix_pre"]):
        design = sm.add_constant(frame[["sim_m2", *controls]])
        model = sm.OLS(y, design).fit(cov_type="HC3", use_t=True)
        scale = frame.sim_m2.std(ddof=1) * 100
        lo, hi = model.conf_int().loc["sim_m2"] * scale
        stats.append(dict(controls="+".join(controls) or "none", n=len(y),
                          effect_pp=model.params.sim_m2 * scale, lo=lo, hi=hi,
                          p=model.pvalues.sim_m2))
    # Match the archived float32 similarity matrix and fixed-seed diagnostic.
    x = scores.to_numpy(dtype=np.float32)
    x = x - x.mean(axis=0)
    x /= np.sqrt((x ** 2).sum(axis=0))
    z = (y - y.mean()).to_numpy()
    z /= np.linalg.norm(z)
    rng = np.random.default_rng(20261114)
    observed = abs((z @ x)[1])
    extreme = sum(np.abs(rng.permutation(z) @ x).max() >= observed for _ in range(20_000))
    return (pd.DataFrame(stats), pearsonr(y, frame.sim_m2).statistic,
            (1 + extreme) / 20_001, frame.sim_m2.corr(frame.vol_post))


if __name__ == "__main__":
    estimates, r, adjusted, legacy = reproduce()
    print("Archived GKG scores, 33 meetings, exploratory, no holdout.")
    print(f"Rolling-window r = {legacy:.6f}, strict r = {r:.6f}, seven-lag permutation p = {adjusted:.6f}")
    print("Annualized volatility percentage points per SD of similarity, HC3 with t intervals")
    print(estimates.to_string(index=False))
