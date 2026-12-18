import numpy as np
import pandas as pd
from splits import top
from cohort import cohort, OUT
from splits import split, pack


def bins(x):

    cumulative = [np.ones(len(x))] + [top(x, k / 10) for k in range(9, 0, -1)] + [np.zeros(len(x))]
    b = np.array([cumulative[i] - cumulative[i + 1] for i in range(10)])
    assert np.all(b >= -1e-10)
    np.testing.assert_allclose(b.sum(axis=0), 1)
    return b


def curve(x, t):
    b = bins(x)
    return 100 * (b @ t) / b.sum(axis=1)


p, r = cohort()
composition = []
rows = []
for year, q in p.groupby("year"):
    scores = pack(q, r)
    s = q.primary_score_mean.to_numpy()
    mass = bins(s).sum(axis=1)
    for h in (1, 2, 3):
        c = q[f"count_h{h}"].to_numpy()
        target = top(c, 0.1)
        rng = np.random.default_rng(20261124 + int(year))
        draws = []
        for rep in range(1000):
            a, b = split(scores, rng)
            draws.append([curve(b, target), curve(b, top(a, 0.1))])
        draws = np.array(draws)
        full = curve(s, target)
        _, gid = np.unique(q.work_group, return_inverse=True)
        members = [np.flatnonzero(gid == j) for j in range(gid.max() + 1)]
        rng = np.random.default_rng(20261124 + 100000 + int(year))
        boot = []
        for rep in range(2000):
            ix = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
            boot.append(curve(s[ix], top(c[ix], 0.1)))
        for series, mean, lo, hi in [
            ("full_score_citation", full, *np.quantile(boot, [0.025, 0.975], axis=0)),
            (
                "half_score_citation",
                draws[:, 0].mean(axis=0),
                *np.quantile(draws[:, 0], [0.025, 0.975], axis=0),
            ),
            (
                "half_score_reviewer",
                draws[:, 1].mean(axis=0),
                *np.quantile(draws[:, 1], [0.025, 0.975], axis=0),
            ),
        ]:
            for j in range(10):
                rows.append(
                    dict(
                        year=year,
                        horizon=h,
                        series=series,
                        decile=j + 1,
                        bin_mass=mass[j],
                        pct=mean[j],
                        low=lo[j],
                        high=hi[j],
                    )
                )
        groups = bins(s)
        missed = target * (1 - top(s, 0.2))
        known = q.decision.ne("").to_numpy()
        accepted = q.decision.str.startswith("Accept").to_numpy()
        for label, mask in [
            ("1-5", groups[:5].sum(0)),
            ("6", groups[5]),
            ("7-8", groups[6:8].sum(0)),
            ("9-10", groups[8:].sum(0)),
        ]:
            weights = target * mask
            composition.append(
                dict(
                    year=year,
                    horizon=h,
                    deciles=label,
                    high_weight=weights.sum(),
                    high_share=100 * weights.sum() / target.sum(),
                    share_of_missed=100 * weights.sum() / missed.sum() if label != "9-10" else 0,
                    known_weight=weights @ known,
                    accepted_weight=weights @ accepted,
                    acceptance_pct=100 * (weights @ accepted) / (weights @ known),
                )
            )
pd.DataFrame(rows).to_csv(OUT / "deciles.csv", index=False)
pd.DataFrame(composition).to_csv(OUT / "composition.csv", index=False)

known = p.decision.ne("")
out = {
    "overall_rejected": int(p.decision.eq("Reject").sum()),
    "overall_known": int(known.sum()),
    "overall_rejection_pct": 100 * p.decision.eq("Reject").sum() / known.sum(),
}
q = p[p.year == 2022]
scores = pack(q, r)
_, gid = np.unique(q.work_group, return_inverse=True)
members = [np.flatnonzero(gid == j) for j in range(gid.max() + 1)]
rng = np.random.default_rng(20261125)
diffs = []
for rep in range(1000):
    ix = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
    ss = scores[ix]
    tt = top(q.count_h3.to_numpy()[ix], 0.1)
    ds = []
    for k in range(20):
        a, b = split(ss, rng)
        pred = top(b, 0.1)
        ds.append(100 * np.dot(pred, top(a, 0.1) - tt) / pred.sum())
    diffs.append(np.mean(ds))
    if rep % 200 == 0:
        print("cluster bootstrap", rep, flush=True)
out["highest_decile_reviewer_minus_citation_2022_ci"] = np.quantile(diffs, [0.025, 0.975]).tolist()

lo, hi = out["highest_decile_reviewer_minus_citation_2022_ci"]
top_group = (
    pd.DataFrame(rows).query("year==2022 and horizon==3 and decile==10").set_index("series").pct
)
pd.DataFrame(
    [
        dict(
            year=2022,
            difference_pp=top_group.half_score_reviewer - top_group.half_score_citation,
            low=lo,
            high=hi,
        )
    ]
).to_csv(OUT / "highest_decile.csv", index=False)
