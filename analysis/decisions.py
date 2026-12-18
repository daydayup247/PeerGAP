import numpy as np
import pandas as pd
from splits import top
from cohort import cohort, OUT


def metrics(reject, known, w, policy):
    eligible = known if policy == "exclude_unknown" else np.ones(len(known), bool)
    outcome = reject if policy == "exclude_unknown" else reject | ~known
    base = outcome[eligible].mean()
    high = np.dot(w, outcome) / np.dot(w, eligible)
    return np.array([100 * base, 100 * high, high / base, 100 * (high - base)])


p, _ = cohort()
rows = []
for year, q in p.groupby("year"):
    q = q.reset_index(drop=True)
    groups = [g.index.to_numpy() for _, g in q.groupby("work_group", sort=True)]
    rej = q.decision.eq("Reject").to_numpy()
    known = q.decision.ne("").to_numpy()
    cit = q.count_h3.to_numpy()
    for policy in ["exclude_unknown", "all_unknown_as_rejected"]:
        rng = np.random.default_rng(np.random.SeedSequence([20261124, int(year), 4]))
        point = metrics(rej, known, (top(cit, 0.1) > 0).astype(float), policy)
        vals = []
        for _ in range(2000):
            ids = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
            vals.append(
                metrics(rej[ids], known[ids], (top(cit[ids], 0.1) > 0).astype(float), policy)
            )
        lo, hi = np.quantile(vals, [0.025, 0.975], axis=0)
        for j, key in enumerate(
            ["overall_rejected_pct", "high_cited_rejected_pct", "risk_ratio", "difference_pp"]
        ):
            rows.append(
                dict(year=year, policy=policy, metric=key, estimate=point[j], low=lo[j], high=hi[j])
            )
pd.DataFrame(rows).to_csv(OUT / "decision_intervals.csv", index=False)

known = p.decision.ne("")
rejected = p.decision.eq("Reject")
pd.DataFrame(
    [
        dict(
            known=known.sum(),
            rejected=rejected.sum(),
            rejection_pct=100 * rejected.sum() / known.sum(),
            withdrawn=p.withdrawn.sum(),
            withdrawn_missing=(p.withdrawn & ~known).sum(),
        )
    ]
).to_csv(OUT / "overall_decisions.csv", index=False)
