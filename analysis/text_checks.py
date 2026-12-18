import numpy as np
import pandas as pd

from cohort import cohort, DATA, OUT

p, _ = cohort()
g = pd.read_csv(DATA / "gaps.csv")
t = pd.read_csv(DATA / "matching_tasks.csv", keep_default_na=False)
assert t.task_id.is_unique and len(t) == 255787
finished = t[t.status == "ok"]
assert len(finished) == 255785 and finished.decision.eq("related").sum() == 39204
assert t.eligible.sum() == 3723
sel = t[t.eligible & t.retained_id.eq("")].set_index("task_id").loc[g.task_id]
np.testing.assert_array_equal(sel.decision, g.label)
np.testing.assert_array_equal(sel.paper_index, g.paper_index)
np.testing.assert_array_equal(sel.model, g.matching_model)
assert set(t.paper_index) == set(p.loc[p.in_matching_frame, "paper_index"])
flow = []
for year, q in p.groupby("year"):
    flow.append(
        dict(
            year=year,
            total=len(q),
            without_concerns=(~q.has_extracted_concern).sum(),
            without_gap=(q.has_extracted_concern & ~q.in_matching_frame).sum(),
            entered=q.in_matching_frame.sum(),
            selected=q.in_final.sum(),
        )
    )
pd.DataFrame(flow).to_csv(OUT / "text_flow.csv", index=False)
finished.groupby(["model", "decision"]).size().rename("tasks").to_csv(OUT / "task_counts.csv")
unpaired = pd.read_csv(DATA / "unpaired.csv")
k = pd.read_csv(DATA / "keyword_pairs.csv")
assert len(set(k.task_id) | set(unpaired.task_id)) == 2000
rel = pd.read_csv(DATA / "relations.csv")
strict = g.copy()
strict["y"] = strict.task_id.isin(rel.loc[rel.relation.eq("equivalent"), "task_id"]).astype(int)
extra = pd.read_csv(DATA / "zero_concern_gaps.csv")
assert len(extra) == 51 and extra.paper_index.nunique() == 28
extra["y"] = 0
limit = set(pd.read_csv(DATA / "cross_source_counts.csv").paper_index)
subsets = {
    "all": g,
    "high": g[g.high_cited],
    "non_high": g[~g.high_cited],
    "exact": strict,
    "resolved": g[~g.task_id.isin(rel.loc[rel.relation.eq("unresolved"), "task_id"])],
    "atria": g[g.matching_model.eq("Atria-Dawn")],
    "expanded": pd.concat([g, extra]),
    "exclude_five": g[~g.paper_index.isin(limit)],
}
subsets.update({f"year_{i}": g[g.lag <= i] for i in [1, 2, 3]})
rows = []
for name, q in subsets.items():
    a = q.groupby("paper_index").y.agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(20261204 if name == "exact" else 20261124)
    b = a[rng.integers(len(a), size=(5000 if name == "exact" else 2000, len(a)))].sum(1)
    lo, hi = np.quantile(100 * b[:, 0] / b[:, 1], [0.025, 0.975])
    rows.append(
        dict(
            group=name,
            gaps=len(q),
            submissions=len(a),
            matches=q.y.sum(),
            rate=100 * q.y.mean(),
            low=lo,
            high=hi,
        )
    )
pd.DataFrame(rows).to_csv(OUT / "gap_sensitivity.csv", index=False)
z = pd.read_csv(DATA / "second_model.csv")


def metrics(x, weights):

    total = weights.sum()
    a = (weights @ x) / total
    nr, nc, ar, ac, agree = a
    pe = nr * ar + (1 - nr) * (1 - ar)
    return dict(
        second_real_pct=100 * nr,
        second_random_pct=100 * nc,
        second_difference_pp=100 * (nr - nc),
        atria_real_pct=100 * ar,
        atria_random_pct=100 * ac,
        atria_difference_pp=100 * (ar - ac),
        real_model_change_pp=100 * (nr - ar),
        random_model_change_pp=100 * (nc - ac),
        difference_model_change_pp=100 * (nr - nc - ar + ac),
        real_agreement_pct=100 * agree,
        real_kappa=float((agree - pe) / (1 - pe)) if pe < 1 else None,
    )


x = np.array(
    [
        z[k].eq("related").astype(int)
        for k in ["second_real", "second_random", "atria_real", "atria_random"]
    ]
    + [z.second_real.eq(z.atria_real).astype(int)]
).T
w = z.analysis_weight.to_numpy()
_, oi = np.unique(z.paper_index, return_inverse=True)
_, di = np.unique(z.donor_paper_index, return_inverse=True)
point = metrics(x, w)
rng = np.random.default_rng(2026112409)
boot = {"source": [], "source_and_donor": []}
for _ in range(2000):
    sw = rng.poisson(1, oi.max() + 1)[oi]
    dw = rng.poisson(1, di.max() + 1)[di]
    for label, weights in [("source", w * sw), ("source_and_donor", w * sw * dw)]:
        boot[label].append(metrics(x, weights))
rows = []
for label, reps in boot.items():
    for key, value in point.items():
        lo, hi = np.nanquantile([v[key] for v in reps], [0.025, 0.975])
        rows.append(dict(cluster=label, metric=key, value=value, low=lo, high=hi))
pd.DataFrame(rows).to_csv(OUT / "model_intervals.csv", index=False)
