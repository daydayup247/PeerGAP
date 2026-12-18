import numpy as np
import pandas as pd
from splits import top
from cohort import cohort, DATA, OUT

papers, _ = cohort()
edges = pd.read_csv(DATA / "venue_links.csv")
draws = pd.read_csv(DATA / "venue_draws.csv")
orders = {
    (t.year, t.replicate): np.fromstring(t.ordered_ids, sep=" ", dtype=int)
    for t in draws.itertuples()
}
codes = ["A*", "A", "B", "C", "Q1", "Q2", "Q3", "Q4"]
strict = {"A*", "Q1"}
broad = {"A*", "A", "Q1", "Q2"}


def metrics(f):
    u = f.drop_duplicates("work_id")
    v = u.grade.value_counts()
    n = len(u)
    rated = sum(v.get(c, 0) for c in codes)
    s = sum(v.get(c, 0) for c in strict)
    b = sum(v.get(c, 0) for c in broad)
    tab = pd.crosstab(f.paper_index, f.grade).reindex(columns=codes + ["ungraded"], fill_value=0)
    ratio = lambda a, b: 100 * (a / b.replace(0, np.nan)).mean()
    st = tab["A*"] + tab.Q1
    br = st + tab.A + tab.Q2
    ra = tab[codes].sum(axis=1)
    vals = [
        100 * s / n if n else np.nan,
        ratio(st, tab.sum(axis=1)),
        100 * s / rated if rated else np.nan,
        ratio(st, ra),
        100 * b / rated if rated else np.nan,
        ratio(br, ra),
        ratio(tab["A*"], tab[["A*", "A", "B", "C"]].sum(axis=1)),
        ratio(tab.Q1, tab[["Q1", "Q2", "Q3", "Q4"]].sum(axis=1)),
    ]
    return dict(
        papers=f.paper_index.nunique(),
        edges=len(f),
        unique_citers=n,
        rated_citers=rated,
        strict_citers=s,
        unrated_citers=n - rated,
        **{f"m{i}": x for i, x in enumerate(vals)},
    )


h = 3
groups = {k: set() for k in ["all", "missed", "other_leaders", "middle_40_60"]}
ns = {}
for y, q in papers.groupby("year"):
    a = top(q.primary_score_mean, 0.2)
    b = top(q[f"count_h{h}"], 0.1)
    mid = top(q[f"count_h{h}"], 0.6) - top(q[f"count_h{h}"], 0.4)
    for name, mask in [
        ("all", np.ones(len(q), bool)),
        ("missed", (b > 0) & (a < 1)),
        ("other_leaders", (b > 0) & (a == 1)),
        ("middle_40_60", mid > 0),
    ]:
        groups[name].update(q.loc[mask, "paper_index"])
    ns[int(y)] = int(((b > 0) & (a < 1)).sum())
fixed = []
ties = pd.read_csv(DATA / "venue_ties.csv")
for name, ids in groups.items():
    eg = edges[edges.paper_index.isin(ids)]
    counts = eg.groupby("paper_index").size().rename("edges").reset_index()
    counts = counts.merge(
        ties[ties.group.eq(name)][["paper_index", "tie_order"]], on="paper_index", how="left"
    )
    top5 = set(
        counts.sort_values(
            ["edges", "tie_order", "paper_index"], ascending=[False, True, True]
        ).paper_index.head(5)
    )
    for reg, f in [
        ("original", eg),
        ("remove_self", eg[~eg.self]),
        ("drop_top5", eg[~eg.paper_index.isin(top5)]),
    ]:
        fixed.append(dict(group=name, regime=reg, **metrics(f)))
random = []
positions = edges.groupby("paper_index").indices
for rep in range(1000):
    ids = np.concatenate([orders[y, rep][:n] for y, n in ns.items()])
    assert len(ids) == sum(ns.values()) and len(np.unique(ids)) == len(ids)
    idx = np.sort(np.concatenate([positions[i] for i in ids if i in positions]))
    random.append(metrics(edges.iloc[idx]))
result = pd.DataFrame(fixed)
cols = ["m" + str(i) for i in range(8)]
result = pd.concat(
    [
        result,
        pd.DataFrame(
            [dict(group="random", regime="original", **pd.DataFrame(random)[cols].mean().to_dict())]
        ),
    ],
    ignore_index=True,
)
result.rename(
    columns=dict(
        zip(
            cols,
            [
                "strict_all_pooled",
                "strict_all_mean",
                "strict_rated_pooled",
                "strict_rated_mean",
                "broad_rated_pooled",
                "broad_rated_mean",
                "conference_mean",
                "journal_mean",
            ],
        )
    )
).to_csv(OUT / "venues.csv", index=False)

pooled = []
for h in [1, 2, 3]:
    for label in ["missed", "other_leaders"]:
        ids = []
        for _, q in papers.groupby("year"):
            selected = top(q.primary_score_mean, 0.2)
            high = top(q[f"count_h{h}"], 0.1) > 0
            mask = (selected < 1) if label == "missed" else (selected == 1)
            ids.extend(q.loc[mask & high, "paper_index"])
        u = edges[edges.lag.le(h) & edges.paper_index.isin(ids)].drop_duplicates("work_id")
        pooled.append(
            dict(
                horizon=h,
                group=label,
                strict_pct=100 * u.grade.isin(strict).mean(),
                broad_pct=100 * u.grade.isin(broad).mean(),
            )
        )
pd.DataFrame(pooled).to_csv(OUT / "venue_windows.csv", index=False)
