import numpy as np
import pandas as pd
from splits import top
from cohort import cohort, DATA, OUT

p, _ = cohort()
links = pd.read_csv(DATA / "citation_links.csv")
union = pd.read_csv(DATA / "cross_source_counts.csv")
limits = set(union.paper_index)
assert len(limits) == 5
assert len(links) == 409596
annual = []
for h in [1, 2, 3]:
    edges = links[links.lag <= h]
    primary = p.paper_index.map(edges.groupby("paper_index").size()).fillna(0)
    np.testing.assert_array_equal(primary, p[f"count_h{h}"])
    scholar = p.paper_index.map(
        edges[edges.in_scholar_analysis].groupby("paper_index").size()
    ).fillna(0)
    combined = p.paper_index.map(
        union[union.lag <= h].groupby("paper_index").union_count.sum()
    ).fillna(primary)
    for name, values in [("primary", primary), ("scholar", scholar), ("union", combined)]:
        for y, q in p.groupby("year"):
            target = top(values.loc[q.index], 0.1)
            selected = top(q.primary_score_mean, 0.2)
            known = q.decision.ne("") & (target > 0)
            annual.append(
                dict(
                    year=y,
                    horizon=h,
                    variant=name,
                    links=values.loc[q.index].sum(),
                    miss_pct=100 * (1 - selected @ target / target.sum()),
                    rejected_pct=100 * q.loc[known, "decision"].eq("Reject").mean(),
                )
            )
pd.DataFrame(annual).to_csv(OUT / "citation_sources.csv", index=False)
print(len(links), links.work_id.nunique())
