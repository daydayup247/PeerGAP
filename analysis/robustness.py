import numpy as np
import pandas as pd
from splits import top
from cohort import cohort, DATA, OUT
from scipy.stats import spearmanr


def miss(s, c):
    a, b = top(s, 0.2), top(c, 0.1)
    return 100 * (1 - a @ b / b.sum())


p, _ = cohort()
p = p.merge(pd.read_csv(DATA / "citation_checks.csv"), on="paper_index", validate="one_to_one")
D = OUT
withdraw = []
for year, q in p.groupby("year"):
    for h in [1, 2, 3]:
        high = top(q[f"count_h{h}"], 0.1) > 0
        known = q.decision.ne("").to_numpy()
        rej = q.decision.eq("Reject").to_numpy()
        wd = q.official_status.eq("Withdrawn_Submission").to_numpy()
        desk = q.official_status.eq("Desk_Rejected_Submission").to_numpy()
        for name, elig, r in [
            ("Original known", known, rej),
            ("Exclude withdrawn", ~wd & (known | desk), rej | desk),
            ("Withdrawn as rejected", known | wd | desk, rej | wd | desk),
        ]:
            withdraw.append(
                dict(
                    policy=name,
                    year=year,
                    horizon=h,
                    overall=100 * (r & elig).sum() / elig.sum(),
                    high=100 * (high & r & elig).sum() / (high & elig).sum(),
                    high_n=int((high & elig).sum()),
                    high_rejected=int((high & r & elig).sum()),
                )
            )
w = pd.DataFrame(withdraw)
w.to_csv(D / "withdrawal_all_windows.csv", index=False)
p["repeat"] = p.duplicated("work_group", keep=False)
assert (p.decision.eq("Reject") & p.any_formal_candidate).sum() == 865
assert (p.decision.eq("Reject") & p.later_year_formal_candidate).sum() == 298
rows = []
for year, q in p.groupby("year"):
    for h in [1, 2, 3]:
        c = q[f"count_h{h}"].to_numpy()
        s = q.primary_score_mean.to_numpy()
        a, b = top(s, 0.2), top(c, 0.1)
        selfn = q[f"self_h{h}"].to_numpy()
        for name, keep, cs, rerank in [
            ("Original analysis", np.ones(len(q), bool), c, True),
            ("Remove confirmed self-citations", np.ones(len(q), bool), c - selfn, True),
            ("Exclude possible repeat submissions", ~q["repeat"].to_numpy(), c, True),
            (
                "Exclude 298 possible later publications",
                ~(q.decision.eq("Reject") & q.later_year_formal_candidate).to_numpy(),
                c,
                True,
            ),
            (
                "Use broader publication rule (exclude 865)",
                ~(q.decision.eq("Reject") & q.any_formal_candidate).to_numpy(),
                c,
                True,
            ),
            (
                "Exclude 865 and keep original groups",
                ~(q.decision.eq("Reject") & q.any_formal_candidate).to_numpy(),
                c,
                False,
            ),
        ]:
            assert (cs >= 0).all()
            value = (
                miss(s[keep], cs[keep])
                if rerank
                else 100 * np.dot(1 - a[keep], b[keep]) / b[keep].sum()
            )
            rows.append(
                dict(
                    year=year,
                    horizon=h,
                    variant=name,
                    n=int(keep.sum()),
                    missed_pct=value,
                    rho=spearmanr(s[keep], cs[keep]).statistic,
                )
            )
pd.DataFrame(rows).to_csv(OUT / "robustness.csv", index=False)
cases = (
    p[p.decision.eq("Reject")]
    .sort_values(["year", "count_h3"], ascending=[True, False])
    .groupby("year")
    .head(2)
)
cases[["year", "paper_key", "count_h3"]].to_csv(OUT / "cases.csv", index=False)
p.groupby(["year", "official_status"]).size().rename("papers").to_csv(OUT / "status.csv")

p["first"] = ~p.duplicated("work_group", keep="first")
checks = []
for year, q in p.groupby("year"):
    for name, keep, cs in [
        ("earliest", q["first"], q.count_h3),
        ("distinct_corpus", q.corpus_multiplicity <= 1, q.count_h3),
        ("distinct_corpus_no_self", q.corpus_multiplicity <= 1, q.count_h3 - q.self_h3),
    ]:
        checks.append(
            dict(
                year=year,
                rule=name,
                n=keep.sum(),
                miss_pct=miss(q.loc[keep, "primary_score_mean"], cs[keep]),
            )
        )
pd.DataFrame(checks).to_csv(OUT / "duplicates.csv", index=False)
