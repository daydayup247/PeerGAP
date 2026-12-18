import numpy as np
import pandas as pd
from splits import top
from cohort import cohort, OUT
from scipy.stats import spearmanr

SEED = 20261124
BOOT = 3000


def measure(score, early, target):
    a, e, b = top(score, 0.2), top(early, 0.2), top(target, 0.1)
    sm = 100 * np.dot(1 - a, b) / b.sum()
    em = 100 * np.dot(1 - e, b) / b.sum()
    return np.array([sm, em, sm - em])


def main():
    p, _ = cohort()
    summaries, boot_rows, weights = [], [], []
    for year, q in p.groupby("year"):
        q = q.reset_index(drop=True)
        score, early = q.primary_score_mean.to_numpy(), q.count_h1.to_numpy()
        groups = [g.index.to_numpy() for _, g in q.groupby("work_group", sort=True)]
        for endpoint, target in [
            ("cumulative_h3", q.count_h3.to_numpy()),
            ("new_years_2_3", (q.count_h3 - q.count_h1).to_numpy()),
        ]:
            point = measure(score, early, target)
            rng = np.random.default_rng(np.random.SeedSequence([SEED, int(year), 3]))
            vals = []
            for rep in range(BOOT):
                sampled = rng.integers(0, len(groups), len(groups))
                ids = np.concatenate([groups[j] for j in sampled])
                v = measure(score[ids], early[ids], target[ids])
                vals.append(v)
                boot_rows.append(
                    dict(
                        year=int(year),
                        endpoint=endpoint,
                        replicate=rep,
                        score_missed_pct=v[0],
                        early_missed_pct=v[1],
                        improvement_pp=v[2],
                    )
                )
            lo, hi = np.quantile(vals, [0.025, 0.975], axis=0)
            summary = dict(
                year=int(year),
                endpoint=endpoint,
                n=len(q),
                work_groups=len(groups),
                predictor_score_spearman=float(spearmanr(score, target).statistic),
                predictor_early_spearman=float(spearmanr(early, target).statistic),
                early_zero_count=int((early == 0).sum()),
                target_zero_count=int((target == 0).sum()),
            )
            for i, name in enumerate(["score_missed_pct", "early_missed_pct", "improvement_pp"]):
                summary[name] = float(point[i])
                summary[name + "_ci_low"] = float(lo[i])
                summary[name + "_ci_high"] = float(hi[i])
            summaries.append(summary)
    pd.DataFrame(summaries).to_csv(OUT / "early_citations.csv", index=False)


if __name__ == "__main__":
    main()
