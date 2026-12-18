import numpy as np
import pandas as pd
from splits import top
from cohort import cohort, DATA, OUT
from collections import Counter
from scipy.stats import rankdata, spearmanr

SEED = 20261126
HERE = OUT / "topics"
HERE.mkdir(exist_ok=True)


def evaluate(score, cit):
    a = top(score, 0.2)
    b = top(cit, 0.1)
    return dict(
        n=len(score),
        score_places=int(np.floor(len(score) * 0.2)),
        citation_places=int(np.floor(len(score) * 0.1)),
        missed_pct=float(100 * np.dot(1 - a, b) / b.sum()),
        rho=float(spearmanr(score, cit).statistic),
    )


def normalized(values, groups):
    total = np.zeros(len(values))
    counts = np.zeros(len(values))
    for ix in groups:
        if len(ix):
            total[ix] += (rankdata(values[ix], method="average") - 0.5) / len(ix)
            counts[ix] += 1
    assert (counts > 0).all()
    return total / counts


def main():
    p, _ = cohort()
    membership = (
        pd.read_csv(DATA / "keyword_membership.csv")
        .groupby("paper_index")
        .keyword_id.apply(list)
        .to_dict()
    )
    p["keywords"] = [membership.get(i, []) for i in p.paper_index]
    results = []
    members = []
    boot = []
    for y, full in p.groupby("year"):
        full = full.reset_index(drop=True)
        freq = Counter(k for keys in full.keywords for k in keys)
        for h in [1, 2, 3]:
            results.append(
                dict(
                    year=int(y),
                    horizon=h,
                    minimum=0,
                    variant="full_cohort_raw",
                    **evaluate(full.primary_score_mean.to_numpy(), full[f"count_h{h}"].to_numpy()),
                )
            )
        for minimum in [5, 10, 20]:
            vocab = {k for k, n in freq.items() if n >= minimum}
            mask = full.keywords.map(lambda x: bool(set(x) & vocab))
            q = full[mask].reset_index(drop=True)
            eligible_keys = [sorted(set(x) & vocab) for x in q.keywords]
            groups = [
                np.array([i for i, keys in enumerate(eligible_keys) if k in keys], dtype=int)
                for k in sorted(vocab)
            ]
            for k, ix in zip(sorted(vocab), groups):
                assert len(ix) == freq[k]
                members.append(dict(year=int(y), minimum=minimum, keyword=k, n=len(ix)))
            score = q.primary_score_mean.to_numpy()
            ns = normalized(score, groups)
            for h in [1, 2, 3]:
                cit = q[f"count_h{h}"].to_numpy()
                nc = normalized(cit, groups)
                for variant, s, c in [
                    ("same_sample_raw", score, cit),
                    ("keyword_citations", score, nc),
                    ("keyword_both", ns, nc),
                ]:
                    results.append(
                        dict(
                            year=int(y),
                            horizon=h,
                            minimum=minimum,
                            variant=variant,
                            **evaluate(s, c),
                        )
                    )
            if minimum == 10:
                basegroups = [g.index.to_numpy() for _, g in q.groupby("work_group", sort=True)]
                rng = np.random.default_rng(SEED + int(y))
                member_masks = [np.isin(np.arange(len(q)), ix) for ix in groups]
                cit = q.count_h3.to_numpy()
                for rep in range(1000):
                    ids = np.concatenate(
                        [basegroups[j] for j in rng.integers(0, len(basegroups), len(basegroups))]
                    )
                    bgroups = [np.flatnonzero(m[ids]) for m in member_masks]
                    bs = score[ids]
                    bc = cit[ids]
                    nc = normalized(bc, bgroups)
                    ns = normalized(bs, bgroups)
                    baseline = evaluate(bs, bc)["missed_pct"]
                    for variant, s in [("keyword_citations", bs), ("keyword_both", ns)]:
                        val = evaluate(s, nc)["missed_pct"]
                        boot.append(
                            dict(
                                year=int(y),
                                replicate=rep,
                                variant=variant,
                                missed_pct=val,
                                difference_pp=val - baseline,
                            )
                        )
            print(
                f"Finished year {y}, minimum {minimum}, eligible {len(q)}, keywords {len(groups)}",
                flush=True,
            )
    r = pd.DataFrame(results)
    r.to_csv(HERE / "results.csv", index=False)
    b = pd.DataFrame(boot)
    b.to_csv(HERE / "bootstrap_replicates.csv", index=False)
    ci = []
    for (y, v), g in b.groupby(["year", "variant"]):
        a = dict(year=int(y), variant=v)
        for field in ["missed_pct", "difference_pp"]:
            a[field + "_low"], a[field + "_high"] = map(
                float, np.quantile(g[field], [0.025, 0.975])
            )
        ci.append(a)
    pd.DataFrame(ci).to_csv(HERE / "bootstrap_intervals.csv", index=False)


if __name__ == "__main__":
    main()
