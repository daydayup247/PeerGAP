import math
import numpy as np
import pandas as pd
from cohort import DATA, OUT as RESULTS

OUT = RESULTS / "s12"
OUT.mkdir(exist_ok=True)
B = 3000
SEED = 20261218


def save(name, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / (name + ".csv"), index=False, float_format="%.8f")


def weights(x, k):
    x = np.asarray(x)
    assert 0 < k <= len(x)
    cutoff = np.partition(x, len(x) - k)[-k]
    higher, equal = (x > cutoff, x == cutoff)
    return higher.astype(float) + equal * ((k - higher.sum()) / equal.sum())


def load():

    def csv(name):
        return pd.read_csv(DATA / (name + ".csv"))

    p = csv("submissions").set_index("paper_index").sort_index()
    assert p.index.tolist() == list(range(8915))
    assert p.count_h3.sum() == 409596
    sc = csv("scores")
    assert len(sc) == 32442
    np.testing.assert_allclose(sc.groupby("paper_index").primary_score.mean(), p["mean"])
    p["published_score"] = (
        pd.concat([sc, csv("earlier_scores")]).groupby("paper_index").primary_score.mean()
    )
    grid = []
    for yr, q in p.groupby("year"):
        c = weights(q.count_h3, len(q) // 10)
        p.loc[q.index, "c"] = c
        p.loc[q.index, "s"] = weights(q.published_score, len(q) // 5)
        for k in [0.1, 0.2, 0.3, 0.4]:
            selected = weights(q.published_score, int(k * len(q)))
            grid.append(dict(year=yr, share=k, miss_pct=100 * (1 - selected @ c / c.sum())))
    save("selection_shares", grid)
    g, r = (csv("gaps"), csv("relations"))
    assert len(g) == 3722 and len(r) == 22876 and (g.paper_index.nunique() == 1322)
    assert not r.duplicated(["task_id", "concern_id"]).any()
    assert set(r.task_id) == set(g.task_id) and g.task_id.is_unique
    g = g.join(p[["c", "s", "n_reviewers", "std", "work_group"]], on="paper_index")
    assert g.high_cited.eq(g.c > 0).all()
    assert g.outside_top_fifth.eq((g.c > 0) & (g.s < 1)).all()
    assert g.other_high_cited.eq((g.c > 0) & (g.s == 1)).all()
    flags = pd.crosstab(r.task_id, r.relation).reindex(g.task_id) > 0
    assert not set(flags.columns) - {
        "equivalent",
        "gap_includes_review",
        "review_includes_gap",
        "different",
    }
    eq, big, small = [
        flags[name].to_numpy()
        for name in ["equivalent", "gap_includes_review", "review_includes_gap"]
    ]
    assert not np.any(~eq & big & small)
    g["strict"] = eq.astype(int)
    g["kind"] = np.select(
        [eq, big, small], ["equivalent", "gap_broader_only", "review_broader_only"], "no_match"
    )
    assert g.y.eq(eq | big | small).all() and g.y.sum() == 1459 and (eq.sum() == 432)
    paired = csv("keyword_pairs")
    v = paired.loc[paired.valid].merge(
        g[
            [
                "task_id",
                "paper_index",
                "s",
                "c",
                "high_cited",
                "outside_top_fifth",
                "other_high_cited",
                "n_reviewers",
            ]
        ],
        on=["paper_index", "task_id"],
        validate="1:1",
    )
    for key in ("real", "random"):
        v[key] = v[key + "_decision"].eq("related").astype(int)
    assert len(v) == 1717 and v.real.sum() == 664 and (v.random.sum() == 74)
    g = g.merge(csv("gap_reviewers"), on="task_id", validate="1:1", how="left")
    v = v.merge(csv("pair_reviewers"), on="task_id", validate="1:1", how="left")
    v["nd"] = v.donor_paper_index.map(p.n_reviewers)
    for frame, prefix, denominator, flag in [
        (g, "", "n_reviewers", "y"),
        (v, "real_", "n_reviewers", "real"),
        (v, "random_", "nd", "random"),
    ]:
        inclusive = frame[prefix + "m"]
        strict = frame[prefix + "eq_m" if prefix else "m_eq"]
        assert ((0 <= strict) & (strict <= inclusive) & (inclusive <= frame[denominator])).all()
        assert (inclusive.gt(0) == frame[flag]).all()
        if prefix:
            frame[prefix + "eq"] = strict.gt(0).astype(int)
        else:
            assert strict.gt(0).eq(frame.strict).all()
    return (p, g, v)


def compare_decisions(p):
    known = p.decision.notna().to_numpy()
    acc = p.decision.str.startswith("Accept", na=False).to_numpy()
    assert known.sum() == 7506 and acc.sum() == 2642
    assert np.array_equal(known, acc | p.decision.eq("Reject").to_numpy())
    years = p.year.to_numpy()
    yr = np.unique(years)
    counts = p.count_h3.to_numpy()
    scores = p["mean"].to_numpy()
    ids = pd.factorize(p.work_group)[0]
    assert ids.min() >= 0
    n = ids.max() + 1

    def calculate(indices):
        stats = []
        for y in yr:
            full = indices[years[indices] == y]
            target = weights(counts[full], len(full) // 10)
            take = known[full]
            sel = full[take]
            accept = acc[sel]
            rank = weights(scores[sel], int(accept.sum()))
            goals = target[take] > 0
            stats.append(
                [
                    len(sel),
                    accept.sum(),
                    goals.sum(),
                    (1 - rank[goals]).sum(),
                    (~accept[goals]).sum(),
                ]
            )
        vals = np.array(stats)
        vals = np.vstack([vals, vals.sum(axis=0)])
        rates = 100 * vals[:, 3:5] / vals[:, 2:3]
        return vals, np.column_stack((rates, rates[:, 0] - rates[:, 1]))

    point, stat = calculate(np.arange(len(p)))
    np.testing.assert_allclose(point[-1, [2, 4]], [855, 183])
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(B):
        m = np.bincount(rng.integers(n, size=n), minlength=n)
        boots.append(calculate(np.repeat(np.arange(len(p)), m[ids]))[1])
    lo, hi = np.quantile(boots, [0.025, 0.975], axis=0)
    rows = []
    for j, y in enumerate([*yr, "pooled"]):
        a, b, c, d, e = point[j]
        rows.append(
            dict(
                year=y,
                known=a,
                places=b,
                high=c,
                score_missed_weight=d,
                rejected=e,
                score_miss_pct=stat[j, 0],
                decision_miss_pct=stat[j, 1],
                difference_pp=stat[j, 2],
                lo=lo[j, 2],
                hi=hi[j, 2],
            )
        )
    save("decision", rows)


def subsets(t):
    return {
        "all": t,
        "high_outside": t[t.outside_top_fifth],
        "high_inside": t[t.other_high_cited],
        "high_strictly_below": t[t.high_cited & (t.s == 0)],
        "high_rejected": t[t.high_cited & t.acceptance.eq("rejected")],
        "other_citations": t[~t.high_cited],
    }


def describe(g):
    rows = []
    for key, q in subsets(g).items():
        rows.append(
            dict(
                group=key,
                n=len(q),
                papers=q.paper_index.nunique(),
                with_match=q.groupby("paper_index").y.max().sum(),
                matches=q.y.sum(),
                inclusive=100 * q.y.mean(),
                strict=100 * q.strict.mean(),
                submission_mean=100 * q.groupby("paper_index").y.mean().mean(),
                **{k: int(q.kind.eq(k).sum()) for k in g.kind.unique()},
            )
        )
    save("correspondence", rows)
    rows = []
    for target in ["y", "strict"]:

        def draws(t):
            a = t.groupby("paper_index")[target].agg(["sum", "size"]).to_numpy()
            z = a[rng.integers(len(a), size=(B, len(a)))]
            return 100 * z[:, :, 0].sum(1) / z[:, :, 1].sum(1)

        rng = np.random.default_rng(SEED)
        left = g[g.outside_top_fifth]
        right = g[g.other_high_cited]
        diff = draws(left) - draws(right)
        rows.append(
            dict(
                comparison="high_outside_minus_inside",
                target=target,
                weight="gap",
                diff=100 * (left[target].mean() - right[target].mean()),
                lo=np.quantile(diff, 0.025),
                hi=np.quantile(diff, 0.975),
            )
        )
        for size in (
            g.loc[g.high_cited & (g.s == 0), "paper_index"].nunique(),
            right.paper_index.nunique(),
        ):
            rng.integers(size, size=(B, size))
        lag = g.pivot_table(index="paper_index", columns="lag", values=target, aggfunc="mean")[
            [1, 3]
        ].dropna()
        delta = 100 * (lag[3] - lag[1]).to_numpy()
        lo, hi = np.quantile(
            delta[rng.integers(len(delta), size=(B, len(delta)))].mean(1), [0.025, 0.975]
        )
        rows.append(
            dict(
                comparison="lag3_minus_lag1",
                target=target,
                weight="submission",
                n=len(lag),
                lag1=100 * lag[1].mean(),
                lag3=100 * lag[3].mean(),
                diff=delta.mean(),
                lo=lo,
                hi=hi,
            )
        )
    save("contrasts", rows)
    common = g.groupby("paper_index").lag.agg(["min", "max"])
    ids = common.index[(common["min"] == 1) & (common["max"] == 3)]
    save(
        "paired_gap_counts",
        g[g.paper_index.isin(ids) & g.lag.isin([1, 3])]
        .groupby("lag")
        .size()
        .reset_index(name="gaps"),
    )


def paired_boot(q, cols, nboot=B):
    values = q[cols].to_numpy(float)
    i = pd.factorize(q.paper_index, sort=True)[0]
    j = pd.factorize(q.donor_paper_index, sort=True)[0]
    ni, nj = (i.max() + 1, j.max() + 1)
    rng = np.random.default_rng(SEED)

    def draw(two):
        sims = []
        for start in range(0, nboot, 100):
            n = min(100, nboot - start)
            if two:
                w = rng.poisson(1, (n, ni))[:, i] * rng.poisson(1, (n, nj))[:, j]
            else:
                w = rng.multinomial(ni, np.full(ni, 1 / ni), size=n)[:, i]
            w = w[w.sum(1) > 0]
            sims.append(w @ values / w.sum(1)[:, None])
        return np.quantile(100 * np.vstack(sims), [0.025, 0.975], axis=0)

    bounds = draw(False)
    both = draw(True)
    return {
        name: dict(
            pct=100 * values[:, k].mean(),
            lo=bounds[0, k],
            hi=bounds[1, k],
            two_lo=both[0, k],
            two_hi=both[1, k],
        )
        for k, name in enumerate(cols)
    }


def controls(v):
    rows = []
    for tag, t in subsets(v).items():
        pairs = [("inclusive", "real", "random"), ("strict", "real_eq", "random_eq")]
        for mode, a, b in pairs:
            q = t.copy()
            q["excess"] = q[a] - q[b]
            summary = paired_boot(q, [a, b, "excess"])
            rows.append(
                dict(
                    group=tag,
                    rule=mode,
                    pairs=len(q),
                    papers=q.paper_index.nunique(),
                    donors=q.donor_paper_index.nunique(),
                    real_n=q[a].sum(),
                    random_n=q[b].sum(),
                    real_pct=summary[a]["pct"],
                    random_pct=summary[b]["pct"],
                    diff_pp=summary["excess"]["pct"],
                    **{k: v for k, v in summary["excess"].items() if k != "pct"},
                )
            )
    save("matched_controls", rows)


def coverage_probability(n, m, k):
    return np.array([1 - math.comb(int(a - b), k) / math.comb(int(a), k) for a, b in zip(n, m)])


def panel(g, v):
    records, control = ([], [])
    for key, cond in [
        ("at_least_3", g.n_reviewers >= 3),
        ("at_least_4", g.n_reviewers >= 4),
        ("exactly_4", g.n_reviewers == 4),
        ("exactly_4_high_out", g.n_reviewers.eq(4) & g.outside_top_fifth),
        ("exactly_4_same_score", g.n_reviewers.eq(4) & g["std"].eq(0)),
        ("all_same_score", g["std"].eq(0)),
        ("all", g.index >= 0),
    ]:
        q = g.loc[cond].copy()
        for metric, m in [("inclusive", "m"), ("strict", "m_eq")]:
            nmatch = int((q[m] > 0).sum())
            nsingle = int((q[m] == 1).sum())
            steps = range(1, int(q.n_reviewers.min()) + 1)
            vals = np.column_stack([coverage_probability(q.n_reviewers, q[m], k) for k in steps])
            means = np.column_stack((vals, np.diff(vals, axis=1)))
            names = [f"k{k}" for k in steps] + [f"gain{k}" for k in list(steps)[1:]]
            frame = pd.DataFrame(means, columns=names)
            frame["n"] = 1
            mat = frame.groupby(q.paper_index.to_numpy()).sum().to_numpy()
            rng = np.random.default_rng(SEED)
            sims = []
            for _ in range(B // 100):
                z = mat[rng.integers(len(mat), size=(100, len(mat)))].sum(1)
                sims.append(z[:, :-1] / z[:, -1:])
            lo, hi = np.quantile(100 * np.vstack(sims), [0.025, 0.975], axis=0)
            for h, label in enumerate(names):
                records.append(
                    dict(
                        group=key,
                        rule=metric,
                        papers=len(mat),
                        gaps=len(q),
                        matched=nmatch,
                        single=nsingle,
                        metric=label,
                        pct=100 * means[:, h].mean(),
                        lo=lo[h],
                        hi=hi[h],
                        paper_mean=100 * (mat[:, h] / mat[:, -1]).mean(),
                    )
                )
    save("review_subset", records)
    for key, mask in [
        ("both_4plus", (v.n_reviewers >= 4) & (v.nd >= 4)),
        ("both_4", (v.n_reviewers == 4) & (v.nd == 4)),
        (
            "both_4plus_equal_concerns",
            (v.n_reviewers >= 4) & (v.nd >= 4) & v.original_concerns.eq(v.donor_concerns),
        ),
    ]:
        for rule, post in [("inclusive", "_m"), ("strict", "_eq_m")]:
            q = v.loc[mask].copy()
            names = []
            for arm, n in [("real", "n_reviewers"), ("random", "nd")]:
                for k in [1, 2, 3, 4]:
                    name = f"{arm}_{k}"
                    q[name] = coverage_probability(q[n], q[arm + post], k)
                    names.append(name)
                q[arm + "_gain"] = q[arm + "_4"] - q[arm + "_3"]
                names.append(arm + "_gain")
            q["increment_diff"] = q.real_gain - q.random_gain
            names.append("increment_diff")
            for name, values in paired_boot(q, names).items():
                control.append(
                    dict(
                        group=key,
                        rule=rule,
                        pairs=len(q),
                        papers=q.paper_index.nunique(),
                        donors=q.donor_paper_index.nunique(),
                        metric=name,
                        **values,
                    )
                )
    save("review_subset_controls", control)


DRAWS = 10000
rng = np.random.default_rng(SEED)


def select(x, k):
    x = np.asarray(x)
    cutoff = np.partition(x, -k, axis=-1)[..., -k, None]
    above, equal = (x > cutoff, x == cutoff)
    return above + (k - above.sum(-1, keepdims=True)) / equal.sum(-1, keepdims=True) * equal


def missmatrix(q, scores):
    n = len(q)
    cap = int(q.acc.sum())
    s = scores.loc[q.index].to_numpy()
    num = q.n_reviewers.to_numpy()
    assert np.array_equal(num, np.isfinite(s).sum(axis=1))
    np.testing.assert_allclose(np.nanmean(s, axis=1), q["mean"])
    draws = []
    for _ in range(DRAWS // 100):
        ids = rng.integers(num, size=(100, n))
        sampled = s[np.arange(n), ids]
        draws.append(select(sampled, cap))
    one = np.vstack(draws)
    fixed = {
        "random": np.full(n, cap / n),
        "one": one.mean(0),
        "mean": select(q["mean"], cap),
        "actual": q.acc.to_numpy(float),
        "later_h1": select(q.count_h1, cap),
    }
    for x in fixed.values():
        assert np.isclose(x.sum(), cap)
    return (fixed, one)


def decision(p):
    scores = pd.read_csv(DATA / "scores.csv").pivot(
        index="paper_index", columns="score_order", values="primary_score"
    )
    allcounts = []
    steps = []
    score6 = []
    same = []
    time = []
    for year, x in p.groupby("year"):
        h3 = weights(x.count_h3, len(x) // 10) > 0
        h23 = weights(x.count_h3 - x.count_h1, len(x) // 10) > 0
        q = (
            x.assign(acc=x.decision.str.startswith("Accept", na=False), h3=h3, h23=h23)
            .dropna(subset=["decision"])
            .copy()
        )
        cap = int(q.acc.sum())
        cutoff = np.sort(q["mean"])[-cap]
        fixed, one = missmatrix(q, scores)
        for key in ["h3", "h23"]:
            t = q[key].to_numpy()
            h = int(t.sum())
            miss = {k: float((1 - v[t]).sum()) for k, v in fixed.items()}
            s = (1 - one[:, t]).sum(axis=1)
            steps.append(
                dict(
                    year=year,
                    target=key,
                    known=len(q),
                    places=cap,
                    high=h,
                    **miss,
                    mcvar=s.var(ddof=1) / DRAWS,
                )
            )
        a = q[q["mean"] == 6]
        for status, b in a.groupby("acc"):
            score6.append(
                dict(
                    year=year,
                    accepted=status,
                    n=len(b),
                    acceptance_rate_with_score6_pct=100 * a.acc.mean(),
                    cutoff_for_same_places=cutoff,
                    median_cites=b.count_h3.median(),
                    high=b.h3.sum(),
                    high_pct=100 * b.h3.mean(),
                )
            )
        q["sum_scores"] = (q["mean"] * q.n_reviewers).round().astype(int)
        np.testing.assert_allclose(q.sum_scores / q.n_reviewers, q["mean"])
        w = q.groupby(["n_reviewers", "sum_scores"]).agg(
            n=("acc", "size"), places=("acc", "sum"), leaders=("h3", "sum")
        )
        w = w[(w.places > 0) & (w.places < w.n)]
        overlap = q.set_index(["n_reviewers", "sum_scores"]).index.isin(w.index)
        observed = int((q.acc & q.h3 & overlap).sum())
        expected = (w.places * w.leaders / w.n).sum()
        perm = rng.hypergeometric(
            w.leaders.to_numpy(),
            (w.n - w.leaders).to_numpy(),
            w.places.to_numpy(),
            size=(DRAWS, len(w)),
        ).sum(axis=1)
        allcounts.append(
            (year, len(w), w.n.sum(), w.places.sum(), w.leaders.sum(), observed, expected, perm)
        )
        for k in (1, 2, 3):
            window = x["count_h" + str(k)]
            previous = 0 if k == 1 else x["count_h" + str(k - 1)]
            for kind, counts in [("annual", window - previous), ("cumulative", window)]:
                c = weights(counts, len(x) // 10)
                time.append(
                    dict(
                        year=year,
                        lag=k,
                        window=kind,
                        miss_pct=100 * (1 - x.s.to_numpy() @ c / c.sum()),
                    )
                )
    raw = pd.DataFrame(steps)
    total = raw.groupby("target", as_index=False).sum(numeric_only=True)
    total["year"] = "pooled"
    ladder = pd.concat([raw, total], ignore_index=True)
    for k in fixed:
        ladder[k + "_miss_pct"] = 100 * ladder.pop(k) / ladder.high
    ladder["one_mcse_pp"] = 100 * np.sqrt(ladder.pop("mcvar")) / ladder.high
    row = ladder[(ladder.year == "pooled") & (ladder.target == "h3")].iloc[0]
    assert (row.known, row.places, row.high) == (7506, 2642, 855)
    assert np.isclose(row.actual_miss_pct, 100 * 183 / 855)
    assert np.isclose(row.mean_miss_pct, 26.19840066)
    save("capacity", ladder)
    save("score6", score6)
    save("citation_timing", time)
    allcounts.append(("pooled", *[sum((a[i] for a in allcounts)) for i in range(1, 8)]))
    for year, cells, n, slots, h, obs, expected, perm in allcounts:
        l, u = np.quantile(perm, [0.025, 0.975])
        same.append(
            dict(
                year=year,
                mixed_cells=cells,
                known=n,
                accepted=slots,
                high=h,
                actual_high_accepted=obs,
                expected_high_accepted=expected,
                observed_cover_pct=100 * obs / h,
                expected_cover_pct=100 * expected / h,
                diff_pp=100 * (obs - expected) / h,
                random_reference_count_low=l,
                random_reference_count_high=u,
            )
        )
    save("same_score_count", same)


def text_data(g):
    time = []
    for label, q in [("all", g), ("high", g[g.high_cited]), ("other", g[~g.high_cited])]:
        for k in (1, 2, 3):
            for mode, f in [("annual", q[q.lag == k]), ("cumulative", q[q.lag <= k])]:
                time.append(
                    dict(
                        group=label,
                        k=k,
                        window=mode,
                        n_gaps=len(f),
                        papers=f.paper_index.nunique(),
                        inclusive_pct=100 * f.y.mean(),
                        strict_pct=100 * f.strict.mean(),
                    )
                )
    save("gap_timing", time)


if __name__ == "__main__":
    papers, gaps, pairs = load()
    compare_decisions(papers)
    decision(papers)
    describe(gaps)
    controls(pairs)
    panel(gaps, pairs)
    text_data(gaps)
