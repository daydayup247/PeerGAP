from pathlib import Path
import argparse

import json


from collections import Counter

import numpy as np
import pandas as pd

from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
HERE = ROOT / "results" / "splits"
HERE.mkdir(parents=True, exist_ok=True)
SEED = 20261124


def top(x, fraction):
    x = np.asarray(x, float)
    assert np.isfinite(x).all()
    k = int(np.floor(len(x) * fraction))
    assert k > 0
    boundary = np.partition(x, len(x) - k)[-k]
    w = (x > boundary).astype(float)
    eq = x == boundary
    w[eq] = (k - w.sum()) / eq.sum()
    assert np.isclose(w.sum(), k) and np.all((w >= 0) & (w <= 1))
    return w


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def split(scores, rng):

    n = np.isfinite(scores).sum(axis=1)
    order = np.argsort(np.where(np.isfinite(scores), rng.random(scores.shape), 2), axis=1)
    shuffled = np.take_along_axis(scores, order, axis=1)
    na = n // 2 + (n % 2) * rng.integers(0, 2, len(n))
    mask = np.arange(scores.shape[1])[None, :] < na[:, None]
    a = np.where(mask, shuffled, 0).sum(axis=1) / na
    b = np.where(~mask & np.isfinite(shuffled), shuffled, 0).sum(axis=1) / (n - na)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return a, b


def pack(q, reviews):
    groups = reviews.groupby("paper_index", sort=False).primary_score.apply(list)
    lists = [groups[i] for i in q.paper_index]
    out = np.full((len(q), max(map(len, lists))), np.nan)
    for i, x in enumerate(lists):
        out[i, : len(x)] = x
    assert (np.isfinite(out).sum(axis=1) >= 2).all()
    return out


def stats(values, prefix):
    return {
        prefix + "_mean": float(np.mean(values)),
        prefix + "_p025": float(np.quantile(values, 0.025)),
        prefix + "_p975": float(np.quantile(values, 0.975)),
    }


def verify_functions():

    np.testing.assert_allclose(top([9, 8, 8, 8, 0], 0.4), [1, 1 / 3, 1 / 3, 1 / 3, 0])

    x = np.arange(100)
    assert np.isclose(top(x, 0.2) @ top(x, 0.1), 10)
    assert np.isclose(top(x, 0.2) @ top(-x, 0.1), 0)

    s = np.array([[1.0, 2.0, 9.0, np.nan], [1.0, 2.0, 3.0, 4.0]])
    rng = np.random.default_rng(54)
    aa, bb = [], []
    for _ in range(6000):
        a, b = split(s, rng)
        assert any(np.isclose(a[0] * na + b[0] * (3 - na), 12) for na in [1, 2])
        assert np.isclose(a[1] + b[1], 5)
        aa.append(a[0])
        bb.append(b[0])
    assert abs(np.mean(aa) - 4) < 0.12 and abs(np.mean(bb) - 4) < 0.12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repetitions", type=int, default=1000)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--inner-splits", type=int, default=20)
    args = ap.parse_args()
    verify_functions()
    p = pd.read_csv(DATA / "submissions.csv").copy()
    original = pd.concat(
        [pd.read_csv(DATA / "scores.csv"), pd.read_csv(DATA / "earlier_scores.csv")]
    )
    p["primary_score_mean"] = p.paper_index.map(
        original.groupby("paper_index").primary_score.mean()
    )
    clean = pd.read_csv(DATA / "scores.csv")
    records, reliability, diagnostics = [], [], []
    for variant in ["unique_reviewers_latest_update", "exclude_two_ambiguous_papers"]:
        rr = clean
        pp = p[~p.paper_index.isin([250, 378])] if variant.startswith("exclude") else p
        for year, q in pp.groupby("year"):
            scores = pack(q, rr)
            nreviews = np.isfinite(scores).sum(axis=1)
            full = np.nanmean(scores, axis=1)
            targets = {h: top(q[f"count_h{h}"], 0.1) for h in [1, 2, 3]}
            diagnostics.append(
                dict(
                    variant=variant,
                    year=int(year),
                    n=len(q),
                    unique_work_groups=int(q.work_group.nunique()),
                    review_count_distribution=json.dumps(dict(Counter(map(int, nreviews)))),
                    mean_score_changes=int(
                        (np.abs(full - q.primary_score_mean.to_numpy()) > 1e-12).sum()
                    ),
                )
            )
            rng = np.random.default_rng(SEED + int(year))
            for rep in range(args.repetitions):
                a, b = split(scores, rng)
                wa, wb = top(a, 0.1), top(b, 0.2)
                missed_review = 100 * (1 - wb @ wa / wa.sum())
                pr, sr = corr(a, b), corr(rankdata(a), rankdata(b))
                reliability.append(
                    dict(
                        variant=variant,
                        year=int(year),
                        repetition=rep,
                        pearson_half=pr,
                        spearman_half=sr,
                        sb_pearson_approx=2 * pr / (1 + pr),
                        ceiling_pearson_approx=np.sqrt(max(0, 2 * pr / (1 + pr))),
                        sb_rank_approx=2 * sr / (1 + sr),
                        ceiling_rank_approx=np.sqrt(max(0, 2 * sr / (1 + sr))),
                    )
                )
                for h, target in targets.items():
                    missed_cite = 100 * (1 - wb @ target / target.sum())
                    records.append(
                        dict(
                            variant=variant,
                            year=int(year),
                            horizon=h,
                            repetition=rep,
                            n=len(q),
                            target_mass=float(target.sum()),
                            review_mismatch_pct=missed_review,
                            citation_mismatch_pct=missed_cite,
                            difference_pp=missed_cite - missed_review,
                            full_panel_mismatch_pct=100
                            * (1 - top(full, 0.2) @ target / target.sum()),
                        )
                    )
            print(f"Completed {variant} {year}", flush=True)
    draws = pd.DataFrame(records)
    draws.to_csv(HERE / "split_draws.csv", index=False)
    rel = pd.DataFrame(reliability)
    rel.to_csv(HERE / "reliability_draws.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(HERE / "cohort_audit.csv", index=False)
    summary = []
    for (variant, year, h), d in draws.groupby(["variant", "year", "horizon"]):
        summary.append(
            dict(
                variant=variant,
                year=year,
                horizon=h,
                n=int(d.n.iloc[0]),
                full_panel_mismatch_pct=float(d.full_panel_mismatch_pct.iloc[0]),
                **{
                    k: v
                    for col in ["review_mismatch_pct", "citation_mismatch_pct", "difference_pp"]
                    for k, v in stats(d[col], col).items()
                },
            )
        )

    for (variant, h), g in draws.groupby(["variant", "horizon"]):
        pooled = (
            g.assign(
                review_num=g.review_mismatch_pct * g.target_mass,
                cite_num=g.citation_mismatch_pct * g.target_mass,
            )
            .groupby("repetition")
            .agg(
                mass=("target_mass", "sum"),
                review=("review_num", "sum"),
                citation=("cite_num", "sum"),
            )
        )
        rv, cv = pooled.review / pooled.mass, pooled.citation / pooled.mass
        summary.append(
            dict(
                variant=variant,
                year="pooled",
                horizon=h,
                n=int(g.groupby("year").n.first().sum()),
                full_panel_mismatch_pct=float(
                    np.average(g.full_panel_mismatch_pct, weights=g.target_mass)
                ),
                **stats(rv, "review_mismatch_pct"),
                **stats(cv, "citation_mismatch_pct"),
                **stats(cv - rv, "difference_pp"),
            )
        )
    pd.DataFrame(summary).to_csv(HERE / "split_summary.csv", index=False)
    rs = []
    for (variant, year), d in rel.groupby(["variant", "year"]):
        rs.append(
            dict(
                variant=variant,
                year=year,
                **{k: v for col in rel.columns[3:] for k, v in stats(d[col], col).items()},
            )
        )
    pd.DataFrame(rs).to_csv(HERE / "reliability_summary.csv", index=False)

    boot = []
    for year, q in p.groupby("year"):
        scores = pack(q, clean)
        counts = q[["count_h1", "count_h2", "count_h3"]].to_numpy()
        _, group_id = np.unique(q.work_group, return_inverse=True)
        members = [np.flatnonzero(group_id == j) for j in range(group_id.max() + 1)]
        rng = np.random.default_rng(SEED + 100000 + int(year))
        for rep in range(args.bootstrap):
            selected_groups = rng.integers(0, len(members), len(members))
            idx = np.concatenate([members[j] for j in selected_groups])
            targets = np.stack([top(counts[idx, h], 0.1) for h in range(3)])
            vals = []
            for inner in range(args.inner_splits):
                original_a, original_b = split(scores, rng)
                a, b = original_a[idx], original_b[idx]
                wa, wb = top(a, 0.1), top(b, 0.2)
                mr = 100 * (1 - wb @ wa / wa.sum())
                mc = 100 * (1 - targets @ wb / targets.sum(axis=1))
                vals.append(np.r_[mr, mc, mc - mr])
            means = np.mean(vals, axis=0)
            for h in range(3):
                boot.append(
                    dict(
                        year=int(year),
                        horizon=h + 1,
                        replicate=rep,
                        review_mismatch_pct=means[0],
                        citation_mismatch_pct=means[1 + h],
                        difference_pp=means[4 + h],
                    )
                )
            if (rep + 1) % 200 == 0:
                print(f"Bootstrap {year}: {rep+1}/{args.bootstrap}", flush=True)
    bd = pd.DataFrame(boot)
    bd.to_csv(HERE / "bootstrap_draws.csv", index=False)
    bs = []
    for (year, h), d in bd.groupby(["year", "horizon"]):
        bs.append(
            dict(
                year=year,
                horizon=h,
                bootstrap_replicates=args.bootstrap,
                inner_splits=args.inner_splits,
                **{
                    k: v
                    for col in ["review_mismatch_pct", "citation_mismatch_pct", "difference_pp"]
                    for k, v in stats(d[col], col).items()
                },
            )
        )
    pd.DataFrame(bs).to_csv(HERE / "bootstrap_summary.csv", index=False)
    print(
        pd.DataFrame(summary)
        .query("variant == 'unique_reviewers_latest_update'")
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
