from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
HERE = ROOT / "results" / "diagnostics"
HERE.mkdir(parents=True, exist_ok=True)
OUT = HERE
import splits as a1

rng = np.random.default_rng(20261202)


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8-sig")


def ci(x):
    return np.quantile(x, [0.025, 0.975]).tolist()


p = pd.read_csv(DATA / "submissions.csv").drop(columns=["mean", "std"])
r = pd.read_csv(DATA / "scores.csv").merge(p[["paper_index", "year"]], on="paper_index")
summ = r.groupby("paper_index").primary_score.agg(["mean", "std", "count"])
p = p.join(summ, on="paper_index")
save(
    "paper_analysis_inputs",
    p[["paper_index", "year", "work_group", "mean", "std", "count", "count_h3", "withdrawn"]],
)
save("review_count_distribution", p.groupby(["year", "count"]).size().reset_index(name="papers"))
save("rating_distribution", r.groupby(["year", "primary_score"]).size().reset_index(name="reviews"))
diagnostics = []
split_results = []
regression = []

for year, g in p.groupby("year"):
    s = a1.pack(g, r)
    n = np.isfinite(s).sum(1)
    means = np.nanmean(s, axis=1)
    grand = np.nansum(s) / n.sum()
    msw = np.nansum((s - means[:, None]) ** 2) / (n.sum() - len(n))
    msb = np.sum(n * (means - grand) ** 2) / (len(n) - 1)
    n0 = (n.sum() - (n * n).sum() / n.sum()) / (len(n) - 1)
    icc = (msb - msw) / (msb + (n0 - 1) * msw)
    for frac in [0.1, 0.2]:
        cut = np.sort(means)[-int(len(g) * frac)]
        diagnostics.append(
            dict(
                year=year,
                selection_fraction=frac,
                n=len(g),
                mean_review_count=n.mean(),
                withdrawn=g.withdrawn.sum(),
                unique_mean_scores=len(set(means)),
                score_cutoff=cut,
                cutoff_ties=sum(means == cut),
                icc_oneway_single=icc,
            )
        )
    for exclude in [False, True]:
        gg = g[~g.withdrawn] if exclude else g
        for mode in ["natural", "1v1", "2v2"]:
            q = gg[gg["count"] >= 4] if mode == "2v2" else gg
            scores = a1.pack(q, r)
            cit = q.count_h3.to_numpy()
            groups = [
                np.asarray(v)
                for v in pd.Series(np.arange(len(q)), index=q.work_group)
                .groupby(level=0)
                .apply(list)
            ]

            def evaluate(ix, reps):
                ss = scores[ix]
                target = a1.top(cit[ix], 0.1)
                acc = []
                for _ in range(reps):
                    if mode == "natural":
                        aa, bb = a1.split(ss, rng)
                    else:
                        order = np.argsort(
                            np.where(np.isfinite(ss), rng.random(ss.shape), 2), axis=1
                        )
                        shuffled = np.take_along_axis(ss, order, axis=1)
                        k = 1 if mode == "1v1" else 2
                        aa = shuffled[:, :k].mean(1)
                        bb = shuffled[:, k : 2 * k].mean(1)
                    select = a1.top(bb, 0.2)
                    review = a1.top(aa, 0.1)
                    acc.append(
                        [
                            100 * (1 - select @ review / review.sum()),
                            100 * (1 - select @ target / target.sum()),
                        ]
                    )
                return np.mean(acc, axis=0)

            point = evaluate(np.arange(len(q)), 1000)
            boot = np.array(
                [
                    evaluate(
                        np.concatenate(
                            [groups[j] for j in rng.integers(len(groups), size=len(groups))]
                        ),
                        20,
                    )
                    for _ in range(1000)
                ]
            )
            low, high = ci(boot[:, 1] - boot[:, 0])
            split_results.append(
                dict(
                    year=year,
                    exclude_withdrawn=exclude,
                    mode=mode,
                    n=len(q),
                    review_mismatch=point[0],
                    citation_mismatch=point[1],
                    difference_pp=point[1] - point[0],
                    ci_low=low,
                    ci_high=high,
                )
            )
            save("split_sensitivity", split_results)
            print("split", split_results[-1], flush=True)
        for scope in ["all", "score_top20"]:
            q = gg.copy()
            q["high"] = a1.top(q.count_h3, 0.1)
            selection = a1.top(q["mean"], 0.2)
            if scope == "score_top20":
                q = q[selection > 0].copy()
            q["sd_z"] = (q["std"] - q["std"].mean()) / q["std"].std()
            x = (q["mean"].to_numpy() - q["mean"].mean()) / q["mean"].std()
            X = np.column_stack(
                [
                    np.ones(len(q)),
                    x,
                    x * x,
                    x * x * x,
                    pd.get_dummies(q["count"], drop_first=True).to_numpy(dtype=float),
                    q.sd_z,
                ]
            )
            y = q.high.to_numpy()
            fit = minimize(
                lambda b: np.sum(np.logaddexp(0, X @ b) - y * (X @ b)),
                np.zeros(X.shape[1]),
                jac=lambda b: X.T @ (expit(X @ b) - y),
                method="BFGS",
                options={"gtol": 1e-7, "maxiter": 1000},
            )
            mu = expit(X @ fit.x)
            bread = np.linalg.pinv(X.T @ ((mu * (1 - mu))[:, None] * X))
            scores = (
                pd.DataFrame(X * (y - mu)[:, None])
                .groupby(q.work_group.to_numpy())
                .sum()
                .to_numpy()
            )
            cov = bread @ (scores.T @ scores) @ bread
            se = np.sqrt(cov[-1, -1])
            beta = fit.x[-1]
            assert np.max(np.abs(X.T @ (mu - y))) < 1e-3
            regression.append(
                dict(
                    year=year,
                    exclude_withdrawn=exclude,
                    scope=scope,
                    n=len(q),
                    sd_odds_ratio=np.exp(beta),
                    ci_low=np.exp(beta - 1.96 * se),
                    ci_high=np.exp(beta + 1.96 * se),
                    p=2 * norm.sf(abs(beta / se)),
                    gradient_max=np.max(np.abs(X.T @ (mu - y))),
                )
            )

        q = gg.copy()
        q["high"] = a1.top(q.count_h3, 0.1)
        parts = []
        for _, cell in q.groupby(["mean", "count"]):
            cut = cell["std"].median()
            low = cell[cell["std"] < cut]
            high = cell[cell["std"] > cut]
            if len(low) and len(high):
                parts.append((len(cell), low.high.to_numpy(), high.high.to_numpy()))
        for _ in range(2000):
            for _, aa, bb in parts:
                rng.choice(aa, len(aa))
                rng.choice(bb, len(bb))
    save("score_diagnostics", diagnostics)
    save("within_year_regression", regression)

d = pd.read_csv(DATA / "gaps.csv")
assert len(d) == 3722 and d.y.sum() == 1459
subsets = {
    "all": d,
    "high_cited": d[d.high_cited],
    "non_high_cited": d[~d.high_cited],
    "method_only": d[d.keep_method],
}
subsets.update({"model_" + str(k): v for k, v in d.groupby("matching_model")})
subsets.update({"decision_" + str(k): v for k, v in d.groupby("acceptance")})
subsets.update({"year_" + str(k): v for k, v in d.groupby("year")})
records = []
for name, q in subsets.items():
    arr = q.groupby("paper_index").y.agg(["sum", "count"]).to_numpy()
    vals = []
    macro = []
    for _ in range(5000):
        draw = arr[rng.integers(len(arr), size=len(arr))]
        x = draw.sum(0)
        vals.append(100 * x[0] / x[1])
        macro.append(100 * np.mean(draw[:, 0] / draw[:, 1]))
    lo, hi = ci(vals)
    records.append(
        dict(
            group=name,
            gaps=len(q),
            papers=q.paper_index.nunique(),
            matches=q.y.sum(),
            match_pct=100 * q.y.mean(),
            ci_low=lo,
            ci_high=hi,
            paper_low=ci(macro)[0],
            paper_high=ci(macro)[1],
            submission_weighted_pct=100 * q.groupby("paper_index").y.mean().mean(),
        )
    )
save("text_subgroups", records)
contrasts = []
for ga, gb in [("non_high_cited", "high_cited"), ("decision_accepted", "decision_rejected")]:
    aa = subsets[ga].groupby("paper_index").y.agg(["sum", "count"]).to_numpy()
    bb = subsets[gb].groupby("paper_index").y.agg(["sum", "count"]).to_numpy()
    vals = []
    for _ in range(5000):
        a = aa[rng.integers(len(aa), size=len(aa))].sum(0)
        b = bb[rng.integers(len(bb), size=len(bb))].sum(0)
        vals.append(100 * (a[0] / a[1] - b[0] / b[1]))
    lo, hi = ci(vals)
    contrasts.append(
        dict(
            comparison=ga + "_minus_" + gb,
            difference_pp=100 * (subsets[ga].y.mean() - subsets[gb].y.mean()),
            ci_low=lo,
            ci_high=hi,
        )
    )
save("text_contrasts", contrasts)
