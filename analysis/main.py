from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.integrate import quad
from scipy.stats import norm
from statsmodels.stats.proportion import proportion_confint
from splits import top

root = Path(__file__).resolve().parents[1]
out = root / "results"
out.mkdir(exist_ok=True)


def load(name):
    return pd.read_csv(root / "data" / (name + ".csv"))


def save(name, records):
    frame = pd.DataFrame(records)
    frame.to_csv(out / (name + ".csv"), index=False)
    print(name)
    print(frame.round(4).to_string(index=False))
    return frame


def intervals(frame, seed):
    values = frame.groupby("paper_index").y.agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(seed)
    batches = []
    for _ in range(20):
        draw = values[rng.integers(len(values), size=(100, len(values)))]
        total = draw.sum(axis=1)
        batches.append(
            np.column_stack(
                (total[:, 0] / total[:, 1], (draw[:, :, 0] / draw[:, :, 1]).mean(axis=1))
            )
        )
    return np.quantile(100 * np.vstack(batches), [0.025, 0.975], axis=0).T.flatten()


p = load("submissions").set_index("paper_index", verify_integrity=True)
r = load("scores")
assert len(p) == 8915 and len(r) == 32442 and p.count_h3.sum() == 409596
assert not r.duplicated(["paper_index", "score_order"]).any()
scores = r.groupby("paper_index").primary_score.agg(["mean", "std", "size"]).loc[p.index]
np.testing.assert_allclose(scores, p[["mean", "std", "n_reviewers"]])
assert p.withdrawn.sum() == 1489 and (p.official_status == "Desk_Rejected_Submission").sum() == 2
original_scores = pd.concat([r[["paper_index", "primary_score"]], load("earlier_scores")])
original_mean = original_scores.groupby("paper_index").primary_score.mean()
records = []
thresholds = []
for year, q in p.groupby("year"):
    score = original_mean.loc[q.index]
    known = q.decision.notna()
    reject = q.decision.eq("Reject")
    acceptance = 1 - reject.sum() / known.sum()
    score_share = int(np.floor(0.2 * len(q))) / len(q)
    citation_share = int(np.floor(0.1 * len(q))) / len(q)
    score_cutoff = norm.isf(score_share)
    citation_cutoff = norm.isf(citation_share)
    for h in (1, 2, 3):
        counts = q[f"count_h{h}"]
        high = top(counts, 0.1)
        selected = top(score, 0.2)
        leaders = high > 0
        missed = 100 * (1 - selected @ high / high.sum())
        rho = spearmanr(score, counts).statistic
        latent = 2 * np.sin(np.pi * rho / 6)
        joint_probability = quad(
            lambda y: norm.pdf(y)
            * norm.cdf((score_cutoff - latent * y) / np.sqrt(1 - latent**2)),
            citation_cutoff,
            np.inf,
            epsabs=1e-11,
            epsrel=1e-11,
        )[0]
        expected = 100 * joint_probability / citation_share
        early = 100 * (1 - top(q.count_h1, 0.2) @ high / high.sum())
        records.append(
            dict(
                year=year,
                horizon=h,
                papers=len(q),
                citations=counts.sum(),
                missed_percent=missed,
                rho_all=rho,
                leaders=leaders.sum(),
                known_leaders=(known & leaders).sum(),
                rejected=(reject & leaders).sum(),
                overall_rejection_pct=100 * reject.sum() / known.sum(),
                copula_pct=expected,
                year_one_selector_miss_pct=early,
            )
        )
        for capacity in (0.1, 0.2, 0.3, acceptance):
            for fraction in (0.05, 0.1, 0.2):
                target = top(counts, fraction)
                thresholds.append(
                    dict(
                        year=year,
                        horizon=h,
                        selection=capacity,
                        target=fraction,
                        missed_pct=100 * (1 - top(score, capacity) @ target / target.sum()),
                    )
                )
annual = save("annual", records)
pd.DataFrame(thresholds).to_csv(out / "thresholds.csv", index=False)
pooled = []
for h, q in annual.groupby("horizon"):
    n, x = q.known_leaders.sum(), q.rejected.sum()
    low, upper = proportion_confint(x, n, method="wilson")
    pooled.append(
        dict(
            horizon=h,
            rejected=x,
            known=n,
            rejection_pct=100 * x / n,
            low=100 * low,
            high=100 * upper,
        )
    )
assert (n, x) == (855, 183)
save("rejection", pooled)

g = load("gaps")
c = load("relations")
assert len(g) == g.task_id.nunique() == 3722 and len(c) == 22876
assert not c.duplicated(["task_id", "concern_id"]).any()
assert set(g.paper_index) == set(p.index[p.in_final])
assert set(g.task_id) == set(c.task_id)
assert g.matching_model.value_counts().to_dict() == {
    "Atria-Dawn": 3500,
    "deepseek-v4.1-flash": 213,
    "glm-5.3": 9,
}
matched = (
    c.relation.isin(["equivalent", "gap_includes_review", "review_includes_gap"])
    .groupby(c.task_id)
    .any()
)
np.testing.assert_array_equal(g.task_id.map(matched), g.y)
assert g.y.sum() == 1459 and g.label.eq("related").equals(g.y.eq(1))
assert c.loc[c.relation.eq("equivalent"), "task_id"].nunique() == 432
save("relations", c.relation.value_counts().rename_axis("relation").reset_index(name="count"))
groups = {
    "all": g,
    "method": g[g.keep_method],
    "accepted": g[g.acceptance.eq("accepted")],
    "rejected": g[g.acceptance.eq("rejected")],
    "non_high": g[~g.high_cited],
    "outside": g[g.outside_top_fifth],
    "inside": g[g.other_high_cited],
}
rows = []
for name, q in groups.items():
    low, high, plow, phigh = intervals(q, 20261124)
    rows.append(
        dict(
            group=name,
            gaps=len(q),
            submissions=q.paper_index.nunique(),
            matches=q.y.sum(),
            gap_pct=100 * q.y.mean(),
            gap_low=low,
            gap_high=high,
            paper_pct=100 * q.groupby("paper_index").y.mean().mean(),
            paper_low=plow,
            paper_high=phigh,
        )
    )
table = save("table1", rows)
np.testing.assert_array_equal(
    table[["gaps", "submissions"]],
    [[3722, 1322], [3057, 1154], [2818, 889], [698, 352], [1014, 720], [1141, 287], [1567, 315]],
)
np.testing.assert_allclose(
    table[["gap_pct", "paper_pct"]].round(1),
    [
        [39.2, 40.8],
        [40.4, 41.5],
        [38.9, 40.1],
        [40.4, 41.1],
        [46, 45.3],
        [35.8, 35.2],
        [37.3, 35.9],
    ],
)
save("models", g.groupby("matching_model").y.agg(["sum", "size", "mean"]).reset_index())

k = load("keyword_pairs")
assert len(k) == 1718 and k.valid.sum() == 1717
valid = k.loc[k.valid].copy()
for col in ("real", "random"):
    valid[col] = valid[col + "_decision"].eq("related").astype(int)
assert (valid.real.sum(), valid.random.sum()) == (664, 74)
z = load("second_model")
assert len(z) == 500 and z.paired_valid.all()
np.testing.assert_allclose(z.analysis_weight, z.stratum_population / z.stratum_sample)
rows = []
for model in ["atria", "second"]:
    real, random = [
        100 * np.average(z[model + "_" + key].eq("related"), weights=z.analysis_weight)
        for key in ["real", "random"]
    ]
    rows.append(dict(model=model, real_pct=real, random_pct=random, difference_pp=real - random))
check = save("second_model", rows)
np.testing.assert_allclose(check[["real_pct", "random_pct"]].round(1), [[34.5, 2.6], [26.9, 2.0]])


def paired_intervals(q):
    values = q[["real", "random"]].to_numpy(float)
    _, source = np.unique(q.paper_index, return_inverse=True)
    _, donor = np.unique(q.donor_paper_index, return_inverse=True)
    n = source.max() + 1
    rng = np.random.default_rng(20261130)
    boot, cross = [], []
    for _ in range(2000):
        weights = rng.multinomial(n, np.full(n, 1 / n))[source]
        boot.append(np.average(values, axis=0, weights=weights))
        weights = rng.poisson(1, n)[source] * rng.poisson(1, donor.max() + 1)[donor]
        if weights.sum():
            cross.append(np.average(values, axis=0, weights=weights))
    result = dict(
        pairs=len(q),
        real_pct=q.real.mean() * 100,
        random_pct=q.random.mean() * 100,
        difference_pp=(q.real - q.random).mean() * 100,
    )
    for suffix, samples in [("source_cluster", boot), ("source_and_donor_cluster", cross)]:
        a = np.array(samples)
        bounds = np.quantile(100 * (a[:, 0] - a[:, 1]), [0.025, 0.975])
        for key, value in zip(["low", "high"], bounds):
            result[suffix + "_difference_" + key] = value
    return result


limits = set(load("cross_source_counts").paper_index)
pairs = {
    "exclude_five": valid[~valid.paper_index.isin(limits)],
    "all": valid,
    "method_filtered": valid[valid.keep_method],
    "two_shared_keywords": valid[valid.shared_count >= 2],
    "exact_concern_count": valid[valid.original_concerns == valid.donor_concerns],
}
pairs.update({str(y): q for y, q in valid.groupby("year")})
pairs.update({name: q for name, q in valid.groupby("acceptance")})
save("keyword_intervals", [dict(group=name, **paired_intervals(q)) for name, q in pairs.items()])
