from pathlib import Path
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
HERE = ROOT / "results" / "panels"
HERE.mkdir(parents=True, exist_ok=True)
SEED, DRAWS, BOOT, INNER = 20261206, 1000, 1000, 20


def top(x, fraction):

    x = np.asarray(x, float)
    n = x.shape[-1]
    k = int(np.floor(n * fraction))
    assert k > 0 and np.isfinite(x).all()
    boundary = np.partition(x, n - k, axis=-1)[..., n - k, None]
    above, equal = x > boundary, x == boundary
    return above + equal * (
        (k - above.sum(axis=-1, keepdims=True)) / equal.sum(axis=-1, keepdims=True)
    )


def sample_scores(scores, m, rng, repetitions):

    keys = rng.random((repetitions, *scores.shape))
    keys = np.where(np.isfinite(scores)[None], keys, 2.0)
    order = np.argsort(keys, axis=-1)[..., :m]
    chosen = np.take_along_axis(np.broadcast_to(scores, keys.shape), order, axis=-1)
    means = (np.cumsum(chosen, axis=-1) / np.arange(1, m + 1)).transpose(0, 2, 1)
    full = np.broadcast_to(np.nanmean(scores, axis=1), (repetitions, 1, len(scores)))
    return np.concatenate([means, full], axis=1)


def measure(means, targets, fractions):
    weights = np.stack([top(means, f) for f in fractions], axis=2)
    return np.einsum("bkfn,hn->bkfh", weights, targets, optimize=False) / targets.sum(axis=1) * 100


def audit_inputs():
    p = pd.read_csv(DATA / "submissions.csv")
    r = pd.read_csv(DATA / "scores.csv")
    p["scores"] = p.paper_index.map(r.groupby("paper_index").primary_score.apply(list))
    np.testing.assert_allclose(p.scores.map(np.mean), p["mean"])
    np.testing.assert_array_equal(p.scores.map(len), p.n_reviewers)
    baseline = []
    for y, q in p.groupby("year"):
        for h in [1, 2, 3]:
            t = top(q[f"count_h{h}"].to_numpy(), 0.1)
            recall = 100 * (top(q.scores.map(np.mean).to_numpy(), 0.2) @ t) / t.sum()
            baseline.append(
                dict(year=y, horizon=h, n=len(q), recall_pct=recall, missed_pct=100 - recall)
            )
    pd.DataFrame(baseline).to_csv(HERE / "full_cohort_baseline.csv", index=False)
    return p, r


def run_case(q, year, name, m, rate, seed):
    n = len(q)
    scores = np.full((n, q.n_reviewers.max()), np.nan)
    for i, values in enumerate(q.scores):
        scores[i, : len(values)] = values
    counts = q[["count_h1", "count_h2", "count_h3"]].to_numpy()
    targets = np.stack([top(counts[:, h], 0.1) for h in range(3)])
    fractions = [0.2, rate]
    labels = ["top20", "annual_acceptance_rate"]
    rng = np.random.default_rng(seed)
    draws = np.concatenate(
        [measure(sample_scores(scores, m, rng, 50), targets, fractions) for _ in range(DRAWS // 50)]
    )
    _, gid = np.unique(q.work_group, return_inverse=True)
    members = [np.flatnonzero(gid == j) for j in range(gid.max() + 1)]
    rng = np.random.default_rng(seed + 1000000)
    boots = []
    started = time.time()
    for b in range(BOOT):
        idx = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
        bt = np.stack([top(counts[idx, h], 0.1) for h in range(3)])

        means = sample_scores(scores, m, rng, INNER)[..., idx]
        boots.append(measure(means, bt, fractions).mean(axis=0))
        if (b + 1) % 250 == 0:
            print(f"{year} {name}: bootstrap {b+1}/{BOOT}; {time.time()-started:.1f}s", flush=True)
    boots = np.asarray(boots)
    np.savez_compressed(
        HERE / f"draws_{year}_{name}.npz",
        recall=draws,
        bootstrap_recall=boots,
        paper_index=q.paper_index.to_numpy(),
    )
    arms = [str(k) for k in range(1, m + 1)] + ["all_available"]
    rows = []
    differences = []
    for a, arm in enumerate(arms):
        for j, label in enumerate(labels):
            for h in range(3):
                v = draws[:, a, j, h]
                bv = boots[:, a, j, h]
                lo, hi = np.quantile(bv, [0.025, 0.975])
                rl, rh = np.quantile(v, [0.025, 0.975])
                rows.append(
                    dict(
                        year=year,
                        sample=name,
                        max_sampled_reviewers=m,
                        n=n,
                        work_groups=len(members),
                        reviewers=arm,
                        selection=label,
                        selection_fraction=fractions[j],
                        horizon=h + 1,
                        target_mass=targets[h].sum(),
                        recall_pct=v.mean(),
                        missed_pct=100 - v.mean(),
                        sampling_ci_low=lo,
                        sampling_ci_high=hi,
                        random_draw_p025=rl,
                        random_draw_p975=rh,
                        mc_se=v.std(ddof=1) / np.sqrt(DRAWS),
                    )
                )
    pairs = sorted(set([(a, 0) for a in range(1, m + 1)] + [(a, a - 1) for a in range(1, m)]))
    for a, b in pairs:
        for j, label in enumerate(labels):
            for h in range(3):
                dv = draws[:, a, j, h] - draws[:, b, j, h]
                db = boots[:, a, j, h] - boots[:, b, j, h]
                lo, hi = np.quantile(db, [0.025, 0.975])
                rlo, rhi = np.quantile(dv, [0.025, 0.975])
                differences.append(
                    dict(
                        year=year,
                        sample=name,
                        n=n,
                        more_reviewers=arms[a],
                        fewer_reviewers=arms[b],
                        selection=label,
                        horizon=h + 1,
                        gain_pp=dv.mean(),
                        sampling_ci_low=lo,
                        sampling_ci_high=hi,
                        random_draw_p025=rlo,
                        random_draw_p975=rhi,
                        mc_se=dv.std(ddof=1) / np.sqrt(DRAWS),
                        within_3pp_by_95ci=bool(lo > -3 and hi < 3),
                        fewer_noninferior_3pp_by_95ci=bool(hi < 3),
                    )
                )
    return rows, differences


def self_check():
    np.testing.assert_allclose(top([9, 8, 8, 8, 0], 0.4), [1, 1 / 3, 1 / 3, 1 / 3, 0])
    x = np.arange(100)
    assert np.isclose(measure(x[None, None, :], top(x, 0.1)[None, :], [0.2])[0, 0, 0, 0], 100)
    assert np.isclose(measure(-x[None, None, :], top(x, 0.1)[None, :], [0.2])[0, 0, 0, 0], 0)
    s = np.array([[1.0, 2.0, 9.0, np.nan], [2.0, 4.0, 6.0, 8.0]])
    v = sample_scores(s, 3, np.random.default_rng(1), 20000)
    np.testing.assert_allclose(v[:, :3, :].mean(axis=0), [[4, 5]] * 3, atol=0.07)
    np.testing.assert_allclose(v[:, 2, 0], 4.0)
    assert np.allclose(top(np.tile(x, (2, 3, 1)), 0.2).sum(axis=-1), 20)


def main():
    self_check()
    p, r = audit_inputs()
    rows = []
    diffs = []
    cohorts = []
    for year, annual in p.groupby("year"):
        dec = annual.decision.fillna("").astype(str)
        accept = dec.str.startswith("Accept")
        reject = dec.eq("Reject")
        assert (accept | reject | dec.eq("")).all()
        rate = accept.sum() / (accept.sum() + reject.sum())
        cases = [
            ("at_least_3", annual[annual.n_reviewers >= 3], 3),
            ("exactly_3", annual[annual.n_reviewers == 3], 3),
            ("at_least_4", annual[annual.n_reviewers >= 4], 4),
        ]
        for m in range(5, int(annual.n_reviewers.max()) + 1):
            q = annual[annual.n_reviewers >= m]
            if len(q) >= 100:
                cases.append((f"at_least_{m}", q, m))
            else:
                cohorts.append(
                    dict(
                        year=year,
                        sample=f"at_least_{m}",
                        n=len(q),
                        status="not_run_n_below_100",
                        annual_acceptance_rate=rate,
                    )
                )
        for name, q, m in cases:
            cohorts.append(
                dict(year=year, sample=name, n=len(q), status="run", annual_acceptance_rate=rate)
            )
            print(f"START {year} {name} n={len(q)}", flush=True)
            rr, dd = run_case(q, year, name, m, float(rate), SEED + int(year) * 100 + len(cohorts))
            rows.extend(rr)
            diffs.extend(dd)
            pd.DataFrame(rows).to_csv(HERE / "summary.csv", index=False)
            pd.DataFrame(diffs).to_csv(HERE / "paired_differences.csv", index=False)
            pd.DataFrame(cohorts).to_csv(HERE / "cohorts.csv", index=False)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
