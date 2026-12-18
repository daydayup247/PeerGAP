from pathlib import Path
import itertools, time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata, norm, chi2
from scipy.special import ndtr, expit
from scipy.integrate import quad
import statsmodels.api as sm
from types import SimpleNamespace
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
HERE = ROOT / "results" / "interactions"
HERE.mkdir(parents=True, exist_ok=True)
import panels as old

SEED = 20261209
BOOT = 1000
INNER = 20
DRAWS = 1000

TGRID = np.unique(np.r_[np.linspace(0, 1, 101), 1 - 1 / np.arange(1, 21)])
KGRID = np.divide(1, 1 - TGRID, out=np.full_like(TGRID, np.inf), where=TGRID < 1)


def save(name, rows):
    pd.DataFrame(rows).to_csv(HERE / (name + ".csv"), index=False, encoding="utf-8-sig")


def ci(v):
    return np.nanquantile(v, [0.025, 0.975], axis=0)


def pack(q):
    s = np.full((len(q), int(q["count"].max())), np.nan)
    for i, v in enumerate(q.scores):
        s[i, : len(v)] = v
    return s


def icc(s):
    n = np.isfinite(s).sum(1)
    mean = np.nanmean(s, 1)
    grand = np.nansum(s) / n.sum()
    msw = np.nansum((s - mean[:, None]) ** 2) / (n.sum() - len(n))
    msb = np.sum(n * (mean - grand) ** 2) / (len(n) - 1)
    n0 = (n.sum() - (n * n).sum() / n.sum()) / (len(n) - 1)
    return (msb - msw) / (msb + (n0 - 1) * msw)


def reliability(r, k):
    return 1 / (1 + (1 - r) / r / np.asarray(k))


def expectation(r, ps=0.2, pc=0.1):

    nodes, weights = np.polynomial.legendre.leggauss(96)
    lower = norm.isf(pc)
    y = (nodes + 1) * (10 - lower) / 2 + lower
    w = weights * (10 - lower) / 2 * norm.pdf(y) / pc * 100
    rr = np.asarray(r)[..., None]
    ans = np.sum(ndtr((norm.isf(ps) - rr * y) / np.sqrt(1 - rr * rr)) * w, axis=-1)
    return ans


def params(s, cit, variant="spearman"):
    r1 = icc(s)
    n = np.isfinite(s).sum(1)
    means = np.nanmean(s, 1)
    kh = 1 / np.mean(1 / n)
    re = reliability(r1, kh) if r1 > 0 else np.nan
    rs = spearmanr(means, cit).statistic
    rg = 2 * np.sin(np.pi * rs / 6)
    if variant == "raw_score_normal_citation":
        z = norm.ppf((rankdata(cit) - 0.5) / len(cit))
        rg = np.corrcoef(means, z)[0, 1]
    latent = rg / np.sqrt(re) if re > 0 else np.nan
    valid = bool(0 < r1 < 1 and np.isfinite(latent) and abs(latent) < 1)
    return dict(
        icc=r1,
        harmonic_review_count=kh,
        reliability_full=re,
        spearman=rs,
        observed_gaussian_r=rg,
        latent_r=latent,
        valid=valid,
    )


def model_case(q, year, case, m):
    s = pack(q)
    cit = q.count_h3.to_numpy()
    n = len(q)
    ps = np.floor(n * 0.2) / n
    pc = np.floor(n * 0.1) / n
    point = params(s, cit)
    assert point["valid"]
    prediction = expectation(point["latent_r"] * np.sqrt(reliability(point["icc"], KGRID)), ps, pc)
    ks = np.arange(1, m + 1)
    predk = expectation(point["latent_r"] * np.sqrt(reliability(point["icc"], ks)), ps, pc)
    target = old.top(cit, 0.1)[None]
    rng = np.random.default_rng(SEED + year * 100 + m * 10 + len(case))
    ds = np.concatenate(
        [
            100 - old.measure(old.sample_scores(s, m, rng, 50), target, [0.2])[:, :m, 0, 0]
            for _ in range(DRAWS // 50)
        ]
    )
    fullmis = float(100 * (1 - old.top(np.nanmean(s, 1), 0.2) @ target[0] / target.sum()))
    g = q.work_group.to_numpy()
    _, gid = np.unique(g, return_inverse=True)
    members = [np.flatnonzero(gid == j) for j in range(gid.max() + 1)]
    bp = []
    bo = []
    bc = []
    bf = []
    start = time.time()
    for b in range(BOOT):
        idx = np.concatenate([members[j] for j in rng.integers(len(members), size=len(members))])
        ss = s[idx]
        cc = cit[idx]
        pr = params(ss, cc)
        bp.append(list(pr.values()))
        nboot = len(idx)
        bs = np.floor(nboot * 0.2) / nboot
        bt = np.floor(nboot * 0.1) / nboot
        if pr["valid"]:
            bc.append(expectation(pr["latent_r"] * np.sqrt(reliability(pr["icc"], KGRID)), bs, bt))
            bf.append(expectation(pr["observed_gaussian_r"], bs, bt))
        else:
            bc.append(np.full(len(KGRID), np.nan))
            bf.append(np.nan)
        tt = old.top(cc, 0.1)[None]
        means = old.sample_scores(s, m, rng, INNER)[..., idx]
        bo.append((100 - old.measure(means, tt, [0.2])[:, :, 0, 0]).mean(0))
        if (b + 1) % 250 == 0:
            print("SB", year, case, b + 1, round(time.time() - start, 1), flush=True)
    bp = pd.DataFrame(bp, columns=point.keys())
    bc = np.asarray(bc)
    bo = np.asarray(bo)
    bf = np.asarray(bf)
    np.savez_compressed(
        HERE / f"sb_{year}_{case}.npz",
        curve=bc,
        observed=bo,
        point_draws=ds,
        parameter_values=bp.to_numpy(dtype=float),
    )
    vlo, vhi = ci(bc)
    pl, ph = ci(bp.drop(columns="valid").to_numpy(dtype=float))
    record = dict(
        year=year,
        sample=case,
        n=n,
        **point,
        miss_infinite=prediction[-1],
        infinite_ci_low=vlo[-1],
        infinite_ci_high=vhi[-1],
        observed_full_miss=fullmis,
        predicted_full_miss=float(expectation(point["observed_gaussian_r"], ps, pc)),
        invalid_bootstrap=int((~bp.valid.astype(bool)).sum()),
    )
    full_delta = bo[:, -1] - bf
    record.update(
        full_observed_minus_model_pp=fullmis - record["predicted_full_miss"],
        full_gap_ci_low=ci(full_delta)[0],
        full_gap_ci_high=ci(full_delta)[1],
    )
    for j, key in enumerate(bp.drop(columns="valid").columns):
        record[key + "_ci_low"] = pl[j]
        record[key + "_ci_high"] = ph[j]
    alt = params(s, cit, "raw_score_normal_citation")
    record["raw_scale_latent_r"] = alt["latent_r"]
    record["raw_scale_infinite_miss"] = (
        float(expectation(alt["latent_r"], ps, pc)) if alt["valid"] else np.nan
    )
    curves = [
        dict(year=year, sample=case, n=n, k=k, t=t, predicted_miss=v, ci_low=lo, ci_high=hi)
        for k, t, v, lo, hi in zip(KGRID, TGRID, prediction, vlo, vhi)
    ]
    obs = []
    for j, k in enumerate(ks):
        loc = np.flatnonzero(np.isclose(TGRID, 1 - 1 / k))[0]
        delta = bo[:, j] - bc[:, loc]
        dlo, dhi = ci(delta)
        olo, ohi = ci(bo[:, j])
        obs.append(
            dict(
                year=year,
                sample=case,
                n=n,
                k=int(k),
                observed_miss=ds[:, j].mean(),
                observed_ci_low=olo,
                observed_ci_high=ohi,
                predicted_miss=predk[j],
                observed_minus_model_pp=ds[:, j].mean() - predk[j],
                gap_ci_low=dlo,
                gap_ci_high=dhi,
            )
        )
    return record, curves, obs


def design(q, mode, sdcol="std", scales=None):
    if scales is None:
        scales = (q["mean"].mean(), q["mean"].std(), q[sdcol].mean(), q[sdcol].std())
    mx, sx, md, sd = scales
    x = (q["mean"].to_numpy() - mx) / sx
    z = (q[sdcol].to_numpy() - md) / sd
    counts = sorted(q["count"].unique())
    dummy = (
        np.column_stack([(q["count"].to_numpy() == v).astype(float) for v in counts[1:]])
        if len(counts) > 1
        else np.empty((len(q), 0))
    )
    X = np.column_stack([np.ones(len(q)), x, x * x, x * x * x, z, dummy, x * z])
    names = (
        ["const", "mean_z", "mean_z2", "mean_z3", "sd_z"]
        + [f"count_{v}" for v in counts[1:]]
        + ["mean_x_sd"]
    )
    ints = [X.shape[1] - 1]
    if mode == "nonlinear_interaction":
        X = np.column_stack([X, x * x * z, x * x * x * z])
        names += ["mean2_x_sd", "mean3_x_sd"]
        ints += [X.shape[1] - 2, X.shape[1] - 1]
    if mode == "mean_by_count":
        X = np.column_stack([X, x[:, None] * dummy])
        names += [f"mean_x_count_{v}" for v in counts[1:]]
    return X, names, ints, scales, counts


def fit_interaction(q, year, mode, horizon=3, sdcol="std"):
    X, names, ints, scales, counts = design(q, mode, sdcol)
    y = q[f"annual_high_h{horizon}"].to_numpy()
    model = sm.GLM(y, X, family=sm.families.Binomial())
    fit = model.fit(maxiter=200)
    grad = np.max(np.abs(X.T @ (fit.fittedvalues - y)))
    assert fit.converged and grad < 1e-4
    beta = np.asarray(fit.params)
    mu = expit(X @ beta)

    bread = np.linalg.pinv(X.T @ ((mu * (1 - mu))[:, None] * X), hermitian=True)
    cluster_scores = (
        pd.DataFrame(X * (y - mu)[:, None]).groupby(q.work_group.to_numpy()).sum().to_numpy()
    )
    ng = len(cluster_scores)
    correction = ng / (ng - 1) * (len(q) - 1) / (len(q) - X.shape[1])
    influence = cluster_scores @ bread
    cov = influence.T @ influence * correction
    assert np.isfinite(cov).all()
    fit = SimpleNamespace(params=beta, cov_params=lambda: cov)
    b = beta[ints]
    vc = cov[np.ix_(ints, ints)]
    wald = float(b @ np.linalg.pinv(vc) @ b)
    pv = chi2.sf(wald, len(ints))
    j = ints[0]
    se = np.sqrt(cov[j, j])
    lo, hi = beta[j] + np.array([-1, 1]) * 1.95996398454 * se
    rec = dict(
        year=year,
        mode=mode,
        horizon=horizon,
        n=len(q),
        sd_variable=sdcol,
        interaction_beta=beta[j],
        se=se,
        beta_ci_low=lo,
        beta_ci_high=hi,
        interaction_or=np.exp(beta[j]),
        or_ci_low=np.exp(lo),
        or_ci_high=np.exp(hi),
        joint_df=len(ints),
        wald=wald,
        p=pv,
        gradient_max=grad,
    )
    np.savez_compressed(
        HERE / f"interaction_{year}_{mode}_h{horizon}.npz",
        beta=beta,
        cov=cov,
        names=names,
        scales=scales,
        counts=counts,
    )
    coefs = [
        dict(year=year, mode=mode, horizon=horizon, term=name, beta=beta[i], se=np.sqrt(cov[i, i]))
        for i, name in enumerate(names)
    ]
    return rec, coefs, (fit, scales, counts, names)


def feasible_sd(values, n):
    out = {}
    for vals in itertools.combinations_with_replacement(values, n):
        total = int(sum(vals))
        s = float(np.std(vals, ddof=1))
        out[total] = max(out.get(total, 0), s)
    return out


def interactions(p):
    results = []
    coefs = []
    pred = []
    support = []
    for year, annual in p.groupby("year"):
        q = annual.copy()
        alphabet = sorted(set(v for vals in q.scores for v in vals))
        for h in [1, 2, 3]:
            q[f"annual_high_h{h}"] = old.top(q[f"count_h{h}"].to_numpy(), 0.1)
        lookup = {int(n): feasible_sd(alphabet, int(n)) for n in q["count"].unique()}
        maxsd = np.array(
            [lookup[int(r.count)][int(round(r.mean * r.count))] for r in q.itertuples()]
        )
        q["sd_fraction_max"] = np.divide(q["std"], maxsd, out=np.zeros(len(q)), where=maxsd > 1e-12)
        assert q.sd_fraction_max.between(-1e-8, 1 + 1e-8).all()
        cell = q.groupby(["mean", "count"])["std"]
        q["sd_within_cell"] = q["std"] - cell.transform("mean")
        informative = (cell.transform("size") >= 4) & (cell.transform("nunique") >= 2)
        save(
            f"boundary_inputs_{year}",
            q[["paper_index", "mean", "std", "count", "sd_fraction_max", "sd_within_cell"]],
        )
        tasks = [
            ("primary", q, 3, "std"),
            ("nonlinear_interaction", q, 3, "std"),
            ("mean_by_count", q, 3, "std"),
            ("exclude_withdrawn", q[~q.withdrawn], 3, "std"),
            ("bounded_sd", q, 3, "sd_fraction_max"),
            ("within_mean_count", q[informative], 3, "sd_within_cell"),
            ("short_window", q, 1, "std"),
            ("short_window", q, 2, "std"),
        ]
        for mode, qq, h, sdcol in tasks:
            rec, cs, fitinfo = fit_interaction(qq, year, mode, h, sdcol)
            results.append(rec)
            coefs.extend(cs)
            print(
                "INTERACTION",
                year,
                mode,
                h,
                "beta",
                round(rec["interaction_beta"], 4),
                "p",
                rec["p"],
                flush=True,
            )
            if mode != "primary":
                continue
            fit, scales, counts, names = fitinfo
            mx, sx, md, sd = scales
            modal = int(q["count"].mode().iloc[0])
            subset = q[q["count"] == modal]
            low, high = np.quantile(subset["std"], [0.25, 0.75])
            vals = np.linspace(*np.quantile(subset["mean"], [0.1, 0.9]), 50)
            for mean in vals:
                near = subset[(subset["mean"] - mean).abs() <= 0.5]
                nl = int((near["std"] <= low).sum())
                nh = int((near["std"] >= high).sum())
                if nl < 10 or nh < 10:
                    continue
                for label, rawsd in [("low_sd", low), ("high_sd", high)]:
                    x = (mean - mx) / sx
                    z = (rawsd - md) / sd
                    row = np.r_[
                        1, x, x * x, x * x * x, z, [float(modal == v) for v in counts[1:]], x * z
                    ]
                    eta = row @ fit.params
                    se = np.sqrt(row @ fit.cov_params() @ row)
                    pred.append(
                        dict(
                            year=year,
                            mean_score=mean,
                            sd_group=label,
                            raw_sd=rawsd,
                            reviewer_count=modal,
                            probability=expit(eta),
                            ci_low=expit(eta - 1.96 * se),
                            ci_high=expit(eta + 1.96 * se),
                            near_low_n=nl,
                            near_high_n=nh,
                        )
                    )
            support.append(
                dict(
                    year=year,
                    modal_count=modal,
                    low_sd=low,
                    high_sd=high,
                    informative_cell_n=int(informative.sum()),
                    max_sd_zero_n=int((maxsd == 0).sum()),
                    score_alphabet=str(alphabet),
                )
            )
    df = pd.DataFrame(results)
    df["p_holm_within_mode"] = np.nan
    for _, g in df.groupby(["mode", "horizon"]):
        df.loc[g.index, "p_holm_within_mode"] = multipletests(g.p, method="holm")[1]
    save("interaction_results", df)
    save("interaction_coefficients", coefs)
    save("interaction_curves", pred)
    save("interaction_support", support)


def main():
    HERE.mkdir(exist_ok=True)
    p = pd.read_csv(DATA / "submissions.csv").drop(columns=["mean", "std"])
    r = pd.read_csv(DATA / "scores.csv")
    summ = r.groupby("paper_index").primary_score.agg(["mean", "std", "count"])
    p = p.join(summ, on="paper_index")
    p["scores"] = p.paper_index.map(r.groupby("paper_index").primary_score.apply(list))
    assert len(p) == 8915 and len(r) == 32442 and p.count_h3.sum() == 409596
    for rho in [0, 0.3, 0.6, 0.85]:
        exact = (
            quad(
                lambda y: norm.pdf(y)
                * norm.cdf((norm.isf(0.2) - rho * y) / np.sqrt(1 - rho * rho)),
                norm.isf(0.1),
                np.inf,
                epsabs=1e-11,
            )[0]
            * 1000
        )
        assert abs(expectation(rho) - exact) < 1e-8
    assert abs(expectation(0) - 80) < 1e-8 and reliability(0.4, np.inf) == 1
    interactions(p)
    records = []
    curves = []
    observed = []
    for year, annual in p.groupby("year"):
        cases = [
            ("all", annual, 2),
            ("at_least_3", annual[annual["count"] >= 3], 3),
            ("at_least_4", annual[annual["count"] >= 4], 4),
        ]
        if (annual["count"] >= 5).sum() >= 100:
            cases.append(("at_least_5", annual[annual["count"] >= 5], 5))
        for case, q, m in cases:
            rr, cc, oo = model_case(q, int(year), case, m)
            records.append(rr)
            curves.extend(cc)
            observed.extend(oo)
            save("sb_parameters", records)
            save("sb_curves", curves)
            save("sb_observed_comparison", observed)
            print(
                "LIMIT",
                year,
                case,
                rr["miss_infinite"],
                rr["infinite_ci_low"],
                rr["infinite_ci_high"],
                flush=True,
            )
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
