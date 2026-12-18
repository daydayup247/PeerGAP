import numpy as np
import pandas as pd

from cohort import cohort, OUT
import splits as a1

HERE = OUT / "threshold_grid"
HERE.mkdir(exist_ok=True)
TAILS = [0.05, 0.1, 0.2]
LABELS = ["top10", "top20", "top30", "accept_known"]
REPS = 1000
BOOT = 1000
INNER = 20


def fractions(dec):
    accept = np.char.startswith(dec.astype(str), "Accept")
    return [0.1, 0.2, 0.3, float(accept.sum() / (dec != "").sum())]


def target_weights(counts):
    return np.stack([a1.top(counts[:, h], t) for h in range(3) for t in TAILS])


def measures(a, b, targets, fracs):
    wb = np.stack([a1.top(b, f) for f in fracs])
    wa = np.stack([a1.top(a, t) for t in TAILS])
    rv = 100 * (1 - wb @ wa.T / wa.sum(axis=1))
    cv = (100 * (1 - wb @ targets.T / targets.sum(axis=1))).reshape(len(LABELS), 3, 3)
    return rv, cv, cv - rv[:, None, :]


def main():
    p, clean = cohort()
    records = []
    rates = []
    for year, q in p.groupby("year"):
        scores = a1.pack(q, clean)
        full = np.nanmean(scores, axis=1)
        dec = q.decision.to_numpy(dtype=str)
        fracs = fractions(dec)
        counts = q[["count_h1", "count_h2", "count_h3"]].to_numpy()
        targets = target_weights(counts)
        rates.append(
            dict(
                year=int(year),
                n=len(q),
                known=int((dec != "").sum()),
                accepted=int(np.char.startswith(dec, "Accept").sum()),
                accept_known=fracs[3],
            )
        )
        rawfull = np.stack([a1.top(q.primary_score_mean, f) for f in fracs])
        cleanfull = np.stack([a1.top(full, f) for f in fracs])
        rawmis = (100 * (1 - rawfull @ targets.T / targets.sum(axis=1))).reshape(len(LABELS), 3, 3)
        cleanmis = (100 * (1 - cleanfull @ targets.T / targets.sum(axis=1))).reshape(len(LABELS), 3, 3)
        rng = np.random.default_rng(a1.SEED + int(year))
        reviews = []
        citations = []
        diffs = []
        for rep in range(REPS):
            a, b = a1.split(scores, rng)
            rv, cv, d = measures(a, b, targets, fracs)
            reviews.append(rv)
            citations.append(cv)
            diffs.append(d)
        reviews = np.asarray(reviews)
        citations = np.asarray(citations)
        diffs = np.asarray(diffs)
        _, gid = np.unique(q.work_group, return_inverse=True)
        members = [np.flatnonzero(gid == j) for j in range(gid.max() + 1)]
        rng = np.random.default_rng(a1.SEED + 100000 + int(year))
        br = []
        bc = []
        bd = []
        for rep in range(BOOT):
            ids = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
            bt = target_weights(counts[ids])
            bf = fractions(dec[ids])
            vals = []
            for inner in range(INNER):
                oa, ob = a1.split(scores, rng)
                vals.append(measures(oa[ids], ob[ids], bt, bf))
            br.append(np.mean([v[0] for v in vals], axis=0))
            bc.append(np.mean([v[1] for v in vals], axis=0))
            bd.append(np.mean([v[2] for v in vals], axis=0))
            if (rep + 1) % 250 == 0:
                print(f"{year} bootstrap {rep+1}/{BOOT}", flush=True)
        br, bc, bd = map(np.asarray, [br, bc, bd])
        np.savez_compressed(
            HERE / f"draws_{year}.npz",
            review=reviews,
            citation=citations,
            difference=diffs,
            bootstrap_review=br,
            bootstrap_citation=bc,
            bootstrap_difference=bd,
        )
        for j, label in enumerate(LABELS):
            for h in range(3):
                for t, tail in enumerate(TAILS):
                    rec = dict(
                        year=int(year),
                        n=len(q),
                        selection=label,
                        selection_fraction=fracs[j],
                        target_fraction=tail,
                        horizon=h + 1,
                        full_original_missed_pct=float(rawmis[j, h, t]),
                        full_clean_missed_pct=float(cleanmis[j, h, t]),
                    )
                    for name, draw, boot in [
                        ("review", reviews[:, j, t], br[:, j, t]),
                        ("citation", citations[:, j, h, t], bc[:, j, h, t]),
                        ("difference", diffs[:, j, h, t], bd[:, j, h, t]),
                    ]:
                        rec[name + "_mean"] = float(draw.mean())
                        rec[name + "_split_p025"], rec[name + "_split_p975"] = map(
                            float, np.quantile(draw, [0.025, 0.975])
                        )
                        rec[name + "_ci_low"], rec[name + "_ci_high"] = map(
                            float, np.quantile(boot, [0.025, 0.975])
                        )
                    records.append(rec)
        print("Completed", year, flush=True)
    out = pd.DataFrame(records)
    out.to_csv(HERE / "results.csv", index=False)
    pd.DataFrame(rates).to_csv(HERE / "acceptance_rates.csv", index=False)


if __name__ == "__main__":
    main()
