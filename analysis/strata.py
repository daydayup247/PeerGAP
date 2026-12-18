from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parents[1] / "results/diagnostics"
p = pd.read_csv(HERE / "paper_analysis_inputs.csv")
rng = np.random.default_rng(20261203)


def top(v):
    v = np.asarray(v)
    k = len(v) // 10
    b = np.sort(v)[-k]
    return (v > b).astype(float) + (v == b) * (k - sum(v > b)) / sum(v == b)


out = []
for year, g in p.groupby("year"):
    for exclude in [False, True]:
        q = g[~g.withdrawn].copy() if exclude else g.copy()
        q["high"] = top(q.count_h3)
        q["mean"] = q["mean"].round(8)
        q["std"] = q["std"].round(8)
        parts = []
        for _, cell in q.groupby(["mean", "count"]):
            cut = cell["std"].median()
            a = cell[cell["std"] <= cut]
            b = cell[cell["std"] > cut]
            if len(a) and len(b):
                parts.append((len(cell), a.high.to_numpy(), b.high.to_numpy()))
        w = np.array([x[0] for x in parts], float)
        w /= w.sum()
        effect = 100 * sum(z * (a.mean() - b.mean()) for z, (_, a, b) in zip(w, parts))
        vals = [
            100
            * sum(
                z * (rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean())
                for z, (_, a, b) in zip(w, parts)
            )
            for _ in range(5000)
        ]
        lo, hi = np.quantile(vals, [0.025, 0.975])
        out.append(
            dict(
                year=year,
                exclude_withdrawn=exclude,
                cells=len(parts),
                compared_papers=sum(n for n, _, _ in parts),
                low_sd_minus_high_sd_pp=effect,
                ci_low=lo,
                ci_high=hi,
            )
        )
pd.DataFrame(out).to_csv(HERE / "exact_mean_count_strata_corrected.csv", index=False)
print(pd.DataFrame(out).to_string(index=False))
