from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def cohort():
    p = pd.read_csv(DATA / "submissions.csv", keep_default_na=False).sort_values("paper_index")
    r = pd.read_csv(DATA / "scores.csv")
    all_scores = pd.concat([r, pd.read_csv(DATA / "earlier_scores.csv")])
    p["primary_score_mean"] = p.paper_index.map(
        all_scores.groupby("paper_index").primary_score.mean()
    )
    assert len(p) == 8915 and len(r) == 32442 and p.count_h3.sum() == 409596
    return p, r
