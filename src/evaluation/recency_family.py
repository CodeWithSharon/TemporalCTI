"""
Recency-family study (additive). Same data, same eligible cases, same nested protocol as final_evaluation.py.

Pre-declared models (all hyperparameters chosen on EARLIER folds only, by mean per-fold MRR@10; folds 2018-2025):
  Recency (tuned)          : the paper's Recency baseline, lookback L in {1,2,3,4} years  (a FAIR tuned baseline)
  Decay recency            : rank unused techniques by sum_y lambda^(Y-1-y) * share_y(t), lambda in {0.3,0.5,0.7,0.9}
                             share_y(t) = fraction of groups active in year y that used t
  Decay recency + peers    : (1-w)*pct(decay score) + w*pct(peer score), w in {0.25,0.5}, lambda as above
                             peer score(g,t) = sum over other groups h of Jaccard(g,h) * 1[h used t in the latest 2 years]
Reference models: Recency (2y, as in the paper), a(t) alone, TemporalCTI+ (per-year gamma/delta chosen in the main experiment).
Every variant tried is reported; nothing is dropped after seeing results.

    python src/evaluation/recency_family.py
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

import baseline_comparison as bc
import robustness_suite as rs
from temporalcti_plus import build_context

FOLDS = list(range(2018, 2026))
LAMS = (0.3, 0.5, 0.7, 0.9)
WS = (0.0, 0.25, 0.5)
LOOKBACKS = (1, 2, 3, 4)
OUT = os.path.join(bc.PROJECT_ROOT, "data", "processed")
CHOSEN = {"creation": "final_chosen_hyperparameters.csv", "reportyear": "ds_reportyear_chosen.csv"}


def prep(train):
    B = pd.crosstab(train.apt_group, train.technique).clip(upper=1)
    gy = train.groupby("year").apt_group.nunique()
    cnt = train.groupby(["year", "technique"]).apt_group.nunique().unstack("year", fill_value=0)
    shares = cnt.div(gy.reindex(cnt.columns), axis=1).reindex(B.columns).fillna(0.0)
    ymax = train.year.max()
    Bv = B.values.astype(float)
    inter = Bv @ Bv.T
    sz = Bv.sum(1)
    sim = inter / np.maximum(sz[:, None] + sz[None, :] - inter, 1)
    np.fill_diagonal(sim, 0.0)
    rec = train[train.year >= ymax - 1]
    R = pd.crosstab(rec.apt_group, rec.technique).reindex(index=B.index, columns=B.columns, fill_value=0).clip(upper=1)
    P = pd.DataFrame(sim @ R.values.astype(float), index=B.index, columns=B.columns)
    decay = {lam: shares.values @ np.array([lam ** (ymax - y) for y in shares.columns]) for lam in LAMS}
    return {"B": B, "P": P, "decay": decay}


def family_pred(pr, g, lam, w):
    B = pr["B"]
    cand = np.where(B.loc[g].values == 0)[0]
    if len(cand) == 0:
        return []
    s = pd.Series(pr["decay"][lam][cand]).rank(pct=True)
    if w > 0:
        s = (1 - w) * s + w * pd.Series(pr["P"].loc[g].values[cand]).rank(pct=True)
    names = B.columns[cand]
    return [n for _, n in sorted(zip(-s.values, names))][:10]


def mrr(pred, new):
    return next((1 / i for i, p in enumerate(pred[:10], 1) if p in new), 0.0)


def run(label):
    df = rs.load(label)
    chosen = pd.read_csv(os.path.join(OUT, CHOSEN[label])).set_index("test_year")
    folds = {}
    for y in FOLDS:
        train, test = df[df.year < y], df[df.year == y]
        folds[y] = {"train": train, "elig": rs.eligible(train, test), "pr": prep(train)}
    # selection tables: mean per-fold MRR@10
    sel = {}
    for y, F in folds.items():
        for L in LOOKBACKS:
            v = [mrr(bc.recency_predictions(F["train"], g, 10, lookback_years=L), n) for g, n in F["elig"].items()]
            sel[("rec", L, y)] = np.mean(v) if v else 0.0
        for lam in LAMS:
            for w in WS:
                v = [mrr(family_pred(F["pr"], g, lam, w), n) for g, n in F["elig"].items()]
                sel[("fam", (lam, w), y)] = np.mean(v) if v else 0.0
    rows, picks = [], []
    for Y in rs.MAIN_YEARS:
        prior = [f for f in FOLDS if f < Y]
        bestL = max(LOOKBACKS, key=lambda L: np.mean([sel[("rec", L, f)] for f in prior]))
        bestD = max(LAMS, key=lambda l: np.mean([sel[("fam", (l, 0.0), f)] for f in prior]))
        bestP = max([(l, w) for l in LAMS for w in WS if w > 0],
                    key=lambda k: np.mean([sel[("fam", k, f)] for f in prior]))
        picks.append({"test_year": Y, "recency_L": bestL, "decay_lambda": bestD, "peer_lambda": bestP[0], "peer_w": bestP[1]})
        F = folds[Y]
        ctx = build_context(F["train"])
        for g, new in F["elig"].items():
            tr = F["train"]
            preds = {
                "Recency (2y, paper)": bc.recency_predictions(tr, g, 10),
                "Recency (tuned lookback)": bc.recency_predictions(tr, g, 10, lookback_years=bestL),
                "Decay recency": family_pred(F["pr"], g, bestD, 0.0),
                "Decay recency + peers": family_pred(F["pr"], g, bestP[0], bestP[1]),
                "a(t) alone": rs.CORE["a(t) alone"](tr, g, ctx),
                "TemporalCTI+": rs.tcti(chosen.loc[Y, "tiered_gamma"], chosen.loc[Y, "tiered_delta"])(tr, g, ctx),
            }
            if any(not p for p in preds.values()):
                continue
            nyr = tr.loc[tr.apt_group == g, "year"].nunique()
            for n, p in preds.items():
                m = rs.case_metrics(p, new)
                m.update(test_year=Y, apt_group=g, model=n, history="1 year" if nyr == 1 else ">=2 years")
                rows.append(m)
    c = pd.DataFrame(rows)
    c.to_csv(os.path.join(OUT, f"fam_cases_{label}.csv"), index=False)
    order = ["Recency (2y, paper)", "Recency (tuned lookback)", "Decay recency", "Decay recency + peers",
             "a(t) alone", "TemporalCTI+"]
    n = c[c.model == "Recency (2y, paper)"]
    print(f"\n===== {label}: N={len(n)} cases, {n.apt_group.nunique()} groups =====")
    t = rs.summarize(c).reindex(order).round(3)
    print(t.to_string())
    t.insert(0, "dataset", label)
    print("\nChosen on earlier folds only:\n", pd.DataFrame(picks).to_string(index=False))
    out = []
    for ref in ("Recency (tuned lookback)", "TemporalCTI+"):
        d = rs.clustered(c, "Decay recency + peers", [ref]).round(3)
        d2 = rs.clustered(c, "Decay recency", [ref]).round(3)
        out += [d, d2]
    d = pd.concat(out)
    d.insert(0, "dataset", label)
    print("\nGroup-clustered 95% CIs (positive = left model better):\n", d.drop(columns="dataset").to_string(index=False))
    for h, sub in c.groupby("history"):
        print(f"\nBy history [{h}] N={len(sub[sub.model == 'TemporalCTI+'])}:\n", rs.summarize(sub).reindex(order).round(3).to_string())
    pd.DataFrame(picks).assign(dataset=label).to_csv(os.path.join(OUT, f"fam_chosen_{label}.csv"), index=False)
    return t, d


if __name__ == "__main__":
    res = [run(lbl) for lbl in rs.DATASETS]
    pd.concat([r[0].reset_index() for r in res]).to_csv(os.path.join(OUT, "fam_overall.csv"), index=False)
    pd.concat([r[1] for r in res]).to_csv(os.path.join(OUT, "fam_diffs.csv"), index=False)
    print("\nDONE")
