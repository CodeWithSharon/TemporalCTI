"""
Extra analysis for TemporalCTI+ (additive; does not modify any existing file or number).

Adds, on the SAME data and the SAME nested rolling-origin protocol as final_evaluation.py:
  1. "TemporalCTI+ without velocity" ablation (gamma fixed at 0, delta chosen on earlier years only)
  2. Recall@10 and nDCG@10 (use ALL newly observed techniques, not just the first hit)
  3. Breakdown by history length (1-year groups vs >=2-year groups) and by test year
  4. Group-clustered bootstrap CIs for TemporalCTI+ minus the no-velocity variant

Run from the repo root:  python src/evaluation/extra_analysis.py
Reads data/processed/final_chosen_hyperparameters.csv (written by final_evaluation.py) so that the
headline model uses exactly the same per-year (gamma, delta) as the reported results.
"""
import math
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
import final_evaluation as fe
from markov_prediction import hybrid_predict
from temporalcti_plus import build_context, predict_tiered, predict_v2

OUT = os.path.join(bc.PROJECT_ROOT, "data", "processed")
DELTAS = (0.25, 0.5, 0.75, 0.9)
NOVEL = "TemporalCTI+ without velocity (gamma=0)"
HEAD, V2 = fe.HEAD, fe.V2
MODELS = ["Recency", "First-order Markov", HEAD, NOVEL, V2]


def case_metrics(pred, new):
    pred = pred[:10]
    r = {f"hit@{k}": int(any(p in new for p in pred[:k])) for k in (1, 3, 5)}
    r["mrr@10"] = next((1 / i for i, p in enumerate(pred, 1) if p in new), 0.0)
    hits = [i for i, p in enumerate(pred, 1) if p in new]
    r["recall@10"] = len(hits) / len(new)
    dcg = sum(1 / math.log2(i + 1) for i in hits)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(new), 10) + 1))
    r["ndcg@10"] = dcg / idcg
    return r


def tiered_top10(train, g, gamma, delta, ctx):
    preds, tier = predict_tiered(train, g, 10, gamma, delta, ctx)
    return [t for t, _ in preds], tier


def main():
    df = bc.load_data()
    chosen = pd.read_csv(os.path.join(OUT, "final_chosen_hyperparameters.csv")).set_index("test_year")
    folds = {}
    for y in fe.FOLD_YEARS:
        train, test = df[df.year < y], df[df.year == y]
        folds[y] = {"train": train, "elig": fe.eligible(train, test), "ctx": build_context(train)}

    # selection table for the no-velocity variant: mean per-fold MRR@10 for each delta, gamma fixed at 0
    tab = {}
    for d in DELTAS:
        for y, F in folds.items():
            v = [fe.mrr(tiered_top10(F["train"], g, 0.0, d, F["ctx"])[0], new) for g, new in F["elig"].items()]
            tab[(d, y)] = float(np.mean(v)) if v else 0.0

    rows, picked = [], []
    for Y in fe.TEST_YEARS:
        F, prior = folds[Y], [f for f in fe.FOLD_YEARS if f < Y]
        d_nov = max(DELTAS, key=lambda d: np.mean([tab[(d, f)] for f in prior]))
        picked.append({"test_year": Y, "novel_delta": d_nov,
                       "head_gamma": chosen.loc[Y, "tiered_gamma"], "head_delta": chosen.loc[Y, "tiered_delta"]})
        train, ctx = F["train"], F["ctx"]
        for g, new in F["elig"].items():
            n_years = train.loc[train.apt_group == g, "year"].nunique()
            head, tier = tiered_top10(train, g, chosen.loc[Y, "tiered_gamma"], chosen.loc[Y, "tiered_delta"], ctx)
            nov, _ = tiered_top10(train, g, 0.0, d_nov, ctx)
            mk, _ = hybrid_predict(train, g, ctx["gm"], ctx["fp"], top_n=10, velocity_map=None, gamma=0.0,
                                   recency_map=None, delta=0.0)
            preds = {"Recency": bc.recency_predictions(train, g, 10),
                     "First-order Markov": [t for t, _ in mk],
                     HEAD: head, NOVEL: nov, V2: [t for t, _ in predict_v2(train, g, 10)]}
            if any(not p for p in preds.values()):
                continue
            for name, p in preds.items():
                m = case_metrics(p, new)
                m.update(test_year=Y, apt_group=g, model=name, history="1 year" if n_years == 1 else ">=2 years")
                rows.append(m)
    cases = pd.DataFrame(rows)
    cases.to_csv(os.path.join(OUT, "extra_cases.csv"), index=False)
    pd.DataFrame(picked).to_csv(os.path.join(OUT, "extra_chosen_hyperparameters.csv"), index=False)

    M = ["hit@1", "hit@3", "hit@5", "mrr@10", "recall@10", "ndcg@10"]
    n = cases[cases.model == HEAD]
    print(f"Cases: {len(n)}  groups: {n.apt_group.nunique()}  (reported N = 167, 86 groups)")
    overall = cases.groupby("model")[M].mean().reindex(MODELS).round(3)
    print("\nOVERALL 2020-2025\n", overall.to_string())
    overall.to_csv(os.path.join(OUT, "extra_overall.csv"))
    by_hist = cases.groupby(["history", "model"])[M].mean().round(3)
    cnt = n.groupby("history").size()
    print("\nBY HISTORY LENGTH (cases:", cnt.to_dict(), ")\n", by_hist.reindex(MODELS, level=1).to_string())
    by_hist.to_csv(os.path.join(OUT, "extra_by_history.csv"))
    by_year = cases[cases.model.isin([HEAD, "Recency", NOVEL])].groupby(["test_year", "model"])[["hit@1", "mrr@10"]].mean().round(3)
    print("\nBY TEST YEAR (cases:", n.groupby("test_year").size().to_dict(), ")\n", by_year.to_string())
    by_year.to_csv(os.path.join(OUT, "extra_by_year.csv"))

    # group-clustered bootstrap: TemporalCTI+ minus no-velocity variant
    rng = np.random.default_rng(7)
    piv = {m: cases.pivot_table(index=["test_year", "apt_group"], columns="model", values=m) for m in M}
    codes, uniq = pd.factorize(piv["mrr@10"].index.get_level_values("apt_group"))
    G = len(uniq)
    Nc = np.bincount(codes, minlength=G).astype(float)
    boot = rng.integers(0, G, (10000, G))
    print("\nTemporalCTI+ minus no-velocity variant (group-clustered 95% CI):")
    for m in M:
        d = (piv[m][HEAD] - piv[m][NOVEL]).to_numpy()
        Sg = np.bincount(codes, weights=d, minlength=G)
        lo, hi = np.percentile(Sg[boot].sum(1) / Nc[boot].sum(1), [2.5, 97.5])
        print(f"  {m:10s} diff {Sg.sum() / Nc.sum():+.3f}  [{lo:+.3f}, {hi:+.3f}]")
    print("\nPer-year hyperparameters:\n", pd.DataFrame(picked).to_string(index=False))


if __name__ == "__main__":
    main()
