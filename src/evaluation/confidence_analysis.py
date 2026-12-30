"""
Selective-prediction check (additive). Pre-declared: confidence of a case = share of groups that used the rank-1 predicted
technique in the latest two training years (from the a(t) model, no tuning). Cases are split into thirds by confidence;
we report Hit@5 / MRR@10 per third and the rank correlation between confidence and the case's reciprocal rank.
    python src/evaluation/confidence_analysis.py
"""
import os, sys, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "analysis")):
    sys.path.insert(0, p)
import robustness_suite as rs
from temporalcti_plus import predict_v2, _adoption_share

def run(label):
    df = rs.load(label); rows = []
    for Y in rs.MAIN_YEARS:
        tr, te = df[df.year < Y], df[df.year == Y]
        yrs = sorted(tr.year.unique()); s2 = _adoption_share(tr, yrs[-2:])
        for g, new in rs.eligible(tr, te).items():
            p = [t for t, _ in predict_v2(tr, g, 10)]
            if not p: continue
            m = rs.case_metrics(p, new); m["conf"] = s2.get(p[0], 0.0); m["test_year"] = Y; m["apt_group"] = g
            rows.append(m)
    c = pd.DataFrame(rows)
    c["third"] = pd.qcut(c["conf"].rank(method="first"), 3, labels=["low", "middle", "high"])
    t = c.groupby("third")[["conf", "hit@1", "hit@5", "mrr@10"]].mean().round(3); t["N"] = c.groupby("third").size()
    r, pv = spearmanr(c["conf"], c["mrr@10"])
    print(f"\n== {label} (N={len(c)}) ==\n{t.to_string()}\nSpearman(conf, reciprocal rank) = {r:.3f} (p={pv:.3f})")
    return t.assign(dataset=label).reset_index()
if __name__ == "__main__":
    pd.concat([run(l) for l in rs.DATASETS]).to_csv(os.path.join(rs.OUT, "confidence_thirds.csv"), index=False)
