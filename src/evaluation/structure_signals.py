"""
Structural-signal study (additive). Same data, eligible cases and nested protocol as final_evaluation.py.

Idea: a group's next documented techniques are not independent of what it already uses. ATT&CK has structure
(parent technique / sub-technique families, and tactics) that the recent-adoption signal ignores.

Pre-declared signals (computed for each candidate technique t and group g, from TRAINING data only):
  core      = a(t), the paper's recent-adoption score (percentile rank of share in the latest year + latest two years)
  family    = max over t's parent families p of (# techniques of g already in family p)        [sibling affinity]
  tactic    = mean over t's tactics of (share of g's techniques that belong to that tactic)    [tactic affinity]
Score = (1-w1-w2)*pct(core) + w1*pct(family) + w2*pct(tactic), pct = percentile rank among the group's candidates.
Weights chosen on earlier folds only by mean per-fold MRR@10 (folds 2018-2025):
  Core + family          : w1 in {0, .25, .5}, w2 = 0
  Core + tactic          : w2 in {0, .25, .5}, w1 = 0
  Core + family + tactic : (w1, w2) in {0,.25,.5}^2 with w1+w2 <= .75
(w = 0 is the unchanged core, so a no-gain outcome is possible and is reported as such.)
Structure comes from the same ATT&CK STIX bundle as the data (v19.1); no new extraction of groups or relationships.

    python src/evaluation/structure_signals.py path/to/enterprise-attack-19.1.json
"""
import itertools
import json
import os
import sys
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

import baseline_comparison as bc
import robustness_suite as rs
from temporalcti_plus import build_context, _adoption_share

FOLDS = list(range(2018, 2026))
OUT = os.path.join(bc.PROJECT_ROOT, "data", "processed")
CHOSEN = {"creation": "final_chosen_hyperparameters.csv", "reportyear": "ds_reportyear_chosen.csv"}
W_FAM = [(w, 0.0) for w in (0.0, 0.25, 0.5)]
W_TAC = [(0.0, w) for w in (0.0, 0.25, 0.5)]
W_BOTH = [(a, b) for a, b in itertools.product((0.0, 0.25, 0.5), repeat=2) if a + b <= 0.75]


def load_struct(path):
    objs = json.load(open(path, encoding="utf-8"))["objects"]
    dead = lambda o: o.get("revoked") or o.get("x_mitre_deprecated")
    ap = {o["id"]: o for o in objs if o["type"] == "attack-pattern"}
    live = {i: o for i, o in ap.items() if not dead(o)}
    parent = {}
    for o in objs:
        if o["type"] == "relationship" and not dead(o) and o["relationship_type"] == "subtechnique-of" \
                and o["source_ref"] in ap and o["target_ref"] in ap:
            parent[o["source_ref"]] = ap[o["target_ref"]]["name"]
    fam, tac = defaultdict(set), defaultdict(set)
    for i, o in live.items():
        fam[o["name"]].add(parent.get(i, o["name"]))
        for k in o.get("kill_chain_phases", []):
            if k.get("kill_chain_name") == "mitre-attack":
                tac[o["name"]].add(k["phase_name"])
    return fam, tac


def pct(a):
    return pd.Series(a).rank(pct=True).to_numpy()


def prep(train):
    years = sorted(train.year.unique())
    s1, s2 = _adoption_share(train, years[-1:]), _adoption_share(train, years[-2:])
    return {"s1": s1, "s2": s2}


def group_scores(train, g, pr, FAM, TAC):
    used = set(train.loc[train.apt_group == g, "technique"])
    cand = sorted(set(train.technique) - used)
    if not cand:
        return None
    core = (pct([pr["s2"].get(t, 0.0) for t in cand]) + pct([pr["s1"].get(t, 0.0) for t in cand])) / 2
    fam_cnt, tac_cnt = defaultdict(int), defaultdict(int)
    for u in used:
        for f in FAM.get(u, {u}):
            fam_cnt[f] += 1
        for k in TAC.get(u, ()):
            tac_cnt[k] += 1
    f_sig = [max([fam_cnt.get(f, 0) for f in FAM.get(t, {t})] or [0]) for t in cand]
    t_sig = [float(np.mean([tac_cnt.get(k, 0) / max(1, len(used)) for k in TAC[t]])) if TAC.get(t) else 0.0 for t in cand]
    return cand, core, pct(f_sig), pct(t_sig)


def rank(sc, w):
    cand, core, fs, ts = sc
    s = (1 - w[0] - w[1]) * core + w[0] * fs + w[1] * ts
    return [n for _, n in sorted(zip(-s, cand))][:10]


def mrr(pred, new):
    return next((1 / i for i, p in enumerate(pred, 1) if p in new), 0.0)


def run(label, FAM, TAC):
    df = rs.load(label)
    chosen = pd.read_csv(os.path.join(OUT, CHOSEN[label])).set_index("test_year")
    folds = {}
    for y in FOLDS:
        tr, te = df[df.year < y], df[df.year == y]
        pr = prep(tr)
        el = rs.eligible(tr, te)
        folds[y] = {"train": tr, "elig": el, "pr": pr, "sc": {g: group_scores(tr, g, pr, FAM, TAC) for g in el}}
    allw = sorted(set(W_FAM + W_TAC + W_BOTH))
    sel = {}
    for y, F in folds.items():
        for w in allw:
            v = [mrr(rank(F["sc"][g], w), n) for g, n in F["elig"].items() if F["sc"][g]]
            sel[(w, y)] = np.mean(v) if v else 0.0
    rows, picks = [], []
    for Y in rs.MAIN_YEARS:
        prior = [f for f in FOLDS if f < Y]
        best = lambda grid: max(grid, key=lambda w: np.mean([sel[(w, f)] for f in prior]))
        wf, wt, wb = best(W_FAM), best(W_TAC), best(W_BOTH)
        picks.append({"test_year": Y, "w_family": wf[0], "w_tactic": wt[1], "both_family": wb[0], "both_tactic": wb[1]})
        F = folds[Y]
        ctx = build_context(F["train"])
        for g, new in F["elig"].items():
            sc = F["sc"][g]
            if not sc:
                continue
            preds = {"Recency (2y)": bc.recency_predictions(F["train"], g, 10),
                     "a(t) alone": rank(sc, (0.0, 0.0)),
                     "Core + family": rank(sc, wf), "Core + tactic": rank(sc, wt), "Core + family + tactic": rank(sc, wb),
                     "TemporalCTI+": rs.tcti(chosen.loc[Y, "tiered_gamma"], chosen.loc[Y, "tiered_delta"])(F["train"], g, ctx)}
            if any(not p for p in preds.values()):
                continue
            nyr = F["train"].loc[F["train"].apt_group == g, "year"].nunique()
            for n, p in preds.items():
                m = rs.case_metrics(p, new)
                m.update(test_year=Y, apt_group=g, model=n, history="1 year" if nyr == 1 else ">=2 years")
                rows.append(m)
    c = pd.DataFrame(rows)
    c.to_csv(os.path.join(OUT, f"struct_cases_{label}.csv"), index=False)
    order = ["Recency (2y)", "a(t) alone", "Core + family", "Core + tactic", "Core + family + tactic", "TemporalCTI+"]
    n = c[c.model == "a(t) alone"]
    print(f"\n===== {label}: N={len(n)} cases, {n.apt_group.nunique()} groups =====")
    t = rs.summarize(c).reindex(order).round(3)
    print(t.to_string())
    print("\nSanity: a(t) alone should equal the earlier run (creation: 0.234 / 0.365 / 0.431 / 0.315)")
    print("\nWeights chosen on earlier folds only:\n", pd.DataFrame(picks).to_string(index=False))
    d = pd.concat([rs.clustered(c, m, ["a(t) alone", "Recency (2y)", "TemporalCTI+"])
                   for m in ("Core + family", "Core + family + tactic")]).round(3)
    print("\nGroup-clustered 95% CIs (positive = left model better):\n", d.to_string(index=False))
    for h, sub in c.groupby("history"):
        print(f"\nBy history [{h}] N={len(sub[sub.model == 'a(t) alone'])}:\n", rs.summarize(sub).reindex(order).round(3).to_string())
    pd.DataFrame(picks).assign(dataset=label).to_csv(os.path.join(OUT, f"struct_chosen_{label}.csv"), index=False)
    return t.assign(dataset=label).reset_index(), d.assign(dataset=label)


if __name__ == "__main__":
    FAM, TAC = load_struct(sys.argv[1])
    print(f"techniques with tactic info: {sum(1 for v in TAC.values() if v)}/{len(TAC)}; "
          f"with a parent family: {sum(1 for k, v in FAM.items() if v != {k})}")
    res = [run(lbl, FAM, TAC) for lbl in rs.DATASETS]
    pd.concat([r[0] for r in res]).to_csv(os.path.join(OUT, "struct_overall.csv"), index=False)
    pd.concat([r[1] for r in res]).to_csv(os.path.join(OUT, "struct_diffs.csv"), index=False)
    print("\nDONE")
