"""
Defender-facing evaluation (additive; nothing existing is modified).

Pre-declared design
-------------------
Models (fixed settings, no tuning): Random (10 seeds), Frequency, Recency, First-order Markov, a(t) alone,
TemporalCTI+ (gamma=0, delta=0.75). Test years 2020-2025. Top-5 predictions per case.

1. MITIGATION COVERAGE. M(t) = ATT&CK mitigations mapped to technique t (STIX 'mitigates' relationships).
   For a case: M_new = union of M(t) over newly documented techniques (cases with empty M_new are skipped for ALL models),
   M_pred = union of M(t) over the top-5 predictions.
       coverage = |M_pred & M_new| / |M_new|
   BASELINE (size-matched): recommend the n globally most common mitigations in the training data, with n = |M_pred|.
   This tests whether technique-specific predictions add anything beyond generic "popular" mitigations.
2. PARENT-TECHNIQUE LEVEL. Predicted techniques are mapped to parent techniques (deduplicated, order kept).
   LENIENT: hit if a predicted parent is the parent of any newly documented technique.
   STRICT : only parents the group had not used before count as targets (cases with none are skipped).

    python src/evaluation/mitigation_parent_eval.py path/to/enterprise-attack-19.1.json
"""
import json
import os
import random
import sys
import warnings
from collections import Counter, defaultdict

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

OUT = os.path.join(bc.PROJECT_ROOT, "data", "processed")
K = 5


def load_attack(path):
    objs = json.load(open(path, encoding="utf-8"))["objects"]
    dead = lambda o: o.get("revoked") or o.get("x_mitre_deprecated")
    ap = {o["id"]: o for o in objs if o["type"] == "attack-pattern"}
    live = {i: o for i, o in ap.items() if not dead(o)}
    coa = {o["id"]: o["name"] for o in objs if o["type"] == "course-of-action" and not dead(o)}
    parent_of = {}
    mit = defaultdict(set)
    for o in objs:
        if o["type"] != "relationship" or dead(o):
            continue
        if o["relationship_type"] == "subtechnique-of" and o["source_ref"] in ap and o["target_ref"] in ap:
            parent_of[o["source_ref"]] = ap[o["target_ref"]]["name"]
        if o["relationship_type"] == "mitigates" and o["source_ref"] in coa and o["target_ref"] in ap:
            mit[o["target_ref"]].add(o["source_ref"])
    name2ids = defaultdict(list)
    for i, o in live.items():
        name2ids[o["name"]].append(i)
    M, P = {}, {}
    for n, ids in name2ids.items():
        M[n] = set().union(*[mit.get(i, set()) for i in ids])
        P[n] = {parent_of.get(i, n) for i in ids}
    return M, P


def boot_diff(df, col_a, col_b, n_boot=5000, seed=5):
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(df["apt_group"])
    G = len(uniq)
    Nc = np.bincount(codes, minlength=G).astype(float)
    S = np.bincount(codes, weights=(df[col_a] - df[col_b]).to_numpy(), minlength=G)
    b = rng.integers(0, G, (n_boot, G))
    lo, hi = np.percentile(S[b].sum(1) / Nc[b].sum(1), [2.5, 97.5])
    return S.sum() / Nc.sum(), lo, hi


def run(label, M, P):
    df = rs.load(label)
    models = {k: rs.CORE[k] for k in ("Frequency", "Recency", "First-order Markov", "a(t) alone", "TemporalCTI+")}
    mit_rows, par_rows = [], []
    for Y in rs.MAIN_YEARS:
        train, test = df[df.year < Y], df[df.year == Y]
        ctx = build_context(train)
        tr_pairs = train.drop_duplicates(["apt_group", "technique"])
        pop = Counter()
        for t in tr_pairs.technique:
            pop.update(M.get(t, ()))
        pop_rank = [m for m, _ in sorted(pop.items(), key=lambda x: (-x[1], x[0]))]
        cand_all = sorted(set(train.technique))
        for g, new in rs.eligible(train, test).items():
            preds = {n: f(train, g, ctx)[:K] for n, f in models.items()}
            if any(not p for p in preds.values()):
                continue
            used = set(train.loc[train.apt_group == g, "technique"])
            cand = [t for t in cand_all if t not in used]
            rnd = [random.Random(s * 7919 + hash(g) % 1000).sample(cand, min(K, len(cand))) for s in range(10)]
            new_m = set().union(*[M.get(t, set()) for t in new])
            # ---- mitigation coverage
            if new_m:
                def cover(lst):
                    mp = set().union(*[M.get(t, set()) for t in lst])
                    base = set(pop_rank[:len(mp)])
                    return len(mp & new_m) / len(new_m), len(mp), len(base & new_m) / len(new_m)
                for n, p in preds.items():
                    c, sz, b = cover(p)
                    mit_rows.append({"test_year": Y, "apt_group": g, "model": n, "cov": c, "size": sz, "base_cov": b})
                r = np.mean([cover(x) for x in rnd], axis=0)
                mit_rows.append({"test_year": Y, "apt_group": g, "model": "Random", "cov": r[0], "size": r[1], "base_cov": r[2]})
            # ---- parent level
            new_par = set().union(*[P.get(t, {t}) for t in new])
            old_par = set().union(*[P.get(t, {t}) for t in used])
            strict_par = new_par - old_par

            def par_hit(lst, targets):
                seen, out = set(), []
                for t in lst:
                    for pp in sorted(P.get(t, {t})):
                        if pp not in seen:
                            seen.add(pp)
                            out.append(pp)
                return int(any(pp in targets for pp in out))
            for n, p in list(preds.items()) + [("Random", rnd[0])]:
                par_rows.append({"test_year": Y, "apt_group": g, "model": n, "mode": "lenient",
                                 "hit": par_hit(p, new_par)})
                if strict_par:
                    par_rows.append({"test_year": Y, "apt_group": g, "model": n, "mode": "strict",
                                     "hit": par_hit(p, strict_par)})
    mit = pd.DataFrame(mit_rows)
    par = pd.DataFrame(par_rows)
    order = ["Random", "Frequency", "Recency", "First-order Markov", "a(t) alone", "TemporalCTI+"]
    print(f"\n===== {label} =====")
    n_m = mit[mit.model == "Recency"]
    print(f"MITIGATION COVERAGE (top-{K} predictions): N={len(n_m)} cases, {n_m.apt_group.nunique()} groups")
    rows = []
    for n in order:
        d = mit[mit.model == n].copy()
        d["gain"] = d["cov"] - d["base_cov"]
        diff, lo, hi = boot_diff(d, "cov", "base_cov")
        rows.append({"model": n, "mean_n_mitigations": d["size"].mean(), "coverage": d["cov"].mean(),
                     "size_matched_popular_baseline": d["base_cov"].mean(), "gain": diff, "gain_lo": lo, "gain_hi": hi})
    mt = pd.DataFrame(rows).round(3)
    print(mt.to_string(index=False))
    mt.insert(0, "dataset", label)
    print("\nPARENT-TECHNIQUE HIT@5 (predictions mapped to parents)")
    prow = []
    for mode in ("lenient", "strict"):
        for n in order:
            d = par[(par["mode"] == mode) & (par.model == n)]
            prow.append({"mode": mode, "model": n, "N": len(d), "hit@5": d.hit.mean()})
    pt = pd.DataFrame(prow).round(3)
    print(pt.to_string(index=False))
    pt.insert(0, "dataset", label)
    return mt, pt


if __name__ == "__main__":
    M, P = load_attack(sys.argv[1])
    print(f"techniques with >=1 mitigation: {sum(1 for v in M.values() if v)}/{len(M)}; "
          f"distinct mitigations: {len(set().union(*M.values()))}")
    res = [run(lbl, M, P) for lbl in rs.DATASETS]
    pd.concat([r[0] for r in res]).to_csv(os.path.join(OUT, "mit_coverage.csv"), index=False)
    pd.concat([r[1] for r in res]).to_csv(os.path.join(OUT, "parent_level.csv"), index=False)
    print("\nDONE")
