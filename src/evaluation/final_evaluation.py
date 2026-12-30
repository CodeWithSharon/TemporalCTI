"""
TemporalCTI+ final evaluation -- ONE self-contained file.

Run from the repository root:
    python src/evaluation/final_evaluation.py

Nested rolling-origin evaluation: for every test year each model sees only years < test year. The target is the set of
techniques a group newly adopts in the test year (eligible group-year cases).

Models
  Random, Frequency, Recency, First-order Markov, ItemCF, UserKNN (tuned), EASE (tuned)     baselines
  TemporalCTI (original)                    Markov + velocity + last-seen recency hybrid
  Original + v2 signal (simple blend)       original hybrid with the recent-adoption signal in the recency slot
  TemporalCTI+ (tiered)                     HEADLINE: hybrid + recent-adoption signal for groups with >= 2 years,
                                            recent-adoption ranking for one-year groups
  v2 alone (ablation)                       recent-adoption ranking only (no Markov / velocity)
Choices made on EARLIER years only: UserKNN neighbourhood size, EASE regularisation, and (gamma, delta) of the
simple blend and of TemporalCTI+.
Uncertainty: group-clustered bootstrap CIs, group-clustered permutation tests, Holm correction.
Outputs: data/processed/final_results_<window>.csv and final_pairs_<window>.csv
"""
import itertools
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
from markov_prediction import (build_global_transition_matrix, build_frequency_prior,
                               build_train_only_velocity, build_train_only_recency, hybrid_predict)
from temporalcti_plus import build_context, predict_tiered, predict_v2

OUT = os.path.join(bc.PROJECT_ROOT, "data", "processed")
FOLD_YEARS = list(range(2018, 2026))
TEST_YEARS = [2020, 2021, 2022, 2023, 2024, 2025]
KNN_GRID = [10, 30, 100, 200]
EASE_GRID = [10, 100, 1000, 3000, 10000]
COMBOS = [(g, d) for g in (0.15, 0.0) for d in (0.25, 0.5, 0.75, 0.9)]
GAMMA_ORIG, DEFAULT_DELTA = 0.15, 0.10
B_BOOT, B_PERM = 10000, 20000
MARGIN = {"hit": 0.05, "other": 0.04}
METRICS = ["hit@1", "hit@3", "hit@5", "mrr@10"]

ORIG, SIMPLE, HEAD, V2 = ("TemporalCTI (original)", "Original + v2 signal (simple blend)",
                          "TemporalCTI+ (tiered)", "v2 alone (ablation)")
ORDER = ["Random", "Frequency", "Recency", "First-order Markov", "ItemCF", "UserKNN (tuned)", "EASE (tuned)",
         ORIG, SIMPLE, HEAD, V2]


# ----------------------------------------------------------------------------- metrics
def case_metrics(pred, new):
    r = {f"hit@{k}": int(any(p in new for p in pred[:k])) for k in (1, 3, 5)}
    r["mrr@10"] = next((1 / i for i, p in enumerate(pred[:10], 1) if p in new), 0.0)
    return r


def mrr(pred, new):
    return next((1 / i for i, p in enumerate(pred[:10], 1) if p in new), 0.0)


# ----------------------------------------------------------------------------- statistics
def holm(ps):
    ps = np.asarray(ps)
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def pair_table(cases, ref, others, metrics, label, seed=11):
    rng = np.random.default_rng(seed)
    piv = {m: cases.pivot_table(index=["test_year", "apt_group"], columns="model", values=m) for m in metrics}
    codes, uniq = pd.factorize(piv[metrics[0]].index.get_level_values("apt_group"))
    G = len(uniq)
    Nc = np.bincount(codes, minlength=G).astype(float)
    boot = rng.integers(0, G, (B_BOOT, G))
    flips = rng.choice([-1.0, 1.0], (B_PERM, G))
    out = []
    for m in metrics:
        for o in others:
            a, b = piv[m][ref].to_numpy(), piv[m][o].to_numpy()
            d = a - b
            Sg = np.bincount(codes, weights=d, minlength=G)
            est = Sg.sum() / Nc.sum()
            lo, hi = np.percentile(Sg[boot].sum(1) / Nc[boot].sum(1), [2.5, 97.5])
            perm = (flips * Sg).sum(1) / Nc.sum()
            p = (np.sum(np.abs(perm) >= abs(est) - 1e-12) + 1) / (B_PERM + 1)
            mg = MARGIN["hit"] if m.startswith("hit") else MARGIN["other"]
            r = {"subset": label, "ref": ref, "vs": o, "metric": m, "N": len(d), "groups": G, "diff": est,
                 "ci_lo": lo, "ci_hi": hi, "perm_p": p, "noninferior": bool(lo > -mg), "margin": mg}
            if m.startswith("hit"):
                r["only_ref"], r["only_other"] = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
            out.append(r)
    T = pd.DataFrame(out)
    T["holm_p"] = np.nan
    for m in metrics:
        idx = T.index[T.metric == m]
        T.loc[idx, "holm_p"] = holm(T.loc[idx, "perm_p"].to_numpy())
    return T


def model_table(cases, label, metrics=METRICS, seed=5):
    rng = np.random.default_rng(seed)
    piv = {m: cases.pivot_table(index=["test_year", "apt_group"], columns="model", values=m) for m in metrics}
    codes, uniq = pd.factorize(piv[metrics[0]].index.get_level_values("apt_group"))
    G = len(uniq)
    Nc = np.bincount(codes, minlength=G).astype(float)
    boot = rng.integers(0, G, (B_BOOT, G))
    rows = []
    for mod in piv[metrics[0]].columns:
        r = {"subset": label, "model": mod, "N": int(Nc.sum()), "groups": G}
        for m in metrics:
            Sg = np.bincount(codes, weights=piv[m][mod].to_numpy(), minlength=G)
            r[m] = Sg.sum() / Nc.sum()
            r[m + "_lo"], r[m + "_hi"] = np.percentile(Sg[boot].sum(1) / Nc[boot].sum(1), [2.5, 97.5])
        rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- collaborative-filtering baselines
def cf_fold(train, test):
    """ItemCF / UserKNN / EASE candidate scores for every eligible group of one test year (train data only)."""
    groups, techs = sorted(train.apt_group.unique()), sorted(train.technique.unique())
    gi = {g: i for i, g in enumerate(groups)}
    ti = {t: i for i, t in enumerate(techs)}
    G, T = len(groups), len(techs)
    X = np.zeros((G, T))
    for g, t in train[["apt_group", "technique"]].drop_duplicates().itertuples(index=False):
        X[gi[g], ti[t]] = 1.0
    Xc = X / (np.linalg.norm(X, axis=0, keepdims=True) + 1e-9)
    S = Xc.T @ Xc
    np.fill_diagonal(S, 0.0)
    Xr = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    U = Xr @ Xr.T
    np.fill_diagonal(U, 0.0)
    gram = X.T @ X
    B = {}
    for lam in EASE_GRID:
        P = np.linalg.inv(gram + lam * np.eye(T))
        Bl = -P / np.diag(P)[None, :]
        np.fill_diagonal(Bl, 0.0)
        B[lam] = Bl
    elig = {}
    for g in sorted(set(groups) & set(test.apt_group)):
        new = set(test[test.apt_group == g].technique) - set(train[train.apt_group == g].technique)
        if not new:
            continue
        x = X[gi[g]]
        cand = np.where(x == 0)[0]
        if len(cand) == 0:
            continue
        sc = {"icf": ((x @ S) / max(1.0, x.sum()))[cand]}
        for k in KNN_GRID:
            idx = np.argsort(-U[gi[g]], kind="stable")[:k]
            sc[f"uknn_{k}"] = (U[gi[g]][idx] @ X[idx])[cand]
        for lam in EASE_GRID:
            sc[f"ease_{lam}"] = (x @ B[lam])[cand]
        elig[g] = (cand, sc, new)
    return techs, elig


def top10(scores, cand, techs):
    order = np.lexsort((cand, -scores))[:10]          # ties -> alphabetical (techs are sorted)
    return [techs[cand[i]] for i in order]


# ----------------------------------------------------------------------------- nested evaluation
def eligible(train, test):
    out = {}
    for g in sorted(set(train.apt_group) & set(test.apt_group)):
        new = set(test[test.apt_group == g].technique) - set(train[train.apt_group == g].technique)
        if new:
            out[g] = new
    return out


def run(df):
    folds = {}
    for y in FOLD_YEARS:
        train, test = df[df.year < y], df[df.year == y]
        techs, cf = cf_fold(train, test)
        folds[y] = {"train": train, "techs": techs, "cf": cf, "elig": eligible(train, test),
                    "ctx": build_context(train), "rec": build_train_only_recency(train)}

    # --- selection tables on every fold (labels of fold y use only data < y for features)
    cf_mrr = {col: {y: [mrr(top10(sc[col], cand, F["techs"]), new) for cand, sc, new in
                        ((c, s, n) for c, s, n in F["cf"].values())]
                    for y, F in folds.items()}
              for col in ["icf"] + [f"uknn_{k}" for k in KNN_GRID] + [f"ease_{l}" for l in EASE_GRID]}

    def pooled(col, prior):
        v = [x for f in prior for x in cf_mrr[col][f]]
        return float(np.mean(v)) if v else 0.0

    def hyb(F, g, gamma, delta):
        c = F["ctx"]
        p, _ = hybrid_predict(F["train"], g, c["gm"], c["fp"], top_n=10, velocity_map=c["vel"] if gamma > 0 else None,
                              gamma=gamma, recency_map=c["v2"], delta=delta)
        return [t for t, _ in p]

    simple_tab, tier_tab = {}, {}
    for combo in COMBOS:
        for y, F in folds.items():
            v1 = [mrr(p, new) for g, new in F["elig"].items() if (p := hyb(F, g, *combo))]
            simple_tab[(combo, y)] = float(np.mean(v1)) if v1 else 0.0
            v2_ = [mrr([t for t, _ in predict_tiered(F["train"], g, 10, combo[0], combo[1], F["ctx"])[0]], new)
                   for g, new in F["elig"].items()]
            tier_tab[(combo, y)] = float(np.mean(v2_)) if v2_ else 0.0

    rows, chosen = [], []
    for Y in TEST_YEARS:
        F, prior = folds[Y], [f for f in FOLD_YEARS if f < Y]
        knn = max(KNN_GRID, key=lambda k: pooled(f"uknn_{k}", prior))
        lam = max(EASE_GRID, key=lambda l: pooled(f"ease_{l}", prior))
        best_s = max(COMBOS, key=lambda c: np.mean([simple_tab[(c, f)] for f in prior]))
        best_t = max(COMBOS, key=lambda c: np.mean([tier_tab[(c, f)] for f in prior]))
        chosen.append({"test_year": Y, "uknn_k": knn, "ease_lambda": lam, "simple_gamma": best_s[0],
                       "simple_delta": best_s[1], "tiered_gamma": best_t[0], "tiered_delta": best_t[1]})
        train, ctx = F["train"], F["ctx"]
        delta_orig = bc.VALIDATED_DELTAS.get(Y, DEFAULT_DELTA)

        def orig_hyb(g, gamma, delta, vel, rec):
            p, _ = hybrid_predict(train, g, ctx["gm"], ctx["fp"], top_n=10, velocity_map=vel, gamma=gamma,
                                  recency_map=rec, delta=delta)
            return [t for t, _ in p]

        for g, (cand, sc, new) in F["cf"].items():
            if g not in F["elig"]:
                continue
            preds = {
                "Random": bc.random_predictions(train, g, 10),
                "Frequency": bc.frequency_predictions(train, g, 10),
                "Recency": bc.recency_predictions(train, g, 10),
                "First-order Markov": orig_hyb(g, 0.0, 0.0, None, None),
                "ItemCF": top10(sc["icf"], cand, F["techs"]),
                "UserKNN (tuned)": top10(sc[f"uknn_{knn}"], cand, F["techs"]),
                "EASE (tuned)": top10(sc[f"ease_{lam}"], cand, F["techs"]),
                ORIG: orig_hyb(g, GAMMA_ORIG, delta_orig, ctx["vel"], F["rec"]),
                SIMPLE: hyb(F, g, *best_s),
                HEAD: [t for t, _ in predict_tiered(train, g, 10, best_t[0], best_t[1], ctx)[0]],
                V2: [t for t, _ in predict_v2(train, g, 10)],
            }
            if any(not p for p in preds.values()):
                continue
            for name, p in preds.items():
                m = case_metrics(p, new)
                m.update(test_year=Y, apt_group=g, model=name)
                rows.append(m)
    return pd.DataFrame(rows), pd.DataFrame(chosen)


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    os.makedirs(OUT, exist_ok=True)
    cases, chosen = run(bc.load_data())
    cases.to_csv(os.path.join(OUT, "final_cases.csv"), index=False)
    chosen.to_csv(os.path.join(OUT, "final_chosen_hyperparameters.csv"), index=False)
    for label, sub in [("2020-2025", cases), ("2022-2025", cases[cases.test_year >= 2022])]:
        tab = model_table(sub, label)
        tab["_o"] = tab.model.map({m: i for i, m in enumerate(ORDER)})
        tab = tab.sort_values("_o").drop(columns="_o")
        keep = ["model", "N", "groups", "hit@1", "hit@1_lo", "hit@1_hi", "hit@3", "hit@5", "hit@5_lo", "hit@5_hi",
                "mrr@10", "mrr@10_lo", "mrr@10_hi"]
        tab[keep].round(3).to_csv(os.path.join(OUT, f"final_results_{label}.csv"), index=False)
        pairs = pair_table(sub, HEAD, [m for m in ORDER if m != HEAD], ["hit@1", "hit@5", "mrr@10"], label)
        pairs.round(4).to_csv(os.path.join(OUT, f"final_pairs_{label}.csv"), index=False)
        print("\n" + "=" * 112)
        print(f"FINAL {label}: N={int(tab.N.iloc[0])} cases, {int(tab.groups.iloc[0])} groups (group-clustered 95% CIs)")
        print("=" * 112)
        print(tab[keep].round(3).to_string(index=False))
        print(f"\n{HEAD} minus other (positive = TemporalCTI+ better):")
        print(pairs[pairs.metric.isin(["hit@1", "mrr@10"])][["vs", "metric", "diff", "ci_lo", "ci_hi", "perm_p", "holm_p"]]
              .round(3).to_string(index=False))
    print("\nChosen on earlier years only:\n", chosen.to_string(index=False))
    print("\nDone. Tables: data/processed/final_results_*.csv, final_pairs_*.csv")


if __name__ == "__main__":
    main()
