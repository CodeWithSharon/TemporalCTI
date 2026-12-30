"""
Robustness suite for TemporalCTI+ (additive; no existing file or number is modified).

Pre-declared settings (decided before running):
  * TemporalCTI+ is run with FIXED gamma=0, delta=0.75 (the values most often selected in the main experiments),
    so these checks involve no tuning.
  * Datasets: 'creation' (data/temporal_db/apt.db) and 'reportyear' (data/temporal_db/apt_reportyear.db).

  A. Shuffle test      : permute the year labels within each group (20 seeds) and re-run; real vs shuffled.
  B. Sensitivity       : lookback window (1/2/3 years), delta, and minimum number of newly observed techniques per case.
  C. Extended window   : more test years (creation 2018-2025, report-year 2016-2025) with group-clustered CIs.

    python src/evaluation/robustness_suite.py [A|B|C ...]      (default: all)
Outputs data/processed/rob_*.csv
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
from markov_prediction import hybrid_predict
from temporalcti_plus import build_context, predict_tiered, predict_v2

OUT = os.path.join(bc.PROJECT_ROOT, "data", "processed")
DATASETS = {"creation": "data/temporal_db/apt.db", "reportyear": "data/temporal_db/apt_reportyear.db"}
MAIN_YEARS = list(range(2020, 2026))
EXT_YEARS = {"creation": list(range(2018, 2026)), "reportyear": list(range(2016, 2026))}
N_SHUFFLE = 20
M = ["hit@1", "hit@3", "hit@5", "mrr@10"]


def load(label):
    bc.DB_PATH = os.path.join(bc.PROJECT_ROOT, DATASETS[label])
    return bc.load_data()[["apt_group", "technique", "year"]]


def case_metrics(pred, new):
    pred = pred[:10]
    r = {f"hit@{k}": int(any(p in new for p in pred[:k])) for k in (1, 3, 5)}
    r["mrr@10"] = next((1 / i for i, p in enumerate(pred, 1) if p in new), 0.0)
    return r


def eligible(train, test, min_new=1):
    out = {}
    for g in sorted(set(train.apt_group) & set(test.apt_group)):
        new = set(test[test.apt_group == g].technique) - set(train[train.apt_group == g].technique)
        if len(new) >= min_new:
            out[g] = new
    return out


def a_window(train, g, w):
    """Rank unused techniques by the percentile rank of their share of groups over the latest w training years."""
    used = set(train.loc[train.apt_group == g, "technique"])
    cand = sorted(set(train.technique) - used)
    if not cand:
        return []
    sub = train[train.year.isin(sorted(train.year.unique())[-w:])]
    share = (sub.groupby("technique").apt_group.nunique() / max(1, sub.apt_group.nunique())).reindex(cand).fillna(0.0)
    sc = share.rank(pct=True)
    return sorted(cand, key=lambda t: (-sc[t], t))[:10]


def tcti(gamma, delta):
    return lambda tr, g, c: [t for t, _ in predict_tiered(tr, g, 10, gamma, delta, c)[0]]


def markov(tr, g, c):
    p, _ = hybrid_predict(tr, g, c["gm"], c["fp"], top_n=10, velocity_map=None, gamma=0.0, recency_map=None, delta=0.0)
    return [t for t, _ in p]


CORE = {
    "Frequency": lambda tr, g, c: bc.frequency_predictions(tr, g, 10),
    "Recency": lambda tr, g, c: bc.recency_predictions(tr, g, 10),
    "First-order Markov": markov,
    "a(t) alone": lambda tr, g, c: [t for t, _ in predict_v2(tr, g, 10)],
    "TemporalCTI+": tcti(0.0, 0.75),
}


def evaluate(df, years, models, min_new=1):
    rows = []
    for Y in years:
        train, test = df[df.year < Y], df[df.year == Y]
        if train.empty or test.empty:
            continue
        elig = eligible(train, test, min_new)
        if not elig:
            continue
        ctx = build_context(train)
        for g, new in elig.items():
            preds = {n: f(train, g, ctx) for n, f in models.items()}
            if any(not p for p in preds.values()):
                continue
            for n, p in preds.items():
                m = case_metrics(p, new)
                m.update(test_year=Y, apt_group=g, model=n)
                rows.append(m)
    return pd.DataFrame(rows)


def summarize(cases):
    return cases.groupby("model")[M].mean()


def clustered(cases, ref, others, n_boot=5000, seed=3):
    """Group-clustered bootstrap CI of (ref - other) for each metric."""
    rng = np.random.default_rng(seed)
    piv = {m: cases.pivot_table(index=["test_year", "apt_group"], columns="model", values=m) for m in M}
    codes, uniq = pd.factorize(piv[M[0]].index.get_level_values("apt_group"))
    G = len(uniq)
    Nc = np.bincount(codes, minlength=G).astype(float)
    boot = rng.integers(0, G, (n_boot, G))
    rows = []
    for o in others:
        for m in M:
            Sg = np.bincount(codes, weights=(piv[m][ref] - piv[m][o]).to_numpy(), minlength=G)
            lo, hi = np.percentile(Sg[boot].sum(1) / Nc[boot].sum(1), [2.5, 97.5])
            rows.append({"ref": ref, "vs": o, "metric": m, "diff": Sg.sum() / Nc.sum(), "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def shuffle_years(df, seed):
    rng = np.random.default_rng(seed)
    d = df.copy()
    d["year"] = d.groupby("apt_group")["year"].transform(lambda s: rng.permutation(s.values))
    return d.drop_duplicates(subset=["apt_group", "technique", "year"])


def part_A():
    models = {k: CORE[k] for k in ("Recency", "First-order Markov", "a(t) alone", "TemporalCTI+")}
    allrows = []
    for label in DATASETS:
        df = load(label)
        real = summarize(evaluate(df, MAIN_YEARS, models))
        per_seed = []
        for s in range(N_SHUFFLE):
            c = evaluate(shuffle_years(df, 1000 + s), MAIN_YEARS, models)
            t = summarize(c)
            t["seed"] = s
            t["N"] = len(c[c.model == "Recency"])
            per_seed.append(t.reset_index())
            print(f"[A {label}] shuffle {s + 1}/{N_SHUFFLE}", flush=True)
        sh = pd.concat(per_seed)
        for mod in models:
            sub = sh[sh.model == mod]
            for m in ("hit@1", "mrr@10"):
                allrows.append({"dataset": label, "model": mod, "metric": m, "real": real.loc[mod, m],
                                "shuffled_mean": sub[m].mean(), "shuffled_lo": sub[m].quantile(0.025),
                                "shuffled_hi": sub[m].quantile(0.975), "real_above_all_shuffles": bool((real.loc[mod, m] > sub[m]).all())})
    t = pd.DataFrame(allrows).round(3)
    t.to_csv(os.path.join(OUT, "rob_A_shuffle.csv"), index=False)
    print("\nA. SHUFFLE TEST (years permuted within each group; 20 seeds)\n", t.to_string(index=False), flush=True)


def part_B():
    out = []
    for label in DATASETS:
        df = load(label)
        models = {"Recency lookback 1y": lambda tr, g, c: bc.recency_predictions(tr, g, 10, lookback_years=1),
                  "Recency lookback 2y": lambda tr, g, c: bc.recency_predictions(tr, g, 10, lookback_years=2),
                  "Recency lookback 3y": lambda tr, g, c: bc.recency_predictions(tr, g, 10, lookback_years=3),
                  "share rank, latest 1y": lambda tr, g, c: a_window(tr, g, 1),
                  "share rank, latest 2y": lambda tr, g, c: a_window(tr, g, 2),
                  "share rank, latest 3y": lambda tr, g, c: a_window(tr, g, 3),
                  "a(t) alone (default)": CORE["a(t) alone"]}
        for d in (0.25, 0.5, 0.75, 0.9):
            models[f"TemporalCTI+ g=0 d={d}"] = tcti(0.0, d)
        models["TemporalCTI+ g=0.15 d=0.75"] = tcti(0.15, 0.75)
        t = summarize(evaluate(df, MAIN_YEARS, models))
        t.insert(0, "sweep", "window/delta/gamma")
        t.insert(0, "dataset", label)
        out.append(t.reset_index())
        for mn in (1, 2, 3):
            mm = {k: CORE[k] for k in ("Recency", "First-order Markov", "a(t) alone", "TemporalCTI+")}
            c = evaluate(df, MAIN_YEARS, mm, min_new=mn)
            t = summarize(c)
            t.insert(0, "sweep", f"min new techniques >= {mn} (N={len(c[c.model == 'Recency'])})")
            t.insert(0, "dataset", label)
            out.append(t.reset_index())
    t = pd.concat(out).round(3)
    t.to_csv(os.path.join(OUT, "rob_B_sensitivity.csv"), index=False)
    print("\nB. SENSITIVITY\n", t.to_string(index=False), flush=True)


def part_C():
    out = []
    for label in DATASETS:
        df = load(label)
        c = evaluate(df, EXT_YEARS[label], CORE)
        c.to_csv(os.path.join(OUT, f"rob_C_cases_{label}.csv"), index=False)
        n = c[c.model == "Recency"]
        t = summarize(c).round(3)
        print(f"\nC. EXTENDED WINDOW [{label}] test years {EXT_YEARS[label][0]}-{EXT_YEARS[label][-1]}: "
              f"N={len(n)} cases, {n.apt_group.nunique()} groups; per-year N: {n.groupby('test_year').size().to_dict()}")
        print(t.to_string())
        d = clustered(c, "TemporalCTI+", ["Recency", "First-order Markov", "a(t) alone"]).round(3)
        print(d.to_string(index=False), flush=True)
        t.insert(0, "dataset", label)
        out.append(t.reset_index())
        d.to_csv(os.path.join(OUT, f"rob_C_diffs_{label}.csv"), index=False)
    pd.concat(out).to_csv(os.path.join(OUT, "rob_C_overall.csv"), index=False)


if __name__ == "__main__":
    parts = sys.argv[1:] or ["A", "B", "C"]
    for p in parts:
        {"A": part_A, "B": part_B, "C": part_C}[p]()
    print("\nDONE", flush=True)
