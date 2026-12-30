"""
Run the UNCHANGED final_evaluation protocol on a different apt_timeline database (same schema).

    python src/evaluation/run_on_dataset.py data/temporal_db/apt_reportyear.db reportyear

Writes data/processed/ds_<label>_results.csv, ds_<label>_pairs.csv, ds_<label>_chosen.csv, ds_<label>_cases.csv
Nothing in final_evaluation.py is modified; only the database path is swapped.
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

import baseline_comparison as bc
import final_evaluation as fe

db, label = sys.argv[1], sys.argv[2]
bc.DB_PATH = os.path.abspath(db)
df = bc.load_data()
print(f"[{label}] {len(df)} rows, {df.apt_group.nunique()} groups, {df.technique.nunique()} techniques, "
      f"years {df.year.min()}-{df.year.max()}", flush=True)
cases, chosen = fe.run(df)
out = os.path.join(bc.PROJECT_ROOT, "data", "processed")
cases.to_csv(os.path.join(out, f"ds_{label}_cases.csv"), index=False)
chosen.to_csv(os.path.join(out, f"ds_{label}_chosen.csv"), index=False)
tab = fe.model_table(cases, label)
tab["_o"] = tab.model.map({m: i for i, m in enumerate(fe.ORDER)})
tab = tab.sort_values("_o").drop(columns="_o")
keep = ["model", "N", "groups", "hit@1", "hit@1_lo", "hit@1_hi", "hit@3", "hit@5", "hit@5_lo", "hit@5_hi",
        "mrr@10", "mrr@10_lo", "mrr@10_hi"]
tab[keep].round(3).to_csv(os.path.join(out, f"ds_{label}_results.csv"), index=False)
pairs = fe.pair_table(cases, fe.HEAD, [m for m in fe.ORDER if m != fe.HEAD], ["hit@1", "hit@5", "mrr@10"], label)
pairs.round(4).to_csv(os.path.join(out, f"ds_{label}_pairs.csv"), index=False)
print(tab[keep].round(3).to_string(index=False))
print("\nChosen on earlier years only:\n", chosen.to_string(index=False))
print("\nTemporalCTI+ minus others (positive = TemporalCTI+ better):")
print(pairs[pairs.metric.isin(["hit@1", "mrr@10"])][["vs", "metric", "diff", "ci_lo", "ci_hi", "perm_p", "holm_p"]]
      .round(3).to_string(index=False))
