"""
Full model comparison (incl. ItemCF, UserKNN, EASE with nested tuning) on an EXTENDED test window. Pre-declared:
test years 2016-2025, selection folds 2014-2025 (selection on earlier folds only), dataset = report-year.
    python src/evaluation/run_extended.py data/temporal_db/apt_reportyear.db reportyear_ext 2016
Same protocol as final_evaluation.py; only the year lists change.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "analysis")):
    sys.path.insert(0, p)
import baseline_comparison as bc
import final_evaluation as fe
first = int(sys.argv[3])
fe.FOLD_YEARS = list(range(first - 2, 2026))
fe.TEST_YEARS = list(range(first, 2026))
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2]]
exec(open(os.path.join(HERE, "run_on_dataset.py")).read())
