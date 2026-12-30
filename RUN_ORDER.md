# TemporalCTI+ update (SCEECS 2026 revision)
Download ATT&CK v19.1: https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack-19.1.json
1. python src/extraction/report_year_extractor.py enterprise-attack-19.1.json   # builds apt_reportyear.db (4,394 rows, 2012-2026)
2. python src/analysis/temporalcti_plus.py                                      # ttp_predictions_plus.csv
3. python src/evaluation/final_evaluation.py                                    # creation-year, 2020-2025 (167 cases)
4. python src/evaluation/run_extended.py data/temporal_db/apt_reportyear.db reportyear_ext 2016   # paper headline, 246 cases
5. optional (first run: python src/evaluation/run_on_dataset.py data/temporal_db/apt_reportyear.db reportyear): extra_analysis.py, robustness_suite.py, recency_family.py, structure_signals.py, mitigation_parent_eval.py, confidence_analysis.py
Headline (report-year, 246 cases, 2016-2025): TemporalCTI+ Hit@1/3/5 = 0.232/0.451/0.553, MRR@10 = 0.366.

Note: data/temporal_db/apt.db now holds the report-year data used by the dashboard and analysis scripts. The old creation-year database is apt_creation.db. Running final_evaluation.py against apt.db overwrites the creation-year result files with report-year results.
