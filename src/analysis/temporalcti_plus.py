"""
TemporalCTI+ (tiered) -- the original TemporalCTI hybrid extended with a recent-adoption signal.
SELF-CONTAINED: also contains v2 (the recent-adoption ranking on its own), so no other new module is needed.
Sits alongside temporalcti_prediction.py / markov_prediction.py; nothing there is modified.

Signals
-------
1. Markov transitions (global + local, with frequency prior)      -- original model
2. Velocity (gamma)                                               -- original model
3. Recent-adoption signal a(t) (delta)                            -- new
       a(t) = ( rank_pct(share of groups using t in the latest year)
              + rank_pct(share of groups using t in the latest two years) ) / 2

Tiers
-----
  group has >= 2 observed years -> original hybrid with a(t) blended in:
                                   score = (1 - delta) * score_with_velocity(gamma) + delta * a(t)
  group has 1 observed year     -> v2: rank the group's unseen techniques by a(t)
                                   (replaces the original similarity-only fallback)

Defaults (gamma=0.15, delta=0.75): gamma is the original constant; delta=0.75 is the value most often selected by
nested rolling-origin validation. The reported results choose (gamma, delta) per test year on earlier years only
(see evaluation/final_evaluation.py). Scores are relative ranking scores, not calibrated probabilities.
"""
import sqlite3

import pandas as pd

from markov_prediction import (build_global_transition_matrix, build_frequency_prior,
                               build_train_only_velocity, hybrid_predict)

GAMMA, DELTA = 0.15, 0.75
GENERIC_TECHNIQUES = {'Tool', 'Malware', 'Vulnerability', 'Exploits', 'Audio-Visual Content', 'Written Content'}


def load_data(db_path='data/temporal_db/apt.db'):
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query("SELECT DISTINCT apt_group, technique, year FROM apt_timeline", conn)
    finally:
        conn.close()
    df = df[~df['technique'].isin(GENERIC_TECHNIQUES)].dropna()
    df['year'] = df['year'].astype(int)
    return df.drop_duplicates()


# ------------------------------------------------------------------ v2 (recent-adoption ranking)
def _adoption_share(df, years):
    sub = df[df['year'].isin(years)]
    n_groups = sub['apt_group'].nunique()
    if n_groups == 0:
        return {}
    return (sub.groupby('technique')['apt_group'].nunique() / n_groups).to_dict()


def predict_v2(train_df, apt_group, top_n=5):
    """[(technique, score)] for one group using ONLY train_df (no look-ahead); equal-weight, no tuned parameters."""
    years = sorted(train_df['year'].unique())
    if not years:
        return []
    used = set(train_df.loc[train_df['apt_group'] == apt_group, 'technique'])
    candidates = sorted(set(train_df['technique']) - used)
    if not candidates:
        return []
    s1, s2 = _adoption_share(train_df, years[-1:]), _adoption_share(train_df, years[-2:])
    c = pd.DataFrame({'technique': candidates})
    c['s1'] = c['technique'].map(lambda t: s1.get(t, 0.0))
    c['s2'] = c['technique'].map(lambda t: s2.get(t, 0.0))
    c['score'] = c['s2'].rank(pct=True) + c['s1'].rank(pct=True)
    c = c.sort_values(['score', 'technique'], ascending=[False, True]).head(top_n)
    return [(t, round(s / 2.0, 4)) for t, s in zip(c['technique'], c['score'])]


# ------------------------------------------------------------------ TemporalCTI+ (tiered)
def v2_signal_map(train_df):
    years = sorted(train_df['year'].unique())
    techs = sorted(train_df['technique'].unique())

    def share(ys):
        sub = train_df[train_df['year'].isin(ys)]
        s = sub.groupby('technique')['apt_group'].nunique() / max(1, sub['apt_group'].nunique())
        return s.reindex(techs).fillna(0.0)

    return ((share(years[-1:]).rank(pct=True) + share(years[-2:]).rank(pct=True)) / 2).to_dict()


def build_context(train_df):
    return {'gm': build_global_transition_matrix(train_df), 'fp': build_frequency_prior(train_df),
            'vel': build_train_only_velocity(train_df), 'v2': v2_signal_map(train_df)}


def predict_tiered(train_df, apt_group, top_n=5, gamma=GAMMA, delta=DELTA, ctx=None):
    """Return ([(technique, score)], tier_label) using ONLY train_df (no look-ahead)."""
    if ctx is None:
        ctx = build_context(train_df)
    n_years = train_df.loc[train_df['apt_group'] == apt_group, 'year'].nunique()
    if n_years >= 2:
        preds, _ = hybrid_predict(train_df, apt_group, ctx['gm'], ctx['fp'], top_n=top_n,
                                  velocity_map=ctx['vel'] if gamma > 0 else None, gamma=gamma,
                                  recency_map=ctx['v2'], delta=delta)
        if preds:
            return preds, 'temporalcti_plus_hybrid'
    return predict_v2(train_df, apt_group, top_n), 'temporalcti_plus_v2'


def predict_all_groups_plus(df, top_n=5, gamma=GAMMA, delta=DELTA):
    ctx = build_context(df)
    rows = []
    for g in sorted(df['apt_group'].unique()):
        preds, tier = predict_tiered(df, g, top_n, gamma, delta, ctx)
        for t, s in preds:
            rows.append({'apt_group': g, 'predicted_technique': t, 'probability': round(float(s), 3),
                         'method': tier, 'gamma': gamma, 'delta': delta})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    data = load_data()
    out = predict_all_groups_plus(data, top_n=5)
    print(f"Groups: {out['apt_group'].nunique()}  Predictions: {len(out)}")
    print(out['method'].value_counts().to_string())
    print(out.head(8).to_string(index=False))
    out.to_csv('data/processed/ttp_predictions_plus.csv', index=False)
    print("\nSaved to data/processed/ttp_predictions_plus.csv")
