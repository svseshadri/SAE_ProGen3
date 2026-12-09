"""Descriptive grouped uncertainty; observations within a group stay together."""
from __future__ import annotations
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests


def resample_groups(frame, group, rng):
    if frame[group].isna().any():
        raise ValueError('Missing group identifiers are not independent observations')
    ids = frame[group].unique()
    if not len(ids):
        raise ValueError('No groups')
    return pd.concat([frame.loc[frame[group] == key].assign(_bootstrap_group=i)
                      for i, key in enumerate(rng.choice(ids, len(ids), replace=True))], ignore_index=True)


def grouped_bootstrap(frame, group, statistic, n_bootstrap=1000, seed=42):
    if n_bootstrap < 2:
        raise ValueError('At least two bootstrap replicates required')
    rng = np.random.default_rng(seed)
    values = np.array([statistic(resample_groups(frame, group, rng)) for _ in range(n_bootstrap)])
    valid = values[np.isfinite(values)]
    return values, (np.quantile(valid, [.025, .975]) if len(valid) else np.array([np.nan, np.nan]))


def leave_one_group_out(frame, group, statistic):
    if frame[group].isna().any():
        raise ValueError('Missing group identifiers')
    return pd.DataFrame([{'omitted_group': key, 'estimate': statistic(frame.loc[frame[group] != key])}
                         for key in frame[group].unique()])


def bh_fdr(pvalues):
    p = np.asarray(pvalues, dtype=float)
    q = np.full(p.shape, np.nan)
    valid = np.isfinite(p)
    if np.any((p[valid] < 0) | (p[valid] > 1)):
        raise ValueError('p-values must be in [0,1]')
    if valid.any():
        q[valid] = multipletests(p[valid], method='fdr_bh')[1]
    return q
