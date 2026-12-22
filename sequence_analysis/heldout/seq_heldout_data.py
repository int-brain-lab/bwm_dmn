"""Local access to seq_trial_spikes.npz (seq_detect/seq_trial_spikes.py, ORCD)
for the quarter-split held-out width test, per type (LLL, RRR) or for their
union.

Trials: a unit's trials in a trial set are identified by (type, position in
that type's list). Quarter of a trial = position % 4 within its own type, so
odd half = Q0 + Q2, even half = Q1 + Q3 (as seq_detect's odd / even sets).
Union ('LLL+RRR'): all LLL and all RRR trials (the two types share no
trials); union quarter k = LLL quarter k + RRR quarter k.

Units: rows of the file (same order as seq_detect.npz).

  D = load(path)
  tr, fb, n = unit_spikes(D, u, 'LLL+RRR')   # trial ids 0..n-1, fine bins, n trials
  q = quarters(D, u, 'LLL+RRR')               # quarter of each trial id
  col_means(tr, fb, trial_ids)                # (72,) seq_detect columns, spikes / trial
  shuffle_p(tr, fb, trial_ids, n, rng)        # seq_detect circular-shift test on a trial subset
  n_active(tr, trial_ids)                     # trials with >= 1 spike (pre-filter)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / 'seq_detect'))
from seq_detect import NF, STARTS, WIDTH, N_DRAWS, colsum  # noqa: E402

TYPES = ('LLL', 'RRR')


def load(path):
    z = np.load(path)
    D = {'uuid': z['uuid'].astype(str), 'ntr': z['ntr'], 'pid': z['cell_pid'],
         'types': list(z['types'])}          # ntr columns (LLL, RRR, or the six-type export)
    n = len(D['uuid'])
    for s in TYPES:
        cell = z[f'{s}_cell']
        o = np.argsort(cell, kind='stable')
        D[s] = dict(trial=z[f'{s}_trial'][o].astype(np.int64), fb=z[f'{s}_fb'][o].astype(np.int64),
                    off=np.searchsorted(cell[o], np.arange(n + 1)))
    return D


def _parts(ts):
    return TYPES if ts == 'LLL+RRR' else (ts,)


def unit_spikes(D, u, ts):
    """Spikes of unit u in trial set ts ('LLL', 'RRR' or 'LLL+RRR'): trial id,
    fine bin, number of trials. Union trial ids: LLL positions, then RRR
    positions + n_LLL."""
    tr, fb, base = [], [], 0
    for s in _parts(ts):
        a, b = D[s]['off'][u], D[s]['off'][u + 1]
        tr.append(D[s]['trial'][a:b] + base), fb.append(D[s]['fb'][a:b])
        base += int(D['ntr'][u, D['types'].index(s)])
    return np.concatenate(tr), np.concatenate(fb), base


def quarters(D, u, ts):
    """Quarter (0-3) of every trial id of unit u in trial set ts."""
    return np.concatenate([np.arange(int(D['ntr'][u, D['types'].index(s)])) % 4 for s in _parts(ts)])


def fine_sum(tr, fb, trial_ids):
    m = np.isin(tr, trial_ids)
    return np.bincount(fb[m], minlength=NF)


def col_means(tr, fb, trial_ids):
    """Mean spikes per trial in the 72 circular 12.5 ms columns (seq_detect's
    P_circ for odd / even trial ids); divide by 0.0125 for Hz."""
    return colsum(fine_sum(tr, fb, trial_ids)) / max(len(trial_ids), 1)


def n_active(tr, trial_ids):
    return len(np.intersect1d(np.unique(tr), trial_ids))


def shuffle_p(tr, fb, trial_ids, n, rng=None, n_draws=N_DRAWS, shifts=None):
    """seq_detect's test on the given trials: statistic = max over the 72
    circular columns of the trial-summed counts; null = every trial circularly
    shifted on its own by a uniform offset on the 300-bin grid. shifts
    (n_draws, n), indexed by trial id, can be passed to reproduce a run."""
    m = np.isin(tr, trial_ids)
    t, f = tr[m], fb[m]
    obs = colsum(np.bincount(f, minlength=NF)).max()
    if shifts is None:
        shifts = rng.integers(0, NF, size=(n_draws, n))
    D = shifts.shape[0]
    g = (f[None] + shifts[:, t]) % NF + (np.arange(D) * NF)[:, None]
    H = np.bincount(g.ravel(), minlength=D * NF).reshape(D, NF)
    M = colsum(H).max(-1)
    return (1 + (M >= obs).sum()) / (D + 1)
