"""Stage pass rates of the all-trials criterion (no cross-validation) with
odd/even peak agreement in place of the +-20 ms reliability step, per trial
type (type fixed), pooled, and union of the six types, by Rastermap group.

Cumulative stages, all trials:
  1 pre-filter   spikes in [0, 150) ms on >= max(10% of trials, 3) trials
  2 peak test    + p < .05 (per-trial circular shuffle, 2,000 draws)
  3 +-12.5 ms    + odd and even peaks within 12.5 ms; units with a silent half
                 fail. Peaks and distance do not wrap: each half's peak is the
                 argmax of its trial-summed PETH over the 67 columns that lie
                 inside [0, 150) ms (the 5 wrapped columns, starts 139.5-147.5
                 ms, are excluded; first column on ties), and the distance is
                 |odd start - even start| on the linear time axis. (The peak
                 test itself keeps the circular PETH, which its shuffles need.)
  4 +-6.25 ms    + the same within 6.25 ms (subset of 3)
Null for stages 1-2: shuffle draw 0 as data (p0). Odd/even peaks of null
draws are not stored, so stages 3-4 have no draw-0 null (chance at matched p:
seq_detect_oddeven_peak.py).

    /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python seq_detect_oddeven_stages.py
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import seq_detect_step2 as S2
import seq_detect_stages as ST

OUT = S2.OUT / 'oddeven_stages'
NAMES = ['pre-filter', '+ p < .05', '+ odd/even peaks within ±12.5 ms', '+ within ±6.25 ms']


def oe_peaks(z):
    """(odd, even) peak column, each (units, types): argmax of P_circ over the
    non-wrapped columns only."""
    cols = np.flatnonzero(z['starts_ms'] + 12.5 <= 150 + 1e-9)
    return cols[z['P_circ'][..., cols].argmax(-1)]          # (2, units, types)


def oe_dist(z):
    """Linear |odd - even peak| in ms; inf if a half has no spike."""
    po, pe = oe_peaks(z)
    d = np.abs(z['starts_ms'][po] - z['starts_ms'][pe])
    d[(z['n_active'][:, :, 1] == 0) | (z['n_active'][:, :, 2] == 0)] = np.inf
    return d


def flags(z, pkey='p'):
    a = ST.stages_all(z, pkey)[:, :, :2]
    d = oe_dist(z)
    return np.concatenate([a, (a[:, :, 1] & (d <= 12.5))[..., None],
                           (a[:, :, 1] & (d <= 6.25))[..., None]], -1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z6, zp = dict(np.load(S2.DATA)), dict(np.load(S2.DATA_POOLED))
    raw = np.load(ST.STACK, allow_pickle=True).flat[0]
    pos = {u: i for i, u in enumerate(np.asarray(raw['uuids']).astype(str))}
    row = np.array([pos.get(u, -1) for u in z6['uuid'].astype(str)])
    ins = row >= 0
    lab = np.full(len(row), -1)
    lab[ins] = raw['rm_labels'][row[ins]]
    cls = np.where(np.isin(lab, ST.SPARSE), 'sparse', np.where(np.isin(lab, ST.DENSE), 'dense', 'other'))
    cls[~ins] = ''
    F6, Fp = flags(z6), flags(zp)
    F = np.concatenate([F6, Fp, F6.any(1, keepdims=True)], 1)          # (units, 8, 4)
    N0 = np.concatenate([ST.stages_all(z6, 'p0')[:, :, :2], ST.stages_all(zp, 'p0')[:, :, :2]], 1)
    N0 = np.concatenate([N0, N0[:, :6].any(1, keepdims=True)], 1)
    types = S2.SHORT + ['pooled', 'union']
    ntr = np.concatenate([z6['ntr'][:, :, 0], zp['ntr'][:, :, 0]], 1)
    res = dict(stages=NAMES, types=types,
               median_trials=[float(np.median(ntr[ins, t])) for t in range(7)])
    for g in ST.GROUPS:
        m = cls == g
        res[g] = dict(units=int(m.sum()),
                      n=F[m].sum(0).tolist(), pct=(100 * F[m].mean(0)).tolist(),
                      null_pct=(100 * N0[m].mean(0)).tolist())
    json.dump(res, open(OUT / 'oddeven_stages.json', 'w'), indent=1)

    fig, axs = plt.subplots(2, 4, figsize=(15, 7), sharey=True)
    for t, ax in enumerate(axs.flat):
        for g in ST.GROUPS:
            ax.plot(range(4), res[g]['pct'][t], 'o-', color=ST.COL[g], label=g)
            ax.plot(range(2), res[g]['null_pct'][t], 'o:', color=ST.COL[g], mfc='none')
        ax.set_yscale('log')
        ax.set_title(types[t] + (f" (median {res['median_trials'][t]:g} trials)" if t < 7 else
                                 ' (pass in ≥ 1 of 6 types)'), fontsize=10)
        ax.set_xticks(range(4), ['pre-filter', '+ p<.05', '+ ±12.5', '+ ±6.25'], fontsize=8)
        ax.spines[['top', 'right']].set_visible(False)
    axs[0, 0].legend(fontsize=8, frameon=False)
    for a in axs[:, 0]:
        a.set_ylabel('% of group passing')
    fig.suptitle('All trials, no cross-validation: cumulative pass rate per stage. Solid = data; '
                 'dotted = shuffle draw 0 as data (pre-filter and peak test only).\n'
                 '±12.5 / ±6.25 = odd-trial and even-trial peaks within that distance', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / 'oddeven_stages.png', dpi=110)
    for g in ST.GROUPS:
        print(g, res[g]['units'], [list(map(int, x)) for x in res[g]['n']])
        print('  null', [[round(v, 2) for v in x] for x in res[g]['null_pct']])


if __name__ == '__main__':
    main()
