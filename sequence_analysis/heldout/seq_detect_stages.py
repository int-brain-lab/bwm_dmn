"""Stage-by-stage pass rates of the seq_detect criterion, per trial type
(six-type run, type fixed) and for the pooled run, by Rastermap class
(sparse / dense / other, current definition in journals/FIG5_CLUSTERS.md:
sparse without cluster 54). Stimulus-aligned runs only.

Stages are cumulative; odd trials select, even trials test:
  1 pre-filter   odd: spikes in [0, 150) ms on >= max(10% of trials, 3) trials
  2 peak test    odd: + p < .05 (per-trial circular shuffle, 2,000 draws)
  3 reliability  odd: + >= 1 spike within +-20 ms of the odd peak on >= 20% of odd trials
  4 even p       even: + p < .05
  5 cv           even: + >= 20% of even trials active within +-20 ms of the odd peak
Null: stages 2-5 with shuffle draw 0 tested as data (p0) in place of p.

    /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python seq_detect_stages.py
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import seq_detect_step2 as S2
from seq_detect_allcells import STACK

SPARSE = [0, 1, 2, 3, 5, 6, 7, 44, 45, 46, 47, 48, 49, 51, 52, 53] + list(range(61, 70))
DENSE = list(range(22, 29))
GROUPS = ('sparse', 'dense', 'other')
COL = {'sparse': S2.COL['sequence'], 'dense': S2.COL['stim/integ'], 'other': S2.COL['other']}
STAGES = ['pre-filter', '+ p < .05', '+ reliability', '+ even p < .05', '+ even reliability (cv)']


def stages(z, pkey):
    """(units, types, 5) cumulative stage flags with the preferred type fixed."""
    wi = list(z['win_ms']).index(S2.W)
    pairs = list(z['rel_pairs'])
    rel = z['rel'][..., wi]
    ntr, nact, p = z['ntr'].astype(float), z['n_active'], z[pkey]
    f = [nact[:, :, 1] >= np.maximum(0.1 * ntr[:, :, 1], 3),
         p[:, :, 1] < S2.ALPHA,
         rel[:, :, pairs.index('odd@odd')] >= S2.REL_MIN,
         p[:, :, 2] < S2.ALPHA,
         rel[:, :, pairs.index('even@odd')] >= S2.REL_MIN]
    return np.stack(np.logical_and.accumulate(f), -1)


def stages_all(z, pkey):
    """(units, types, 3) cumulative flags on all trials, no cross-validation:
    pre-filter, + p < .05, + reliability (all@all)."""
    wi = list(z['win_ms']).index(S2.W)
    rel = z['rel'][..., wi][:, :, list(z['rel_pairs']).index('all@all')]
    ntr, nact, p = z['ntr'].astype(float), z['n_active'], z[pkey]
    f = [nact[:, :, 0] >= np.maximum(0.1 * ntr[:, :, 0], 3), p[:, :, 0] < S2.ALPHA,
         rel >= S2.REL_MIN]
    return np.stack(np.logical_and.accumulate(f), -1)


def main():
    z6 = dict(np.load(S2.DATA))
    zp = dict(np.load(S2.DATA_POOLED))
    assert (z6['uuid'] == zp['uuid']).all()
    raw = np.load(STACK, allow_pickle=True).flat[0]
    pos = {u: i for i, u in enumerate(np.asarray(raw['uuids']).astype(str))}
    row = np.array([pos.get(u, -1) for u in z6['uuid'].astype(str)])
    ins = row >= 0
    lab = np.full(len(row), -1)
    lab[ins] = raw['rm_labels'][row[ins]]
    cls = np.where(np.isin(lab, SPARSE), 'sparse', np.where(np.isin(lab, DENSE), 'dense', 'other'))
    cls[~ins] = ''

    types = S2.SHORT + ['pooled']
    S = np.concatenate([stages(z6, 'p'), stages(zp, 'p')], 1)     # (units, 7, 5)
    S0 = np.concatenate([stages(z6, 'p0'), stages(zp, 'p0')], 1)
    ntr = np.concatenate([z6['ntr'][:, :, 1], zp['ntr'][:, :, 1]], 1)
    res = dict(stages=STAGES, types=types,
               med_trials_per_half=[float(np.median(ntr[ins, t])) for t in range(7)],
               calib_p0_odd=[float((np.concatenate([z6['p0'][:, :, 1], zp['p0'][:, :, 1]], 1)[ins, t]
                                    < S2.ALPHA).mean()) for t in range(7)])
    for g in GROUPS:
        m = cls == g
        res[g] = dict(n=int(m.sum()),
                      pct=(100 * S[m].mean(0)).tolist(),        # (7 types, 5 stages)
                      n_pass=S[m].sum(0).tolist(),
                      pct_null=(100 * S0[m].mean(0)).tolist())
    A = np.concatenate([stages_all(z6, 'p'), stages_all(zp, 'p')], 1)     # (units, 7, 3)
    A0 = np.concatenate([stages_all(z6, 'p0'), stages_all(zp, 'p0')], 1)
    nta = np.concatenate([z6['ntr'][:, :, 0], zp['ntr'][:, :, 0]], 1)
    res['all_trials'] = dict(stages=['pre-filter', '+ p < .05', '+ reliability'],
                             med_trials=[float(np.median(nta[ins, t])) for t in range(7)])
    for g in GROUPS:
        m = cls == g
        res['all_trials'][g] = dict(n=int(m.sum()), pct=(100 * A[m].mean(0)).tolist(),
                                    n_pass=A[m].sum(0).tolist(),
                                    pct_null=(100 * A0[m].mean(0)).tolist())
    # union over the six types: a unit counts at stage s if it reaches s in any type
    for key, F, F0 in [('union_cv', S, S0), ('union_all_trials', A, A0)]:
        U, U0 = F[:, :6].any(1), F0[:, :6].any(1)
        res[key] = {g: dict(n=int((cls == g).sum()), pct=(100 * U[cls == g].mean(0)).tolist(),
                            n_pass=U[cls == g].sum(0).tolist(),
                            pct_null=(100 * U0[cls == g].mean(0)).tolist()) for g in GROUPS}
        print(key, {g: (res[key][g]['n_pass'], [round(v, 2) for v in res[key][g]['pct_null']])
                    for g in GROUPS})
    json.dump(res, open(S2.OUT / 'stages.json', 'w'), indent=1)

    for t, ty in enumerate(types):
        print(f'\n{ty}  (median {res["med_trials_per_half"][t]:.0f} trials per half)')
        for g in GROUPS:
            r = res[g]
            print(f'{g:7s} {r["n"]:6d} ' + ' '.join(f'{v:5.1f}' for v in r['pct'][t])
                  + f'  n_cv={r["n_pass"][t][4]}  null: ' + ' '.join(f'{v:4.1f}' for v in r['pct_null'][t][1:]))

    fig, axs = plt.subplots(1, 8, figsize=(25, 4), sharey=True)
    x = np.arange(5)
    for t, ax in enumerate(axs):
        for k, g in enumerate(GROUPS):
            d = res['union_cv'][g] if t == 7 else dict(pct=res[g]['pct'][t], pct_null=res[g]['pct_null'][t])
            ax.plot(x, d['pct'], 'o-', color=COL[g], label=f'{g} (n = {res[g]["n"]:,})')
            ax.plot(x[1:], d['pct_null'][1:], ':', color=COL[g], lw=1)
        ax.set_yscale('log')
        ax.set_ylim(0.01, 100)
        ax.set_xticks(x, ['pre', 'p', 'rel', 'even p', 'cv'], fontsize=8)
        ax.set_title('union of the 6 types' if t == 7 else
                     f'{types[t]} ({res["med_trials_per_half"][t]:.0f} tr/half)', fontsize=9)
        ax.spines[['top', 'right']].set_visible(False)
    axs[0].set_ylabel('% of group passing up to the stage')
    axs[0].legend(fontsize=7, frameon=False, loc='lower left')
    fig.suptitle('cumulative pass rate per stage; dotted = null (shuffle draw 0 as data)', fontsize=10)
    fig.tight_layout()
    fig.savefig(S2.OUT / 'stages.png', dpi=130)

    ra = res['all_trials']
    fig, axs = plt.subplots(1, 8, figsize=(20.5, 3.8), sharey=True)
    x = np.arange(3)
    for t, ax in enumerate(axs):
        for g in GROUPS:
            d = res['union_all_trials'][g] if t == 7 else dict(pct=ra[g]['pct'][t], pct_null=ra[g]['pct_null'][t])
            ax.plot(x, d['pct'], 'o-', color=COL[g], label=f'{g} (n = {ra[g]["n"]:,})')
            ax.plot(x[1:], d['pct_null'][1:], ':', color=COL[g], lw=1)
        ax.set_yscale('log')
        ax.set_ylim(0.3, 100)
        ax.set_xticks(x, ['pre', 'p', 'rel'], fontsize=8)
        ax.set_title('union of the 6 types' if t == 7 else
                     f'{types[t]} ({ra["med_trials"][t]:.0f} trials)', fontsize=9)
        ax.spines[['top', 'right']].set_visible(False)
    axs[0].set_ylabel('% of group passing up to the stage')
    axs[0].legend(fontsize=7, frameon=False, loc='lower left')
    fig.suptitle('all trials, no cross-validation: cumulative pass rate per stage; '
                 'dotted = null (shuffle draw 0 as data)', fontsize=10)
    fig.tight_layout()
    fig.savefig(S2.OUT / 'stages_all_trials.png', dpi=130)
    for t, ty in enumerate(types):
        print(ty, ra['med_trials'][t], {g: [round(v, 1) for v in ra[g]['pct'][t]] for g in GROUPS},
              {g: round(ra[g]['pct_null'][t][2], 1) for g in GROUPS})


if __name__ == '__main__':
    main()
