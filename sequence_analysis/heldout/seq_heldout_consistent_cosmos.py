"""Sensitivity check of the rate-matched Cosmos contrast (Methods, quarter-split subsection).

Units: sparse / dense units that pass selection on Q0 + Q2 in LLL or RRR (smaller-p type) and
whose Q1 + Q3 peak lies within 6.25 ms of their Q0 + Q2 peak (176 sparse, 978 dense).
Equal numbers of sparse and dense units are drawn per 0.1 log10-rate bin (200 matchings).
Reported: median shares, and the median two-sided p over matchings, each from 2,000 shuffles
of the group labels within rate bins (uncorrected).

Input: ../heldout_results/heldout_select/heldout_consistent_units.npz (uuid, group; bundled) and
$DMN_DATA/concat_cvTrue.npy. `--cache heldout_tiling_cache.npz` (from seq_heldout_tiling.py)
rebuilds the unit list first.
Out: ../heldout_results/heldout_select/heldout_consistent_cosmos.json
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from iblatlas.regions import BrainRegions

HS = Path(__file__).resolve().parent.parent / 'heldout_results' / 'heldout_select'
UNITS = HS / 'heldout_consistent_units.npz'
COSMOS = ['Isocortex', 'HPF', 'OLF', 'CTXsp', 'CNU', 'TH', 'HY', 'MB', 'HB', 'CB']
SETS = {'forebrain': COSMOS[:5], 'mb_hb_cb': COSMOS[7:], 'HPF': ['HPF'], 'OLF': ['OLF']}
BW, N_MATCH, N_SHUF = 0.1, 200, 2000


def build_units(cache):
    c = np.load(cache)
    types = ('LLL', 'RRR')
    p = np.stack([np.where(c[f'{t}_passed'], c[f'{t}_p'], np.inf) for t in types], 1)
    best = p.argmin(1)
    get = lambda k: np.stack([c[f'{t}_{k}'] for t in types], 1)[np.arange(len(p)), best]
    m = np.isfinite(p.min(1)) & get('act_ho') & (np.abs(get('pk_ho') - get('pk_sel')) <= 6.25)
    np.savez_compressed(UNITS, uuid=c['uuid'][m].astype(str), group=c['group'][m].astype(str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache')
    a = ap.parse_args()
    if a.cache:
        build_units(a.cache)
    u = np.load(UNITS)
    data = Path(os.environ.get('DMN_DATA', '~/dmn')).expanduser()
    r = np.load(data / 'concat_cvTrue.npy', allow_pickle=True).flat[0]
    pos = {str(x): i for i, x in enumerate(r['uuids'])}
    row = np.array([pos[x] for x in u['uuid']])
    cos = BrainRegions().id2acronym(np.asarray(r['ids'])[row], mapping='Cosmos').astype(str)
    lfr = np.log10(np.maximum(np.asarray(r['fr'], float)[row] / 0.0125, 1e-3))
    b = np.floor(lfr / BW).astype(int)
    good = np.isin(cos, COSMOS)
    sel = {g: np.flatnonzero((u['group'] == g) & good) for g in ('sparse', 'dense')}
    out = {'n_units': {g: int((u['group'] == g).sum()) for g in sel},
           'n_labelled': {g: len(v) for g, v in sel.items()}}

    rng = np.random.default_rng(0)
    share = {k: [] for k in SETS}
    pval = {k: [] for k in SETS}
    for _ in range(N_MATCH):
        s, d = [], []
        for v in np.intersect1d(b[sel['sparse']], b[sel['dense']]):
            x, y = (sel[g][b[sel[g]] == v] for g in ('sparse', 'dense'))
            m = min(len(x), len(y))
            s.extend(rng.choice(x, m, replace=False))
            d.extend(rng.choice(y, m, replace=False))
        idx, n = np.r_[s, d].astype(int), len(s)
        order = np.argsort(b[idx], kind='stable')
        lab = np.r_[np.ones(n), np.zeros(n)][order]
        bins = b[idx][order]
        # shuffle labels within rate bins: sort random keys inside each bin
        perm = np.argsort(rng.random((N_SHUF, 2 * n)) + 2.0 * (bins - bins.min()), axis=1)
        shuf = lab[perm]
        for k, regs in SETS.items():
            y = np.isin(cos[idx], regs).astype(float)
            share[k].append((100 * y[:n].mean(), 100 * y[n:].mean()))
            obs = y[:n].sum() - y[n:].sum()
            null = 2 * (shuf @ y[order]) - y.sum()
            pval[k].append((1 + np.sum(np.abs(null) >= abs(obs) - 1e-9)) / (N_SHUF + 1))
    out['matched_n_each'] = n
    for k in SETS:
        med = np.median(share[k], 0)
        out[k] = dict(sparse_pct=round(float(med[0]), 2), dense_pct=round(float(med[1]), 2),
                      p_median=float(np.median(pval[k])),
                      p_5_95=[float(q) for q in np.percentile(pval[k], [5, 95])])
    json.dump(out, open(HS / 'heldout_consistent_cosmos.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
