"""Step 2 of journals/SEQ_DETECT.md: apply the Taxidis 2020 / Dorian 2025
sequence-cell criteria to the seq_detect output, as published (all trials)
and cross-validated (odd trials select, even trials test).

Groups: fig5 classes (Rastermap sequence, stim/integ, other) by uuid, and the
fr+region partners of the sequence cells (5 draws) from the contrast step
(figure5_new/contrast/reliab_units.npz, indices into contrast_peths.npz).

    /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python seq_detect_step2.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

DATA = Path('/home/mic/dmn/ari_update/local_run/res/seq_detect/seq_detect.npz')
DATA_POOLED = Path('/home/mic/dmn/ari_update/local_run/res/seq_detect_pooled/seq_detect.npz')
TAG = ''
CON = Path.home() / 'Downloads/ONE/openalyx.internationalbrainlab.org/dmn/res/contrast_split/contrast_peths.npz'
UNITS = (Path.home() / 'Downloads/ONE/openalyx.internationalbrainlab.org'
         / 'dmn/figs/figure5_new/contrast/reliab_units.npz')
OUT = Path(__file__).resolve().parent / 'journals/figs/seq_detect'
W = 20            # ms, reliability window (+-0.5 s of 3.5 s, scaled to 150 ms)
REL_MIN = 0.2     # Dorian: active on >= 20% of preferred trials near the peak
ALPHA = 0.05
SHORT = ['chg', 'LLL', 'LRL', 'RRR', 'RLR', 'mis']   # block_change, stimLbLcL, stimLbRcL, ...
# fig5_v2 colours (fig5.SEQ_COL, fig5_v2.PART_COL, fig5.STINT_COL, fig5.SHUF_COL);
# copied, since importing fig5 opens a ONE client
COL = {'sequence': '#01789a', 'fr+region partners': '#6a3d9a',
       'stim/integ': '#e58324', 'other': '#888a8c'}


CONTRASTS = ('low', 'high', 'low_nz')


def use_pooled(contrast=None, align='stim'):
    """Switch to the pooled run (one type: the union of the six types'
    trials). Outputs get the suffix _pooled. With contrast (low, high,
    low_nz): the pooled run on that contrast group's trials only
    (seq_detect.py --pooled --contrast), suffix _pooled_{contrast}."""
    global DATA, TAG
    if contrast is None:
        DATA, TAG = DATA_POOLED, '_pooled'
    else:
        DATA = Path.home() / f'Downloads/ONE/openalyx.internationalbrainlab.org/dmn/res/seq_detect_pooled_{contrast}/seq_detect.npz'
        TAG = f'_pooled_{contrast}'
    if align == 'move':        # seq_detect.py --pooled --align move (all contrasts only)
        assert contrast is None
        DATA, TAG = DATA_POOLED.parent.parent / 'seq_detect_pooled_move' / 'seq_detect.npz', '_pooled_move'


def load():
    z = dict(np.load(DATA))
    want = TAG.split('_pooled_')[1] if '_pooled_' in TAG and TAG != '_pooled_move' else 'all'
    align = str(z['align']) if 'align' in z else 'stim'
    if align != ('move' if TAG == '_pooled_move' else 'stim'):
        raise RuntimeError(f'{DATA}: align {align} does not match {TAG}')
    got = str(z['contrast']) if 'contrast' in z else 'all'
    if got != want:
        raise RuntimeError(f'{DATA}: contrast {got}, expected {want}')
    u = np.load(UNITS, allow_pickle=True)
    cu = np.load(CON)['uuid'].astype(str)
    pos = {x: i for i, x in enumerate(z['uuid'].astype(str))}
    to_z = np.array([pos[x] for x in cu])            # contrast order -> seq_detect order
    cls = np.full(len(z['uuid']), '', object)
    cls[to_z] = u['cls']
    groups = {c: np.flatnonzero(cls == c) for c in ('sequence', 'stim/integ', 'other')}
    partners = [to_z[u[f'partners_{s}']] for s in range(5)]
    return z, groups, partners


def criteria(z):
    """Per unit: pass flags for each version (see the journal)."""
    ntr = z['ntr'].astype(float)                      # (cells, 6 types, 3 sets)
    obs, nact = z['obs'].astype(float), z['n_active']
    wi = list(z['win_ms']).index(W)
    pairs = list(z['rel_pairs'])
    rel = z['rel'][..., wi]                           # (cells, 6, pairs)
    cells = np.arange(len(obs))
    out = {}
    with np.errstate(invalid='ignore', divide='ignore'):
        mean_peak = np.where(ntr > 0, obs / ntr, -1)  # max of the trial average
    # 'paper', 'odd': preferred type = highest peak of the trial average, p of
    # that type. 'paper_tc', 'odd_tc' (type-corrected): preferred type = the
    # type with the smallest p (ties: higher peak), tested with p_corr (min p
    # over the six types against its shuffle distribution).
    for name, s, pk, tc in [('paper', 0, 'all@all', False), ('odd', 1, 'odd@odd', False),
                            ('paper_tc', 0, 'all@all', True), ('odd_tc', 1, 'odd@odd', True)]:
        if tc:
            pv = np.where(ntr[:, :, s] > 0, z['p'][:, :, s], 2.0)
            key = pv - 1e-9 * mean_peak[:, :, s] / (mean_peak[:, :, s].max() + 1)
            pref = key.argmin(1)
            sig = z['p_corr'][:, s] < ALPHA
            sig0 = z['p0_corr'][:, s] < ALPHA
        else:
            pref = mean_peak[:, :, s].argmax(1)
            sig = z['p'][cells, pref, s] < ALPHA
            sig0 = z['p0'][cells, pref, s] < ALPHA
        n = ntr[cells, pref, s]
        pre = nact[cells, pref, s] >= np.maximum(0.1 * n, 3)
        r = rel[cells, pref, pairs.index(pk)] >= REL_MIN
        out[name] = dict(pref=pref, pre=pre, sig=sig, rel=r, passed=pre & sig & r,
                         null=pre & sig0 & r)
    for name in ('odd', 'odd_tc'):
        o = out[name]
        pref = o['pref']
        o['rep_rel'] = rel[cells, pref, pairs.index('even@odd')] >= REL_MIN
        o['rep_sig'] = z['p'][cells, pref, 2] < ALPHA
        o['cv'] = o['passed'] & o['rep_rel'] & o['rep_sig']
        o['dpeak'] = np.abs(z['peak'][cells, pref, 2].astype(int) - z['peak'][cells, pref, 1])
    return out


def rate_hz(z):
    """Mean rate over the six types and both halves, from the stack binning."""
    P = np.nanmean(z['P_exact'], axis=(0, 2, 3))      # counts per 12.5 ms column
    return P / 0.0125


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z, groups, partners = load()
    C = criteria(z)
    hz = rate_hz(z)
    sets = {'sequence': [groups['sequence']], 'fr+region partners': partners,
            'stim/integ': [groups['stim/integ']], 'other': [groups['other']]}
    rows = {}
    for g, draws in sets.items():
        def frac(flag):
            v = [100 * flag[i].mean() for i in draws]
            return [float(np.mean(v)), float(np.min(v)), float(np.max(v))]
        P, O, PT, OT = C['paper'], C['odd'], C['paper_tc'], C['odd_tc']
        rows[g] = dict(
            n=int(len(draws[0])), median_hz=float(np.median(hz[draws[0]])),
            prefilter=frac(P['pre']), paper=frac(P['passed']), paper_null=frac(P['null']),
            paper_tc=frac(PT['passed']), paper_tc_null=frac(PT['null']),
            odd=frac(O['passed']), odd_null=frac(O['null']), cv=frac(O['cv']),
            odd_tc=frac(OT['passed']), odd_tc_null=frac(OT['null']), cv_tc=frac(OT['cv']),
            n_cv=int(O['cv'][draws[0]].sum()), n_cv_tc=int(OT['cv'][draws[0]].sum()),
            pref_type_paper={SHORT[t]: float((P['pref'][draws[0]][P['passed'][draws[0]]] == t).mean())
                             for t in range(6)},
            pref_type_tc={SHORT[t]: float((PT['pref'][draws[0]][PT['passed'][draws[0]]] == t).mean())
                          for t in range(6)},
            dpeak_cv_median=float(np.median(O['dpeak'][draws[0]][O['cv'][draws[0]]]))
            if O['cv'][draws[0]].any() else None)
    json.dump(rows, open(OUT / f'step2{TAG}.json', 'w'), indent=1)

    # table to stdout
    print(f"{'group':20s} {'n':>6s} {'Hz':>5s} {'paper':>6s} {'null':>5s} {'tc':>6s} {'null':>5s} "
          f"{'odd':>6s} {'odd_tc':>6s} {'null':>5s} {'cv':>6s} {'cv_tc':>6s} {'n_cv':>5s} {'n_tc':>5s}")
    for g, r in rows.items():
        print(f"{g:20s} {r['n']:6d} {r['median_hz']:5.1f} {r['paper'][0]:6.1f} {r['paper_null'][0]:5.1f} "
              f"{r['paper_tc'][0]:6.1f} {r['paper_tc_null'][0]:5.1f} {r['odd'][0]:6.1f} "
              f"{r['odd_tc'][0]:6.1f} {r['odd_tc_null'][0]:5.1f} {r['cv'][0]:6.1f} {r['cv_tc'][0]:6.1f} "
              f"{r['n_cv']:5d} {r['n_cv_tc']:5d}")
    for g, r in rows.items():
        print(g, 'pref type, paper:', {k: round(v, 2) for k, v in r['pref_type_paper'].items()},
              ' type-corrected:', {k: round(v, 2) for k, v in r['pref_type_tc'].items()})

    # figure
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    gs = list(sets)
    x = np.arange(len(gs))
    w = 0.2
    for j, (key, nkey, lab, al, hat) in enumerate([
            ('paper', 'paper_null', 'paper (all trials)', 1.0, None),
            ('cv', None, 'cross-validated', 0.45, None),
            ('paper_tc', 'paper_tc_null', 'type-corrected (all trials)', 1.0, '//'),
            ('cv_tc', None, 'type-corrected, cross-validated', 0.45, '//')]):
        xx = x + (j - 1.5) * w
        ax[0].bar(xx, [rows[g][key][0] for g in gs], w * 0.95, color=[COL[g] for g in gs],
                  alpha=al, hatch=hat, edgecolor='w', label=lab)
        if nkey:
            ax[0].scatter(xx, [rows[g][nkey][0] for g in gs], marker='_', s=120, c='k',
                          zorder=3, label='null (draw 0 as data)' if j == 0 else None)
    ax[0].set_xticks(x, [g.replace(' partners', '\npartners') for g in gs], fontsize=8)
    ax[0].set_ylabel('% of units passing')
    ax[0].set_title('pass rate: solid = all trials, faint = cross-validated,\nhatched = type-corrected', fontsize=9)
    ax[0].legend(fontsize=7)

    edges = np.quantile(hz[groups['sequence']], np.linspace(0, 1, 7))
    edges[0], edges[-1] = 0, np.inf
    for g in gs:
        idx = np.concatenate(sets[g])
        b = np.digitize(hz[idx], edges) - 1
        cen = [np.median(hz[idx][b == k]) for k in range(6) if (b == k).sum() > 20]
        val = [100 * C['paper']['passed'][idx][b == k].mean() for k in range(6) if (b == k).sum() > 20]
        ax[1].plot(cen, val, 'o-', color=COL[g], label=g)
    ax[1].set_xscale('log')
    ax[1].set_xlabel('mean rate over the six types (Hz); bins = sequence-cell sextiles')
    ax[1].set_ylabel('% passing (paper)')
    ax[1].legend(fontsize=7)
    ax[1].set_title('pass rate vs firing rate', fontsize=9)

    if TAG.startswith('_pooled'):
        ax[2].axis('off')
        ax[2].text(0.5, 0.5, 'pooled run: one trial set\n(no preferred type)', ha='center',
                   va='center', transform=ax[2].transAxes)
    for k, g in enumerate(gs if not TAG.startswith('_pooled') else []):
        f = [rows[g]['pref_type_paper'][s] for s in SHORT]
        ax[2].bar(np.arange(6) + (k - 1.5) * 0.2, f, 0.2, color=COL[g], label=g)
    ax[2].set_xticks(range(6), SHORT)
    ax[2].set_ylabel('fraction of passing units')
    ax[2].set_title('preferred type of paper-passing units', fontsize=9)

    t_ms = z['starts_ms'] + 6.25
    for g in gs:
        idx = np.concatenate(sets[g])
        sel = idx[C['paper']['passed'][idx]]
        pk = z['peak'][sel, C['paper']['pref'][sel], 0]
        ax[3].hist(t_ms[pk], bins=np.linspace(0, 150, 25), histtype='step', density=True,
                   color=COL[g], lw=1.5, label=g)
    ax[3].set_xlabel('peak time (ms after stimulus, column centre)')
    ax[3].set_ylabel('density')
    ax[3].set_title('peak time of paper-passing units', fontsize=9)
    for a in ax:
        a.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / f'step2{TAG}.png', dpi=150)
    print('->', OUT / f'step2{TAG}.png')


if __name__ == '__main__':
    import sys
    if 'pooled' in sys.argv[1:]:
        c = [a for a in sys.argv[1:] if a in CONTRASTS]
        use_pooled(c[0] if c else None)
    main()
