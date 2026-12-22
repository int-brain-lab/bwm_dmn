"""Held-out width of late sparse units vs dense units that fire at low rates
naturally (neon's <= 8 Hz rows). Same pipeline and measure as part A of
seq_heldout_popac.py (population Cross-AC half-width), with the dense pool
restricted to dense units (Rastermap 22-28) whose stack rate (concat_cvTrue
'fr' x 80) is <= --max-hz:
  selection   odd half (Q0 + Q2): pre-filter, shuffle p < .05 (seq_detect odd
              set), Q0 / Q2 peaks within 6.25 ms, odd peak 75-150 ms
  pairs       peak-matched to late sparse units, even half (Q1 + Q3)
              equalised in trials and spikes; NM matchings
  null        each paired dense unit vs a second peak-matched low-rate dense
              unit, treated the same way
Calibration (--calib NS): the late low-rate dense units are split at random
into two halves; one half plays "sparse" and the other is the dense pool, and
the whole test (pairs, null, CI, p vs null) is run on that split. Repeated NS
times; the share of splits with p vs null < .05 and with a gap CI excluding 0
should be about 5%.

    PYTHONPATH=... python seq_heldout_lowrate.py SPIKES.npz SEQ.npz [--max-hz 8] [--nm 100] [--calib 20]
    python seq_heldout_lowrate.py fig           # figure from the json
"""
import argparse
import json

import numpy as np

import seq_detect_stages as ST
import seq_heldout_data as H
import seq_heldout_popac as PA
import seq_heldout_width as W

OUT = 'journals/figs/seq_detect/heldout_width/heldout_lowrate.json'


def sub(X, keep):
    """Subset of a late() triple (units, peaks, odd var dict)."""
    return X[0][keep], X[1][keep], {u: X[2][u] for u in X[0][keep]}


def run_set(D, s, S, De, nm, seed):
    acc = {}
    reps = [PA.one(D, s, S, De, [seed, m], acc) for m in range(nm)]
    o = PA.summarise(reps, acc, D['pid'])
    o['paired_dense'] = sorted(int(u) for u in acc[('dense', 'raw')])
    return o


def plot(res, path, ref='journals/figs/seq_detect/heldout_width/heldout_popac.json'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    R0 = json.load(open(ref))['A']
    C = {'sparse': '#1f77b4', 'dense': '#d62728', 'thin': '#ff7f0e'}
    fig, axs = plt.subplots(3, 3, figsize=(13, 11))
    for j, s in enumerate(W.SETS):
        r = res['sets'][s]
        o = r['A']
        a = axs[0, j]
        for g, lab in (('sparse', 'late sparse'), ('dense', f'low-rate dense (≤ {res["max_hz"]:g} Hz)')):
            p = np.array(o[f'profile_{g}'])
            ci = o['raw']['ci_' + g]
            a.plot(np.arange(len(p)) - len(p) // 2, p, color=C[g], lw=1.8,
                   label=f'{lab}: {o["raw"][g]:.1f} ms [{ci[0]:.1f}, {ci[1]:.1f}]')
        p = np.array(R0[s]['profile_dense'])
        a.plot(np.arange(len(p)) - len(p) // 2, p, color=C['thin'], lw=1.2, ls='--',
               label=f'all dense, thinned (earlier): {R0[s]["raw"]["dense"]:.1f} ms')
        a.axhline(.5, color='grey', lw=.6, ls=':')
        a.set(xlim=(-60, 60), ylim=(-.6, 1.05), xlabel='lag (ms)')
        a.set_title(f'{s}: population Q1 x Q3 correlation, {o["n_pairs"]:.0f} pairs\n'
                    f'(half-width, 95% CI over insertions)', fontsize=9)
        a.legend(fontsize=7, frameon=False, loc='lower center')
        x = o['raw']
        a = axs[1, j]
        b = np.arange(-15, 25, 1)
        a.hist(x['null_gaps'], b, color='grey', alpha=.5, label='dense 2 - dense (null)')
        a.hist(x['gaps'], b, color=C['dense'], alpha=.6, label='low-rate dense - sparse')
        a.axvline(0, color='k', lw=.6)
        p = x['p_vs_null']
        a.set_title(f'{s}: gap {x["gap"]:.1f} ms [{x["ci_gap"][0]:.1f}, {x["ci_gap"][1]:.1f}], '
                    f'p vs null {"≤ .01" if p < .01 else "= " + f"{p:.3f}"[1:]}', fontsize=9)
        a.set_xlabel('gap in population half-width (ms)')
        a.legend(fontsize=7.5, frameon=False, loc='upper left')
        a = axs[2, j]
        cal = r.get('calib', [])
        if cal:
            cal = sorted(cal, key=lambda c: c['gap'])
            y = np.arange(len(cal))
            for i, c in enumerate(cal):
                bad = c['ci_gap'][0] > 0 or c['ci_gap'][1] < 0
                a.plot(c['ci_gap'], [i, i], color='k' if not bad else C['dense'], lw=1)
            a.plot([c['gap'] for c in cal], y, 'o', color='grey', ms=4)
            for i, c in enumerate(cal):
                if c['p_vs_null'] < .05:
                    a.plot(c['gap'], i, 'o', color=C['dense'], ms=5)
            a.axvline(0, color='k', lw=.6)
            a.set_yticks([])
            pv = np.array([c['p_vs_null'] for c in cal])
            ex = np.mean([(c['ci_gap'][0] > 0) | (c['ci_gap'][1] < 0) for c in cal])
            a.set_title(f'{s}: calibration, low-rate dense half vs other half\n'
                        f'{len(cal)} splits; p vs null < .05 in {(pv < .05).mean():.0%}, CI excludes 0 in {ex:.0%}',
                        fontsize=9)
            a.set_xlabel('gap (ms) with 95% CI, one row per split')
    for a in axs.ravel():
        a.spines[['top', 'right']].set_visible(False)
    axs[0, 0].set_ylabel('correlation / lag 0'), axs[1, 0].set_ylabel('matchings (of 100)')
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('spikes', help="spikes npz, or 'fig' to plot --out"), ap.add_argument('seq', nargs='?')
    ap.add_argument('--max-hz', type=float, default=8.0)
    ap.add_argument('--nm', type=int, default=100)
    ap.add_argument('--calib', type=int, default=0)
    ap.add_argument('--calib-nm', type=int, default=30)
    ap.add_argument('--count', action='store_true', help='selection counts only')
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    if a.spikes == 'fig':
        plot(json.load(open(a.out)), a.out.replace('.json', '.png'))
        return
    D = H.load(a.spikes)
    z = np.load(a.seq)
    t6, pp = list(z['types']), z['p']
    p_odd = {s: pp[:, t6.index(f), 1] for s, f in (('LLL', 'stimLbLcL'), ('RRR', 'stimRbRcR'))}
    raw = np.load(ST.STACK, allow_pickle=True).flat[0]
    su = np.asarray(raw['uuids']).astype(str)
    lab = dict(zip(su, raw['rm_labels']))
    fr = dict(zip(su, np.asarray(raw['fr'], float) * 80))
    groups = np.array(['sparse' if lab.get(u, -1) in ST.SPARSE else 'dense' if lab.get(u, -1) in ST.DENSE
                       else 'other' for u in D['uuid']])
    hz = np.array([fr.get(u, np.nan) for u in D['uuid']])
    nt = D['ntr'][:, :2].sum(1)
    wrate = sum(np.diff(D[s]['off']) for s in H.TYPES) / np.maximum(nt, 1) / .15   # Hz in [0, 150) ms, LLL + RRR
    uni = {'sparse': np.flatnonzero(groups == 'sparse'),
           'dense': np.flatnonzero((groups == 'dense') & (hz <= a.max_hz))}
    n_dense_all = int((groups == 'dense').sum())
    print('dense units', n_dense_all, 'of which stack rate <= %.1f Hz:' % a.max_hz, len(uni['dense']), flush=True)
    P = {s: {g: W.select(D, s, uni[g], p_odd[s]) for g in uni} for s in H.TYPES}
    Sp, De = {}, {}
    for s in W.SETS:
        for g, X in (('sparse', Sp), ('dense', De)):
            ok = P[s][g] if s != 'LLL+RRR' else P['LLL'][g] | P['RRR'][g]
            X[s] = PA.late(D, s, uni[g][ok])
            if g == 'dense':
                print(s, 'low-rate dense pass', int(ok.sum()), 'late', len(X[s][0]),
                      '| late sparse', len(Sp[s][0]), flush=True)
    res = dict(max_hz=a.max_hz, n_dense_all=n_dense_all, n_dense_lowrate=len(uni['dense']),
               n_sparse=len(uni['sparse']), sets={})
    for s in W.SETS:
        res['sets'][s] = dict(
            n_pass=int((P[s]['dense'] if s != 'LLL+RRR' else P['LLL']['dense'] | P['RRR']['dense']).sum()),
            n_late=len(De[s][0]), n_sparse_late=len(Sp[s][0]),
            stack_hz_late=dict(dense=float(np.median(hz[De[s][0]])), sparse=float(np.median(hz[Sp[s][0]]))),
            window_hz_late=dict(dense=float(np.median(wrate[De[s][0]])), sparse=float(np.median(wrate[Sp[s][0]]))),
            peaks_late=dict(dense=De[s][1].tolist(), sparse=Sp[s][1].tolist()))
    if a.count:
        print(json.dumps({s: {k: v for k, v in x.items() if k != 'peaks_late'} for s, x in res['sets'].items()}, indent=1))
        return
    for k, s in enumerate(W.SETS):
        o = run_set(D, s, Sp[s], De[s], a.nm, 51 + k)
        o['n_paired_dense_units'] = len(o['paired_dense'])
        res['sets'][s]['A'] = o
        PA.show('lowrate', s, o)
    if a.calib:
        for k, s in enumerate(W.SETS):
            cal = []
            for c in range(a.calib):
                g = np.random.default_rng([77, k, c])
                n = len(De[s][0])
                perm = g.permutation(n)
                h1, h2 = np.sort(perm[:n // 2]), np.sort(perm[n // 2:])
                o = run_set(D, s, sub(De[s], h1), sub(De[s], h2), a.calib_nm, 900 + 10 * k + c)
                x = o['raw']
                cal.append(dict(gap=x['gap'], ci_gap=x['ci_gap'], p_vs_null=x['p_vs_null'], n_pairs=o['n_pairs'],
                                sparse=x['sparse'], dense=x['dense'], per_unit_gap=o['per_unit']['gap'],
                                per_unit_p=o['per_unit']['p_vs_null']))
                print('calib', s, c, 'gap %.2f CI %s p %.3f' % (x['gap'], np.round(x['ci_gap'], 1), x['p_vs_null']), flush=True)
            res['sets'][s]['calib'] = cal
            pv = np.array([x['p_vs_null'] for x in cal])
            ci = np.array([x['ci_gap'] for x in cal])
            print('calib', s, 'share p<.05 %.2f, CI excl 0 %.2f, median gap %.2f' % (
                (pv < .05).mean(), ((ci[:, 0] > 0) | (ci[:, 1] < 0)).mean(), np.median([x['gap'] for x in cal])), flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
