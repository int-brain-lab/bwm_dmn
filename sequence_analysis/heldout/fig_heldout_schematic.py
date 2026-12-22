"""Schematic of the quarter-split held-out design and of what panel b of
fig_sparse_dense_summary cross-correlates, drawn with one real sparse / dense
pair from the LLL + RRR late set (seq_heldout_popac.py part A, matching 0).

a  trials of one type, in session order, cycle Q0 Q1 Q2 Q3 (position % 4);
   Q0 + Q2 select, Q1 + Q3 measure.
b  selection half (Q0, Q2 PETHs) of the example sparse unit and of the dense
   unit matched to it on Q0 + Q2 peak time (12.5 ms bins).
c  measurement half: Q1 and Q3 PETHs of the same two units, after the dense
   unit is cut to the sparse unit's Q1 / Q3 trial counts and thinned to its
   spike count.
d  Q1 x Q3 cross-correlation C(lag) of each example unit, / C(0); half-width
   = lag where it falls to 0.5. Thick lines: sum of C over all pairs, / its
   lag 0 (the panel b profile, heldout_popac.json).
Example pair: the pair whose own C / C(0) is closest to the population
profiles (pick below). Single-unit C curves are noisy, which is why panel b
sums C over all pairs before reading the width.

    PYTHONPATH=... python fig_heldout_schematic.py SPIKES.npz SEQ.npz
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import seq_detect_stages as ST
import seq_heldout_data as H
import seq_heldout_popac as PA
import seq_heldout_width as W
from fig_sparse_dense_summary import C as GC, clean, letter

HERE = Path(__file__).resolve().parent
POPAC = HERE / 'journals/figs/seq_detect/heldout_width/heldout_popac.json'
OUT = HERE / 'journals/figs/seq_detect/oddeven_summary'
CACHE = OUT / 'heldout_schematic_example.npz'
C = GC
QC = ['#8c8c8c', '#e6a700', '#bdbdbd', '#7b3294']     # Q0, Q1, Q2, Q3
S = 'LLL+RRR'


def quarter_curves(D, u, s, ks):
    tr, fb, n = H.unit_spikes(D, u, s)
    q = H.quarters(D, u, s)
    return [W.hz(H.col_means(tr, fb, np.flatnonzero(q == k))) for k in ks]


def build(spikes, seq):
    D = H.load(spikes)
    z = np.load(seq)
    t6, pp = list(z['types']), z['p']
    p_odd = {s: pp[:, t6.index(f), 1] for s, f in (('LLL', 'stimLbLcL'), ('RRR', 'stimRbRcR'))}
    raw = np.load(ST.STACK, allow_pickle=True).flat[0]
    lab = dict(zip(np.asarray(raw['uuids']).astype(str), raw['rm_labels']))
    groups = np.array(['sparse' if lab.get(u, -1) in ST.SPARSE else 'dense' if lab.get(u, -1) in ST.DENSE else 'other'
                       for u in D['uuid']])
    uni = {g: np.flatnonzero(groups == g) for g in ('sparse', 'dense')}
    L = {}
    for g in uni:
        ok = W.select(D, 'LLL', uni[g], p_odd['LLL'], 500) | W.select(D, 'RRR', uni[g], p_odd['RRR'], 500)
        L[g] = PA.late(D, S, uni[g][ok])
        print(g, 'late LLL + RRR', len(L[g][0]), flush=True)
    rng = np.random.default_rng([11, 2, 0])            # popac part A, union, matching 0
    a, b = W.peak_match(L['sparse'][1], L['dense'][1], rng)
    us, ud = L['sparse'][0][a], L['dense'][0][b]
    Q = {k: np.zeros((len(us), 2, len(W.T))) for k in ('q0', 'q2', 'q1', 'q3')}
    pk = np.zeros((len(us), 2))
    for j, (u, v) in enumerate(zip(us, ud)):
        for i, (x, e) in enumerate(zip((u, v), W.even_pair(D, S, u, v, rng))):
            Q['q0'][j, i], Q['q2'][j, i] = quarter_curves(D, x, S, (0, 2))
            Q['q1'][j, i], Q['q3'][j, i], pk[j, i] = e[0], e[1], e[3]
    np.savez(CACHE, uuid=np.c_[D['uuid'][us], D['uuid'][ud]], peak=L['sparse'][1][a], pk=pk, **Q)
    print(len(us), 'pairs cached', flush=True)


def pick(E, prof):
    """Example pair: Q0 + Q2 peak at 95-125 ms, both units' Q1 + Q3 peak
    within 12.5 ms of their Q0 + Q2 peak; of those, the pair whose own
    C / C(0) (|lag| <= 40 ms) is closest (sum of squares, both units) to the
    population profiles."""
    best, j0 = np.inf, None
    for j in range(len(E['peak'])):
        if not 95 <= E['peak'][j] <= 125:
            continue
        err = 0.
        for i, g in enumerate(('sparse', 'dense')):
            odd, ev = E['q0'][j, i] + E['q2'][j, i], E['q1'][j, i] + E['q3'][j, i]
            c = PA.cc(E['q1'][j, i], E['q3'][j, i])
            if abs(W.T[odd.argmax()] - W.T[ev.argmax()]) > 12.5 or not c[PA.K] > 0:
                err = np.inf
                break
            pr = np.array(prof[g])
            m = len(pr) // 2
            err += np.sum((c[PA.K - 40:PA.K + 41] / c[PA.K] - pr[m - 40:m + 41]) ** 2)
        if err < best:
            best, j0 = err, j
    return j0


def halfw(c):
    k = len(c) // 2
    c = c / c[k]
    i = k
    while i < len(c) - 1 and c[i + 1] >= .5:
        i += 1
    return i - k + (c[i] - .5) / (c[i] - c[i + 1])


def plot():
    E = np.load(CACHE)
    pop = json.load(open(POPAC))['A'][S]
    j = pick(E, {g: pop[f'profile_{g}'] for g in ('sparse', 'dense')})
    T = W.T
    fig = plt.figure(figsize=(7.2, 2.55))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.2, 1, 1, 1.05], height_ratios=[1, 1], wspace=.55, hspace=.75,
                          left=.012, right=.985, top=.86, bottom=.15)

    # ---- a: quarter assignment
    aa = fig.add_subplot(gs[:, 0])
    aa.set_xlim(0, 1), aa.set_ylim(0, 1), aa.axis('off')
    n = 12
    x0, w = .02, .9 / n
    for i in range(n):
        k = i % 4
        aa.add_patch(plt.Rectangle((x0 + i * w + .004, .66), w - .008, .13, color=QC[k], lw=0))
        aa.text(x0 + (i + .5) * w, .725, f'Q{k}', ha='center', va='center', fontsize=5,
                color='w' if k in (1, 3) else 'k')
    aa.annotate('', xy=(x0 + n * w + .07, .725), xytext=(x0 + n * w + .005, .725),
                arrowprops=dict(arrowstyle='->', lw=.7, color='.3'))
    aa.text(x0, .83, 'trials of one type (LLL or RRR),\nin session order', ha='left', va='bottom', fontsize=6)
    aa.text(x0, .615, 'quarter = trial position mod 4', ha='left', va='top', fontsize=5.5, color='.35')
    aa.text(x0, .47, 'Q0 + Q2: select', fontsize=6.5, fontweight='bold', va='top', color='.35')
    aa.text(x0, .39, '• shuffle test p < .05\n• Q0 and Q2 peaks within 6.25 ms\n'
                     '• for b: peak at 75–150 ms; each\n  sparse unit paired with a dense\n  unit of the same peak time',
            fontsize=5.5, va='top', linespacing=1.3)
    aa.text(x0, .07, 'Q1 + Q3: measure', fontsize=6.5, fontweight='bold', va='top', color=QC[3])
    aa.text(x0, -.01, 'never used to select', fontsize=5.5, va='top', color='.35')
    letter(fig, aa, 'a', dx=0.0, dy=0.0)

    # ---- b, c: selection and measurement halves of the example pair
    for col, (ks, ttl, lt) in enumerate((((0, 2), 'select: Q0, Q2', 'b'), ((1, 3), 'measure: Q1, Q3', 'c'))):
        for i, g in enumerate(('sparse', 'dense')):
            ax = fig.add_subplot(gs[i, 1 + col])
            for k, ls in zip(ks, ('-', '-')):
                ax.plot(T, E[f'q{k}'][j, i], color=QC[k], lw=.9, ls=ls, label=f'Q{k}')
            if col == 0:
                ax.axvspan(75, 150, color='.93', zorder=-1, lw=0)
                ax.set_ylabel(f'{g}\nrate (Hz)', color=C[g], labelpad=1)
            ax.axvline(E['peak'][j], color=C[g], lw=.6, ls=':')
            ax.set_xlim(0, 150), ax.set_xticks([0, 75, 150]), ax.set_ylim(bottom=0)
            clean(ax)
            if i == 0:
                ax.set_title(ttl, pad=9)
                ax.legend(frameon=False, fontsize=5.5, loc='lower left', bbox_to_anchor=(0, .98), ncol=2,
                          handlelength=1.2, borderaxespad=0, columnspacing=1)
                letter(fig, ax, lt, dx=-.065 if col == 0 else -.045, dy=.05)
            else:
                ax.set_xlabel('time from stimulus (ms)', labelpad=1)
                if col == 1:
                    th = int(np.argmin(E['pk'][j]))
                    ax.set_title(f'equal trials and spikes (here the {("sparse", "dense")[th]}\nunit is thinned, '
                                 f'to {100 * E["pk"][j, th]:.0f}% of its spikes)', fontsize=5.5, color='.3', pad=2)

    # ---- d: cross-correlation
    ad = fig.add_subplot(gs[:, 3])
    for i, g in enumerate(('sparse', 'dense')):
        c = PA.cc(E['q1'][j, i], E['q3'][j, i])
        lag = np.arange(len(c)) - PA.K
        ad.plot(lag, c / c[PA.K], color=C[g], lw=.6, alpha=.55)
        pr = np.array(pop[f'profile_{g}'])
        ad.plot(np.arange(len(pr)) - len(pr) // 2, pr, color=C[g], lw=1.6, label=f'{g}, {pop["n_pairs"]:.0f} pairs')
        h = pop['raw'][g]
        ad.plot([h, h], [.5, 0], color=C[g], lw=.6, ls='--')
        ad.text(31, .9 - .1 * i, f'{g} {h:.1f} ms', color=C[g], fontsize=5.5, va='center')
    ad.text(31, 1.0, 'half-width (at 0.5)', color='.3', fontsize=5.5, va='center')
    ad.axhline(0, color='.6', lw=.5)
    ad.axhline(.5, color='.6', lw=.4, ls=':')
    ad.set_xlim(0, 60), ad.set_xticks([0, 30, 60]), ad.set_ylim(-.45, 1.08), ad.set_yticks([0, .5, 1])
    ad.set_xlabel('lag (ms)', labelpad=1)
    ad.set_ylabel('Q1 × Q3 correlation / lag 0', labelpad=1)
    ad.set_title('cross-correlate Q1 with Q3', pad=9)
    ad.plot([], [], color='.4', lw=.6, alpha=.55, label='example unit')
    ad.legend(frameon=False, fontsize=5.5, loc='lower left', handlelength=1.2, borderaxespad=0)
    clean(ad)
    letter(fig, ad, 'd', dx=-.055, dy=.05)
    fig.savefig(OUT / 'fig_heldout_schematic.png', dpi=300)
    fig.savefig(OUT / 'fig_heldout_schematic.pdf')
    hw = [halfw(PA.cc(E['q1'][j, i], E['q3'][j, i])) for i in range(2)]
    print('example', E['uuid'][j], 'peak %.1f ms, half-widths sparse %.1f dense %.1f ms' % (E['peak'][j], *hw))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('spikes', nargs='?'), ap.add_argument('seq', nargs='?')
    a = ap.parse_args()
    if a.spikes:
        build(a.spikes, a.seq)
    plot()
