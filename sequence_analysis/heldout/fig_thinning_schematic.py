"""Schematic of the two ways panel b of fig_sparse_dense_summary equalises
dense units to sparse ones, drawn with a real sparse / dense pair from the
LLL + RRR late set (pair 52 of heldout_schematic_example.npz, the matching of
fig_heldout_schematic.py; chosen there as a pair whose dense unit is thinned
and whose Q1 and Q3 curves agree).

Rows: the sparse unit; the dense unit thinned AFTER selection (A); the dense
unit thinned BEFORE selection (B). Columns: Q0 + Q2 trials (what selection
sees), the selection result, Q1 + Q3 trials as measured.

A  the dense unit is selected on its own spikes (natural rate); at
   measurement its Q1 and Q3 trials are cut to the sparse unit's counts and
   its spikes binomially thinned to the sparse unit's spike count
   (seq_heldout_width.even_pair).
B  every dense unit is first thinned on all trials to the spikes per trial of
   a late sparse unit (in the analysis a random one per draw; here the
   example's own sparse unit), then put through the whole Q0 + Q2 selection
   again (shuffle test rerun), then paired and equalised as in A
   (seq_heldout_popac.thin_all).
Counts: heldout_popac.json (A: matching set; B: median of 30 thinning draws).

    PYTHONPATH=... python fig_thinning_schematic.py SPIKES.npz
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import seq_heldout_data as H
import seq_heldout_width as W
from fig_sparse_dense_summary import C, clean, letter

HERE = Path(__file__).resolve().parent
OUT = HERE / 'journals/figs/seq_detect/oddeven_summary'
EX = OUT / 'heldout_schematic_example.npz'
CACHE = OUT / 'thinning_schematic_example.npz'
POPAC = HERE / 'journals/figs/seq_detect/heldout_width/heldout_popac.json'
S, J = 'LLL+RRR', 52
QC = ['#8c8c8c', '#e6a700', '#bdbdbd', '#7b3294']


def thin_unit(D, v, p, rng):
    """Copy of D with unit v's spikes (both types, all trials) kept with probability p."""
    D2 = dict(D)
    for s in H.TYPES:
        a, b = D[s]['off'][v], D[s]['off'][v + 1]
        keep = np.ones(len(D[s]['trial']), bool)
        keep[a:b] = rng.random(b - a) < p
        cell = np.repeat(np.arange(len(D['uuid'])), np.diff(D[s]['off']))[keep]
        D2[s] = dict(trial=D[s]['trial'][keep], fb=D[s]['fb'][keep],
                     off=np.searchsorted(cell, np.arange(len(D['uuid']) + 1)))
    return D2


def rate(D, u):
    tr, fb, n = H.unit_spikes(D, u, S)
    return len(tr) / n / 0.15


def passes(D, u):
    """Full Q0 + Q2 selection in LLL or RRR, and the late window on the union."""
    ok = {s: bool(W.select(D, s, np.array([u]), None, 2000)[0]) for s in H.TYPES}
    pk = W.T[W.odd_curve(D, u, S).argmax()]
    return ok, float(pk)


def build(spikes):
    D = H.load(spikes)
    E = np.load(EX)
    us, ud = E['uuid'][J]
    u, v = (int(np.flatnonzero(D['uuid'] == x)[0]) for x in (us, ud))
    rs, rd = rate(D, u), rate(D, v)
    pB = min(1, rs / rd)
    DB = thin_unit(D, v, pB, np.random.default_rng(5))
    out = {}
    for tag, DD, x in (('s', D, u), ('a', D, v), ('b', DB, v)):
        tr, fb, n = H.unit_spikes(DD, x, S)
        q = H.quarters(DD, x, S)
        ok, pk = passes(DD, x)
        out[tag] = dict(tr=tr, fb=fb, q=q, ok=ok, pk=pk, rate=rate(DD, x))
    # measurement equalisation (as seq_heldout_width.even_pair): Q1 / Q3 trials
    # cut to the smaller count per quarter, then the unit with more spikes thinned
    g = np.random.default_rng(0)
    for tag in ('a', 'b'):
        keep = []
        for k in (1, 3):
            ids = [np.flatnonzero(out[t]['q'] == k) for t in ('s', tag)]
            m = min(len(i) for i in ids)
            keep.append([np.sort(g.choice(i, m, replace=False)) for i in ids])
        sel = [np.concatenate([keep[0][j], keep[1][j]]) for j in range(2)]
        sp = []
        for j, t in enumerate(('s', tag)):
            msk = np.isin(out[t]['tr'], sel[j])
            sp.append((out[t]['tr'][msk], out[t]['fb'][msk]))
        ns = [len(x[0]) for x in sp]
        big = int(ns[1] > ns[0])
        pk_ = min(ns) / max(ns)
        m = g.random(ns[big]) < pk_
        sp[big] = (sp[big][0][m], sp[big][1][m])
        out[tag]['meas'] = dict(trials=sel[1], tr=sp[1][0], fb=sp[1][1], keep=pk_ if big == 1 else 1.0,
                                n_tr=len(sel[1]))
        out['s'][f'meas_{tag}'] = dict(trials=sel[0], tr=sp[0][0], fb=sp[0][1], keep=pk_ if big == 0 else 1.0)
    flat = {}
    for tag, d in out.items():
        for k, x in d.items():
            if isinstance(x, dict) and k != 'ok':
                for kk, y in x.items():
                    flat[f'{tag}_{k}_{kk}'] = y
            elif k == 'ok':
                for s, y in x.items():
                    flat[f'{tag}_ok_{s}'] = y
            else:
                flat[f'{tag}_{k}'] = x
    np.savez(CACHE, uuid=E['uuid'][J], pB=pB, **flat)
    print('rates (Hz): sparse %.1f dense %.1f; B keeps %.0f%%' % (rs, rd, 100 * pB))
    for tag in 'sab':
        print(tag, out[tag]['ok'], 'peak %.1f' % out[tag]['pk'], 'rate %.1f' % out[tag]['rate'])


def raster(ax, tr, fb, trials, col):
    """Spikes of all the given trials, in session order (one row per trial)."""
    trials = np.asarray(trials)
    row = np.full(int(max(trials.max(), tr.max() if len(tr) else 0)) + 1, -1)
    row[trials] = np.arange(len(trials))
    m = np.isin(tr, trials)
    ax.scatter(fb[m] * W.FINE * 1e3, row[tr[m]], s=.6, color=col, lw=0, marker='s', rasterized=True)
    ax.set_xlim(0, 150), ax.set_ylim(len(trials) - .5, -.5)
    ax.set_xticks([0, 75, 150]), ax.set_yticks([])
    ax.spines[['top', 'right', 'left']].set_visible(False)
    return len(trials), m.sum() / len(trials) / 0.15


def plot():
    Z = np.load(CACHE)
    pop = json.load(open(POPAC))
    fig = plt.figure(figsize=(7.2, 3.6))
    gs = fig.add_gridspec(3, 5, width_ratios=[.95, 1, 1.05, 1, 1.05], wspace=.35, hspace=.55,
                          left=.01, right=.99, top=.9, bottom=.09)
    rows = [('s', 'sparse unit', C['sparse'], None),
            ('a', 'dense unit,\nthinned AFTER selection', C['dense'], 'A'),
            ('b', 'dense unit,\nthinned BEFORE selection', C['dense'], 'B')]
    nA, nB = pop['A'][S]['n_pairs'], pop['B'][S]['n_pairs']
    lateA, lateB = 518, pop['B'][S]['n_dense_late']     # A: late LLL + RRR dense passers (fig_heldout_schematic.py build)
    for r, (tag, name, col, blk) in enumerate(rows):
        q = Z[f'{tag}_q']
        lab = fig.add_subplot(gs[r, 0])
        lab.axis('off')
        lab.text(0, .62, name, fontsize=7, color=col, va='center', fontweight='bold')
        if tag == 'b':
            lab.text(0, .2, f'all trials thinned first, to the\nsparse unit\'s rate: '
                            f'{100 * float(Z["pB"]):.0f}% of spikes kept', fontsize=5.5, va='center', color='.3')
        elif tag == 'a':
            lab.text(0, .2, 'all spikes kept for selection', fontsize=5.5, va='center', color='.3')
        # Q0 + Q2 raster
        ax = fig.add_subplot(gs[r, 1])
        odd = np.flatnonzero(q % 2 == 0)
        nt, hz = raster(ax, Z[f'{tag}_tr'], Z[f'{tag}_fb'], odd, col)
        ax.set_ylabel(f'Q0 + Q2 trials ({nt})', fontsize=5.5, labelpad=1)
        ax.text(1, 1.02, f'{hz:.1f} Hz', transform=ax.transAxes, ha='right', va='bottom',
                fontsize=5.5, color='.3')
        if r == 0:
            ax.set_title('what selection sees', pad=10)
        if r == 2:
            ax.set_xlabel('time from stimulus (ms)', labelpad=1)
        # selection result
        tx = fig.add_subplot(gs[r, 2])
        tx.axis('off')
        ok = [s for s in H.TYPES if bool(Z[f'{tag}_ok_{s}'])]
        res = ('passes in ' + ' and '.join(ok)) if ok else 'fails'
        tx.annotate('', xy=(.98, .55), xytext=(.02, .55), xycoords='axes fraction',
                    arrowprops=dict(arrowstyle='->', lw=.8, color='.4'))
        tx.text(.5, .7, f'select: {res}', ha='center', va='bottom', fontsize=6)
        sub = {'s': f'Q0 + Q2 peak {float(Z["s_pk"]):.0f} ms',
               'a': f'{lateA} late dense units pass\n(natural rate) → {nA:.0f} pairs',
               'b': f'{lateB:.0f} late dense units pass\n(median of 30 draws) → {nB:.0f} pairs'}[tag]
        tx.text(.5, .42, sub, ha='center', va='top', fontsize=5.5, color='.3')
        if r == 0:
            tx.set_title('selection on Q0 + Q2', pad=10)
        # Q1 + Q3 raster as measured
        ax = fig.add_subplot(gs[r, 3])
        if tag == 's':
            m = {k: Z[f's_meas_a_{k}'] for k in ('trials', 'tr', 'fb', 'keep')}
        else:
            m = {k: Z[f'{tag}_meas_{k}'] for k in ('trials', 'tr', 'fb', 'keep')}
        nt, hz = raster(ax, m['tr'], m['fb'], m['trials'], col)
        ax.set_ylabel(f'Q1 + Q3 trials ({nt})', fontsize=5.5, labelpad=1)
        ax.text(1, 1.02, f'{hz:.1f} Hz', transform=ax.transAxes, ha='right', va='bottom', fontsize=5.5, color='.3')
        if r == 0:
            ax.set_title('what is measured', pad=10)
        if r == 2:
            ax.set_xlabel('time from stimulus (ms)', labelpad=1)
        # measurement note
        tx = fig.add_subplot(gs[r, 4])
        tx.axis('off')
        note = {'s': 'Q1 + Q3 as recorded\n(thinned instead if it has\nmore spikes than its partner)',
                'a': f'cut to the sparse unit\'s\nQ1 / Q3 trials, then thinned\nto its spike count: '
                     f'{100 * float(m["keep"]):.0f}% kept',
                'b': f'cut to the sparse unit\'s\nQ1 / Q3 trials, then matched\nto its spike count: '
                     f'{100 * float(m["keep"]):.0f}% kept'}[tag]
        tx.text(.05, .55, note, ha='left', va='center', fontsize=5.5, color='.3')
        if r == 0:
            tx.set_title('then Q1 × Q3 width', pad=10)
    fig.text(.005, .975, 'e', fontsize=10, fontweight='bold', va='top')
    fig.savefig(OUT / 'fig_thinning_schematic.png', dpi=300)
    fig.savefig(OUT / 'fig_thinning_schematic.pdf')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('spikes', nargs='?')
    a = ap.parse_args()
    if a.spikes:
        build(a.spikes)
    plot()
