"""Temporal width of single-unit average PETHs, sparse vs dense, for units
passing pre-filter + p < .05 (all trials) with odd and even peaks within
+-W ms (seq_detect_oddeven_stages.flags; no wrap-around).

Curve: all-trial PETH of a unit in a type (trial-weighted mean of the odd and
even P_circ halves, no odd/even split) on the 67 non-wrapped columns inside
[0, 150) ms, at column centres (start + 6.25 ms). 'union' = units passing in
>= 1 of the six types; their curve is the pooled run (all six types' trials).

Half-max width (FWHM): level = min + (max - min) / 2 of the curve; width =
the contiguous stretch around the peak above that level, edges linearly
interpolated, in ms. If the stretch reaches the window edge (6.25 or
143.75 ms) the width is cut there ('edge-truncated'). The 12.5 ms boxcar
sets a floor of about 12.5 ms.

Peak-time-matched: units are binned by peak time of the curve
(12.5 ms bins over [0, 150) ms); in each bin the same number of sparse and
dense units is drawn at random (the smaller group's count), and the median
widths are compared on those subsets. Rows: all units; units whose peak
is in 0-75 ms; units whose peak is in 75-150 ms (each matched separately).
p = two-sided permutation test of the sparse - dense difference in median
width on the matched subsets (group labels shuffled, 5000 perms).

    /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python seq_detect_oddeven_spread.py
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import seq_detect_step2 as S2
import seq_detect_stages as ST
from seq_detect_oddeven_stages import flags

OUT = S2.OUT / 'oddeven_spread'
GR = ['sparse', 'dense']
LAG = np.arange(-100, 101, 1.0)
PBINS = np.arange(12.5, 150, 12.5)
HALVES = {'all peaks': (0, 150), 'peak 0-75 ms': (0, 75), 'peak 75-150 ms': (75, 150)}


def curves(z):
    n = z['ntr'][:, :, 1:].astype(float)
    P = z['P_circ'].astype(float)
    with np.errstate(invalid='ignore'):
        c = (P[0] * n[:, :, 0, None] + P[1] * n[:, :, 1, None]) / n.sum(2)[:, :, None]
    nw = np.flatnonzero(z['starts_ms'] + 12.5 <= 150 + 1e-9)
    return c[..., nw] / 0.0125, z['starts_ms'][nw] + 6.25          # Hz, (units, types, 67)


def fwhm(c, t):
    i = int(c.argmax())
    lo, hi = c.min(), c.max()
    lev = lo + 0.5 * (hi - lo)
    a = i
    while a > 0 and c[a - 1] >= lev:
        a -= 1
    b = i
    while b < len(c) - 1 and c[b + 1] >= lev:
        b += 1
    tl = t[0] if a == 0 else np.interp(lev, [c[a - 1], c[a]], [t[a - 1], t[a]])
    tr = t[-1] if b == len(c) - 1 else np.interp(lev, [c[b + 1], c[b]], [t[b + 1], t[b]])
    return tr - tl, (a == 0) or (b == len(c) - 1)


def perm_p(a, b, rng, n=5000):
    d0 = np.median(a) - np.median(b)
    x, na = np.concatenate([a, b]), len(a)
    d = np.empty(n)
    for i in range(n):
        rng.shuffle(x)
        d[i] = np.median(x[:na]) - np.median(x[na:])
    return float((np.sum(np.abs(d) >= abs(d0)) + 1) / (n + 1))


def peak_match(ps, pd, rng):
    bs, bd = np.digitize(ps, PBINS), np.digitize(pd, PBINS)
    S, D = [], []
    for b in np.unique(bs):
        i_s, i_d = np.flatnonzero(bs == b), np.flatnonzero(bd == b)
        m = min(len(i_s), len(i_d))
        S += list(rng.choice(i_s, m, replace=False))
        D += list(rng.choice(i_d, m, replace=False))
    return np.array(S, int), np.array(D, int)


def fmt_p(p):
    return 'p ≤ .001' if p <= .001 else f'p = {p:.3f}'.replace('0.', '.')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob('*'):
        f.unlink()
    z6, zp = dict(np.load(S2.DATA)), dict(np.load(S2.DATA_POOLED))
    raw = np.load(ST.STACK, allow_pickle=True).flat[0]
    pos = {u: i for i, u in enumerate(np.asarray(raw['uuids']).astype(str))}
    row = np.array([pos.get(u, -1) for u in z6['uuid'].astype(str)])
    lab = np.full(len(row), -1)
    lab[row >= 0] = raw['rm_labels'][row[row >= 0]]
    cls = np.where(np.isin(lab, ST.SPARSE), 'sparse', np.where(np.isin(lab, ST.DENSE), 'dense', 'other'))
    cls[row < 0] = ''
    c6, t = curves(z6)
    cp, _ = curves(zp)
    C = np.concatenate([c6, cp], 1)                          # (units, 7, 67)
    F6 = flags(z6)
    types = S2.SHORT + ['union']
    rng = np.random.default_rng(0)
    res = dict(types=types, halves=list(HALVES))
    for wi, W in ((2, 12.5), (3, 6.25)):
        PS = np.concatenate([F6[:, :, wi], F6[:, :, wi].any(1, keepdims=True)], 1)
        fig, axs = plt.subplots(3, 7, figsize=(21, 9))
        fl, axl = plt.subplots(2, 7, figsize=(21, 6.3))
        r = {}
        for k, ty in enumerate(types):
            w, pk = {}, {}
            for g in GR:
                idx = np.flatnonzero((cls == g) & PS[:, k])
                w[g] = np.array([fwhm(C[u, k], t)[0] for u in idx])
                pk[g] = t[C[idx, k].argmax(1)]
            r[ty] = {}
            for h, (hn, (lo, hi)) in enumerate(HALVES.items()):
                ms, md = [(pk[g] >= lo) & (pk[g] < hi) for g in GR]
                S, D = peak_match(pk['sparse'][ms], pk['dense'][md], rng)
                ws, wd = w['sparse'][ms][S], w['dense'][md][D]
                rm = r[ty][hn] = dict(
                    n_passing=[int(ms.sum()), int(md.sum())], n=int(len(S)),
                    median_peak_ms=[float(np.median(pk['sparse'][ms][S])), float(np.median(pk['dense'][md][D]))],
                    median_width=[float(np.median(ws)), float(np.median(wd))],
                    q_width=[np.percentile(ws, [25, 50, 75]).tolist(), np.percentile(wd, [25, 50, 75]).tolist()],
                    p_median=perm_p(ws.copy(), wd.copy(), rng))
                ax = axs[h, k]
                for g, x in zip(GR, (ws, wd)):
                    ax.hist(x, bins=np.arange(0, 146, 5), density=True, histtype='step', lw=1.5,
                            color=ST.COL[g], label=f'{g} median {np.median(x):.0f} ms')
                ax.set_title((f"{ty}{' (pooled PETH)' if ty == 'union' else ''}\n" if h == 0 else '')
                             + f"{rm['n']} each, {fmt_p(rm['p_median'])}", fontsize=9)
                ax.legend(fontsize=7, frameon=False)
                ax.set_xlim(0, 100)
                ax.tick_params(labelsize=7)
                ax.spines[['top', 'right']].set_visible(False)
                if h == 2:
                    ax.set_xlabel('half-max width (ms)', fontsize=8)
                if hn == 'peak 75-150 ms':          # late-half figure: unmatched (row 0), matched (row 1)
                    wu_s, wu_d = w['sparse'][ms], w['dense'][md]
                    rm['unmatched'] = dict(n=[len(wu_s), len(wu_d)],
                                           median_width=[float(np.median(wu_s)), float(np.median(wu_d))],
                                           p_median=perm_p(wu_s.copy(), wu_d.copy(), rng))
                    for row, (xs, xd, ttl) in enumerate((
                            (wu_s, wu_d, f"unmatched, {len(wu_s)} / {len(wu_d)}, {fmt_p(rm['unmatched']['p_median'])}"),
                            (ws, wd, f"peak-time-matched, {rm['n']} each, {fmt_p(rm['p_median'])}"))):
                        a = axl[row, k]
                        for g, x in zip(GR, (xs, xd)):
                            a.hist(x, bins=np.arange(0, 146, 5), density=True, histtype='step', lw=1.5,
                                   color=ST.COL[g], label=f'{g} median {np.median(x):.0f} ms')
                        a.set_title((f"{ty}{' (pooled PETH)' if ty == 'union' else ''}\n" if row == 0 else '')
                                    + ttl, fontsize=9)
                        a.legend(fontsize=7, frameon=False)
                        a.set_xlim(0, 100)
                        a.tick_params(labelsize=7)
                        a.spines[['top', 'right']].set_visible(False)
                    axl[1, k].set_xlabel('half-max width (ms)', fontsize=8)
        for h, hn in enumerate(HALVES):
            axs[h, 0].set_ylabel(f'{hn}\ndensity', fontsize=9)
        fig.suptitle(f'Half-max width of the all-trial average PETH, sparse vs dense units passing pre-filter + '
                     f'p < .05 with odd/even peaks within ±{W:g} ms (curve over [0, 150) ms, no wrap).\n'
                     f'Peak-time-matched: same number of sparse and dense units per 12.5 ms peak-time bin. '
                     f'Rows: all peaks; peak in 0-75 ms; peak in 75-150 ms. '
                     f'p = permutation test of the median difference.', fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(OUT / f'oddeven_width_w{W:g}.png', dpi=100)
        plt.close(fig)
        axl[0, 0].set_ylabel('unmatched\ndensity', fontsize=9)
        axl[1, 0].set_ylabel('peak-time-matched\ndensity', fontsize=9)
        fl.suptitle(f'Half-max width of the all-trial average PETH, units peaking at 75-150 ms only: sparse vs dense '
                    f'units passing pre-filter + p < .05 with odd/even peaks within ±{W:g} ms.\n'
                    f'Top: all such units (sparse n / dense n). Bottom: same number of sparse and dense units per '
                    f'12.5 ms peak-time bin. p = permutation test of the median difference.', fontsize=10)
        fl.tight_layout(rect=(0, 0, 1, 0.9))
        fl.savefig(OUT / f'oddeven_width_late_w{W:g}.png', dpi=100)
        plt.close(fl)
        res[f'w{W:g}'] = r
        for ty in types:
            print(W, ty, {hn: (r[ty][hn]['n_passing'], r[ty][hn]['n'],
                               [round(v, 1) for v in r[ty][hn]['median_width']],
                               round(r[ty][hn]['p_median'], 4)) for hn in HALVES},
                  r[ty]['peak 75-150 ms']['unmatched'])
    json.dump(res, open(OUT / 'oddeven_width.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
