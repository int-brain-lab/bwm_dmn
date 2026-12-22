"""Held-out width test, sparse vs dense, LLL, RRR and their union (option A),
from trial-level spikes (seq_trial_spikes.npz, ORCD; seq_heldout_data.py).

Quarters by position in each type's own trial list (Q = position % 4);
odd half = Q0 + Q2 (selection), even half = Q1 + Q3 (measurement).

Selection, per type, on the odd half only:
  pre-filter   odd-half trials with >= 1 spike >= max(10% of odd trials, 3)
  shuffle      seq_detect circular-shift test on the odd trials, p < .05
               (from seq_detect.npz set 'odd' if --seq is given, else run here)
  agreement    Q0 and Q2 peaks (argmax over the 67 non-wrapped columns)
               within 6.25 ms
  window       odd-half peak at 75-150 ms
Union (A, as the existing union set): units passing in LLL or in RRR; odd
peak, window and measurement on the union trials (LLL + RRR, quarter k = LLL
quarter k + RRR quarter k).

Pairs: sparse and dense units matched on odd-half peak time (12.5 ms bins,
PBINS, seed 100 + k).

Measurement on the even half, per pair and redraw (R redraws):
  trials   Q1 and Q3 trials subsampled at random to the smaller of the two
           units' counts, separately per quarter
  spikes   the unit with more spikes in its kept trials is binomially thinned
           (each spike kept with probability n_small / n_large), so both have
           the same expected spike count; usually the dense unit
  FWHM@odd half-max width of the even curve (Hz, 67 columns) around the
           ODD-half peak column: level = min + 0.5 (c[odd peak] - min),
           contiguous region around the odd peak (no even-half argmax)
  Cross-AC neon's cross-half autocorrelation HWHM of the Q1 and Q3 curves
           (crossac_hwhm); per unit, same pairs, trials and thinning
  group    product P(t) = (q1(t) - b)(q3(t) - b) per unit, q1 / q3 the Q1 /
           Q3 curves, b the unit's odd-half median (x thinning probability);
           E[P] = s(t)^2 (noise-free in expectation). Group profile = sum of
           P / sum of A over the group's units (ratio of sums), A = (odd curve
           at its peak - b)^2 (x thinning^2, from independent trials), on a
           lag axis aligned to the odd peak;
           width where the profile >= 1/4 of its value at lag 0 (= half max
           of s, any shape). Read only at group level: a per-unit product
           width failed the synthetic null (equal true widths, different
           depth of modulation -> 4-9 ms spurious gap for every baseline
           choice tried), the group profile did not.
Calibration: for every pair, a second peak-matched dense unit (from the
unused dense pool, else any other dense unit) thinned to the same sparse
unit's counts -> dense vs dense gap, expected 0.

p: permutation test of the difference in medians (perm_p), redraw 0;
R redraws: median gap (dense - sparse) and share with p < .01.

    PYTHONPATH=... python seq_heldout_width.py SPIKES.npz [--seq seq_detect.npz] [--groups groups.npz] [--out DIR]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import seq_heldout_data as H
from seq_detect_oddeven_spread import PBINS, perm_p, fmt_p, peak_match
from seq_detect import STARTS, FINE

NW = np.flatnonzero(STARTS * FINE * 1e3 + 12.5 <= 150 + 1e-9)
T = STARTS[NW] * FINE * 1e3 + 6.25                    # column centres, ms
LO, HI, TOL = 75, 150, 6.25
LAG = np.arange(-75, 75.5, 1.0)
SETS = ('LLL', 'RRR', 'LLL+RRR')
COL = {'sparse': '#1f77b4', 'dense': '#ff7f0e', 'calib': '#7f7f7f'}


def hz(c):
    return c[NW] / 0.0125


def select(D, s, units, p_odd=None, n_draws=2000):
    """Per unit: pass (bool), odd peak time (ms), on type s."""
    ok = np.zeros(len(units), bool)
    for j, u in enumerate(units):
        tr, fb, n = H.unit_spikes(D, u, s)
        q = H.quarters(D, u, s)
        odd = np.flatnonzero(q % 2 == 0)
        if n == 0 or H.n_active(tr, odd) < max(0.1 * len(odd), 3):
            continue
        p = p_odd[u] if p_odd is not None else H.shuffle_p(tr, fb, odd, n, np.random.default_rng([u, 7]), n_draws)
        if p >= .05:
            continue
        q0, q2 = (np.flatnonzero(q == k) for k in (0, 2))
        if H.n_active(tr, q0) == 0 or H.n_active(tr, q2) == 0:
            continue
        c0, c2 = (H.col_means(tr, fb, x)[NW] for x in (q0, q2))
        if abs(T[c0.argmax()] - T[c2.argmax()]) > TOL:
            continue
        ok[j] = True
    return ok


def odd_curve(D, u, s):
    tr, fb, n = H.unit_spikes(D, u, s)
    q = H.quarters(D, u, s)
    return hz(H.col_means(tr, fb, np.flatnonzero(q % 2 == 0)))


def width_at(c, i, frac):
    """Width of the contiguous region around column i where c >= frac-level;
    level = min + frac (c[i] - min) for frac 0.5 (FWHM@odd), or frac * c[i]
    for the product (min = 0). NaN if c[i] is not above the level base."""
    lo = c.min() if frac == 0.5 else 0.0
    if not c[i] > lo:
        return np.nan
    lev = lo + frac * (c[i] - lo)
    a = i
    while a > 0 and c[a - 1] >= lev:
        a -= 1
    b = i
    while b < len(c) - 1 and c[b + 1] >= lev:
        b += 1
    tl = T[0] if a == 0 else np.interp(lev, [c[a - 1], c[a]], [T[a - 1], T[a]])
    tr = T[-1] if b == len(c) - 1 else np.interp(lev, [c[b + 1], c[b]], [T[b + 1], T[b]])
    return tr - tl


def even_pair(D, s, ua, ub, rng, equalize=True):
    """Even-half data of units ua (target counts) and ub, equalised: kept
    trials per quarter subsampled to the smaller count, then the unit with
    more spikes binomially thinned. Returns per unit (q1 curve, q3 curve,
    even curve, thinning probability)."""
    X = []
    for u in (ua, ub):
        tr, fb, n = H.unit_spikes(D, u, s)
        X.append((tr, fb, H.quarters(D, u, s)))
    keep = []
    for k in (1, 3):
        ids = [np.flatnonzero(x[2] == k) for x in X]
        m = min(len(i) for i in ids)
        keep.append([rng.choice(i, m, replace=False) for i in ids] if equalize else ids)
    sp = []
    for j, (tr, fb, _) in enumerate(X):
        ids = np.concatenate([keep[0][j], keep[1][j]])
        msk = np.isin(tr, ids)
        sp.append((tr[msk], fb[msk]))
    ns = [len(x[0]) for x in sp]
    pk = [1.0, 1.0]
    if equalize and min(ns) > 0 and ns[0] != ns[1]:
        big = int(ns[1] > ns[0])
        pk[big] = min(ns) / max(ns)
        tr, fb = sp[big]
        m = rng.random(len(tr)) < pk[big]
        sp[big] = (tr[m], fb[m])
    out = []
    for j, (tr, fb) in enumerate(sp):
        q1, q3 = keep[0][j], keep[1][j]
        out.append((hz(H.col_means(tr, fb, q1)), hz(H.col_means(tr, fb, q3)),
                    hz(H.col_means(tr, fb, np.concatenate([q1, q3]))), pk[j]))
    return out


GRID = np.arange(T[0], T[-1] + 1e-9, 1.0)          # 1 ms grid (columns are not evenly spaced)
KMAX = 90


def crossac_hwhm(a, b):
    """neon's cross-half autocorrelation HWHM of two independent curves:
    both interpolated to a 1 ms grid and mean-subtracted; C(k) = sum over the
    overlap of a(t) b(t + k) / overlap length; symmetrised (C(k) + C(-k)) / 2;
    normalised by C(0); HWHM = first lag where it falls below 0.5
    (interpolated). Noise-free Gaussians at 110 ms, 12.5 ms boxcar: true FWHM
    15 / 30 / 45 ms -> 11.0 / 17.9 / 24.8 ms (neon: 11.3 / 18.4 / 24.5).
    NaN if C(0) <= 0 or it never falls below 0.5."""
    x, y = np.interp(GRID, T, a), np.interp(GRID, T, b)
    x, y = x - x.mean(), y - y.mean()
    n = len(x)
    c = np.empty(2 * KMAX + 1)
    for i, k in enumerate(range(-KMAX, KMAX + 1)):
        c[i] = ((x[:n - k] * y[k:]).sum() if k >= 0 else (x[-k:] * y[:n + k]).sum()) / (n - abs(k))
    c = (c + c[::-1]) / 2
    if not c[KMAX] > 0:
        return np.nan
    c = c / c[KMAX]
    i = KMAX
    while i < 2 * KMAX and c[i + 1] >= 0.5:
        i += 1
    return np.nan if i == 2 * KMAX else float(i - KMAX + (c[i] - 0.5) / (c[i] - c[i + 1]))


def measures(ev, oc, ip):
    """FWHM@odd, and the unit's product P on LAG (aligned to the odd peak)
    with its odd-half scale A appended as the last element."""
    q1, q3, e, pk = ev
    b0 = np.median(oc)
    b = b0 * pk
    P = (q1 - b) * (q3 - b)
    A = ((oc[ip] - b0) * pk) ** 2
    prof = np.interp(T[ip] + LAG, T, P, left=np.nan, right=np.nan)
    return width_at(e, ip, 0.5), crossac_hwhm(q1, q3), np.r_[prof, A]


def group_width(profs):
    """Group profile = sum of P / sum of A over units covering each lag (a
    ratio of sums: no single unit with a small A dominates); width where it is
    >= 1/4 of its value at lag 0."""
    X = np.asarray(profs)
    if X.ndim != 2 or len(X) == 0:
        return np.nan, np.full(len(LAG), np.nan)
    P, A = X[:, :-1], X[:, -1:]
    ok = np.isfinite(P) & np.isfinite(A) & (A > 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        p = np.where(ok, P, 0).sum(0) / np.where(ok, A, 0).sum(0)
    p[ok.mean(0) < 0.1] = np.nan
    i0 = int(np.flatnonzero(LAG == 0)[0])
    if not p[i0] > 0:
        return np.nan, p
    a = b = i0
    while a > 0 and p[a - 1] >= 0.25 * p[i0]:
        a -= 1
    while b < len(p) - 1 and p[b + 1] >= 0.25 * p[i0]:
        b += 1
    return float(LAG[b] - LAG[a]), p


def run(D, groups, p_odd, R, n_draws, calib_seed=0, PASS=None, match_seed=0, equalize=True):
    uni = {g: np.flatnonzero(groups == g) for g in ('sparse', 'dense')}
    PASS = {} if PASS is None else PASS
    for s in ('LLL', 'RRR'):
        PASS[s] = PASS.get(s) or {g: select(D, s, uni[g], None if p_odd is None else p_odd[s], n_draws) for g in uni}
    res, figdat = {}, {}
    for k, s in enumerate(SETS):
        U, pk = {}, {}
        for g in uni:
            ok = PASS[s][g] if s != 'LLL+RRR' else PASS['LLL'][g] | PASS['RRR'][g]
            cand = uni[g][ok]
            oc = {u: odd_curve(D, u, s) for u in cand}
            ip = {u: int(oc[u].argmax()) for u in cand}
            keep = [u for u in cand if LO <= T[ip[u]] < HI]
            U[g], pk[g] = np.array(keep, int), np.array([T[ip[u]] for u in keep])
            figdat.setdefault(s, {})[g] = (oc, ip)
        S, Dd = peak_match(pk['sparse'], pk['dense'], np.random.default_rng(100 + k if match_seed == 0 else [100 + k, match_seed]))
        us, ud = U['sparse'][S], U['dense'][Dd]
        # calibration partner: another dense unit in the same peak bin
        rngc = np.random.default_rng([200 + k, calib_seed])
        bins_d = np.digitize(pk['dense'], PBINS)
        uc = []
        for j, d in enumerate(Dd):
            pool = np.flatnonzero((bins_d == bins_d[d]) & (np.arange(len(U['dense'])) != d))
            unused = np.setdiff1d(pool, Dd)
            uc.append(U['dense'][rngc.choice(unused if len(unused) else pool)] if len(pool) else -1)
        uc = np.array(uc)
        oc_all = {**figdat[s]['sparse'][0], **figdat[s]['dense'][0]}
        ip_all = {**figdat[s]['sparse'][1], **figdat[s]['dense'][1]}
        reps = []
        for r in range(R):
            g = np.random.default_rng([k, r])
            W = np.full((len(us), 3, 2), np.nan)          # pair, (sparse, dense, calib), (fwhm, product)
            PR = [[], [], []]
            for j, (a, b, c) in enumerate(zip(us, ud, uc)):
                evs, evd = even_pair(D, s, a, b, g, equalize)
                for col, (u, ev) in enumerate(((a, evs), (b, evd))):
                    f1, f2, pr = measures(ev, oc_all[u], ip_all[u])
                    W[j, col] = f1, f2
                    PR[col].append(pr)
                if c >= 0:
                    _, evc = even_pair(D, s, a, c, g, equalize)
                    f1, f2, pr = measures(evc, oc_all[c], ip_all[c])
                    W[j, 2] = f1, f2
                    PR[2].append(pr)
            reps.append((W, [group_width(p)[0] for p in PR], [group_width(p)[1] for p in PR] if r == 0 else None))
            if r == 0:
                PR0 = PR
        out = dict(n_pass={g: int((PASS[s][g] if s != 'LLL+RRR' else PASS['LLL'][g] | PASS['RRR'][g]).sum())
                           for g in uni},
                   n_late={g: len(U[g]) for g in uni}, n_pairs=len(us), n_calib=int((uc >= 0).sum()))
        prng = np.random.default_rng(0)
        for mi, mname in enumerate(('fwhm_at_odd_peak', 'crossac_hwhm')):
            for cmp_, col in (('sparse_vs_dense', 1), ('dense_vs_calib', 2)):
                ref = 0 if col == 1 else 1
                gaps, ps = [], []
                for r, (W, _, _) in enumerate(reps):
                    x, y = W[:, ref, mi], W[:, col, mi]
                    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
                    if len(x) < 3 or len(y) < 3:
                        continue
                    gaps.append(np.median(y) - np.median(x))
                    ps.append(perm_p(x.copy(), y.copy(), prng, n=2000 if r == 0 else 500))
                W0 = reps[0][0]
                out[f'{mname}:{cmp_}'] = dict(
                    median=[float(np.nanmedian(W0[:, ref, mi])), float(np.nanmedian(W0[:, col, mi]))],
                    n_finite=[int(np.isfinite(W0[:, ref, mi]).sum()), int(np.isfinite(W0[:, col, mi]).sum())],
                    p=float(ps[0]) if ps else None, gap_median=float(np.median(gaps)) if gaps else None,
                    frac_p_lt_01=float(np.mean(np.array(ps) < .01)) if ps else None,
                    frac_p_lt_05=float(np.mean(np.array(ps) < .05)) if ps else None)
        gw = np.array([x[1] for x in reps])               # (R, 3)
        out['group_product_width'] = dict(sparse_dense_calib_median=[float(np.nanmedian(gw[:, i])) for i in range(3)],
                                          dense_minus_sparse_95=[float(x) for x in np.nanpercentile(gw[:, 1] - gw[:, 0], [2.5, 97.5])],
                                          dense_minus_calib_95=[float(x) for x in np.nanpercentile(gw[:, 1] - gw[:, 2], [2.5, 97.5])])
        # bootstrap over pairs (redraw 0): dense - sparse and dense - calib group widths
        brng = np.random.default_rng(300 + k)
        ps_, pd_ = np.asarray(PR0[0]), np.asarray(PR0[1])
        pc_ = np.asarray(PR0[2]) if len(PR0[2]) == len(PR0[0]) else None
        bs = []
        for _ in range(500):
            i = brng.integers(0, len(ps_), len(ps_))
            row = [group_width(ps_[i])[0], group_width(pd_[i])[0]]
            row.append(group_width(pc_[i])[0] if pc_ is not None else np.nan)
            bs.append(row)
        bs = np.array(bs)
        out['group_product_width']['boot_pairs_dense_minus_sparse_95'] = [
            float(x) for x in np.nanpercentile(bs[:, 1] - bs[:, 0], [2.5, 97.5])]
        out['group_product_width']['boot_pairs_dense_minus_calib_95'] = [
            float(x) for x in np.nanpercentile(bs[:, 1] - bs[:, 2], [2.5, 97.5])]
        out['_W0'], out['_prof0'] = reps[0][0], reps[0][2]
        res[s] = out
        print(s, {kk: v for kk, v in out.items() if not kk.startswith('_')}, flush=True)
    return res


def plot(res, path, title):
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    b = np.arange(0, 120, 5)
    for k, s in enumerate(SETS):
        o = res[s]
        W = o['_W0']
        for row, (mi, name) in enumerate(((0, 'fwhm_at_odd_peak'),)):
            a = axs[row, k]
            for col, g in enumerate(('sparse', 'dense', 'calib')):
                x = W[:, col, mi]
                x = x[np.isfinite(x)]
                lab = {'sparse': 'sparse', 'dense': 'dense, thinned', 'calib': 'dense 2, thinned (calib.)'}[g]
                a.hist(x, b, density=True, histtype='step', lw=1.6, color=COL[g],
                       label=f'{lab} {np.median(x):.1f} ms' if len(x) else lab)
            sd, dc = o[f'{name}:sparse_vs_dense'], o[f'{name}:dense_vs_calib']
            a.set_title(f'{s}, {o["n_pairs"]} pairs: half-max width at the odd-half peak\n'
                        f'sparse vs dense {fmt_p(sd["p"]) if sd["p"] else ""}, gap {sd["gap_median"] or np.nan:.1f} ms, '
                        f'p<.01 in {sd["frac_p_lt_01"] or 0:.0%}\ndense vs calib gap {dc["gap_median"] or np.nan:.1f} ms, '
                        f'p<.05 in {dc["frac_p_lt_05"] or 0:.0%}', fontsize=9)
            a.set_xlabel('width on even half (ms)', fontsize=8)
            a.legend(fontsize=7, frameon=False)
        a = axs[1, k]
        g = o['group_product_width']
        for col, nm in enumerate(('sparse', 'dense', 'calib')):
            p = o['_prof0'][col]
            if p is not None:
                a.plot(LAG, p / np.nanmax(p[np.abs(LAG) < 1]), color=COL[nm], label=f'{nm} {g["sparse_dense_calib_median"][col]:.0f} ms')
        a.axhline(0.25, color='k', lw=.6, ls=':')
        a.set_xlim(-60, 60)
        a.set_title(f'{s}: group Q1xQ3 profile (normalised at lag 0); width at 1/4\n'
                    f'95% bootstrap over pairs: dense - sparse {g["boot_pairs_dense_minus_sparse_95"][0]:.0f} to '
                    f'{g["boot_pairs_dense_minus_sparse_95"][1]:.0f} ms,\ndense - calib '
                    f'{g["boot_pairs_dense_minus_calib_95"][0]:.0f} to {g["boot_pairs_dense_minus_calib_95"][1]:.0f} ms',
                    fontsize=9)
        a.set_xlabel('lag from odd-half peak (ms)', fontsize=8)
        a.legend(fontsize=7, frameon=False)
    for a in axs.ravel():
        a.spines[['top', 'right']].set_visible(False)
        a.tick_params(labelsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('spikes', type=Path)
    ap.add_argument('--seq', type=Path, help='seq_detect.npz: use its odd-half shuffle p')
    ap.add_argument('--groups', type=Path, help='npz with uuid, group (sparse / dense / other); default Rastermap clusters')
    ap.add_argument('--out', type=Path, default=Path('journals/figs/seq_detect/heldout_width'))
    ap.add_argument('--reps', type=int, default=100)
    ap.add_argument('--n-draws', type=int, default=2000)
    ap.add_argument('--tag', default='')
    ap.add_argument('--no-equalize', action='store_true',
                    help='no trial subsampling or spike thinning (neon-style: each unit at its own counts)')
    a = ap.parse_args()
    D = H.load(a.spikes)
    if a.groups:
        z = np.load(a.groups)
        gm = dict(zip(z['uuid'].astype(str), z['group'].astype(str)))
    else:
        import seq_detect_stages as ST
        raw = np.load(ST.STACK, allow_pickle=True).flat[0]
        lab = dict(zip(np.asarray(raw['uuids']).astype(str), raw['rm_labels']))
        gm = {u: ('sparse' if l in ST.SPARSE else 'dense' if l in ST.DENSE else 'other') for u, l in lab.items()}
    groups = np.array([gm.get(u, 'other') for u in D['uuid']])
    p_odd = None
    if a.seq:
        z = np.load(a.seq)
        if not np.array_equal(z['uuid'].astype(str), D['uuid']):
            raise SystemExit('uuid order differs between seq_detect.npz and the spike file')
        t6 = list(z['types'])
        p_odd = {s: z['p'][:, t6.index(full), 1] for s, full in (('LLL', 'stimLbLcL'), ('RRR', 'stimRbRcR'))}
    res = run(D, groups, p_odd, a.reps, a.n_draws, equalize=not a.no_equalize)
    a.out.mkdir(parents=True, exist_ok=True)
    plot(res, a.out / f'heldout_width{a.tag}.png',
         'Held-out width: selected on odd trials (Q0+Q2), measured on even trials (Q1+Q3); dense thinned to the '
         'paired sparse unit\'s trials and spikes. Union = passes in LLL or RRR.')
    json.dump({s: {k: v for k, v in o.items() if not k.startswith('_')} for s, o in res.items()},
              open(a.out / f'heldout_width{a.tag}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
