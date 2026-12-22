"""Stimulus vs movement locking from a fast / slow reaction-time split, with an
SNR-free population measure (SEQ_HELDOUT_SUMMARY.md, RT-split locking step).

Trials: each unit's chosen type (LLL or RRR, the passing type with the smaller
selection p; seq_heldout_lr_readout / seq_heldout_lr_move rule), measurement
half only (Q1 + Q3, positions % 4 in {1, 3}). RT from heldout_rt.npz
(seq_heldout_rt_data.py). Fast / slow = RT below / at or above the median RT
of the insertion's Q1 + Q3 trials of that type.

Per unit and alignment (stimulus [0, 150) ms, movement [-150, 0) ms): fast and
slow PETHs on the 67 non-wrapped 12.5 ms columns (spikes / trial);
  cov_RT    covariance over columns of the fast and the slow PETH
  cov_perm  the same for R random splits of the same trials into groups of the
            same sizes (fast / slow labels permuted)
  r_RT, r_perm  the same as Pearson r (per-unit; biased by noise).
Population, per group of units and alignment a:
  rho_a = sum_u cov_RT / mean_draws(sum_u cov_perm)
The noise of disjoint trial sets is independent, so E[cov] is the covariance
of the true fast and slow PETHs, whatever the noise level: rho is the RT-split
covariance as a share of the random-split covariance, and its expectation does
not depend on firing rate or trial count. A stimulus-locked population keeps
rho_stim = 1 and loses movement-aligned covariance (rho_move < 1); a
movement-locked one the reverse. Locking index SL = rho_stim - rho_move.
  p (rho_a < 1): permutation test, share of the R random-split population sums
  <= the RT-split sum, (1 + #) / (R + 1).
  CI: bootstrap over insertions (2,000 draws).

    PYTHONPATH=... python seq_heldout_rt_lock.py real   [--R 200]
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'seq_detect'))
from seq_detect import N_DRAWS, NF, colsum  # noqa: E402

from seq_heldout_select import NW, T  # noqa: E402

SPIKES = Path('/home/mic/dmn/ari_update/local_run/res/seq_trial_spikes_all/seq_trial_spikes.npz')
SEQ = Path('/home/mic/dmn/ari_update/local_run/res/seq_detect/seq_detect.npz')
OUT = HERE / 'journals/figs/seq_detect/heldout_select'
TYPES = ('LLL', 'RRR')
TI = (1, 3)                                    # six-type index of LLL, RRR
AL = ('', 'mv_')                               # stimulus, movement
TM = T - 150.0                                 # movement column centres (ms before first movement)
PK_MIN = 0.0                                   # --pk-min: keep unit-types whose Q0 + Q2 peak is >= this (ms)
SFX = ''                                       # output suffix ('_late' with --pk-min 75)


def chance_peak(D, u, j):
    """Q0 + Q2 peak (ms, column centre) of a unit on its draw-0-shifted spikes."""
    H = unit_H(D, u, j, '', draw0_shift(D, u, j))
    n = D['ntr'][u, j]
    return T[colsum(H[np.arange(n) % 2 == 0].sum(0))[NW].argmax()]


# ---------------------------------------------------------------- data
def load():
    z = np.load(SPIKES)
    hs = np.load(OUT / 'heldout_select.npz')
    rt = np.load(OUT / 'heldout_rt.npz')
    uuid = z['uuid'].astype(str)
    assert np.array_equal(hs['uuid'], uuid)
    pids = z['pids'].astype(str)
    assert np.array_equal(rt['pids'], pids)
    pid = z['cell_pid'].astype(str)
    D = dict(uuid=uuid, pid=pid, pids=pids, ins=np.searchsorted(pids, pid), group=hs['group'],
             ntr=z['ntr'][:, list(TI)].astype(int), passed=hs['passed'][:, list(TI)],
             chance=hs['chance'][:, list(TI)], odd_peak=hs['odd_peak_ms'][:, list(TI)])
    assert np.array_equal(z['ntr'], z['mv_ntr'])
    n = len(uuid)
    for A in AL:
        for s in TYPES:
            cell = z[f'{A}{s}_cell']
            o = np.argsort(cell, kind='stable')
            D[A + s] = dict(trial=z[f'{A}{s}_trial'][o], fb=z[f'{A}{s}_fb'][o],
                            off=np.searchsorted(cell[o], np.arange(n + 1)))
    for j, s in enumerate(TYPES):
        D['rt_' + s], D['rtoff_' + s], D['con_' + s] = rt[f'{s}_rt'], rt[f'{s}_off'], rt[f'{s}_con']
    sd = np.load(SEQ)
    assert np.array_equal(sd['uuid'].astype(str), uuid)
    D['p'], D['p0'] = sd['p'][:, list(TI), 1], sd['p0'][:, list(TI), 1]
    return D


def chosen(passed, p):
    """-> any-pass mask, chosen type column (0 LLL, 1 RRR)."""
    return passed.any(1), np.where(passed, p, np.inf).argmin(1)


def unit_rt(D, u, j):
    s = TYPES[j]
    k = D['ins'][u]
    a = D['rtoff_' + s][k]
    return D['rt_' + s][a:a + D['ntr'][u, j]]


def unit_H(D, u, j, A, shift=None):
    """(n_trials, NF) fine spike counts of unit u, type column j, alignment A.
    shift: (n_trials,) circular shift per trial (chance world)."""
    d = D[A + TYPES[j]]
    a, b = d['off'][u], d['off'][u + 1]
    tr, fb = d['trial'][a:b].astype(np.int64), d['fb'][a:b].astype(np.int64)
    if shift is not None:
        fb = (fb + shift[tr]) % NF
    n = D['ntr'][u, j]
    return np.bincount(tr * NF + fb, minlength=n * NF).reshape(n, NF).astype(float)


def draw0_shift(D, u, j):
    """seq_detect's draw-0 (odd-set) shift of every trial position (seq_heldout_select.draw0_shifts)."""
    n = D['ntr'][u, j]
    rng = np.random.default_rng([zlib.crc32(D['pid'][u].encode()), TI[j]])
    return rng.integers(0, NF, size=(N_DRAWS, n))[0]


def meas_trials(n):
    return np.flatnonzero(np.arange(n) % 4 % 2 == 1)


def unit_con(D, u, j):
    s = TYPES[j]
    a = D['rtoff_' + s][D['ins'][u]]
    return D['con_' + s][a:a + D['ntr'][u, j]]


def fast_mask(rt_unit, trials, rt_min=None, con=None):
    """Fast / slow on the given trials at the median RT of those trials;
    with rt_min, trials below it are dropped first; with con (|contrast| per
    trial), the median is taken within each contrast level (levels with < 2
    trials dropped). -> kept trials, fast mask."""
    t = trials if rt_min is None else trials[rt_unit[trials] >= rt_min]
    if con is None:
        return t, rt_unit[t] < np.median(rt_unit[t])
    keep, f = [], []
    for c in np.unique(con[t]):
        tc = t[con[t] == c]
        if len(tc) < 2:
            continue
        keep.append(tc), f.append(rt_unit[tc] < np.median(rt_unit[tc]))
    o = np.argsort(np.concatenate(keep))
    return np.concatenate(keep)[o], np.concatenate(f)[o]


# ---------------------------------------------------------------- measure
def split_stats(Hs, Hm, fast, R, rng):
    """Hs, Hm (n, NF) fine counts of the kept trials; fast (n,) bool.
    -> cov (2, R + 1), r (2, R + 1); index 0 = RT split, 1.. = random splits."""
    n, nf = len(fast), int(fast.sum())
    L = np.empty((R + 1, n), bool)
    L[0] = fast
    if R:
        L[1:] = fast[np.argsort(rng.random((R, n)), 1)]
    cov, r = np.full((2, R + 1), np.nan), np.full((2, R + 1), np.nan)
    if nf == 0 or nf == n:
        return cov, r
    Lf = L.astype(float)
    for i, H in enumerate((Hs, Hm)):
        X = colsum(H)[:, NW]
        F = Lf @ X / nf
        S = (X.sum(0)[None] - Lf @ X) / (n - nf)
        F -= F.mean(1, keepdims=True)
        S -= S.mean(1, keepdims=True)
        cov[i] = (F * S).mean(1)
        den = F.std(1) * S.std(1)
        with np.errstate(invalid='ignore', divide='ignore'):
            r[i] = np.where(den > 0, cov[i] / den, np.nan)
    return cov, r


def unit_stats(D, u, j, R, rng, rt_min=None, chance=False, trials=None, by_contrast=False):
    rtu = unit_rt(D, u, j)
    t = meas_trials(D['ntr'][u, j]) if trials is None else trials
    t, f = fast_mask(rtu, t, rt_min, unit_con(D, u, j) if by_contrast else None)
    sh = draw0_shift(D, u, j) if chance else None
    Hs, Hm = unit_H(D, u, j, '', sh)[t], unit_H(D, u, j, 'mv_', sh)[t]
    return split_stats(Hs, Hm, f, R, rng)


def population(cov, ins, nboot=2000, seed=0):
    """cov (units, 2, R + 1), ins (units,) insertion ids. -> dict of rho, SL, p, CIs."""
    ok = np.isfinite(cov).all((1, 2))
    cov, ins = cov[ok], ins[ok]
    C = cov.sum(0)                                          # (2, R + 1)
    ceil = C[:, 1:].mean(1)
    rho = C[:, 0] / ceil
    R = C.shape[1] - 1
    p = (1 + (C[:, 1:] <= C[:, :1]).sum(1)) / (R + 1)
    # calibration: one random split as data against the others
    cal = np.mean([[(1 + np.sum(np.delete(C[a, 1:], k) <= C[a, 1 + k])) / R < .05 for k in range(R)]
                   for a in range(2)], 1) if R > 1 else [np.nan, np.nan]
    pi, inv = np.unique(ins, return_inverse=True)
    G = np.zeros((len(pi), 2, 2))
    np.add.at(G[:, :, 0], inv, cov[:, :, 0])
    np.add.at(G[:, :, 1], inv, cov[:, :, 1:].mean(2))
    g = np.random.default_rng(seed)
    B = np.array([G[g.integers(0, len(pi), len(pi))].sum(0) for _ in range(nboot)])
    rb = B[:, :, 0] / B[:, :, 1]
    slb = rb[:, 0] - rb[:, 1]
    ci = lambda x: np.nanpercentile(x, [2.5, 97.5]).tolist()
    return dict(n_units=int(ok.sum()), n_insertions=int(len(pi)), rho_stim=float(rho[0]), rho_move=float(rho[1]),
                SL=float(rho[0] - rho[1]), p_stim_lt1=float(p[0]), p_move_lt1=float(p[1]),
                ci_rho_stim=ci(rb[:, 0]), ci_rho_move=ci(rb[:, 1]), ci_SL=ci(slb),
                p_SL_gt0_boot=float(min(1, 2 * (1 + np.sum(slb <= 0)) / (nboot + 1))),
                calib_frac_p05=[float(x) for x in cal],
                ceil_per_unit=(ceil / ok.sum()).tolist(), boot_SL=slb, boot_rho=rb)


def per_unit_r(r):
    """mean per-unit r, RT split and random split (mean over draws), per alignment."""
    return dict(r_stim=float(np.nanmean(r[:, 0, 0])), r_move=float(np.nanmean(r[:, 1, 0])),
                r_stim_rand=float(np.nanmean(np.nanmean(r[:, 0, 1:], 1))),
                r_move_rand=float(np.nanmean(np.nanmean(r[:, 1, 1:], 1))))


def run_set(D, units, cols, R, seed, **kw):
    g = np.random.default_rng(seed)
    cov = np.zeros((len(units), 2, R + 1))
    r = np.zeros_like(cov)
    for i, (u, j) in enumerate(zip(units, cols)):
        cov[i], r[i] = unit_stats(D, u, j, R, g, **kw)
    return cov, r


def summary(cov, r, ins):
    P = population(cov, ins)
    P.update(per_unit_r(r))
    return P


def clean(d):
    return {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}


def stack_rate(D):
    import seq_detect_stages as ST
    raw = np.load(ST.STACK, allow_pickle=True).flat[0]
    fr = dict(zip(np.asarray(raw['uuids']).astype(str), np.asarray(raw['fr'], float) * 80))
    return np.array([fr.get(u, np.nan) for u in D['uuid']])


def boot_diff(covA, insA, covB, insB, nboot=2000, seed=1):
    """Independent insertion bootstraps of two sets -> SL_A - SL_B draws."""
    out = []
    for cov, ins, sd in ((covA, insA, seed), (covB, insB, seed + 7)):
        ok = np.isfinite(cov).all((1, 2))
        c, i = cov[ok], ins[ok]
        pi, inv = np.unique(i, return_inverse=True)
        G = np.zeros((len(pi), 2, 2))
        np.add.at(G[:, :, 0], inv, c[:, :, 0])
        np.add.at(G[:, :, 1], inv, c[:, :, 1:].mean(2))
        g = np.random.default_rng(sd)
        B = np.array([G[g.integers(0, len(pi), len(pi))].sum(0) for _ in range(nboot)])
        rb = B[:, :, 0] / B[:, :, 1]
        out.append(rb[:, 0] - rb[:, 1])
    return out[0] - out[1]


def p_two(d):
    """two-sided bootstrap p for a difference distribution d (H0: 0)."""
    return float(min(1, 2 * min(1 + np.sum(d <= 0), 1 + np.sum(d >= 0)) / (len(d) + 1)))


# ---- paired, thinned dense (as seq_heldout_popac part A)
def unit_meas(D, u, j, by_contrast=False):
    """Q1 / Q3 trial ids, their fine counts (uint8) in both alignments, fast mask on all Q1 + Q3
    (by_contrast: median within contrast level)."""
    n = D['ntr'][u, j]
    rtu = unit_rt(D, u, j)
    t, f = fast_mask(rtu, meas_trials(n), None, unit_con(D, u, j) if by_contrast else None)
    return dict(t=t, q=t % 4, fast=f, Hs=unit_H(D, u, j, '')[t].astype(np.uint8), Hm=unit_H(D, u, j, 'mv_')[t].astype(np.uint8))


def equalise(A, B, g):
    """Subsample each unit's Q1 and Q3 trials to the smaller count per quarter, then
    thin the unit with more spikes (per alignment) to the other's count.
    -> per unit (Hs, Hm, fast) of the kept trials."""
    keep = [[], []]
    for qq in (1, 3):
        ia, ib = np.flatnonzero(A['q'] == qq), np.flatnonzero(B['q'] == qq)
        m = min(len(ia), len(ib))
        keep[0].append(g.choice(ia, m, replace=False)), keep[1].append(g.choice(ib, m, replace=False))
    X = []
    for U, k in zip((A, B), keep):
        k = np.sort(np.concatenate(k))
        X.append([U['Hs'][k].astype(float), U['Hm'][k].astype(float), U['fast'][k]])
    for h in (0, 1):
        na, nb = X[0][h].sum(), X[1][h].sum()
        if na > 0 and nb > 0 and na != nb:
            big = int(nb > na)
            X[big][h] = g.binomial(X[big][h].astype(int), min(na, nb) / max(na, nb)).astype(float)
    return X


def paired(D, sp, br, dpass, nm, R, seed0=0, by_contrast=False):
    """sp: sparse units; br: chosen type column per unit; dpass (units, 2): dense
    passing per type. Per matching: peak-matched pairs within type (12.5 ms bins of
    the Q0 + Q2 peak; seq_detect_oddeven_spread.peak_match), dense equalised to the
    sparse unit's trials and spikes; null partner = a second dense unit of the same
    bin, equalised to the same sparse unit.
    -> per-matching rows and per-sparse-unit accumulators (summed over matchings)."""
    from seq_detect_oddeven_spread import PBINS, peak_match
    cache = {}

    def M(u, j):
        if (u, j) not in cache:
            cache[(u, j)] = unit_meas(D, u, j, by_contrast)
        return cache[(u, j)]

    acc = {k: {} for k in ('sparse', 'dense', 'dense_n', 'calib', 'dense_nat')}
    rows = []

    def add(k, u, c):
        x = np.stack([c[:, 0], c[:, 1:].mean(1)], 1)
        acc[k][u] = acc[k].get(u, 0) + x

    for m in range(nm):
        g = np.random.default_rng([seed0, m])
        cs, cd, cc, cdn, cnat = [], [], [], [], []
        for j in (0, 1):
            S = sp[br[sp] == j]
            De = np.flatnonzero(dpass[:, j])
            a_, b_ = peak_match(D['odd_peak'][S, j], D['odd_peak'][De, j], g)
            bins = np.digitize(D['odd_peak'][De, j], PBINS)
            for ia, ib in zip(a_, b_):
                u, v = S[ia], De[ib]
                Xs, Xd = equalise(M(u, j), M(v, j), g)
                c_s = split_stats(Xs[0], Xs[1], Xs[2], R, g)[0]
                c_d = split_stats(Xd[0], Xd[1], Xd[2], R, g)[0]
                cs.append(c_s), cd.append(c_d), add('sparse', u, c_s), add('dense', u, c_d)
                Mv = M(v, j)                                  # same dense unit, natural spikes, all Q1 + Q3
                c_n = split_stats(Mv['Hs'].astype(float), Mv['Hm'].astype(float), Mv['fast'], R, g)[0]
                cnat.append(c_n), add('dense_nat', u, c_n)
                pool = np.flatnonzero((bins == bins[ib]) & (De != v))
                un = pool[~np.isin(pool, b_)]
                pool = un if len(un) else pool
                if len(pool):
                    w = De[g.choice(pool)]
                    c_c = split_stats(*equalise(M(u, j), M(w, j), g)[1], R, g)[0]
                    cc.append(c_c), cdn.append(c_d), add('calib', u, c_c), add('dense_n', u, c_d)
        P = {k: population(np.array(c), np.zeros(len(c), int), nboot=1)
             for k, c in (('sparse', cs), ('dense', cd), ('calib', cc), ('dense_n', cdn), ('dense_nat', cnat))}
        rows.append({k: (v['rho_stim'], v['rho_move'], v['SL']) for k, v in P.items()} | {'n': len(cs), 'n_null': len(cc)})
        if m % 10 == 0:
            print(f'  matching {m}: pairs {len(cs)}, SL sparse {P["sparse"]["SL"]:.3f} dense {P["dense"]["SL"]:.3f}', flush=True)
    return rows, acc


def paired_summary(D, rows, acc, nboot=2000):
    """gap = SL(sparse) - SL(thinned dense) per matching; null = SL(second dense) - SL(dense)
    on the pairs with a partner. p vs null (two-sided) = (1 + #|null| >= |median gap|) / (nm + 1).
    CI: bootstrap over the sparse units' insertions of the matching-summed covariances."""
    get = lambda k, i: np.array([r[k][i] for r in rows])
    out = {'n_pairs': float(np.median([r['n'] for r in rows])), 'n_null_pairs': float(np.median([r['n_null'] for r in rows]))}
    for i, q in enumerate(('rho_stim', 'rho_move', 'SL')):
        gap, null = get('sparse', i) - get('dense', i), get('calib', i) - get('dense_n', i)
        out[q] = dict(sparse=float(np.median(get('sparse', i))), dense=float(np.median(get('dense', i))),
                      dense_natural=float(np.median(get('dense_nat', i))),
                      dense_all=get('dense', i).tolist(), dense_nat_all=get('dense_nat', i).tolist(),
                      gap=float(np.median(gap)), null=float(np.median(null)),
                      p_vs_null=float((1 + np.sum(np.abs(null) >= abs(np.median(gap)))) / (len(null) + 1)),
                      gaps=gap.tolist(), null_gaps=null.tolist())
    g = np.random.default_rng(3)
    for tag, (k1, k2) in (('gap', ('sparse', 'dense')), ('null', ('calib', 'dense_n')), ('thin_vs_natural', ('dense', 'dense_nat'))):
        us = np.array(list(acc[k1]))
        A1, A2 = np.array([acc[k1][u] for u in us]), np.array([acc[k2][u] for u in us])
        pi, inv = np.unique(D['ins'][us], return_inverse=True)
        G1, G2 = np.zeros((len(pi), 2, 2)), np.zeros((len(pi), 2, 2))
        np.add.at(G1, inv, A1), np.add.at(G2, inv, A2)
        d = []
        for _ in range(nboot):
            ii = g.integers(0, len(pi), len(pi))
            s1, s2 = G1[ii].sum(0), G2[ii].sum(0)
            r1, r2 = s1[:, 0] / s1[:, 1], s2[:, 0] / s2[:, 1]
            d.append((r1[0] - r1[1]) - (r2[0] - r2[1]))
        d = np.array(d)
        out[f'boot_{tag}_SL'] = dict(ci=np.percentile(d, [2.5, 97.5]).tolist(), p=p_two(d))
    return out


def real(a):
    D = load()
    grp = D['group']
    anyr, br = chosen(D['passed'], D['p'])
    anyc, bc = chosen(D['chance'], D['p0'])
    hz = stack_rate(D)
    ix = np.arange(len(grp))
    late_r = D['odd_peak'][ix, br] >= PK_MIN
    late_c = np.ones(len(grp), bool)
    if PK_MIN > 0:
        for u in np.flatnonzero(anyc & np.isin(grp, ('sparse', 'dense'))):
            late_c[u] = chance_peak(D, u, bc[u]) >= PK_MIN
    sets = {'sparse': (np.flatnonzero(anyr & (grp == 'sparse') & late_r), br, False),
            'dense': (np.flatnonzero(anyr & (grp == 'dense') & late_r), br, False),
            'dense_le8hz': (np.flatnonzero(anyr & (grp == 'dense') & (hz <= 8) & late_r), br, False),
            'sparse_chance': (np.flatnonzero(anyc & (grp == 'sparse') & late_c), bc, True),
            'dense_chance': (np.flatnonzero(anyc & (grp == 'dense') & late_c), bc, True)}
    res, store = {'pk_min': PK_MIN}, {}
    for name, (u, cols, ch) in sets.items():
        for tag, kw in (('all_rt', {}), ('rt_ge_150', dict(rt_min=.15)), ('by_contrast', dict(by_contrast=True))):
            cov, r = run_set(D, u, cols[u], a.R, 0, chance=ch, **kw)
            P = summary(cov, r, D['ins'][u])
            store[f'{name}|{tag}'] = (cov, D['ins'][u], P)
            res[f'{name}|{tag}'] = clean(P)
            print(name, tag, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[f'{name}|{tag}'].items()
                              if k in ('n_units', 'rho_stim', 'rho_move', 'SL', 'ci_SL', 'p_stim_lt1', 'p_move_lt1',
                                       'r_stim', 'r_move', 'r_stim_rand', 'r_move_rand')}, flush=True)
    # what drives the sparse and dense values: peak bins, top units
    for name in ('sparse', 'dense', 'dense_le8hz'):
        for tag in ('all_rt', 'by_contrast'):
            cov, ins, _ = store[f'{name}|{tag}']
            u = sets[name][0]
            pk = D['odd_peak'][u, sets[name][1][u]]
            edges = [0, 25, 125, 150] if PK_MIN == 0 else [PK_MIN, 100, 125, 150]
            labs = [f'peak {e0:g}-{e1:g}' for e0, e1 in zip(edges[:-1], edges[1:])]
            dr = {'bins': labs}
            for lab, e0, e1 in zip(labs, edges[:-1], edges[1:]):
                m = (pk >= e0) & (pk < e1)
                P = population(cov[m], ins[m], nboot=1000)
                dr[lab] = dict(n=int(m.sum()), rho_stim=P['rho_stim'], rho_move=P['rho_move'], SL=P['SL'], ci_SL=P['ci_SL'],
                               share_ceil_stim=float(np.nansum(cov[m][:, 0, 1:].mean(1)) / np.nansum(cov[:, 0, 1:].mean(1))))
            ce = np.nan_to_num(cov[:, 0, 1:].mean(1) + cov[:, 1, 1:].mean(1))
            o = np.argsort(-ce)
            n5 = int(np.ceil(.05 * len(o)))
            dr['top5pct_share_ceiling'] = float(ce[o[:n5]].sum() / ce.sum())
            P = population(cov[o[n5:]], ins[o[n5:]], nboot=1000)
            dr['without_top5pct'] = dict(rho_stim=P['rho_stim'], rho_move=P['rho_move'], SL=P['SL'], ci_SL=P['ci_SL'])
            res[f'drivers|{name}|{tag}'] = dr
            print('drivers', name, tag, json.dumps(dr), flush=True)
    # sparse vs low-rate dense (unpaired): insertion bootstrap of the SL difference
    for tag in ('all_rt', 'rt_ge_150', 'by_contrast'):
        cA, iA, _ = store[f'sparse|{tag}']
        cB, iB, _ = store[f'dense_le8hz|{tag}']
        d = boot_diff(cA, iA, cB, iB)
        res[f'sparse_vs_le8hz|{tag}'] = dict(diff=res[f'sparse|{tag}']['SL'] - res[f'dense_le8hz|{tag}']['SL'],
                                             ci=np.percentile(d, [2.5, 97.5]).tolist(), p=p_two(d))
    # calibration of that test: low-rate dense split at random into halves (by insertion), 50 splits
    cB, iB, _ = store['dense_le8hz|all_rt']
    pis = np.unique(iB)
    ps = []
    for k in range(50):
        g = np.random.default_rng([11, k])
        h = np.isin(iB, g.choice(pis, len(pis) // 2, replace=False))
        ps.append(p_two(boot_diff(cB[h], iB[h], cB[~h], iB[~h], nboot=500, seed=k)))
    res['calib_unpaired_frac_p05'] = float(np.mean(np.array(ps) < .05))
    # chance sets: share of SL draws (bootstrap) etc. are reported in the population entries
    # paired, thinned dense
    sp = sets['sparse'][0]
    dpass = D['passed'] & (grp == 'dense')[:, None] & (D['odd_peak'] >= PK_MIN)
    rows, acc = paired(D, sp, br, dpass, a.nm, a.Rp)
    res['paired_thinned'] = paired_summary(D, rows, acc)
    print('paired', {k: v for k, v in res['paired_thinned'].items() if k not in ('rho_stim', 'rho_move', 'SL')},
          {q: {k: round(v, 3) for k, v in res['paired_thinned'][q].items() if not isinstance(v, list)}
           for q in ('rho_stim', 'rho_move', 'SL')}, flush=True)
    # (e) all sparse and dense units, unselected: all trials, LLL and RRR (each unit-type once)
    for gname in ('sparse', 'dense'):
        uu = np.flatnonzero(grp == gname)
        U, J = np.repeat(uu, 2), np.tile([0, 1], len(uu))
        keep = D['odd_peak'][U, J] >= PK_MIN
        U, J = U[keep], J[keep]
        g = np.random.default_rng(5)
        cov = np.zeros((len(U), 2, a.Re + 1))
        r = np.zeros_like(cov)
        for i, (u, j) in enumerate(zip(U, J)):
            n = D['ntr'][u, j]
            if n < 8:
                cov[i] = r[i] = np.nan
                continue
            cov[i], r[i] = unit_stats(D, u, j, a.Re, g, trials=np.arange(n))
        P = summary(cov, r, D['ins'][U])
        res[f'all_{gname}_unselected'] = clean(P)
        store[f'all_{gname}_unselected'] = (cov, D['ins'][U], P)
        print('all', gname, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in clean(P).items()
                             if k in ('n_units', 'rho_stim', 'rho_move', 'SL', 'ci_SL', 'r_stim', 'r_move', 'r_stim_rand', 'r_move_rand')}, flush=True)
    json.dump(res, open(OUT / f'heldout_rt_lock{SFX}.json', 'w'), indent=1)
    np.savez_compressed(OUT / f'heldout_rt_lock_boot{SFX}.npz',
                        **{k.replace('|', '__') + '__SL': v[2]['boot_SL'] for k, v in store.items()},
                        **{k.replace('|', '__') + '__rho': v[2]['boot_rho'] for k, v in store.items()})
    examples(D, sets, br)


def examples(D, sets, br, k=4):
    """Fast and slow PETHs (Q1 + Q3) for the k sparse and k dense units with the largest
    stimulus-aligned random-split covariance per spike (cached for the figure)."""
    out = {}
    g = np.random.default_rng(0)
    for name in ('sparse', 'dense'):
        u = sets[name][0]
        sc = []
        for x in u:
            c, r = unit_stats(D, x, br[x], 20, g)
            sc.append(np.nanmean(r[0, 1:]))
        top = u[np.argsort(-np.nan_to_num(np.array(sc), nan=-9))[:k]]
        for x in top:
            j = br[x]
            rtu = unit_rt(D, x, j)
            t, f = fast_mask(rtu, meas_trials(D['ntr'][x, j]))
            for A, nm in (('', 'stim'), ('mv_', 'move')):
                X = colsum(unit_H(D, x, j, A)[t])[:, NW] / 0.0125
                out[f'{name}|{x}|{nm}|fast'] = X[f].mean(0)
                out[f'{name}|{x}|{nm}|slow'] = X[~f].mean(0)
            out[f'{name}|{x}|info'] = np.array([j, np.median(1e3 * rtu[t][f]), np.median(1e3 * rtu[t][~f]), len(t),
                                                D['odd_peak'][x, j]])
    np.savez_compressed(OUT / f'heldout_rt_examples{SFX}.npz', **out)


def paired_con(a):
    """The paired, thinned-dense test with the fast / slow median taken within contrast level."""
    D = load()
    grp = D['group']
    anyr, br = chosen(D['passed'], D['p'])
    sp = np.flatnonzero(anyr & (grp == 'sparse') & (D['odd_peak'][np.arange(len(grp)), br] >= PK_MIN))
    rows, acc = paired(D, sp, br, D['passed'] & (grp == 'dense')[:, None] & (D['odd_peak'] >= PK_MIN), a.nm, a.Rp,
                       by_contrast=True)
    o = paired_summary(D, rows, acc)
    json.dump(o, open(OUT / f'heldout_rt_lock_paired_con{SFX}.json', 'w'), indent=1)
    print({k: v for k, v in o.items() if k not in ('rho_stim', 'rho_move', 'SL')},
          {q: {k: round(v, 3) for k, v in o[q].items() if not isinstance(v, list)} for q in ('rho_stim', 'rho_move', 'SL')})


# ---------------------------------------------------------------- synthetic
SNR = {'sparse': (3.0, 15.0), 'dense': (12.0, 40.0)}      # baseline, peak amplitude (Hz)
DT = 0.5                                                  # ms per fine bin
TS = (np.arange(NF) + .5) * DT                            # stimulus-window bin centres (ms)
TAU = TS - 150.0                                          # movement-window bin centres (ms)


def sim_unit(rt_ms, L, kind, b, A, sd, g):
    """Fine counts (n, NF) in both windows for one synthetic unit. kind
    'stim': rate b + A N(t - L); 'move': b + A N(t - RT - (L - 150)), t = time
    from stimulus onset. One gamma gain per trial (shape 2, mean 1). Movement-
    window bins that fall inside [0, 150) ms after the stimulus take the
    stimulus window's counts (shared spikes, as in the real windows)."""
    n = len(rt_ms)
    gain = g.gamma(2.0, 0.5, n)[:, None]
    lam = lambda t: (b + A * np.exp(-.5 * ((t - (L if kind == 'stim' else rt_ms[:, None] + L - 150)) / sd) ** 2)) * DT * 1e-3
    Hs = g.poisson(lam(np.broadcast_to(TS, (n, NF))) * gain).astype(float)
    tm = rt_ms[:, None] + TAU[None]
    Hm = g.poisson(lam(tm) * gain).astype(float)
    i = np.floor(tm / DT).astype(int)
    ok = (i >= 0) & (i < NF)
    r_, c_ = np.nonzero(ok)
    Hm[r_, c_] = Hs[r_, i[ok]]
    return Hs, Hm


def synth(a):
    D = load()
    anyr, br = chosen(D['passed'], D['p'])
    units = np.flatnonzero(anyr & (D['group'] == 'sparse') & (D['odd_peak'][np.arange(len(br)), br] >= PK_MIN))
    L = D['odd_peak'][units, br[units]]
    print('synthetic units', len(units), flush=True)
    res = {}
    for fwhm in (15.0, 30.0):
        sd = fwhm / 2.3548
        for kind in ('stim', 'move'):
            for snr, (b, A) in SNR.items():
                rows = []
                for rep in range(a.reps):
                    g = np.random.default_rng([rep, int(fwhm), kind == 'stim', snr == 'sparse'])
                    cov = np.zeros((len(units), 2, a.R + 1))
                    r = np.zeros_like(cov)
                    nsp = []
                    for i, (u, j) in enumerate(zip(units, br[units])):
                        rtu = unit_rt(D, u, j)
                        t, f = fast_mask(rtu, meas_trials(D['ntr'][u, j]))
                        Hs, Hm = sim_unit(1e3 * rtu[t], L[i], kind, b, A, sd, g)
                        nsp.append(Hs.sum(1).mean())
                        cov[i], r[i] = split_stats(Hs, Hm, f, a.R, g)
                    P = population(cov, D['ins'][units], nboot=200)
                    P.update(per_unit_r(r))
                    rows.append([P['rho_stim'], P['rho_move'], P['SL'], P['r_stim'], P['r_move'],
                                 P['p_stim_lt1'] < .05, P['p_move_lt1'] < .05, P['p_SL_gt0_boot'] < .05, np.mean(nsp)])
                rows = np.array(rows, float)
                key = f'fwhm{fwhm:g}|{kind}|{snr}'
                res[key] = dict(zip(('rho_stim', 'rho_move', 'SL', 'r_stim', 'r_move', 'frac_p_stim', 'frac_p_move',
                                     'frac_p_SL', 'spikes_per_trial'), map(float, rows.mean(0))))
                res[key].update({f'sd_{k}': float(v) for k, v in zip(('rho_stim', 'rho_move', 'SL', 'r_stim', 'r_move'), rows[:, :5].std(0))})
                res[key]['draws'] = rows[:, :5].tolist()
                print(key, {k: round(v, 3) for k, v in res[key].items() if k != 'draws'}, flush=True)
    json.dump(res, open(OUT / f'heldout_rt_synth{SFX}.json', 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('--R', type=int, default=200)
    ap.add_argument('--reps', type=int, default=20)
    ap.add_argument('--nm', type=int, default=100)
    ap.add_argument('--Rp', type=int, default=30)
    ap.add_argument('--Re', type=int, default=20)
    ap.add_argument('--pk-min', type=float, default=0.0)
    a = ap.parse_args()
    PK_MIN = a.pk_min
    SFX = '' if PK_MIN == 0 else f'_pk{PK_MIN:g}'
    {'real': real, 'synth': synth, 'paired_con': paired_con}[a.cmd](a)
