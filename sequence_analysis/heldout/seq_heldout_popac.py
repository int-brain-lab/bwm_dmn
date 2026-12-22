"""Checks of neon's third reply (held-out strict set, seq_heldout_width.py).

Population Cross-AC: the Q1 x Q3 cross-correlation C(k) (crossac_hwhm's C,
before normalising) is averaged over units FIRST, then HWHM is read once.
  raw   plain sum of C over units
  norm  each unit's C divided by its odd-half curve variance (x thinning
        probability^2), so that strong units do not dominate; the odd half is
        independent of Q1 / Q3 noise
A  strict late sets, peak-matched pairs, dense thinned to the sparse unit's
   even-half trials and spikes; NM matchings; dense vs dense null as in
   seq_heldout_calib.py. Also held-out r(Q1, Q3) (12 non-overlapping 12.5 ms
   bins) and per-unit C(0) sign, sparse vs thinned dense.
B  thin-then-select: EVERY dense unit (pass or not) is first thinned on all
   trials to the spikes / trial of a random strict late sparse unit, then put
   through the whole odd-half selection again (shuffle test recomputed), then
   peak-matched and equalised as in A. Equal rate at selection and at
   measurement; NB repeats.
CI: bootstrap over insertions of the units' C averaged over matchings.

    PYTHONPATH=... python seq_heldout_popac.py SPIKES.npz SEQ.npz [--groups g.npz] [--out F.json]
"""
import argparse
import json

import numpy as np

import seq_detect_stages as ST
import seq_heldout_data as H
import seq_heldout_width as W
from seq_detect_oddeven_spread import PBINS, peak_match

N = len(W.GRID)
K = W.KMAX
OV = N - np.abs(np.arange(-K, K + 1))
# 12 non-overlapping columns of the circular STARTS grid are not all present;
# r uses columns at least 12.5 ms apart
NOV = [0]
for _i in range(1, len(W.T)):
    if W.T[_i] - W.T[NOV[-1]] >= 12.5 - 1e-6:
        NOV.append(_i)


def cc(a, b):
    x, y = np.interp(W.GRID, W.T, a), np.interp(W.GRID, W.T, b)
    c = np.correlate(y - y.mean(), x - x.mean(), 'full')[N - 1 - K:N + K] / OV
    return (c + c[::-1]) / 2


def hwhm(c):
    if not c[K] > 0:
        return np.nan
    c = c / c[K]
    b = np.flatnonzero(c[K:] < .5)
    if not len(b):
        return np.nan
    i = K + b[0] - 1
    return float(i - K + (c[i] - .5) / (c[i] - c[i + 1]))


def rr(a, b):
    a, b = a[NOV], b[NOV]
    return np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan


def thin_all(D, dense, rates, rng):
    """Copy of D with each dense unit thinned (both types, all trials) to a
    random target rate (spikes / trial over LLL + RRR); never raised."""
    D2 = dict(D)
    tgt = rng.choice(rates, len(D['uuid']))
    nt = D['ntr'][:, :2].sum(1)
    cnt = sum(np.diff(D[s]['off']) for s in H.TYPES)
    p = np.ones(len(nt))
    p[dense] = np.minimum(1, tgt[dense] * nt[dense] / np.maximum(cnt[dense], 1))
    for s in H.TYPES:
        cell = np.repeat(np.arange(len(nt)), np.diff(D[s]['off']))
        m = rng.random(len(cell)) < p[cell]
        D2[s] = dict(trial=D[s]['trial'][m], fb=D[s]['fb'][m], off=np.searchsorted(cell[m], np.arange(len(nt) + 1)))
    return D2




def late(D, s, units):
    oc = {u: W.odd_curve(D, u, s) for u in units}
    keep = [u for u in units if W.LO <= W.T[oc[u].argmax()] < W.HI]
    return np.array(keep, int), np.array([W.T[oc[u].argmax()] for u in keep]), {u: np.var(oc[u][:]) for u in keep}


def boot(C, w, pid, rng, n=1000):
    """C: unit -> summed C, w: unit -> draws; insertion bootstrap of hwhm."""
    u = np.array(list(C))
    M = np.array([C[x] for x in u])
    pi, inv = np.unique(pid[u], return_inverse=True)
    G = np.zeros((len(pi), M.shape[1]))
    np.add.at(G, inv, M)
    return np.array([hwhm(G[rng.integers(0, len(pi), len(pi))].sum(0)) for _ in range(n)])


def one(D, s, S, De, seed, acc):
    """One matching + redraw. S, De = (units, peaks, odd var). Returns dict."""
    g = np.random.default_rng(seed)
    a, b = W.peak_match(S[1], De[1], g) if len(De[0]) else ([], [])
    us, ud = S[0][a], De[0][b]
    bins = np.digitize(De[1], PBINS)
    cs = {k: [] for k in ('sparse', 'dense', 'calib')}
    r = {k: [] for k in cs}
    pos = {k: [] for k in cs}
    per = {k: [] for k in cs}
    nrm = {k: [] for k in cs}
    for j, (u, v) in enumerate(zip(us, ud)):
        e1, e2 = W.even_pair(D, s, u, v, g)
        pool = np.flatnonzero((bins == bins[b[j]]) & (De[0] != v))
        un = pool[~np.isin(pool, b)]
        pool = un if len(un) else pool
        items = [('sparse', u, e1, S[2][u]), ('dense', v, e2, De[2][v])]
        if len(pool):
            w = De[0][g.choice(pool)]
            items.append(('calib', w, W.even_pair(D, s, u, w, g)[1], De[2][w]))
        for k, x, e, va in items:
            c = cc(e[0], e[1])
            cs[k].append(c), r[k].append(rr(e[0], e[1])), pos[k].append(c[K] > 0), per[k].append(hwhm(c))
            cn = c / (va * e[3] ** 2)
            nrm[k].append(cn)
            for nm, q in (('raw', c), ('norm', cn)):
                d = acc.setdefault((k, nm), {})
                d[x] = d.get(x, 0) + q
    out = dict(n=len(us))
    for k in cs:
        out[k] = dict(raw=hwhm(np.sum(cs[k], 0)), norm=hwhm(np.sum(nrm[k], 0)), per_unit=float(np.nanmedian(per[k])),
                      r=float(np.nanmedian(r[k])), pos=float(np.mean(pos[k])))
    return out


def summarise(reps, acc, pid):
    rng = np.random.default_rng(1)
    o = dict(n_pairs=float(np.median([x['n'] for x in reps])))
    for q in ('raw', 'norm', 'per_unit', 'r', 'pos'):
        v = {k: np.array([x[k][q] for x in reps]) for k in ('sparse', 'dense', 'calib')}
        g, c = v['dense'] - v['sparse'], v['calib'] - v['dense']
        o[q] = dict({k: float(np.nanmedian(x)) for k, x in v.items()}, gap=float(np.nanmedian(g)),
                    gaps=g.tolist(), null_gaps=c.tolist(),
                    p_vs_null=float((1 + np.sum(c >= np.nanmedian(g))) / (len(c) + 1)))
    for q in ('raw', 'norm'):
        bs, bd = (boot(acc[(k, q)], None, pid, rng) for k in ('sparse', 'dense'))
        d = bd - bs
        o[q]['ci_sparse'], o[q]['ci_dense'], o[q]['ci_gap'] = (np.nanpercentile(x, [2.5, 97.5]).tolist() for x in (bs, bd, d))
        o[q]['boot_p'] = float(min(1, 2 * (1 + np.sum(~(d > 0))) / (len(d) + 1)))
    # what drives the raw population mean: units ranked by |C(0)|
    for k in ('sparse', 'dense'):
        M = np.array(list(acc[(k, 'raw')].values()))
        M = M[np.argsort(-np.abs(M[:, K]))]
        n5 = int(np.ceil(.05 * len(M)))
        o[f'drive_{k}'] = dict(n_units=len(M), top5pct_share=float(M[:n5, K].sum() / M[:, K].sum()),
                               no_top1=hwhm(M[1:].sum(0)), no_top5pct=hwhm(M[n5:].sum(0)), no_top10pct=hwhm(M[2 * n5:].sum(0)))
        o[f'profile_{k}'] = (M.sum(0) / M[:, K].sum()).tolist()
    return o


def show(tag, s, o):
    print(tag, s, 'pairs', o['n_pairs'])
    print('   drive', {k: {a: round(b, 2) for a, b in o[f'drive_{k}'].items()} for k in ('sparse', 'dense')})
    for q in ('raw', 'norm', 'per_unit', 'r', 'pos'):
        x = o[q]
        print('   %-8s sparse %.2f dense %.2f dense2 %.2f gap %.2f null %.2f p_null %.3f' % (
            q, x['sparse'], x['dense'], x['calib'], x['gap'], np.nanmedian(x['null_gaps']), x['p_vs_null']),
            ('CI sp %s dn %s gap %s bootp %.3f' % (*(np.round(x[c], 1) for c in ('ci_sparse', 'ci_dense', 'ci_gap')), x['boot_p'])) if 'ci_gap' in x else '', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('spikes'), ap.add_argument('seq', nargs='?')
    ap.add_argument('--groups'), ap.add_argument('--nm', type=int, default=100), ap.add_argument('--nb', type=int, default=30)
    ap.add_argument('--drop', type=int, nargs='*', default=[])
    ap.add_argument('--out', default='journals/figs/seq_detect/heldout_width/heldout_popac.json')
    a = ap.parse_args()
    D = H.load(a.spikes)
    if a.groups:
        z = np.load(a.groups, allow_pickle=True)
        groups, p_odd = z['group'].astype(str), None
        D['pid'] = np.arange(len(D['uuid']))
    else:
        z = np.load(a.seq)
        t6, pp = list(z['types']), z['p']
        p_odd = {s: pp[:, t6.index(f), 1] for s, f in (('LLL', 'stimLbLcL'), ('RRR', 'stimRbRcR'))}
        raw = np.load(ST.STACK, allow_pickle=True).flat[0]
        lab = dict(zip(np.asarray(raw['uuids']).astype(str), raw['rm_labels']))
        dn = [c for c in ST.DENSE if c not in a.drop]
        groups = np.array(['sparse' if lab.get(u, -1) in ST.SPARSE else 'dense' if lab.get(u, -1) in dn else 'other'
                           for u in D['uuid']])
    uni = {g: np.flatnonzero(groups == g) for g in ('sparse', 'dense')}
    P = {s: {g: W.select(D, s, uni[g], None if p_odd is None else p_odd[s], 500) for g in uni} for s in H.TYPES}

    def sets(D, P, g):
        o = {}
        for s in W.SETS:
            ok = P[s][g] if s != 'LLL+RRR' else P['LLL'][g] | P['RRR'][g]
            o[s] = late(D, s, uni[g][ok])
        return o
    Sp, De = sets(D, P, 'sparse'), sets(D, P, 'dense')
    res = {'A': {}, 'B': {}}
    for k, s in enumerate(W.SETS):
        acc = {}
        reps = [one(D, s, Sp[s], De[s], [11, k, m], acc) for m in range(a.nm)]
        res['A'][s] = summarise(reps, acc, D['pid'])
        show('A', s, res['A'][s])
    nt = D['ntr'][:, :2].sum(1)
    cnt = sum(np.diff(D[s]['off']) for s in H.TYPES)
    su = Sp['LLL+RRR'][0]
    rates = cnt[su] / nt[su]
    print('target rates (Hz) quartiles', np.percentile(rates / .15, [25, 50, 75]).round(2))
    acc, reps, npass, rd = {s: {} for s in W.SETS}, {s: [] for s in W.SETS}, [], []
    for m in range(a.nb):
        g = np.random.default_rng([22, m])
        D2 = thin_all(D, uni['dense'], rates, g)
        P2 = {s: {'dense': W.select(D2, s, uni['dense'], None, 500)} for s in H.TYPES}
        De2 = sets(D2, P2, 'dense')
        npass.append([len(De2[s][0]) for s in W.SETS])
        c2 = sum(np.diff(D2[s]['off']) for s in H.TYPES)
        rd.append(np.median((c2 / nt / .15)[De2['LLL+RRR'][0]]))
        for k, s in enumerate(W.SETS):
            reps[s].append(one(D2, s, Sp[s], De2[s], [33, k, m], acc[s]))
    print('B: late dense passing after thinning (LLL, RRR, union), median', np.median(npass, 0), 'of', len(uni['dense']))
    print('median rate (Hz) of late dense passing after thinning', np.median(rd))
    res['B_rate'] = float(np.median(rd))
    res['sparse_rate'] = float(np.median(rates / .15))
    for s in W.SETS:
        res['B'][s] = summarise(reps[s], acc[s], D['pid'])
        res['B'][s]['n_dense_late'] = float(np.median(np.array(npass)[:, W.SETS.index(s)]))
        show('B', s, res['B'][s])
    res['n_dense'], res['n_sparse'] = len(uni['dense']), len(uni['sparse'])
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
