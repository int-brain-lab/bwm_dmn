"""Do held-out sparse peaks tile the stimulus window [0, 150) ms beyond chance?

Quarter-split selection as seq_heldout_select.py (selection on Q0 + Q2:
pre-filter, shuffle p < .05, Q0 / Q2 peaks within 6.25 ms); peaks measured on
Q1 + Q3 (argmax over the 67 non-wrapped columns, column centre in ms).

Held-out-consistent unit (in a type): passes the selection in that type and
its Q1 + Q3 peak lies within 6.25 ms of its Q0 + Q2 peak. Binned by its
Q1 + Q3 peak into six 25 ms bins.

Chance worlds k = 0 .. K-1: seq_detect's shuffle draw k used as data (shifts
regenerated with seq_detect's seeds, odd shifts, indexed by stimulus-list
position, one shift per trial for all quarters). The shuffle step uses p_k =
draw k against the other 1,999 draws (k = 0 is seq_detect's p0), from the
odd-trial null maxima recomputed here for every pre-filtered sparse unit.
Agreement and the held-out peak use the draw-k-shifted spikes. k = 0
reproduces seq_heldout_select's 'chance'.

Tiling statistic (per type, and in each unit's best type = passing type with
the smallest selection p; for chance draw k, p_k): coverage C = the number
of the six 25 ms bins in which real held-out-consistent units outnumber
chance, bin p = (1 + #{k: n_k >= n_real}) / (K + 1) < .05. C = 6 means every
bin holds more consistent units than chance (an intersection-union test:
the largest bin p is the p for "all six bins"). Null and calibration: each
chance draw's C_k against the other draws. Real and chance counts come from
the same pool of 11,778 sparse units, so no count matching is needed; the
rate version (per passing unit) is reported as a check.

Output: journals/figs/seq_detect/heldout_select/heldout_tiling_cache.npz,
heldout_tiling.{json,png}

    python seq_heldout_tiling.py SPIKES SEQ_DETECT_NPZ [--draws K]   # build cache (~5 min for K = 200)
    python seq_heldout_tiling.py --report
"""
import argparse
import time
from pathlib import Path

import numpy as np

from seq_heldout_select import NF, NW, OUT, SHORT, T, colsum, draw0_shifts

N_DRAWS = 2000
GR = ('sparse', 'dense')


def qcols(cell, q, fb, units, n_c):
    """(len(units), 4, 72) quarter column sums."""
    pos = np.full(n_c, -1)
    pos[units] = np.arange(len(units))
    m = pos[cell] >= 0
    S = np.bincount((pos[cell[m]] * 4 + q[m]) * NF + fb[m], minlength=len(units) * 4 * NF)
    return colsum(S.reshape(len(units), 4, NF))


def peaks(C):
    """(..., 72) -> peak (ms), and whether the max is shared by columns > 12.5 ms apart."""
    X = C[..., NW]
    mx = X.max(-1, keepdims=True)
    tie = X == mx
    first = tie.argmax(-1)
    last = X.shape[-1] - 1 - tie[..., ::-1].argmax(-1)
    return T[first], (T[last] - T[first]) > 12.5


def null_max(t, c, f, nloc, sh, dc=50):
    """(2000, nloc) max over columns of trial-summed shifted counts."""
    M = np.zeros((sh.shape[0], nloc), np.int32)
    for a in range(0, sh.shape[0], dc):
        b = min(sh.shape[0], a + dc)
        g = ((np.arange(b - a)[:, None] * nloc + c[None]) * NF + (f[None] + sh[a:b][:, t]) % NF)
        H = np.bincount(g.ravel(), minlength=(b - a) * nloc * NF).reshape(b - a, nloc, NF)
        M[a:b] = colsum(H).max(-1)
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('spikes', type=Path, nargs='?')
    ap.add_argument('seq', type=Path, nargs='?')
    ap.add_argument('--draws', type=int, default=200)
    ap.add_argument('--report', action='store_true')
    a = ap.parse_args()
    if a.report:
        return report()
    K = a.draws
    z = np.load(a.spikes)
    sd = np.load(a.seq)
    hs = np.load(OUT / 'heldout_select.npz')
    uuid = z['uuid'].astype(str)
    assert np.array_equal(hs['uuid'], uuid) and np.array_equal(sd['uuid'].astype(str), uuid)
    n_c = len(uuid)
    grp = hs['group']
    pids = z['pids'].astype(str)
    ins = np.searchsorted(pids, z['cell_pid'].astype(str))
    units = np.flatnonzero(np.isin(grp, GR))
    sp_units = np.flatnonzero(grp == 'sparse')
    out = dict(uuid=uuid[units], group=grp[units], K=K)
    checks = {}
    for ti, s in enumerate(SHORT):
        t0 = time.time()
        cell, trial, fb = z[f'{s}_cell'], z[f'{s}_trial'].astype(np.int64), z[f'{s}_fb'].astype(np.int64)
        ntr = z['ntr'][:, ti].astype(int)
        off = z[f'{s}_tsess_off'].astype(np.int64)
        keep = np.isin(cell, units)
        cell, trial, fb = cell[keep], trial[keep], fb[keep]
        q = trial % 4
        # real: quarter peaks, pre-filter, pass
        C = qcols(cell, q, fb, units, n_c)
        pk_sel, tie_sel = peaks(C[:, 0] + C[:, 2])
        pk_ho, tie_ho = peaks(C[:, 1] + C[:, 3])
        pk0, _ = peaks(C[:, 0])
        pk2, _ = peaks(C[:, 2])
        odd = q % 2 == 0
        key = np.unique(cell[odd].astype(np.int64) * 100000 + trial[odd])
        a_odd = np.bincount(key // 100000, minlength=n_c)[units]
        a0 = np.bincount(np.unique(cell[q == 0].astype(np.int64) * 100000 + trial[q == 0]) // 100000, minlength=n_c)[units]
        a2 = np.bincount(np.unique(cell[q == 2].astype(np.int64) * 100000 + trial[q == 2]) // 100000, minlength=n_c)[units]
        n_odd = (ntr[units] + 1) // 2
        pre = (a_odd >= np.maximum(0.1 * n_odd, 3)) & (n_odd > 0)
        agr = (a0 > 0) & (a2 > 0) & (np.abs(pk0 - pk2) <= 6.25)
        passed = pre & (sd['p'][units, ti, 1] < .05) & agr
        checks[f'{s}_real_pass_equal'] = bool(np.array_equal(passed, hs['passed'][units, ti]))
        act_ho = (C[:, 1] + C[:, 3]).sum(1) > 0
        out.update({f'{s}_pre': pre, f'{s}_passed': passed, f'{s}_pk_sel': pk_sel, f'{s}_pk_ho': pk_ho,
                    f'{s}_tie_sel': tie_sel, f'{s}_tie_ho': tie_ho, f'{s}_act_ho': act_ho,
                    f'{s}_a0': a0, f'{s}_a2': a2, f'{s}_p': sd['p'][units, ti, 1]})

        # chance: pre-filtered sparse units, null maxima on odd trials, K draws as data
        cu = units[pre & (grp[units] == 'sparse')]                # global unit ids
        cpos = np.full(n_c, -1)
        cpos[cu] = np.arange(len(cu))
        m = cpos[cell] >= 0
        cc, ct, cf, cq = cpos[cell[m]], trial[m], fb[m], q[m]
        ci = ins[cell[m]]
        SH = np.zeros((K, off[-1]), np.int64)                       # draw k shift of every trial (flat)
        Mfull = np.zeros((N_DRAWS, len(cu)), np.int32)
        for k_, p_ in enumerate(pids):
            n = off[k_ + 1] - off[k_]
            if n == 0:
                continue
            sh = draw0_shifts(p_, ti, n)
            SH[:, off[k_]:off[k_ + 1]] = sh[:K]
            mi = (ci == k_) & (cq % 2 == 0)
            loc = np.unique(cc[mi])
            if len(loc) == 0:
                continue
            lpos = np.searchsorted(loc, cc[mi])
            Mfull[:, loc] = null_max(ct[mi], lpos, cf[mi], len(loc), sh)
        # p_k = (1 + #{j != k: M_j >= M_k}) / N_DRAWS
        Ms = np.sort(Mfull, 0)
        n_ge = N_DRAWS - np.stack([np.searchsorted(Ms[:, i], Mfull[:K, i], 'left') for i in range(len(cu))], 1)
        pk_ = n_ge / N_DRAWS                                        # includes self: 1 + others
        checks[f'{s}_p0_maxdiff'] = float(np.abs(pk_[0] - sd['p0'][cu, ti, 1]).max()) if len(cu) else 0.0
        gidx = off[ci] + ct
        ch_pass = np.zeros((K, len(cu)), bool)
        ch_sel = np.zeros((K, len(cu)))
        ch_ho = np.zeros((K, len(cu)))
        ch_tsel = np.zeros((K, len(cu)), bool)
        ch_tho = np.zeros((K, len(cu)), bool)
        ch_act = np.zeros((K, len(cu)), bool)
        loc_a0, loc_a2 = a0[np.searchsorted(units, cu)], a2[np.searchsorted(units, cu)]
        for k in range(K):
            f_k = (cf + SH[k, gidx]) % NF
            S = np.bincount((cc * 4 + cq) * NF + f_k, minlength=len(cu) * 4 * NF)
            Ck = colsum(S.reshape(len(cu), 4, NF))
            q0, _ = peaks(Ck[:, 0])
            q2, _ = peaks(Ck[:, 2])
            ch_pass[k] = (pk_[k] < .05) & (loc_a0 > 0) & (loc_a2 > 0) & (np.abs(q0 - q2) <= 6.25)
            ch_sel[k], ch_tsel[k] = peaks(Ck[:, 0] + Ck[:, 2])
            ch_ho[k], ch_tho[k] = peaks(Ck[:, 1] + Ck[:, 3])
            ch_act[k] = (Ck[:, 1] + Ck[:, 3]).sum(1) > 0
        ref = np.zeros(n_c, bool)
        ref[cu] = ch_pass[0]
        checks[f'{s}_chance0_equal'] = bool(np.array_equal(ref[sp_units], hs['chance'][sp_units, ti]))
        out.update({f'{s}_cu': np.searchsorted(units, cu), f'{s}_ch_pass': ch_pass, f'{s}_ch_p': pk_.astype(np.float32),
                    f'{s}_ch_sel': ch_sel.astype(np.float32), f'{s}_ch_ho': ch_ho.astype(np.float32),
                    f'{s}_ch_tsel': ch_tsel, f'{s}_ch_tho': ch_tho, f'{s}_ch_act': ch_act})
        print(s, f'{time.time() - t0:.0f}s', {k_: v for k_, v in checks.items() if k_.startswith(s)},
              'pass real', int(passed[grp[units] == 'sparse'].sum()), 'chance mean', ch_pass.sum(1).mean(), flush=True)
    np.savez_compressed(OUT / 'heldout_tiling_cache.npz', **out, checks=np.array(str(checks)))
    print(checks)


EDGES = np.arange(0, 151, 25)
NB = len(EDGES) - 1


def load_sets():
    """Per set (type or 'best'): real sparse / dense and K chance draws, as dicts of
    (n,) or (K, n) arrays over the same local unit index."""
    c = np.load(OUT / 'heldout_tiling_cache.npz')
    K = int(c['K'])
    grp = c['group']
    n = len(grp)
    R = {k: np.zeros((n, 6), dt) for k, dt in (('pass', bool), ('ho', float), ('sel', float), ('act', bool),
                                                ('tie', bool), ('p', float))}
    CH = {k: np.zeros((K, n, 6), dt) for k, dt in (('pass', bool), ('ho', float), ('sel', float), ('act', bool),
                                                   ('tie', bool), ('p', float))}
    for ti, s in enumerate(SHORT):
        R['pass'][:, ti] = c[f'{s}_passed']
        R['ho'][:, ti], R['sel'][:, ti], R['act'][:, ti] = c[f'{s}_pk_ho'], c[f'{s}_pk_sel'], c[f'{s}_act_ho']
        R['tie'][:, ti] = c[f'{s}_tie_ho'] | c[f'{s}_tie_sel']
        R['p'][:, ti] = c[f'{s}_p']
        cu = c[f'{s}_cu']
        CH['pass'][:, cu, ti] = c[f'{s}_ch_pass']
        CH['ho'][:, cu, ti], CH['sel'][:, cu, ti] = c[f'{s}_ch_ho'], c[f'{s}_ch_sel']
        CH['act'][:, cu, ti] = c[f'{s}_ch_act']
        CH['tie'][:, cu, ti] = c[f'{s}_ch_tho'] | c[f'{s}_ch_tsel']
        CH['p'][:, cu, ti] = c[f'{s}_ch_p']

    def pick(D, ti):
        if ti is not None:
            return {k: v[..., ti] for k, v in D.items()}
        P = np.where(D['pass'], D['p'], np.inf)
        b = P.argmin(-1)[..., None]
        out = {k: np.take_along_axis(v, b, -1)[..., 0] for k, v in D.items()}
        out['pass'] = D['pass'].any(-1)
        return out
    sets = {}
    for name, ti in [(s, i) for i, s in enumerate(SHORT)] + [('best', None)]:
        r, ch = pick(R, ti), pick(CH, ti)
        sets[name] = dict(sparse={k: v[grp == 'sparse'] for k, v in r.items()},
                          dense={k: v[grp == 'dense'] for k, v in r.items()},
                          chance={k: v[:, grp == 'sparse'] for k, v in ch.items()})
    return sets, K


def consistent(d, excl_tie=False):
    m = d['pass'] & d['act'] & (np.abs(d['ho'] - d['sel']) <= 6.25)
    if excl_tie:
        m &= ~d['tie']
    return m


def hist(d, mask):
    """Counts per 25 ms bin of the Q1 + Q3 peak of the masked units; works on (n,) or (K, n)."""
    b = np.clip(np.searchsorted(EDGES, d['ho'], 'right') - 1, 0, NB - 1)
    return np.stack([(mask & (b == i)).sum(-1) for i in range(NB)], -1)


def bin_p(nr, nk):
    """One-sided per-bin p of real counts nr (NB,) against chance counts nk (K, NB)."""
    return (1 + (nk >= nr[None]).sum(0)) / (len(nk) + 1)


def coverage(nr, nk):
    """C, max bin p, and C_k of every chance draw against the other draws (calibration)."""
    K = len(nk)
    pb = bin_p(nr, nk)
    pk = np.stack([(1 + (np.delete(nk, k, 0) >= nk[k][None]).sum(0)) / K for k in range(K)])
    return dict(C=int((pb < .05).sum()), p_all=float(pb.max()), bins_p=pb.tolist(),
                Ck=(pk < .05).sum(1), calib_bin_frac_p05=float((pk < .05).mean()),
                calib_frac_C6=float(((pk < .05).sum(1) == NB).mean()))


EDGE = (T[0], T[-1])


def report():
    import json
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from seq_detect_stages import COL
    sets, K = load_sets()
    res = {}
    for name, S in sets.items():
        sp, ch, de = S['sparse'], S['chance'], S['dense']
        o = dict(n_pass_real=int(sp['pass'].sum()), n_pass_chance_mean=float(ch['pass'].sum(1).mean()),
                 n_pass_chance_draw0=int(ch['pass'][0].sum()), dense_pass=int(de['pass'].sum()))

        def edge(d):
            return np.isin(d['ho'], EDGE) | np.isin(d['sel'], EDGE)
        variants = (('main', lambda d: consistent(d)),
                    ('no_distant_ties', lambda d: consistent(d, True)),
                    ('no_edge_columns', lambda d: consistent(d) & ~edge(d)))
        for tag, f in variants:
            mr, mk = f(sp), f(ch)
            nr, nk = hist(sp, mr), hist(ch, mk)
            cv = coverage(nr, nk)
            o[tag] = dict(n_cons_real=int(mr.sum()), n_cons_chance_mean=float(mk.sum(1).mean()),
                          bins_real=nr.tolist(), bins_chance_mean=nk.mean(0).round(2).tolist(),
                          bins_chance_95=np.percentile(nk, 95, 0).tolist(),
                          excess=(nr - nk.mean(0)).round(1).tolist(),
                          **{k: v for k, v in cv.items() if k != 'Ck'},
                          p_C=float((1 + (cv['Ck'] >= cv['C']).sum()) / (K + 1)))
            if tag == 'main':
                o['_nr'], o['_nk'], o['_Ck'] = nr, nk, cv['Ck']
        # rate version (matched counts): consistent units per passing unit, per bin
        mr, mk = consistent(sp), consistent(ch)
        rr = hist(sp, mr) / max(o['n_pass_real'], 1)
        rk = hist(ch, mk) / np.maximum(ch['pass'].sum(1), 1)[:, None]
        pr = bin_p(rr, rk)
        o['rate'] = dict(real=rr.round(4).tolist(), chance_mean=rk.mean(0).round(4).tolist(),
                         bins_p=pr.tolist(), C=int((pr < .05).sum()))
        # artifacts among consistent units
        o['first_col_cons'] = dict(real=int((mr & (sp['ho'] == T[0])).sum()),
                                   chance_mean=float((mk & (ch['ho'] == T[0])).sum(1).mean()))
        o['last_col_cons'] = dict(real=int((mr & (sp['ho'] == T[-1])).sum()),
                                  chance_mean=float((mk & (ch['ho'] == T[-1])).sum(1).mean()))
        o['distant_tie_cons'] = dict(real=int((mr & sp['tie']).sum()), chance_mean=float((mk & ch['tie']).sum(1).mean()))
        o['_pass_r'] = hist(sp, sp['pass'] & sp['act'])
        o['_pass_k'] = hist(ch, ch['pass'] & ch['act'])
        o['_dense_pass'] = hist(de, de['pass'] & de['act'])
        o['_dense_cons'] = hist(de, consistent(de))
        o['dense_cons_bins'] = o['_dense_cons'].tolist()
        o['late_share_cons'] = dict(real=float(o['_nr'][-1] / max(o['_nr'].sum(), 1)),
                                    chance=float(o['_nk'][:, -1].sum() / max(o['_nk'].sum(), 1)),
                                    dense=float(o['_dense_cons'][-1] / max(o['_dense_cons'].sum(), 1)))
        res[name] = o
        m_ = o['main']
        print(f"{name}: pass {o['n_pass_real']} / {o['n_pass_chance_mean']:.1f}; cons {m_['n_cons_real']} / "
              f"{m_['n_cons_chance_mean']:.1f}; bins {m_['bins_real']} vs {m_['bins_chance_mean']}; C {m_['C']} "
              f"(p_all {m_['p_all']:.3f}, calib bin {m_['calib_bin_frac_p05']:.3f}, C6 {m_['calib_frac_C6']:.3f}); "
              f"no ties C {o['no_distant_ties']['C']}, no edge C {o['no_edge_columns']['C']}, rate C {o['rate']['C']}",
              flush=True)
    json.dump({n: {k: v for k, v in o.items() if not k.startswith('_')} for n, o in res.items()},
              open(OUT / 'heldout_tiling.json', 'w'), indent=1)

    def pfmt(p):
        return '≤ .005' if p <= 1 / (K + 1) + 1e-12 else '= ' + f'{p:.3f}'.lstrip('0')

    # figure: rows = all passing units, held-out-consistent units, excess over chance
    names = SHORT + ['best']
    fig, ax = plt.subplots(3, 7, figsize=(15.5, 7.6))
    x = EDGES[:-1] + 12.5
    for j, name in enumerate(names):
        o = res[name]
        for i, (r_, k_, d_, lab) in enumerate(((o['_pass_r'], o['_pass_k'], o['_dense_pass'], 'all passing units'),
                                               (o['_nr'], o['_nk'], o['_dense_cons'], 'held-out-consistent'))):
            A = ax[i, j]
            A.bar(x, r_, 23, color=COL['sparse'], alpha=0.6, label='sparse, real')
            lo, hi = np.percentile(k_, [2.5, 97.5], 0)
            A.fill_between(np.r_[0, x, 150], np.r_[lo[0], lo, lo[-1]], np.r_[hi[0], hi, hi[-1]], step='mid',
                           color='k', alpha=0.15, lw=0, zorder=3, label='sparse, chance 95% band')
            A.step(np.r_[0, x, 150], np.r_[k_.mean(0)[0], k_.mean(0), k_.mean(0)[-1]], where='mid', color='k', lw=1.2,
                   label='sparse, chance mean', zorder=4)
            if d_.sum():
                A.step(np.r_[0, x, 150], np.r_[d_[0], d_, d_[-1]] / d_.sum() * r_.sum(), where='mid',
                       color=COL['dense'], lw=1.2, ls='--', label='dense, real (scaled to sparse total)', zorder=4)
            A.set_xticks(EDGES[::2], [])
            A.set_xlim(0, 150)
            A.spines[['top', 'right']].set_visible(False)
            if j == 0:
                A.set_ylabel(f'{lab}\n(units per 25 ms bin)', fontsize=8)
            if i == 0:
                A.set_title(f'{name}\npassing: real {o["n_pass_real"]}, chance {o["n_pass_chance_mean"]:.0f}', fontsize=8)
            else:
                A.text(0.98, 0.97, f'real {o["main"]["n_cons_real"]}\nchance {o["main"]["n_cons_chance_mean"]:.1f}',
                       transform=A.transAxes, fontsize=7, va='top', ha='right')
        A = ax[2, j]
        nr, nk = o['_nr'], o['_nk']
        ex = nr - nk.mean(0)
        lo, hi = np.percentile(nk - nk.mean(0), [2.5, 97.5], 0)
        pb = np.array(o['main']['bins_p'])
        A.bar(x, ex, 23, color=np.where(pb < .05, COL['sparse'], '#bbbbbb'), alpha=0.8)
        A.fill_between(np.r_[0, x, 150], np.r_[lo[0], lo, lo[-1]], np.r_[hi[0], hi, hi[-1]], step='mid',
                       color='k', alpha=0.2, lw=0, zorder=3)
        A.axhline(0, color='k', lw=0.6)
        A.set_xticks(EDGES[::2], EDGES[::2])
        A.set_xlim(0, 150)
        A.set_xlabel('Q1 + Q3 peak (ms)', fontsize=8)
        A.set_title(f'C = {o["main"]["C"]} of 6 bins; all bins p {pfmt(o["main"]["p_all"])}', fontsize=8)
        A.spines[['top', 'right']].set_visible(False)
    ax[2, 0].set_ylabel('consistent units:\nreal − chance mean', fontsize=8)
    h, l_ = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, fontsize=8, ncol=4, loc='lower center')
    fig.suptitle('Held-out peak times of sparse units selected on Q0 + Q2 (Q1 + Q3 peak, 25 ms bins). '
                 'Consistent: Q1 + Q3 peak within 6.25 ms of the Q0 + Q2 peak.\n'
                 f'Chance: {K} shuffle draws used as data, through the same selection. Bottom: coloured bins exceed '
                 'chance at p < .05; grey band = 95% range of a chance draw', fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(OUT / 'heldout_tiling.png', dpi=140)

if __name__ == '__main__':
    main()
