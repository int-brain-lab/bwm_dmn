"""New statistics for the sparse vs dense summary figure (union of the six
types; units passing the +-6.25 ms test aligned to stimulus in >= 1 type:
pre-filter + p < .05 + odd/even peaks within 6.25 ms, all trials).

Best type: for each unit, the type it passes in with the smallest p
(all trials); its curves and peaks below come from that type.
1 move_peak_r   Movement-aligned odd vs even peak in the unit's best type
                (per-type move run seq_detect_move, [-150, 0) ms before
                first movement; peaks as oe_peaks, non-wrapped columns).
                r = Pearson r over units. Neither half was used to select on
                movement.
2 move_locked   % of units that also pass the same test aligned to movement
                in >= 1 type (per-type move run, seq_detect_move).
Both are compared at matched firing rate: units binned by log10 rate (0.1;
rate = stack 'fr' / 12.5 ms, Figure 5's rate), equal numbers of sparse and
dense units drawn per bin; 200 draws. p (draw 0): sparse / dense labels
shuffled within rate bins on the matched set, 2,000 shuffles, two-sided.
Calibration: 200 shuffles tested as data against the others.

3 cosmos        Share of the passing units of each group in each Cosmos region
                (root/void dropped). p: sparse / dense labels shuffled among
                the passing units of both groups, 5,000 shuffles, two-sided
                on the share difference; Bonferroni over the 10 regions.

    /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python seq_detect_oddeven_summary_stats.py
"""
import json
from collections import Counter

import numpy as np
from iblatlas.regions import BrainRegions

import seq_detect_step2 as S2
import seq_detect_stages as ST
from seq_detect_oddeven_stages import flags, oe_peaks

OUT = S2.OUT / 'oddeven_summary'
MOVE6 = S2.DATA.parent.parent / 'seq_detect_move' / 'seq_detect.npz'
MOVEP = S2.DATA.parent.parent / 'seq_detect_pooled_move' / 'seq_detect.npz'
N_DRAW, N_SHUF, N_SHUF_C, BW, SEED = 200, 2000, 5000, 0.1, 0


def load():
    z6 = dict(np.load(S2.DATA))
    m6 = dict(np.load(MOVE6))
    zp = dict(np.load(S2.DATA_POOLED)) if S2.DATA_POOLED.exists() else None
    mp = dict(np.load(MOVEP)) if MOVEP.exists() else None
    assert list(m6['types']) == list(z6['types'])
    for z in [z for z in (zp, m6, mp) if z is not None]:
        assert (z['uuid'] == z6['uuid']).all()
    assert str(m6['align']) == 'move' and (mp is None or str(mp['align']) == 'move')
    raw = np.load(ST.STACK, allow_pickle=True).flat[0]
    pos = {u: i for i, u in enumerate(np.asarray(raw['uuids']).astype(str))}
    row = np.array([pos.get(u, -1) for u in z6['uuid'].astype(str)])
    ok = row >= 0
    lab = np.full(len(row), -1)
    lab[ok] = raw['rm_labels'][row[ok]]
    ids = np.zeros(len(row), int)
    ids[ok] = np.asarray(raw['ids'])[row[ok]]
    br = BrainRegions()
    reg = {m: np.array(br.id2acronym(ids, mapping=m)).astype(str) for m in ('Beryl', 'Cosmos')}
    lfr = np.full(len(row), np.nan)
    lfr[ok] = np.log10(np.maximum(np.asarray(raw['fr'], float)[row[ok]] / 0.0125, 1e-3))
    grp = {'sparse': np.isin(lab, ST.SPARSE) & ok, 'dense': np.isin(lab, ST.DENSE) & ok}
    F6 = flags(z6)[:, :, 3]
    stim = F6.any(1)
    best = np.where(F6, z6['p'][:, :, 0], np.inf).argmin(1)     # meaningful where stim
    move = flags(m6)[:, :, 3].any(1)
    return dict(z6=z6, zp=zp, mp=mp, m6=m6, best=best, F6=F6, raw=raw, row=row, ok=ok, lab=lab, reg=reg, lfr=lfr, grp=grp,
                stim=stim, move=move)


def match(bs, bd, rng):
    S, D = [], []
    for b in np.intersect1d(bs, bd):
        i_s, i_d = np.flatnonzero(bs == b), np.flatnonzero(bd == b)
        m = min(len(i_s), len(i_d))
        S += list(rng.choice(i_s, m, replace=False))
        D += list(rng.choice(i_d, m, replace=False))
    return np.array(S, int), np.array(D, int)


def shuffle_within(bb, rng):
    idx = np.arange(len(bb))
    perm = idx.copy()
    for v in np.unique(bb):
        m = idx[bb == v]
        perm[m] = rng.permutation(m)
    return perm


def matched_test(xs, xd, bs, bd, stat, rng):
    """xs, xd: per-unit data (columns = units); stat(x) -> number. Rate-matched
    draws, then a within-bin label shuffle on draw 0."""
    vs, vd = [], []
    for d in range(N_DRAW):
        S, D = match(bs, bd, rng)
        if d == 0:
            S0, D0 = S, D
        vs.append(stat(xs[..., S])), vd.append(stat(xd[..., D]))
    X = np.concatenate([xs[..., S0], xd[..., D0]], -1)
    bb = np.concatenate([bs[S0], bd[D0]])
    n0 = len(S0)
    d0 = stat(X[..., n0:]) - stat(X[..., :n0])
    null = np.empty(N_SHUF)
    for k in range(N_SHUF):
        Xp = X[..., shuffle_within(bb, rng)]
        null[k] = stat(Xp[..., n0:]) - stat(Xp[..., :n0])
    p = float((np.sum(np.abs(null) >= abs(d0)) + 1) / (N_SHUF + 1))
    cal = float(np.mean([(np.sum(np.abs(np.delete(null, i)) >= abs(null[i])) + 1) / N_SHUF < .05
                         for i in range(200)]))
    return dict(n_matched_each=int(n0),
                matched_median={'sparse': float(np.median(vs)), 'dense': float(np.median(vd))},
                matched_95={'sparse': np.percentile(vs, [2.5, 97.5]).tolist(),
                            'dense': np.percentile(vd, [2.5, 97.5]).tolist()},
                diff_draw0=float(d0), p=p, calib_frac_p05=cal), (S0, D0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = load()
    rng = np.random.default_rng(SEED)
    t = L['m6']['starts_ms'] + 6.25 - 150
    OM = oe_peaks(L['m6'])                                 # (2, units, types)
    OEm = OM[:, np.arange(OM.shape[1]), L['best']]         # (2, units), best type
    sel = {g: np.flatnonzero(L['grp'][g] & L['stim']) for g in L['grp']}
    b = {g: np.floor(L['lfr'][sel[g]] / BW).astype(int) for g in sel}
    res = dict(n={g: int(len(sel[g])) for g in sel},
               median_rate_hz={g: float(10 ** np.median(L['lfr'][sel[g]])) for g in sel})

    # 1 movement-aligned odd vs even peak r
    q = {g: np.stack([t[OEm[0, sel[g]]], t[OEm[1, sel[g]]]]) for g in sel}
    r_of = lambda x: float(np.corrcoef(x[0], x[1])[0, 1])
    res['move_peak_r'], (S0, D0) = matched_test(q['sparse'], q['dense'], b['sparse'], b['dense'], r_of, rng)
    res['move_peak_r']['unmatched'] = {g: r_of(q[g]) for g in q}
    res['move_peak_r']['median_rate_hz_matched'] = {
        'sparse': float(10 ** np.median(L['lfr'][sel['sparse'][S0]])),
        'dense': float(10 ** np.median(L['lfr'][sel['dense'][D0]]))}
    # 2 movement-locked fraction
    ml = {g: L['move'][sel[g]].astype(float) for g in sel}
    pct = lambda x: float(100 * x.mean())
    res['move_locked'], _ = matched_test(ml['sparse'], ml['dense'], b['sparse'], b['dense'], pct, rng)
    res['move_locked']['unmatched'] = {g: pct(ml[g]) for g in ml}
    res['move_locked']['base_pct_of_group'] = {g: pct(L['move'][L['grp'][g]]) for g in L['grp']}
    # 3 Cosmos shares
    cos = L['reg']['Cosmos']
    keep = {g: sel[g][~np.isin(cos[sel[g]], ['root', 'void'])] for g in sel}
    regs = sorted(set(cos[keep['sparse']]) | set(cos[keep['dense']]))
    allc = np.concatenate([cos[keep['sparse']], cos[keep['dense']]])
    ns = len(keep['sparse'])
    share = lambda c: np.array([np.mean(c == a) for a in regs])
    d0 = share(allc[:ns]) - share(allc[ns:])
    null = np.empty((N_SHUF_C, len(regs)))
    for k in range(N_SHUF_C):
        pm = rng.permutation(allc)
        null[k] = share(pm[:ns]) - share(pm[ns:])
    p = (np.sum(np.abs(null) >= np.abs(d0), 0) + 1) / (N_SHUF_C + 1)
    glob = Counter(cos[L['ok']])
    res['cosmos'] = dict(regions=regs, n={g: int(len(keep[g])) for g in keep},
                         share_pct={g: (100 * share(cos[keep[g]])).tolist() for g in keep},
                         share_pct_all_cluster_units={g: (100 * share(cos[L['grp'][g] & ~np.isin(cos, ['root', 'void'])])).tolist()
                                                      for g in L['grp']},
                         n_stack_units=[int(glob[a]) for a in regs],
                         p=p.tolist(), p_bonf=np.minimum(p * len(regs), 1).tolist())
    json.dump(res, open(OUT / 'summary_stats.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'cosmos'}, indent=1))
    c = res['cosmos']
    print('cosmos n', c['n'])
    for i, a in enumerate(regs):
        print(f"{a:10s} sparse {c['share_pct']['sparse'][i]:5.1f}  dense {c['share_pct']['dense'][i]:5.1f}  "
              f"p_bonf {c['p_bonf'][i]:.4f}")


if __name__ == '__main__':
    main()
