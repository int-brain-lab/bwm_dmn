"""Held-out measures of the summary figure panels a, c, e/f and g, on the
quarter-split set (seq_heldout_select.py), for real passing units and, as a
control, for chance-passing units.

Real: units passing the Q0 + Q2 selection in a type; every measure on the
real spikes of the measurement half (Q1 + Q3), or Q0 + Q2 only to sort.
Chance: units passing the same selection on seq_detect's shuffle draw 0
(seq_heldout_select 'chance'); every measure on the same draw-0-shifted
spikes, i.e. the panel as it would look with no stimulus locking. Each
trial keeps one shift (seq_detect's draw-0 odd shifts, indexed by its
position in the stimulus list), for all quarters; movement-aligned spikes
of a trial get the shift of the same session trial.

a  per type: units passing in that type; Q1 + Q3 stimulus PETH (Hz,
   67 columns), min-max scaled, sorted by the Q0 + Q2 peak; r = Pearson
   correlation over units of Q0 + Q2 peak vs Q1 + Q3 peak.
c  as a, movement-aligned ([-150, 0) ms), same units and order; r = Q1 vs
   Q3 movement peak (both measurement quarters).
e/f Beryl / Cosmos region of the units passing in >= 1 type (Cosmos shares).
g  best type (passing type with the smallest selection p; for chance, p0):
   Q1 vs Q3 peak r over units, against peaks re-paired within Beryl region
   (seq_detect_oddeven_hierarchy.test).

Output: journals/figs/seq_detect/heldout_select/heldout_panels.{npz,json},
heldout_panels_ac.png, heldout_panels_fg.png

    python seq_heldout_panels.py SPIKES SEQ_DETECT_NPZ
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import seq_detect_oddeven_hierarchy as HI
from seq_detect_stages import COL
from seq_detect_oddeven_summary_stats import load
from seq_heldout_select import NF, NW, OUT, SHORT, T, colsum, draw0_shifts

GR = ('sparse', 'dense')
KIND = ('real', 'chance')
COSMOS = ['Isocortex', 'HPF', 'OLF', 'CTXsp', 'CNU', 'TH', 'HY', 'MB', 'HB', 'CB']


def quarter_cols(cell, q, fb, units, n_c):
    """(len(units), 4, 72) column sums per quarter for the given cells."""
    pos = np.full(n_c, -1)
    pos[units] = np.arange(len(units))
    m = pos[cell] >= 0
    S = np.bincount((pos[cell[m]] * 4 + q[m]) * NF + fb[m], minlength=len(units) * 4 * NF)
    return colsum(S.reshape(len(units), 4, NF))


def n_quarter(ntr):
    return np.stack([(ntr - k + 3) // 4 for k in range(4)], -1)   # trials in quarter k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('spikes', type=Path)
    ap.add_argument('seq', type=Path)
    a = ap.parse_args()
    z = np.load(a.spikes)
    sd = np.load(a.seq)
    hs = np.load(OUT / 'heldout_select.npz')
    L = load()
    uuid = z['uuid'].astype(str)
    assert np.array_equal(hs['uuid'], uuid) and np.array_equal(L['z6']['uuid'].astype(str), uuid)
    n_c = len(uuid)
    grp = hs['group']
    SEL = {'real': hs['passed'], 'chance': hs['chance']}
    units = np.flatnonzero((SEL['real'] | SEL['chance']).any(1) & np.isin(grp, GR))
    pid = z['cell_pid'].astype(str)
    pids = np.array(z['pids'].astype(str))
    ins = np.searchsorted(pids, pid)

    # per type, alignment and kind: (units, 4, 72) quarter column sums
    Q = {}
    for ti, s in enumerate(SHORT):
        ntr = z['ntr'][:, ti].astype(int)
        cell, trial, fb = z[f'{s}_cell'], z[f'{s}_trial'].astype(np.int64), z[f'{s}_fb'].astype(np.int64)
        sh_s = np.empty_like(fb)
        mcell, mtrial, mfb = z[f'mv_{s}_cell'], z[f'mv_{s}_trial'].astype(np.int64), z[f'mv_{s}_fb'].astype(np.int64)
        mpos = np.full(len(mfb), -1)                          # stimulus-list position of each movement spike's trial
        sh_m = np.zeros_like(mfb)
        o_s, o_m = z[f'{s}_tsess_off'], z[f'mv_{s}_tsess_off']
        ins_s, ins_m = ins[cell], ins[mcell]
        for k, p_ in enumerate(pids):
            ts, tm = z[f'{s}_tsess'][o_s[k]:o_s[k + 1]], z[f'mv_{s}_tsess'][o_m[k]:o_m[k + 1]]
            if len(ts) == 0:
                continue
            sh0 = draw0_shifts(p_, ti, len(ts))[0]
            m = ins_s == k
            sh_s[m] = (fb[m] + sh0[trial[m]]) % NF
            look = {t_: i for i, t_ in enumerate(ts)}
            mp = np.array([look.get(t_, -1) for t_ in tm])     # movement list position -> stimulus position
            m = ins_m == k
            mpos[m] = mp[mtrial[m]]
            ok = m & (mpos >= 0)
            sh_m[ok] = (mfb[ok] + sh0[mpos[ok]]) % NF
        keep = mpos >= 0
        Q[s] = dict(ntr=n_quarter(ntr[units]),
                    stim=dict(real=quarter_cols(cell, trial % 4, fb, units, n_c),
                              chance=quarter_cols(cell, trial % 4, sh_s, units, n_c)),
                    move=dict(real=quarter_cols(mcell[keep], mpos[keep] % 4, mfb[keep], units, n_c),
                              chance=quarter_cols(mcell[keep], mpos[keep] % 4, sh_m[keep], units, n_c)),
                    dropped_move_spikes=int((~keep).sum()))
        print(s, 'movement spikes without a stimulus-list trial:', Q[s]['dropped_move_spikes'], flush=True)

    def pk(C):
        return T[C[:, NW].argmax(1)]

    res = {'a': {}, 'c': {}, 'g': {}, 'ef': {}}
    R = {}                                                   # rasters for the figure
    for ti, s in enumerate(SHORT):
        for kind in KIND:
            for g in GR:
                u = np.flatnonzero(SEL[kind][units, ti] & (grp[units] == g))
                nq = Q[s]['ntr'][u]
                S_, M_ = Q[s]['stim'][kind][u], Q[s]['move'][kind][u]
                sel_pk = pk(S_[:, 0] + S_[:, 2])
                ev = (S_[:, 1] + S_[:, 3]) / np.maximum(nq[:, 1] + nq[:, 3], 1)[:, None] / 0.0125
                mev = (M_[:, 1] + M_[:, 3]) / np.maximum(nq[:, 1] + nq[:, 3], 1)[:, None] / 0.0125
                act = (S_[:, 1] + S_[:, 3]).sum(1) > 0
                r_a = float(np.corrcoef(sel_pk[act], pk(S_[:, 1] + S_[:, 3])[act])[0, 1]) if act.sum() > 2 else np.nan
                m13 = (M_[:, 1].sum(1) > 0) & (M_[:, 3].sum(1) > 0)
                r_c = float(np.corrcoef(pk(M_[:, 1])[m13], pk(M_[:, 3])[m13])[0, 1]) if m13.sum() > 2 else np.nan
                res['a'][f'{s}|{kind}|{g}'] = dict(n=int(len(u)), r=r_a, n_r=int(act.sum()))
                res['c'][f'{s}|{kind}|{g}'] = dict(n=int(len(u)), r=r_c, n_r=int(m13.sum()))
                o = np.argsort(sel_pk, kind='stable')
                R[f'a|{s}|{kind}|{g}'] = ev[o][:, NW]
                R[f'c|{s}|{kind}|{g}'] = mev[o][:, NW]

    # g: best type, Q1 vs Q3 peak, region re-pairing null
    beryl, cosmos = L['reg']['Beryl'], L['reg']['Cosmos']
    pkey = {'real': 'p', 'chance': 'p0'}
    rng = np.random.default_rng(HI.SEED)
    nulls = {}
    for kind in KIND:
        P = np.where(SEL[kind][units], sd[pkey[kind]][units, :, 1], np.inf)
        best = P.argmin(1)
        for g in GR:
            m = SEL[kind][units].any(1) & (grp[units] == g)
            iu = np.flatnonzero(m)
            q1 = np.array([Q[SHORT[best[i]]]['stim'][kind][i, 1] for i in iu])
            q3 = np.array([Q[SHORT[best[i]]]['stim'][kind][i, 3] for i in iu])
            ok = (q1.sum(1) > 0) & (q3.sum(1) > 0) & ~np.isin(beryl[units[iu]], ['root', 'void', ''])
            reg = beryl[units[iu]][ok]
            rr, cnt = np.unique(reg, return_counts=True)
            ok2 = np.isin(reg, rr[cnt >= 2])
            out, null = HI.test(pk(q1[ok][ok2]), pk(q3[ok][ok2]), reg[ok2], rng)
            out['n'] = int(ok2.sum())
            res['g'][f'{kind}|{g}'] = out
            nulls[f'{kind}|{g}'] = null
            u_all = units[iu]
            cz = cosmos[u_all]
            cz = cz[~np.isin(cz, ['root', 'void', ''])]
            res['ef'][f'{kind}|{g}'] = dict(n=int(len(cz)), share_pct={c: float(100 * (cz == c).mean()) for c in COSMOS})
            print(kind, g, 'g:', {k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()}, flush=True)

    json.dump(res, open(OUT / 'heldout_panels.json', 'w'), indent=1)
    np.savez_compressed(OUT / 'heldout_panels.npz', **{k: v.astype(np.float32) for k, v in R.items()},
                        **{f'null|{k}': v for k, v in nulls.items()})

    # figure 1: rasters a and c; rows sparse real, sparse chance, dense real, dense chance
    rows = [(g, kind) for g in GR for kind in KIND]
    for panel, t0, xl in (('a', 0, 'time from stimulus (ms)'), ('c', -150, 'time from first movement (ms)')):
        fig, ax = plt.subplots(4, 6, figsize=(11, 9.5))
        for i, (g, kind) in enumerate(rows):
            for j, s in enumerate(SHORT):
                X = R[f'{panel}|{s}|{kind}|{g}']
                A_ = ax[i, j]
                if len(X):
                    lo, hi = X.min(1, keepdims=True), X.max(1, keepdims=True)
                    A_.imshow((X - lo) / np.where(hi > lo, hi - lo, 1), aspect='auto', cmap='Greys',
                              interpolation='none', vmin=0, vmax=1, extent=(t0, t0 + 150, len(X), 0))
                d = res[panel][f'{s}|{kind}|{g}']
                A_.text(0.03, 0.03, f'{d["n"]}\nr = {d["r"]:.2f}', transform=A_.transAxes, fontsize=7,
                        color=COL[g], bbox=dict(fc='w', ec='none', pad=0.5, alpha=0.85))
                A_.set_yticks([])
                A_.set_xticks([t0, t0 + 150] if i == 3 else [])
                if i == 0:
                    A_.set_title(s)
                if j == 0:
                    A_.set_ylabel(f'{g}\n{kind}', color=COL[g], fontsize=9)
        fig.suptitle(f'panel {panel}, held out: Q1 + Q3 PETH sorted by Q0 + Q2 peak; {xl}; '
                     f'r = {"Q0+Q2 vs Q1+Q3 stimulus peak" if panel == "a" else "Q1 vs Q3 movement peak"}\n'
                     'chance rows: units passing on shuffle draw 0, shown on the same shuffled spikes', fontsize=9)
        fig.tight_layout()
        fig.savefig(OUT / f'heldout_panels_{panel}.png', dpi=120)
        plt.close(fig)

    # figure 2: g and Cosmos shares
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw=dict(width_ratios=[1.4, 1]))
    y = np.arange(len(COSMOS))
    for k, (kind, g) in enumerate([(kd, g) for g in GR for kd in KIND]):
        v = [res['ef'][f'{kind}|{g}']['share_pct'][c] for c in COSMOS]
        ax[0].barh(y + (k - 1.5) * 0.2, v, 0.19, color=COL[g], alpha=1 if kind == 'real' else 0.4,
                   label=f'{g} {kind} (n = {res["ef"][f"{kind}|{g}"]["n"]})')
    ax[0].set_yticks(y, COSMOS)
    ax[0].invert_yaxis()
    ax[0].set_xlabel('% of passing units')
    ax[0].legend(frameon=False, fontsize=7)
    ax[0].set_title('e/f: Cosmos region, real vs chance-passing units', fontsize=9)
    for k, (kind, g) in enumerate([(kd, g) for g in GR for kd in KIND]):
        o = res['g'][f'{kind}|{g}']
        ax[1].hist(nulls[f'{kind}|{g}'], bins=np.arange(-0.4, 1.0, 0.02), color=COL[g], alpha=0.35, lw=0)
        ax[1].axvline(o['r'], color=COL[g], lw=1.6, ls='-' if kind == 'real' else ':')
        ax[1].text(0.02, 0.95 - 0.09 * k, f'{g} {kind}: r = {o["r"]:.2f} (null {o["r_null_mean"]:.2f}), '
                   f'p {HI.fmt_p(o["p"])}, n = {o["n"]}', transform=ax[1].transAxes, fontsize=6.5, color=COL[g])
    ax[1].set_xlabel('Q1 vs Q3 peak r (best type)')
    ax[1].set_yticks([])
    ax[1].set_title('g: real (solid) / chance (dotted) vs re-paired within region', fontsize=9)
    for a_ in ax:
        a_.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / 'heldout_panels_fg.png', dpi=150)
    print(json.dumps({k: v for k, v in res.items() if k in ('a', 'c')}, indent=0)[:3000])


if __name__ == '__main__':
    main()
