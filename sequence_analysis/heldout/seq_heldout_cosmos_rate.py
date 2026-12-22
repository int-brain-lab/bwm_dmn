"""Does panel f's Cosmos contrast (sparse forebrain, dense midbrain/hindbrain/cerebellum)
survive rate matching?

Units: LLL-or-RRR held-out passing units (heldout_select.npz, as panel f).
Rate: stack 'fr' / 12.5 ms (log10), as panel d's rate matching.

1. rate-only expectation: each passing unit is given the Cosmos distribution of all
   stack units in its log10-rate bin (0.1); the group's expected shares are the mean.
   If panel f were only the rate gradient, observed = expected.
2. rate-matched: equal numbers of sparse and dense passing units per rate bin
   (seq_detect_oddeven_summary_stats.match), 200 draws; shares median [95%].
   p for the forebrain-share difference: group labels shuffled within rate bins
   on draw 0, 2,000 shuffles, two-sided.

3. per-region tests on all passing units (panel f's stars): sparse - dense share
   difference; null = sparse / dense labels shuffled among the passing units
   (plain, as the all-trial summary_stats.json) or within log10-rate bins
   (rate-stratified); 20,000 shuffles, two-sided, Bonferroni over the 10 regions.

4. observed vs rate-only expectation (SI f stars), per group and region: null =
   each passing unit's Cosmos label redrawn from the stack units in its rate bin,
   5,000 draws; two-sided on |share - null mean|; Bonferroni over the 10 regions
   within each group. Calibration: 200 null draws, each tested against the rest.
5. rate-matched, per region (SI g stars): on the first matching, sparse - dense
   share, labels shuffled within rate bins, 20,000 shuffles, two-sided,
   Bonferroni over 10 regions. Calibration: 200 shuffles tested against the rest.

Forebrain = Isocortex, HPF, OLF, CTXsp, CNU; MB/HB/CB = MB, HB, CB.
Out: journals/figs/seq_detect/heldout_select/heldout_cosmos_rate.{json,png}
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import seq_detect_oddeven_summary_stats as SS
from seq_detect_oddeven_summary_stats import BW, OUT, load

HS = OUT.parent / 'heldout_select'
GR = ['sparse', 'dense']
COL = {'sparse': SS.ST.COL['sparse'], 'dense': SS.ST.COL['dense']}
COSMOS = ['Isocortex', 'HPF', 'OLF', 'CTXsp', 'CNU', 'TH', 'HY', 'MB', 'HB', 'CB']
FORE, HIND = ['Isocortex', 'HPF', 'OLF', 'CTXsp', 'CNU'], ['MB', 'HB', 'CB']
N_DRAW, N_SHUF, N_SHUF_C, N_REG = 200, 2000, 5000, 20000
EDGES = [0, 2, 4, 8, 16, np.inf]
BANDS = ['< 2', '2-4', '4-8', '8-16', '≥ 16']


def shares(c):
    return np.array([(c == k).mean() for k in COSMOS]) * 100


def fore(c):
    return 100 * np.isin(c, FORE).mean()


def main():
    rng = np.random.default_rng(0)
    L = load()
    hs = np.load(HS / 'heldout_select.npz')
    cos = L['reg']['Cosmos']
    good = L['ok'] & np.isin(cos, COSMOS) & np.isfinite(L['lfr'])
    sel = {g: np.flatnonzero((hs['group'] == g) & hs['passed'][:, [1, 3]].any(1) & good) for g in GR}
    b = np.where(good, np.floor(np.nan_to_num(L['lfr']) / BW), -999).astype(int)
    out = {'n': {g: int(len(sel[g])) for g in GR},
           'median_rate_hz': {g: float(10 ** np.median(L['lfr'][sel[g]])) for g in GR}}

    # rate by Cosmos, all stack units with a label
    out['median_rate_hz_by_cosmos_all_units'] = {k: float(10 ** np.median(L['lfr'][good & (cos == k)])) for k in COSMOS}

    # 1. rate-only expectation
    pool = np.flatnonzero(good)
    P = {}
    for bb in np.unique(b[pool]):
        cz = cos[pool[b[pool] == bb]]
        P[bb] = shares(cz)
    obs, exp = {}, {}
    for g in GR:
        obs[g] = shares(cos[sel[g]])
        exp[g] = np.mean([P[bb] for bb in b[sel[g]]], 0)
    out['observed_pct'] = {g: dict(zip(COSMOS, obs[g].round(2).tolist())) for g in GR}
    out['rate_only_expected_pct'] = {g: dict(zip(COSMOS, exp[g].round(2).tolist())) for g in GR}
    fsum = lambda v, ks: float(sum(v[COSMOS.index(k)] for k in ks))
    out['forebrain_pct'] = {g: dict(observed=fsum(obs[g], FORE), rate_only=fsum(exp[g], FORE)) for g in GR}
    out['mb_hb_cb_pct'] = {g: dict(observed=fsum(obs[g], HIND), rate_only=fsum(exp[g], HIND)) for g in GR}

    # 2. rate-matched
    bs, bd = b[sel['sparse']], b[sel['dense']]
    M = {g: [] for g in GR}
    for d in range(N_DRAW):
        S, D = SS.match(bs, bd, rng)
        if d == 0:
            S0, D0 = S, D
        M['sparse'].append(shares(cos[sel['sparse'][S]])), M['dense'].append(shares(cos[sel['dense'][D]]))
    M = {g: np.array(M[g]) for g in GR}
    out['matched_n_each'] = int(len(S0))
    out['matched_median_rate_hz'] = {'sparse': float(10 ** np.median(L['lfr'][sel['sparse'][S0]])),
                                     'dense': float(10 ** np.median(L['lfr'][sel['dense'][D0]]))}
    out['matched_pct'] = {g: {k: [float(np.median(M[g][:, i])), float(np.percentile(M[g][:, i], 2.5)),
                                  float(np.percentile(M[g][:, i], 97.5))] for i, k in enumerate(COSMOS)} for g in GR}
    fi, hi = [COSMOS.index(k) for k in FORE], [COSMOS.index(k) for k in HIND]
    for nm, ix in (('forebrain', fi), ('mb_hb_cb', hi)):
        v = {g: M[g][:, ix].sum(1) for g in GR}
        out[f'matched_{nm}_pct'] = {g: [float(np.median(v[g])), float(np.percentile(v[g], 2.5)),
                                        float(np.percentile(v[g], 97.5))] for g in GR}
        # label shuffle within rate bins on draw 0
        c0 = np.concatenate([cos[sel['sparse'][S0]], cos[sel['dense'][D0]]])
        b0 = np.concatenate([bs[S0], bd[D0]])
        lab0 = np.r_[np.zeros(len(S0), bool), np.ones(len(D0), bool)]
        ks = [COSMOS[i] for i in ix]
        stat = lambda lab: 100 * (np.isin(c0[~lab], ks).mean() - np.isin(c0[lab], ks).mean())
        d0 = stat(lab0)
        null = []
        for _ in range(N_SHUF):
            l = lab0.copy()
            for bb in np.unique(b0):
                m = np.flatnonzero(b0 == bb)
                l[m] = rng.permutation(l[m])
            null.append(stat(l))
        null = np.array(null)
        out[f'matched_{nm}_diff_draw0'] = float(d0)
        out[f'matched_{nm}_p'] = float((1 + np.sum(np.abs(null) >= abs(d0))) / (N_SHUF + 1))
    # 4. observed vs rate-only expectation, per group and region
    rng = np.random.default_rng(4)
    Rg = len(COSMOS)
    code = {k: i for i, k in enumerate(COSMOS)}
    cidx = np.array([code.get(c, -1) for c in cos])
    pool_idx = {bb: cidx[pool[b[pool] == bb]] for bb in np.unique(b[pool])}
    NE = 5000

    def two_sided(obs, null):
        mu = null.mean(0)
        return (np.sum(np.abs(null - mu) >= np.abs(obs - mu) - 1e-12, 0) + 1) / (len(null) + 1)

    def calib(null, k=200):
        q = []
        for i in range(k):
            q.append(two_sided(null[i], np.delete(null, i, 0)) < .05)
        return float(np.mean(q))

    out['vs_rate_expectation'] = {}
    for g in GR:
        cnt = np.zeros((NE, Rg))
        for bb in np.unique(b[sel[g]]):
            nu = int(np.sum(b[sel[g]] == bb))
            dr = pool_idx[bb][rng.integers(len(pool_idx[bb]), size=(NE, nu))]
            for r_ in range(Rg):
                cnt[:, r_] += (dr == r_).sum(1)
        null = 100 * cnt / len(sel[g])
        pv = two_sided(obs[g], null)
        res = {k: dict(observed=float(obs[g][i]), expected=float(null[:, i].mean()), p=float(pv[i]),
                       p_bonf=float(min(1, pv[i] * Rg))) for i, k in enumerate(COSMOS)}
        for nm, ks in (('forebrain', FORE), ('mb_hb_cb', HIND)):
            ix = [code[k] for k in ks]
            pa = two_sided(obs[g][ix].sum()[None], null[:, ix].sum(1)[:, None])[0]
            res[nm] = dict(observed=float(obs[g][ix].sum()), expected=float(null[:, ix].sum(1).mean()), p=float(pa))
        res['calib_frac_p05'] = calib(null)
        out['vs_rate_expectation'][g] = res

    # 5. rate-matched, per region, on the first matching
    rng = np.random.default_rng(5)
    NE = N_REG
    c0 = np.concatenate([cos[sel['sparse'][S0]], cos[sel['dense'][D0]]])
    b0 = np.concatenate([bs[S0], bd[D0]])
    lab0 = np.r_[np.zeros(len(S0), bool), np.ones(len(D0), bool)]
    OH0 = (c0[:, None] == np.array(COSMOS)[None]).astype(float)
    dif0 = lambda l: 100 * (OH0[~l].mean(0) - OH0[l].mean(0))
    st0 = [np.flatnonzero(b0 == v) for v in np.unique(b0)]
    nullm = np.empty((NE, Rg))
    for i in range(NE):
        l = lab0.copy()
        for m in st0:
            l[m] = rng.permutation(l[m])
        nullm[i] = dif0(l)
    d00 = dif0(lab0)
    pv = (np.sum(np.abs(nullm) >= np.abs(d00) - 1e-12, 0) + 1) / (NE + 1)
    out['matched_region_test'] = {k: dict(diff_pct=float(d00[i]), p=float(pv[i]), p_bonf=float(min(1, pv[i] * Rg)))
                                  for i, k in enumerate(COSMOS)}
    q = []
    for i in range(200):
        rest = np.delete(nullm, i, 0)
        q.append((np.sum(np.abs(rest) >= np.abs(nullm[i]) - 1e-12, 0) + 1) / len(nullm) < .05)
    out['matched_region_test']['calib_frac_p05'] = float(np.mean(q))

    # 3b. per-region tests (panel f stars)
    rng = np.random.default_rng(3)
    cc = np.concatenate([cos[sel['sparse']], cos[sel['dense']]])
    bb_ = np.concatenate([b[sel['sparse']], b[sel['dense']]])
    lab = np.r_[np.zeros(len(sel['sparse']), bool), np.ones(len(sel['dense']), bool)]
    OH = (cc[:, None] == np.array(COSMOS)[None]).astype(float)
    dif = lambda l: 100 * (OH[~l].mean(0) - OH[l].mean(0))
    d0 = dif(lab)
    strata = [np.flatnonzero(bb_ == v) for v in np.unique(bb_)]
    out['region_test'] = {}
    for nm in ('plain', 'rate_stratified'):
        null = np.empty((N_REG, len(COSMOS)))
        for i in range(N_REG):
            if nm == 'plain':
                l = rng.permutation(lab)
            else:
                l = lab.copy()
                for m in strata:
                    l[m] = rng.permutation(l[m])
            null[i] = dif(l)
        pv = (np.sum(np.abs(null) >= np.abs(d0) - 1e-12, 0) + 1) / (N_REG + 1)
        out['region_test'][nm] = {k: dict(diff_pct=float(d0[i]), p=float(pv[i]), p_bonf=float(min(1, pv[i] * len(COSMOS))))
                                  for i, k in enumerate(COSMOS)}
        q = [(np.sum(np.abs(np.delete(null, i, 0)) >= np.abs(null[i]) - 1e-12, 0) + 1) / len(null) < .05 for i in range(200)]
        out['region_test'][nm]['calib_frac_p05'] = float(np.mean(q))

    # 3. forebrain share by rate band: passing units of each group, and all stack units
    hz = 10 ** np.where(good, L['lfr'], np.nan)
    band = lambda m, lo, hi: m & (hz >= lo) & (hz < hi)
    out['forebrain_by_rate_band'] = {}
    for nm, m in (('sparse', np.isin(np.arange(len(cos)), sel['sparse'])),
                  ('dense', np.isin(np.arange(len(cos)), sel['dense'])), ('all stack units', good)):
        out['forebrain_by_rate_band'][nm] = [dict(band=f'{lo}-{hi}', n=int(band(m, lo, hi).sum()),
                                                  pct=float(100 * np.isin(cos[band(m, lo, hi)], FORE).mean()))
                                             for lo, hi in zip(EDGES[:-1], EDGES[1:])]
    json.dump(out, open(HS / 'heldout_cosmos_rate.json', 'w'), indent=1)

    # figure
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.6), gridspec_kw=dict(width_ratios=[1, 1.1, 1.3, 1.3]))
    a = ax[0]
    bins = np.arange(-1, 2.3, 0.1)
    for g in GR:
        a.hist(L['lfr'][sel[g]], bins, histtype='step', color=COL[g], density=True,
               label=f'{g} (n = {len(sel[g])}, median {out["median_rate_hz"][g]:.1f} Hz)')
    a.set_xlabel('log10 firing rate (Hz)'), a.set_ylabel('density'), a.legend(frameon=False, fontsize=6)
    a.set_title('passing units: firing rate')
    a = ax[1]
    xb = np.arange(len(BANDS))
    for nm, col, ls in (('sparse', COL['sparse'], '-'), ('dense', COL['dense'], '-'), ('all stack units', 'grey', '--')):
        F = out['forebrain_by_rate_band'][nm]
        a.plot(xb, [f['pct'] for f in F], ls, color=col, marker='o', ms=3, label=nm)
        if nm != 'all stack units':
            for x_, f in zip(xb, F):
                a.annotate(str(f['n']), (x_, f['pct']), textcoords='offset points', xytext=(0, 4), fontsize=5.5,
                           color=col, ha='center')
    a.set_xticks(xb, BANDS), a.set_xlabel('firing rate (Hz)'), a.set_ylabel('% forebrain')
    a.set_ylim(0, 80), a.set_title('forebrain share by rate band\n(numbers: passing units)')
    a.legend(frameon=False, fontsize=6)
    y = np.arange(len(COSMOS))
    a = ax[2]
    for j, g in enumerate(GR):
        yy = y + (j - .5) * .38
        a.barh(yy, obs[g], .36, color=COL[g], label=f'{g}, observed')
        for k, y_ in enumerate(yy):
            a.plot([exp[g][k]] * 2, [y_ - .18, y_ + .18], 'k', lw=1.2)
    a.plot([], [], 'k', lw=1.2, label='expected from rate alone')
    a.set_yticks(y, COSMOS), a.invert_yaxis(), a.set_xlabel('% of passing units')
    a.set_xlim(0, 32), a.set_title('observed (bars) vs expected\nfrom rate alone (ticks)'), a.legend(frameon=False, fontsize=6, loc='upper right')
    a = ax[3]
    for j, g in enumerate(GR):
        yy = y + (j - .5) * .38
        med = [out['matched_pct'][g][k][0] for k in COSMOS]
        lo = [out['matched_pct'][g][k][1] for k in COSMOS]
        hi_ = [out['matched_pct'][g][k][2] for k in COSMOS]
        a.barh(yy, med, .36, color=COL[g], xerr=[np.subtract(med, lo), np.subtract(hi_, med)],
               error_kw=dict(lw=.6), label=g)
    a.set_yticks(y, COSMOS), a.invert_yaxis(), a.set_xlabel('% of passing units')
    fm = out['matched_forebrain_pct']
    a.set_title(f'rate-matched, {out["matched_n_each"]} each\n'
                f'forebrain {fm["sparse"][0]:.0f}% vs {fm["dense"][0]:.0f}%, '
                f'p {"≤.001" if out["matched_forebrain_p"] <= .001 else "= %.3f" % out["matched_forebrain_p"]}')
    a.set_xlim(0, 32), a.legend(frameon=False, fontsize=6, loc='upper right')
    for a in ax:
        a.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(HS / 'heldout_cosmos_rate.png', dpi=200)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
