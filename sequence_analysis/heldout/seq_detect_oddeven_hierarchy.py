"""Peak order vs region (hierarchy) order for units passing the +-6.25 ms test
in >= 1 of the six trial types (pre-filter + p < .05 + odd/even peaks within
+-6.25 ms, all trials; seq_detect_oddeven_stages.flags). The test of
seq_detect_hierarchy.py (SEQ_DETECT.md, "Peak order vs region order").

Groups: sparse, dense, other (Rastermap stack labels), all (the three).
Peak: argmax over the non-wrapped columns (oe_peaks) of the odd and of the
    even PETH of the pooled run (all six types' trials), in ms (column
    centre). Not held out: selection required odd/even agreement in >= 1 type.
r: Pearson r over units of odd vs even pooled peak.
Region-preserving null: each unit's odd peak paired with the even peak of
    another unit of the same region (Beryl, or Cosmos; random cyclic
    re-pairing, never the unit itself), 2,000 draws. Gives the r that region
    order alone produces. p = (1 + #{r_null >= r}) / (N + 1). Units in
    root/void or alone in their Beryl region dropped.
Calibration: each of the first 200 null draws tested as data against the
    other draws; fraction with p < .05 should be ~.05.
Early: odd peak before the last ~20 ms (centre < 130 ms).

    /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python seq_detect_oddeven_hierarchy.py
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from iblatlas.regions import BrainRegions

import seq_detect_step2 as S2
import seq_detect_stages as ST
from seq_detect_oddeven_stages import flags, oe_peaks

OUT = S2.OUT / 'oddeven_hierarchy'
N_PERM, SEED, EARLY_MS = 2000, 0, 130
COL = dict(ST.COL, all='k')


def perm_within(reg, rng):
    idx = np.arange(len(reg))
    out = idx.copy()
    for g in np.unique(reg):
        m = rng.permutation(idx[reg == g])
        out[m] = np.roll(m, -1)
    return out


def test(po, pe, reg, rng):
    r = np.corrcoef(po, pe)[0, 1]
    null = np.array([np.corrcoef(po, pe[perm_within(reg, rng)])[0, 1] for _ in range(N_PERM)])
    p = (1 + (null >= r).sum()) / (N_PERM + 1)
    cal = [((1 + (np.delete(null, i) >= null[i]).sum()) / N_PERM) < .05 for i in range(200)]
    _, cnt = np.unique(reg, return_counts=True)
    return dict(r=float(r), r_null_mean=float(null.mean()), r_null_95=float(np.percentile(null, 95)),
                p=float(p), calib_frac_p05=float(np.mean(cal)), n_regions=int(len(cnt))), null


def fmt_p(p):
    return '≤ .001' if p <= 1 / (N_PERM + 1) else f'= {p:.3f}'.replace('0.', '.')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    br = BrainRegions()
    z6, zp = dict(np.load(S2.DATA)), dict(np.load(S2.DATA_POOLED))
    assert (z6['uuid'] == zp['uuid']).all()
    raw = np.load(ST.STACK, allow_pickle=True).flat[0]
    pos = {u: i for i, u in enumerate(np.asarray(raw['uuids']).astype(str))}
    row = np.array([pos.get(u, -1) for u in z6['uuid'].astype(str)])
    ok = row >= 0
    lab = np.full(len(row), -1)
    lab[ok] = raw['rm_labels'][row[ok]]
    ids = np.zeros(len(row), int)
    ids[ok] = np.asarray(raw['ids'])[row[ok]]
    regs = {m: np.array(br.id2acronym(ids, mapping=m)).astype(str) for m in ('Beryl', 'Cosmos')}
    inS, inD = np.isin(lab, ST.SPARSE), np.isin(lab, ST.DENSE)
    passing = flags(z6)[:, :, 3].any(1) & ok
    t = zp['starts_ms'] + 6.25
    OE = oe_peaks(zp)[:, :, 0]
    sets = {'sparse': passing & inS, 'dense': passing & inD, 'other': passing & ~inS & ~inD, 'all': passing}
    rng = np.random.default_rng(SEED)
    res, nulls, keep = {}, {}, {}
    for g, m_ in sets.items():
        sel = np.flatnonzero(m_ & ~np.isin(regs['Beryl'], ['root', 'void']))
        n_all = len(sel)
        u_, c_ = np.unique(regs['Beryl'][sel], return_counts=True)
        sel = sel[np.isin(regs['Beryl'][sel], u_[c_ >= 2])]
        po, pe = t[OE[0, sel]], t[OE[1, sel]]
        e = po < EARLY_MS
        res[g] = dict(n=int(len(sel)), n_dropped=int(m_.sum() - len(sel)), n_dropped_alone=int(n_all - len(sel)),
                      n_early=int(e.sum()))
        for m in ('Beryl', 'Cosmos'):
            reg = regs[m][sel]
            res[g][m], nulls[g, m] = test(po, pe, reg, rng)
            ue, ce = np.unique(reg[e], return_counts=True)
            ee = e & np.isin(reg, ue[ce >= 2])
            res[g][m + '_early'], nulls[g, m + '_early'] = test(po[ee], pe[ee], reg[ee], rng)
        keep[g] = (sel, po, pe)
        print(g, json.dumps(res[g]))
    json.dump(res, open(OUT / 'oddeven_hierarchy_w6.25.json', 'w'), indent=1)

    fig, axs = plt.subplots(2, 5, figsize=(22, 8.5))
    for k, g in enumerate(sets):
        ax = axs[0, k]
        for m, ls in [('Beryl', '-'), ('Cosmos', '--')]:
            ax.hist(nulls[g, m], bins=40, histtype='step', color=COL[g], ls=ls, lw=1.5,
                    label=f'{m}-preserving null')
        ax.axvline(res[g]['Beryl']['r'], color='k', lw=1.5, label=f"real r = {res[g]['Beryl']['r']:.2f}")
        ax.set_xlabel('odd vs even peak r', fontsize=12)
        ax.set_ylabel('null draws', fontsize=12)
        ax.set_title(f"{g} (n = {res[g]['n']:,})\nnull mean: Beryl {res[g]['Beryl']['r_null_mean']:.2f}, "
                     f"Cosmos {res[g]['Cosmos']['r_null_mean']:.2f}; p {fmt_p(res[g]['Beryl']['p'])}", fontsize=12)
        ax.legend(frameon=False, fontsize=9, loc='upper center')
    ax = axs[0, 4]
    x = np.arange(len(sets))
    for j, (key, lb, a) in enumerate([('Beryl', 'all peaks', 1), ('Beryl_early', 'early peaks', 0.5)]):
        ax.bar(x + (j - 0.5) * 0.38, [res[g][key]['r'] for g in sets], 0.36,
               color=[COL[g] for g in sets], alpha=a, label=f'real r, {lb}')
        ax.scatter(x + (j - 0.5) * 0.38, [res[g][key]['r_null_mean'] for g in sets], marker='_',
                   s=250, color='r', zorder=3, label='Beryl-only r (null mean)' if j == 0 else None)
    ax.set_xticks(x, list(sets), fontsize=11)
    ax.set_ylabel('odd vs even peak r', fontsize=12)
    ax.set_title('real r vs Beryl region alone\n(solid: all peaks; faint: early peaks)', fontsize=12)
    axs[1, 4].axis('off')
    axs[1, 4].legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=11, loc='upper left')
    for k, g in enumerate(sets):
        ax = axs[1, k]
        sel, po, pe = keep[g]
        q = perm_within(regs['Beryl'][sel], np.random.default_rng(1))
        jit = np.random.default_rng(2).uniform(-1, 1, (2, len(po)))
        ax.scatter(po + jit[0], pe[q] + jit[1], s=3, c=COL[g], alpha=0.3, lw=0)
        ax.plot([0, 150], [0, 150], color='0.6', lw=0.7)
        ax.set_aspect('equal')
        ax.set_xlim(0, 150), ax.set_ylim(0, 150)
        ax.set_xlabel('odd peak (ms)', fontsize=12)
        ax.set_ylabel('even peak, other unit\nsame Beryl region (ms)', fontsize=12)
        ax.set_title(f'{g}: one null draw, r = {np.corrcoef(po, pe[q])[0, 1]:.2f}', fontsize=12)
    fig.suptitle('Pooled-run odd vs even peak order vs region order, units passing the ±6.25 ms test in ≥ 1 of the six '
                 'types. Null: even peaks re-paired within region.\nThe real r is not held out (selection required '
                 'odd/even agreement in ≥ 1 type).', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / 'oddeven_hierarchy_w6.25.png', dpi=110)


if __name__ == '__main__':
    main()
