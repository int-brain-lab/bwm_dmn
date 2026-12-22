"""Steps 2-3 of journals/SEQ_DETECT.md on all units together (no group
split), for the three cross-validated versions, and the Rastermap cluster
identity of the units that pass.

Versions (seq_detect_step2.criteria):
  paper   six-type run, preferred type = highest peak, p of that type ('odd')
  tc      six-type run, type-corrected: preferred type = smallest p, p_corr ('odd_tc')
  pooled  pooled run, one trial set ('odd' on the pooled file)
Each: 'odd' = passes on odd trials; 'cv' = also passes on even trials.

Step 3 (held out): units passing on odd trials, sorted by odd peak, even
trials shown; peak reproducibility as in seq_detect_step3.

Clusters: rm_labels of the stack (concat_cvTrue.npy, Rastermap fit on the
train half, 100 clusters numbered along the sort), joined on uuid; classes
from fig5 (NEW_SEQ_CLUSTERS, NEW_STINT_CLUSTERS; copied, fig5 opens ONE).

    /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python seq_detect_allcells.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import seq_detect_step2 as S2
from seq_detect_step3 import minmax, N_PERM, NEAR, LATE

STACK = Path('/home/mic/dmn/concat_cvTrue.npy')
SEQ_CL = [0, 1, 2, 3, 5, 6, 7] + [44, 45, 46, 47, 48, 49, 51, 52, 53, 54] + list(range(61, 70))
STINT_CL = list(range(22, 29))
COLC = {'sequence': S2.COL['sequence'], 'stim/integ': S2.COL['stim/integ'],
        'other': S2.COL['other']}
VERS = ['paper', 'tc', 'pooled']
VNAME = {'paper': 'paper', 'tc': 'type-corrected', 'pooled': 'pooled types'}


def load_all():
    z6 = dict(np.load(S2.DATA))
    zp = dict(np.load(S2.DATA_POOLED))
    assert (z6['uuid'] == zp['uuid']).all()
    C6, Cp = S2.criteria(z6), S2.criteria(zp)
    flags = {'paper': C6['odd'], 'tc': C6['odd_tc'], 'pooled': Cp['odd']}
    zs = {'paper': z6, 'tc': z6, 'pooled': zp}
    raw = np.load(STACK, allow_pickle=True).flat[0]
    pos = {u: i for i, u in enumerate(np.asarray(raw['uuids']).astype(str))}
    row = np.array([pos.get(u, -1) for u in z6['uuid'].astype(str)])
    lab = np.full(len(row), -1)
    lab[row >= 0] = raw['rm_labels'][row[row >= 0]]
    cls = np.where(np.isin(lab, SEQ_CL), 'sequence',
                   np.where(np.isin(lab, STINT_CL), 'stim/integ', 'other'))
    cls[row < 0] = ''
    return zs, flags, lab, cls, S2.rate_hz(z6)


def peak_stats(z, O, sel, rng):
    pref = O['pref'][sel]
    A, B = z['P_circ'][0, sel, pref], z['P_circ'][1, sel, pref]
    po, pe = A.argmax(1), B.argmax(1)
    d = np.abs(po - pe)
    near0 = np.array([(np.abs(po - pe[rng.permutation(len(pe))]) <= NEAR).mean()
                      for _ in range(N_PERM)])
    e = po < LATE
    return A, B, po, pe, dict(
        n=int(len(sel)), r_peak=float(np.corrcoef(po, pe)[0, 1]),
        frac_near=float((d <= NEAR).mean()), frac_near_null=float(near0.mean()),
        p_near=float((1 + (near0 >= (d <= NEAR).mean()).sum()) / (N_PERM + 1)),
        r_peak_early=float(np.corrcoef(po[e], pe[e])[0, 1]),
        frac_peak_last20ms=float((~e).mean()))


def main():
    out = S2.OUT
    zs, flags, lab, cls, hz = load_all()
    ins = lab >= 0
    n_all = int(ins.sum())
    rng = np.random.default_rng(0)
    res = {'n_units_in_stack': n_all}

    # ---- step 2 (all units) and cluster identity
    for v in VERS:
        O = flags[v]
        r = dict(odd=int((O['passed'] & ins).sum()), odd_null=int((O['null'] & ins).sum()),
                 cv=int((O['cv'] & ins).sum()))
        cv = O['cv'] & ins
        r['cv_by_class'] = {c: int((cv & (cls == c)).sum()) for c in COLC}
        r['class_size'] = {c: int((cls == c).sum()) for c in COLC}
        cl_n = np.bincount(lab[ins], minlength=100)
        cl_p = np.bincount(lab[cv], minlength=100)
        order = np.argsort(-cl_p)
        cum = np.cumsum(cl_p[order]) / max(cl_p.sum(), 1)
        r['clusters_for_half'] = int(np.searchsorted(cum, 0.5) + 1)
        r['clusters_with_any'] = int((cl_p > 0).sum())
        r['top_clusters'] = [dict(cluster=int(k), cls=('sequence' if k in SEQ_CL else
                                                      'stim/integ' if k in STINT_CL else 'other'),
                                  n_pass=int(cl_p[k]), n=int(cl_n[k]),
                                  frac_of_cluster=float(cl_p[k] / cl_n[k]),
                                  frac_of_passing=float(cl_p[k] / cl_p.sum()))
                             for k in order[:15]]
        r['frac_pass_per_cluster'] = (cl_p / np.maximum(cl_n, 1)).tolist()
        r['n_per_cluster'] = cl_n.tolist()
        r['median_hz_cv'] = float(np.median(hz[cv]))
        res[v] = r

    # ---- step 3 figure: odd-passing units of all classes, per version
    fig = plt.figure(figsize=(12, 13))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.75], hspace=0.45, wspace=0.35,
                          left=0.07, right=0.95, top=0.92, bottom=0.05)
    fig.suptitle('all units passing on odd trials, per version; strip right of each raster = fig5 class '
                 '(teal sequence, orange stim/integ, grey other)', fontsize=10)
    for k, v in enumerate(VERS):
        O = flags[v]
        sel = np.flatnonzero(O['passed'] & ins)
        A, B, po, pe, st = peak_stats(zs[v], O, sel, rng)
        res[v]['step3'] = st
        order = np.argsort(po, kind='stable')
        for j, (X, lab_) in enumerate([(A, 'odd (sorted)'), (B, 'even (held out)')]):
            ax = fig.add_subplot(gs[j, k])
            ax.imshow(minmax(X[order]), aspect='auto', cmap='gray_r', interpolation='none',
                      extent=[0, 150, len(sel), 0])
            ax.set_title(f'{VNAME[v]}, passing on odd (n = {len(sel)}):\n{lab_}', fontsize=9)
            ax.set_xlabel('ms after stimulus', fontsize=8)
            # class strip: which fig5 class each row belongs to
            strip = fig.add_axes([ax.get_position().x1 + 0.003, ax.get_position().y0,
                                  0.006, ax.get_position().height])
            cc = np.array([matplotlib.colors.to_rgb(COLC.get(c, '#ffffff')) for c in cls[sel][order]])
            strip.imshow(cc[:, None, :], aspect='auto', interpolation='none')
            strip.axis('off')
        ax = fig.add_subplot(gs[2, k])
        t = zs[v]['starts_ms'] + 6.25
        for c in ['other', 'stim/integ', 'sequence']:
            m = cls[sel] == c
            ax.scatter(t[po[m]] + rng.uniform(-1, 1, m.sum()), t[pe[m]] + rng.uniform(-1, 1, m.sum()),
                       s=2, alpha=0.35, color=COLC[c], lw=0, label=c)
        ax.plot([0, 150], [0, 150], 'k', lw=0.5)
        ax.set_aspect('equal')
        ax.set_xlabel('odd peak (ms)', fontsize=8)
        ax.set_ylabel('even peak (ms)', fontsize=8)
        ax.set_title(f"r = {st['r_peak']:.2f}; |Δ| ≤ 10 ms: {100 * st['frac_near']:.0f}% "
                     f"(null {100 * st['frac_near_null']:.0f}%)", fontsize=8)
        if k == 0:
            ax.legend(fontsize=7, markerscale=4, frameon=False)
    fig.savefig(out / 'allcells_step3.png', dpi=130)

    # ---- cluster figure: fraction of each Rastermap cluster passing (cv)
    fig, axs = plt.subplots(3, 1, figsize=(15, 8), sharex=True)
    k_ = np.arange(100)
    ccl = [COLC['sequence'] if k in SEQ_CL else COLC['stim/integ'] if k in STINT_CL
           else COLC['other'] for k in k_]
    for ax, v in zip(axs, VERS):
        f = np.array(res[v]['frac_pass_per_cluster'])
        ax.bar(k_, 100 * f, color=ccl, width=0.85)
        ax.set_ylabel(f'{VNAME[v]}\n% of cluster\npassing (cv)', fontsize=8)
        ax.axhline(100 * res[v]['cv'] / n_all, color='k', lw=0.6, ls=':')
        ax.spines[['top', 'right']].set_visible(False)
    axs[-1].set_xlabel('Rastermap cluster (numbered along the sort); dotted = all units')
    axs[-1].set_xticks(range(0, 100, 5))
    hs = [matplotlib.patches.Patch(color=COLC[c]) for c in COLC]
    axs[0].legend(hs, ['sequence clusters', 'stim/integ clusters', 'other clusters'],
                  fontsize=7, frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(out / 'allcells_clusters.png', dpi=130)
    json.dump(res, open(out / 'allcells.json', 'w'), indent=1)

    # ---- print
    print(f'units in stack: {n_all}')
    for v in VERS:
        r = res[v]
        print(f"\n{VNAME[v]}: odd {r['odd']} (null {r['odd_null']}), cv {r['cv']} "
              f"({100 * r['cv'] / n_all:.1f}%), median rate {r['median_hz_cv']:.1f} Hz")
        print('  cv by class:', {c: f"{r['cv_by_class'][c]} ({100 * r['cv_by_class'][c] / r['cv']:.1f}% of passing; "
                                    f"{100 * r['cv_by_class'][c] / r['class_size'][c]:.1f}% of class)" for c in COLC})
        print(f"  clusters with any: {r['clusters_with_any']}, clusters holding half: {r['clusters_for_half']}")
        print('  step3:', {k: round(x, 3) for k, x in r['step3'].items()})
        for t in r['top_clusters'][:10]:
            print(f"   cl {t['cluster']:2d} {t['cls']:10s} pass {t['n_pass']:5d}/{t['n']:5d} "
                  f"({100 * t['frac_of_cluster']:.0f}% of cluster, {100 * t['frac_of_passing']:.1f}% of passing)")


if __name__ == '__main__':
    main()
