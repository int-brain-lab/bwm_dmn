"""Summary figure, held out, LLL + RRR: sparse vs dense units
selected on Q0 + Q2 and measured on Q1 + Q3, with chance controls.

Selection (seq_heldout_select.py, heldout_select.npz), per trial type, on
Q0 + Q2 only (quarter = trial position % 4 in the type's list): pre-filter
(>= max(10% of Q0 + Q2 trials, 3) active), shuffle p < .05, Q0 / Q2 peaks
within 6.25 ms; stimulus-aligned [0, 150) ms. Every measure is on Q1 + Q3.
LLL or RRR: a unit passing in either type, counted once, in the one with the
smaller selection p (the chosen type; seq_heldout_lr_readout.py). Chance:
seq_detect's shuffle draw 0 used as data (every trial's spikes shifted at
random within the window), through the selection, measured on the same
shifted spikes.

a, b  the whole stack (54,569 units) in the Rastermap order fit on odd trials
   (100 clusters, fig5.load_new_data), odd (a, train) and even (b, test)
   trials, all 21 trial-type segments; fig5.raster rendering (gray_r,
   RASTER_NORM), averaged over RM_BIN consecutive rows; grey lines, cluster
   boundaries; bars, sparse (25 clusters) and dense (clusters 22-28) units.
   Odd / even here are the stack's halves, not the quarter split.
c  LLL and RRR: Q1 + Q3 stimulus PETH of the units passing in that type,
   min-max scaled, sorted by the Q0 + Q2 peak; real rows; n and r = Q0 + Q2 vs
   Q1 + Q3 peak (seq_heldout_panels.py).
d  example late sparse / dense pair (fig_heldout_schematic.py's pick and cache; Supplementary
   Fig. S2b, c): Q0, Q2 PETHs (select) and Q1, Q3 PETHs after equalising trials and spikes (measure).
e  rho_stim and rho_move (fast vs slow RT covariance / random split), split within contrast,
   as Fig 5e's bars (seq_heldout_rt_lock.py, step 9).
f  held-out width of late-peaking units: population profile (seq_heldout_popac.py,
   seq_heldout_lowrate.py); gap vs dense - dense null for dense thinned
   after selection, before selection, and dense units at <= 8 Hz natural rate.
   (The movement test panel, seq_heldout_lr_move.py, was dropped on 2026-12-21.)
g  Beryl pies of the LLL-or-RRR passing units (fig5 convention).
h  Cosmos shares of the LLL-or-RRR passing units; * = p < .05 after Bonferroni,
   sparse / dense labels shuffled within log10-rate bins (seq_heldout_cosmos_rate.py,
   which also has the rate-matched shares drawn in the SI figure).
i  Fig 5h partner test (seq_heldout_lr_partner.py): r of each unit's Q1 peak with its
   own Q3 peak (same unit; 95% bootstrap CI over units) and with the Q3 peak of a random
   unit of the same Beryl region on another probe (solid histogram), or of the same
   Cosmos division (dashed), 1,000 draws each. Real units only.

The counts and latency spread per 25 ms bin (lr_tiling below) are drawn in the
SI figure (fig_sparse_dense_summary_si.py). Earlier versions were removed on
2026-12-20 (history in SEQ_HELDOUT_SUMMARY.md).

    PYTHONPATH=/Users/ariliu/int-brain-lab/paper-brain-wide-map \
      /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python fig_sparse_dense_summary.py
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import seq_detect_stages as ST
from dmn_bwm import peth_dictm
from fig5 import NEW_DATA_PATH, NEW_SEQ_CLUSTERS, NEW_STINT_CLUSTERS, raster
import seq_detect_oddeven_hierarchy as H
import seq_heldout_tiling as TL
from seq_detect_contrast_allcells import PALETTE, region_pie
from seq_detect_oddeven_summary_stats import OUT, load

WID = OUT.parent / 'heldout_width'
HELDOUT, LOWRATE = WID / 'heldout_popac.json', WID / 'heldout_lowrate.json'
HS = OUT.parent / 'heldout_select'
SPARSE_CL = [c for c in NEW_SEQ_CLUSTERS if c != 54]          # FIG5_CLUSTERS.md, from 2026-12-01
DENSE_CL = list(NEW_STINT_CLUSTERS)
RM_BIN = 20                                                    # stack rows averaged per drawn row
RM_CACHE = OUT / 'rastermap_rows.npz'

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'font.family': ['Liberation Sans', 'DejaVu Sans'],
                     'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.linewidth': 0.6})
GR = ['sparse', 'dense']
C = {g: ST.COL[g] for g in GR}
LR = ['LLL', 'RRR']
COSMOS = ['Isocortex', 'HPF', 'OLF', 'CTXsp', 'CNU', 'TH', 'HY', 'MB', 'HB', 'CB']


def fmt_p(p, floor=None):
    if floor is not None and p <= floor:
        return 'p ≤.001' if floor <= .001 else f'p ≤{floor:.3f}'.replace('0.', '.', 1)
    return 'p ≤.001' if p <= .001 else f'p = {p:.3f}'.replace('0.', '.', 1)


def clean(a):
    a.spines[['top', 'right']].set_visible(False)


def letter(fig, a, s, dx=-0.045, dy=0.012):
    bb = a.get_position()
    fig.text(bb.x0 + dx, bb.y1 + dy, s, fontsize=12, fontweight='bold', va='bottom')


def scale(X):
    lo, hi = X.min(1, keepdims=True), X.max(1, keepdims=True)
    return (X - lo) / np.where(hi > lo, hi - lo, 1)


def lr_tiling():
    """LLL-or-RRR held-out-consistent sparse units, real and 200 chance draws (seq_heldout_lr_readout.py)."""
    c = np.load(HS / 'heldout_tiling_cache.npz')
    K, grp = int(c['K']), c['group']
    n = len(grp)
    keys = (('pass', bool), ('ho', float), ('sel', float), ('act', bool), ('p', float))
    R = {k: np.zeros((n, 2), dt) for k, dt in keys}
    CH = {k: np.zeros((K, n, 2), dt) for k, dt in keys}
    for j, s in enumerate(LR):
        R['pass'][:, j], R['ho'][:, j], R['sel'][:, j] = c[f'{s}_passed'], c[f'{s}_pk_ho'], c[f'{s}_pk_sel']
        R['act'][:, j], R['p'][:, j] = c[f'{s}_act_ho'], c[f'{s}_p']
        cu = c[f'{s}_cu']
        CH['pass'][:, cu, j], CH['ho'][:, cu, j], CH['sel'][:, cu, j] = c[f'{s}_ch_pass'], c[f'{s}_ch_ho'], c[f'{s}_ch_sel']
        CH['act'][:, cu, j], CH['p'][:, cu, j] = c[f'{s}_ch_act'], c[f'{s}_ch_p']

    def pick(D):
        b = np.where(D['pass'], D['p'], np.inf).argmin(-1)[..., None]
        o = {k: np.take_along_axis(v, b, -1)[..., 0] for k, v in D.items()}
        o['pass'] = D['pass'].any(-1)
        return o
    r, ch = pick(R), pick(CH)
    sp = {k: v[grp == 'sparse'] for k, v in r.items()}
    de = {k: v[grp == 'dense'] for k, v in r.items()}
    chs = {k: v[:, grp == 'sparse'] for k, v in ch.items()}
    mr, mk, md = TL.consistent(sp), TL.consistent(chs), TL.consistent(de)
    nr, nk = TL.hist(sp, mr), TL.hist(chs, mk)
    cv = TL.coverage(nr, nk)
    return dict(pass_real=int(sp['pass'].sum()), pass_chance=chs['pass'].sum(1), cons_real=int(mr.sum()),
                cons_chance=mk.sum(1), bins_real=nr, bins_chance=nk, dense_bins=TL.hist(de, md), cov=cv,
                dense_pass=int(de['pass'].sum()), dense_cons=int(md.sum()))


def rastermap_rows():
    """Whole stack in its stored Rastermap order (fit on odd trials), odd
    (concat_z_train) and even (concat_z) halves, each averaged over RM_BIN
    consecutive rows; cluster edges in stack rows."""
    if RM_CACHE.exists():
        c = np.load(RM_CACHE, allow_pickle=True)
        return {k: (c[k].flat[0] if k == 'len' else c[k]) for k in c.files}
    raw = np.load(NEW_DATA_PATH, allow_pickle=True).flat[0]
    isort = raw['isort']
    lab = raw['rm_labels'][isort]
    assert (np.diff(lab) >= 0).all() and lab[0] == 0 and lab[-1] == 99
    n = len(isort)
    assert (n, int(np.isin(lab, SPARSE_CL).sum()), int(np.isin(lab, DENSE_CL).sum())) == (54569, 11778, 3632)
    nb = -(-n // RM_BIN)

    def binr(X):
        X = np.vstack([X[isort].astype(np.float32), np.full((nb * RM_BIN - n, X.shape[1]), np.nan, np.float32)])
        return np.nanmean(X.reshape(nb, RM_BIN, -1), 1)
    edges = np.concatenate([[0], np.flatnonzero(lab[1:] != lab[:-1]) + 1, [n]])
    out = dict(train=binr(raw['concat_z_train']), test=binr(raw['concat_z']), edges=edges, n=n,
               len=np.array(dict(raw['len']), dtype=object))
    np.savez_compressed(RM_CACHE, **out)
    out['len'] = out['len'].flat[0]
    return out


def rastermap_panel(ax, axb, X, RM, title, ylabel):
    """fig5.raster on RM_BIN-row averages; grey cluster lines; sparse / dense bars in axb."""
    raster(ax, X, RM['len'], labels={k: peth_dictm[k] for k in RM['len']})
    for t in ax.texts:
        t.set_fontsize(6)
    for ln in ax.lines:
        ln.set_lw(0.35)
    e = RM['edges'] / RM_BIN - 0.5
    for y in e[1:-1]:
        ax.axhline(y, color='0.6', lw=0.12)
    tk = np.arange(0, 100, 10)
    ax.set_yticks((e[tk] + e[tk + 1]) / 2, [str(v) for v in tk])
    ax.tick_params(axis='y', labelsize=6.5, length=1.5, pad=1)
    ax.set_ylim(e[-1], e[0])
    if ylabel:
        ax.set_ylabel('Rastermap cluster', labelpad=1)
    ax.set_title(title, pad=40)
    w = X.shape[1]
    ax.plot([w - 96, w], [e[-1] * 1.02] * 2, color='k', lw=1, clip_on=False)   # 96 bins = 200 ms
    ax.text(w - 48, e[-1] * 1.035, '200 ms', ha='center', va='top', fontsize=6.5)
    for sp_ in ax.spines.values():
        sp_.set_linewidth(0.4)
    axb.set_ylim(e[-1], e[0]), axb.set_xlim(0, 1), axb.axis('off')
    for g, cl in (('sparse', SPARSE_CL), ('dense', DENSE_CL)):
        for c in cl:
            axb.add_patch(plt.Rectangle((0.1, e[c]), 0.45, e[c + 1] - e[c], color=C[g], lw=0))
    axb.text(0.75, (e[44] + e[54]) / 2, 'sparse', rotation=90, va='center', ha='left', fontsize=7.5, color=C['sparse'])
    axb.text(0.75, (e[22] + e[29]) / 2, 'dense', rotation=90, va='center', ha='left', fontsize=7.5, color=C['dense'])


WBLOCKS = [('after', 'dense thinned after selection', 'thinned\nafter selection'),
           ('before', 'dense thinned before selection', 'thinned\nbefore selection'),
           ('lowrate', 'dense at ≤ 8 Hz natural rate', '≤ 8 Hz\nnatural rate')]


def width_forest(ax, R, LW, sets, FS=5.5, stars=False):
    """Held-out width gap (dense - sparse half-width, dot and 95% CI) vs the
    dense - dense null (grey band, 95%; line, median), one block per control
    of the dense units. sets = ('LLL+RRR',) gives one row per control (main
    figure); ('LLL', 'RRR', 'LLL+RRR') three rows per control (SI)."""
    src = {'after': R['A'], 'before': R['B'], 'lowrate': {s_: LW[s_]['A'] for s_ in LW}}
    lab = {'LLL': 'LLL', 'RRR': 'RRR', 'LLL+RRR': 'LLL + RRR'}
    one = len(sets) == 1
    step = 1 if one else len(sets) + 1
    top = (len(WBLOCKS) - 1) * step + len(sets) - 1
    yt, yl, out = [], [], {}
    for bi, (bk, btxt, short) in enumerate(WBLOCKS):
        D = src[bk]
        for si, s_ in enumerate(sets):
            xr = D[s_]['raw']
            y = top - bi * step - si
            lo_, hi_ = np.percentile(xr['null_gaps'], [2.5, 97.5])
            ax.add_patch(plt.Rectangle((lo_, y - 0.25), hi_ - lo_, 0.5, color='0.85', lw=0))
            ax.plot([np.median(xr['null_gaps'])] * 2, [y - 0.25, y + 0.25], color='0.55', lw=0.8)
            ax.plot(xr['ci_gap'], [y, y], color='k', lw=1)
            ax.scatter([xr['gap']], [y], s=11, color='k', zorder=3)
            p = xr['p_vs_null']
            if stars:                                        # * at the CI end; p values in the caption
                if p < .05:
                    ax.text(xr['ci_gap'][1] + 0.6, y, '*', va='center', ha='left', fontsize=FS + 3)
                ptxt = ''
            else:
                ptxt = '   ' + ('≤.01' if p < .0100001 else f'{p:.3f}'[1:])
            ax.text(1.03, y, f'{xr["sparse"]:.1f} / {xr["dense"]:.1f}' + ptxt,
                    transform=ax.get_yaxis_transform(), va='center', fontsize=FS)
            yt.append(y), yl.append(short if one else lab[s_])
            out[f'{s_}|{bk}'] = dict(n_pairs=float(D[s_]['n_pairs']), sparse=xr['sparse'], dense=xr['dense'],
                                     gap=xr['gap'], ci_gap=xr['ci_gap'],
                                     null_median=float(np.median(xr['null_gaps'])), p_vs_null=p)
        if not one:
            ax.text(-0.55, top - bi * step + 0.75, btxt, ha='left', va='bottom', fontsize=FS, style='italic',
                    zorder=5, bbox=dict(fc='w', ec='none', pad=0.3), transform=ax.get_yaxis_transform())
    ax.set_yticks(yt, yl)
    if one:
        ax.tick_params(axis='y', labelsize=FS)
    ax.text(1.03, top + (0.55 if one else 0.95), 'sparse / dense (ms)' + ('' if stars else '   p'),
            transform=ax.get_yaxis_transform(),
            fontsize=FS, va='bottom', color='0.3')
    ax.axvline(0, color='k', lw=0.4)
    ax.set_xlim(-10, 15), ax.set_ylim(-0.6, top + (0.6 if one else 1.4))
    ax.set_xlabel('dense − sparse half-width (ms)', labelpad=1)
    ax.set_title('gap (dot, 95% CI) vs dense − dense null (grey)', pad=10 if not one else 8)
    ax.tick_params(axis='y', length=0)
    clean(ax)
    ax.spines['left'].set_visible(False)
    return out


def main():
    L = load()
    hs = np.load(HS / 'heldout_select.npz')
    assert (hs['uuid'] == L['z6']['uuid'].astype(str)).all()
    grp = {g: hs['group'] == g for g in GR}
    for g in GR:
        assert (grp[g] == L['grp'][g]).all()
    ng = {g: int(grp[g].sum()) for g in GR}
    SEL = {'real': hs['passed'][:, [1, 3]].any(1), 'chance': hs['chance'][:, [1, 3]].any(1)}
    npass = {g: int((SEL['real'] & grp[g]).sum()) for g in GR}
    PJ = json.load(open(HS / 'heldout_panels.json'))
    PZ = np.load(HS / 'heldout_panels.npz')
    MV = json.load(open(HS / 'heldout_lr_move.json'))
    PC = json.load(open(HS / 'heldout_popac_chance.json'))
    R = json.load(open(HELDOUT))
    LW = json.load(open(LOWRATE))['sets']
    assert npass['sparse'] == MV['n']['sparse'] and npass['dense'] == MV['n']['dense']
    extra = {}

    # rows: a, b | c, d, e | f, g (two pies), h, i
    fig = plt.figure(figsize=(7.2, 9.2))    # full width on a Letter page
    gs = fig.add_gridspec(5, 1, height_ratios=[0.95, 0.25, 1.5, 0.5, 0.62], hspace=0.0, left=0.075, right=0.975,
                          top=0.925, bottom=0.075)
    r0 = gs[0].subgridspec(1, 5, width_ratios=[1, 0.08, 0.13, 1, 0.08], wspace=0.0)
    r1 = gs[2].subgridspec(1, 3, width_ratios=[0.95, 0.8, 1.25], wspace=0.25)
    r3 = gs[4].subgridspec(1, 3, width_ratios=[1.1, 1.25, 1.0], wspace=0.35)
    c1 = r1[1].subgridspec(2, 1, height_ratios=[0.8, 1.3], hspace=0.42)        # d example pair over e rho
    ex = c1[0].subgridspec(2, 3, width_ratios=[0.2, 1, 1], wspace=0.15, hspace=0.25)[:, 1:].subgridspec(2, 2, wspace=0.32, hspace=0.25)
    rs = c1[1].subgridspec(3, 3, width_ratios=[0.42, 1, 0.04], height_ratios=[0.22, 1, 0.12])   # e: rho panel

    # ---- a, b: whole stack, Rastermap order fit on odd trials; odd (train) and even (test) halves
    RM = rastermap_rows()
    for k, (X, ttl, col) in enumerate(((RM['train'], 'train: odd trials, sorted by their Rastermap fit', 0),
                                      (RM['test'], 'test: even trials, same order (cross-validated)', 3))):
        a = fig.add_subplot(r0[col])
        rastermap_panel(a, fig.add_subplot(r0[col + 1]), X, RM, ttl, k == 0)
        letter(fig, a, 'ab'[k], dx=-0.05, dy=0.035)
    extra['rastermap'] = dict(n=int(RM['n']), rows_per_drawn_row=RM_BIN,
                              n_sparse=int(sum(np.diff(RM['edges'])[c] for c in SPARSE_CL)),
                              n_dense=int(sum(np.diff(RM['edges'])[c] for c in DENSE_CL)))

    def type_grid(spec, panel, t0, xlab, rlab, lift=0.0):
        """Rows sparse, dense (real passing units); columns LLL, RRR."""
        sub = spec.subgridspec(2, 2, wspace=0.08, hspace=0.1)
        for i_, g in enumerate(GR):
            for k, ty in enumerate(LR):
                a = fig.add_subplot(sub[i_, k])
                if lift:                                     # shift the grid up (figure fraction)
                    p_ = a.get_position()
                    a.set_position([p_.x0, p_.y0 + lift, p_.width, p_.height])
                X = PZ[f'{panel}|{ty}|real|{g}'].astype(float)
                a.imshow(scale(X), aspect='auto', cmap='Greys', interpolation='none', vmin=0, vmax=1,
                         extent=(t0, t0 + 150, len(X), 0))
                a.set_yticks([])
                tk = [t0, t0 + 75, t0 + 150]
                last = i_ == 1
                a.set_xticks(tk if last else [], ([f'{v:g}' for v in tk] if k == 0 else ['', f'{tk[1]:g}', f'{tk[2]:g}'])
                             if last else [])
                a.tick_params(labelsize=7.5, pad=1, length=2)
                if i_ == 0:
                    a.set_title(ty, fontsize=8.5, pad=2)
                d = PJ[panel][f'{ty}|real|{g}']
                a.text(0.03, 0.03, f'{d["n"]}\nr = {d["r"]:.2f}', transform=a.transAxes, ha='left', va='bottom',
                       fontsize=7, color=C[g], bbox=dict(fc='w', ec='none', pad=0.4, alpha=0.85), linespacing=1.05)
                if k == 0:
                    a.set_ylabel(f'{g}\n{100 * npass[g] / ng[g]:.1f}%', color=C[g], fontweight='bold', fontsize=8,
                                 labelpad=2)
                for sp_ in a.spines.values():
                    sp_.set_linewidth(0.4)
                if i_ == 0 and k == 0:
                    first = a
                if last and k == 0:
                    a10 = a
        fig.text((first.get_position().x0 + a.get_position().x1) / 2, a10.get_position().y0 - 0.026,
                 f'{xlab};\nQ1 + Q3 trials, sorted by Q0 + Q2\nstimulus peak; {rlab}', ha='center', va='top',
                 fontsize=7.5)
        return first

    # ---- c: stimulus-aligned rasters
    a00 = type_grid(r1[0], 'a', 0, 'time from stimulus (ms)', 'r: Q0 + Q2 vs Q1 + Q3 peak', lift=0.015)
    letter(fig, a00, 'c', dx=-0.05, dy=0.015)
    extra['a'] = {k: PJ['a'][k] for k in PJ['a'] if k.split('|')[0] in LR and '|real|' in k}
    extra['pct_pass_LLL_or_RRR'] = {g: 100 * npass[g] / ng[g] for g in GR}

    # ---- f: held-out width
    bsub = r1[2].subgridspec(2, 1, height_ratios=[1.2, 1], hspace=0.85)
    btop = bsub[0].subgridspec(1, 3, width_ratios=[0.3, 1, 0.1])
    o, ol = R['A']['LLL+RRR'], LW['LLL+RRR']['A']
    ab = fig.add_subplot(btop[1])
    prof = [(o['profile_sparse'], o['raw']['sparse'], C['sparse'], '-', 'sparse'),
            (o['profile_dense'], o['raw']['dense'], C['dense'], '-', 'dense, thinned')]   # ≤ 8 Hz: forest row only
    for j, (pr, w, col, ls, lb) in enumerate(prof):
        pr = np.array(pr)
        lag = np.arange(len(pr)) - len(pr) // 2
        ab.plot(lag, pr, color=col, lw=1.0, ls=ls)
        ab.text(0.04, 0.03 + 0.13 * (1 - j), f'{lb} {w:.1f}', transform=ab.transAxes, color=col, fontsize=7,
                va='bottom')
    ab.axhline(0.5, color='0.7', lw=0.4)
    ab.set_xlim(0, 60), ab.set_xticks([0, 30, 60])
    ab.set_ylim(-0.45, 1.05), ab.set_yticks([0, 0.5, 1])
    ab.set_xlabel('lag (ms)', labelpad=1)
    ab.set_ylabel('correlation / lag 0', labelpad=1)
    ab.set_title('Q1 × Q3 cross-correlogram,\nLLL + RRR; half-width (ms)', pad=3)
    clean(ab)
    letter(fig, ab, 'f', dx=-0.06, dy=0.012)
    assert np.allclose(PC['real']['LLL+RRR']['raw']['sparse'], o['raw']['sparse'])
    af_ = fig.add_subplot(bsub[1].subgridspec(1, 3, width_ratios=[0.5, 1, 0.62])[1])
    extra['b'] = width_forest(af_, R, LW, ('LLL+RRR',), FS=7, stars=True)

    # ---- d: example sparse / dense pair, selection and measurement halves (Supplementary Fig. S2b, c)
    import fig_heldout_schematic as HSC                     # lazy: it imports this module
    EX = np.load(HSC.CACHE)
    popx = json.load(open(HSC.POPAC))['A'][HSC.S]
    jx = HSC.pick(EX, {g: popx[f'profile_{g}'] for g in GR})
    exa = {}
    for col, (ks, ttl) in enumerate((((0, 2), 'select'), ((1, 3), 'measure'))):
        for i, g in enumerate(GR):
            ax = fig.add_subplot(ex[i, col])
            for k in ks:
                ax.plot(HSC.W.T, EX[f'q{k}'][jx, i], color=HSC.QC[k], lw=0.7)
            if col == 0:
                ax.axvspan(75, 150, color='.93', zorder=-1, lw=0)
                ax.set_ylabel(g, color=C[g], fontsize=7, labelpad=2)
            ax.axvline(EX['peak'][jx], color=C[g], lw=0.5, ls=':')
            ax.set_xlim(0, 150), ax.set_ylim(bottom=0), ax.set_yticks([])
            ax.set_xticks([0, 75, 150], ['0', '', '150'] if i == 1 else [])
            ax.tick_params(labelsize=6, length=2, pad=1)
            if i == 0:
                ax.set_title(ttl, fontsize=7, pad=9)
                for q_, k in enumerate(ks):
                    ax.text(0.5 + (q_ - 0.5) * 0.4, 1.02, f'Q{k}', transform=ax.transAxes, color=HSC.QC[k],
                            fontsize=6, ha='center', va='bottom', fontweight='bold')
            clean(ax)
            exa[i, col] = ax
    fig.text((exa[1, 0].get_position().x0 + exa[1, 1].get_position().x1) / 2, exa[1, 0].get_position().y0 - 0.028,
             'time from stimulus (ms)', ha='center', fontsize=6.5)
    letter(fig, exa[0, 0], 'd', dx=-0.06, dy=0.02)
    extra['example_pair'] = dict(uuid=[str(u) for u in np.atleast_1d(EX['uuid'][jx])], peak_ms=float(EX['peak'][jx]))

    # ---- e: rho_stim and rho_move (fast / slow RT split within contrast; step 9) as Fig 5e's bars
    RL = json.load(open(HS / 'heldout_rt_lock.json'))
    el = fig.add_subplot(rs[1, 1])
    rows = [('sparse', 'sparse', C['sparse']), ('dense', 'dense', C['dense'])]   # ≤ 8 Hz dense: caption only
    extra['c'] = {}
    bw = 0.36
    for k_, (key, lab_, col) in enumerate(rows):
        o = RL[f'{key}|by_contrast']
        for j_, (rk, hatch) in enumerate((('stim', None), ('move', '////'))):
            x_ = k_ + (j_ - 0.5) * bw
            v_, ci_ = o[f'rho_{rk}'], o[f'ci_rho_{rk}']
            el.bar(x_, v_, bw, color=col if hatch is None else 'w', edgecolor=col, hatch=hatch, lw=1,
                   alpha=0.55 if key == 'dense_le8hz' and hatch is None else 1)
            el.errorbar(x_, v_, yerr=[[v_ - ci_[0]], [ci_[1] - v_]], color='k', lw=0.9, capsize=2)
        if o['p_SL_gt0_boot'] < .05:                        # stimulus vs movement differ (SL != 0)
            top_ = max(o['ci_rho_stim'][1], o['ci_rho_move'][1]) + 0.05
            el.plot([k_ - bw / 2, k_ - bw / 2, k_ + bw / 2, k_ + bw / 2], [top_ - 0.03, top_, top_, top_ - 0.03],
                    color='k', lw=0.7)
            el.text(k_, top_ - 0.02, '*', ha='center', va='bottom', fontsize=10)
        extra['c'][key] = dict(n=o['n_units'], rho_stim=o['rho_stim'], ci_rho_stim=o['ci_rho_stim'],
                               rho_move=o['rho_move'], ci_rho_move=o['ci_rho_move'], SL=o['SL'],
                               p_SL=o['p_SL_gt0_boot'])
    el.axhline(1, color='0.5', lw=0.6, ls=':')
    el.set_xticks(range(len(rows)), [r_[1] for r_ in rows], fontsize=7)
    el.set_ylim(0, 1.55), el.set_yticks([0, 0.5, 1])
    el.set_xlim(-0.6, len(rows) - 0.4)
    el.set_ylabel('fast vs slow RT\ncovariance\n(normalized), ρ', labelpad=2, fontsize=7)
    el.set_title('stimulus or movement?', pad=16)
    el.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc='0.4', ec='0.4', label='stimulus'),
                       plt.Rectangle((0, 0), 1, 1, fc='w', ec='0.4', hatch='////', label='movement')],
              frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7, handlelength=1.3,
              columnspacing=1.0, borderaxespad=0)
    clean(el)
    letter(fig, el, 'e', dx=-0.105, dy=0.015)


    # ---- g: Beryl pies of the LLL-or-RRR passing units
    beryl = L['reg']['Beryl']
    ok = L['ok'] & ~np.isin(beryl, ['root', 'void', ''])
    pal = np.load(PALETTE, allow_pickle=True).flat[0]['palette']
    ae = []
    extra['e'] = {}
    for j, g in enumerate(GR):
        a = fig.add_subplot(r3[0].subgridspec(1, 2, wspace=0.75)[j], projection='polar')
        p_ = a.get_position()                                # shift the pies left (figure fraction)
        a.set_position([p_.x0 - 0.035, p_.y0, p_.width, p_.height])
        m = (grp[g] & SEL['real'])[ok]
        wv = region_pie(a, beryl[ok], m, pal, True, n_labels=0)
        reg_, v_ = list(wv), np.array(list(wv.values()))
        mid_ = 2 * np.pi * (np.cumsum(v_) - v_ / 2)
        put = []                                             # 6 largest wedges, names only, skip crowded ones
        for i_ in np.argsort(-v_):
            if len(put) == 6:
                break
            if any(abs((mid_[i_] - q + np.pi) % (2 * np.pi) - np.pi) < np.radians(22) for q in put):
                continue
            put.append(mid_[i_])
            ang = np.degrees(mid_[i_])
            rot, ha = (ang + 180, 'right') if 90 < ang < 270 else (ang, 'left')
            a.text(mid_[i_], 1.05, reg_[i_], rotation=rot, rotation_mode='anchor', ha=ha, va='center',
                   fontsize=6.5, color=pal[reg_[i_]])
        a.set_title(f'{g}\nn = {m.sum():,}', color=C[g], fontweight='bold', pad=22)
        ae.append(a)
        extra['e'][g] = dict(n=int(m.sum()), n_regions=int(len(np.unique(beryl[ok][m]))))
    letter(fig, ae[0], 'g', dx=-0.012, dy=0.06)

    # ---- h: Cosmos shares of the passing units; * = rate-stratified label shuffle, Bonferroni
    cos = L['reg']['Cosmos']
    bad = np.isin(cos, ['root', 'void', ''])
    share = {}
    for g in GR:
        cz = cos[SEL['real'] & grp[g] & ~bad]
        share['real', g] = dict(n=int(len(cz)), share_pct={c: float(100 * (cz == c).mean()) for c in COSMOS})
    CR = json.load(open(HS / 'heldout_cosmos_rate.json'))
    assert all(CR['n'][g] == share['real', g]['n'] for g in GR)
    rt = CR['region_test']['rate_stratified']
    af = fig.add_subplot(r3[1])
    p_ = af.get_position()                                  # lift h slightly
    af.set_position([p_.x0, p_.y0 + 0.012, p_.width, p_.height])
    x = np.arange(len(COSMOS))
    for j, g in enumerate(GR):
        af.bar(x + (j - 0.5) * 0.38, [share['real', g]['share_pct'][c] for c in COSMOS], 0.36, color=C[g])
    for i, c in enumerate(COSMOS):
        if rt[c]['p_bonf'] < .05:
            v = max(share['real', g]['share_pct'][c] for g in GR)
            af.text(i, v + 0.3, '*', ha='center', va='bottom', fontsize=10)
    af.set_xticks(x, COSMOS, rotation=45, ha='right', rotation_mode='anchor', fontsize=7)
    af.set_xlim(-0.6, len(COSMOS) - 0.4), af.set_ylim(0, 30)
    af.set_ylabel('% of passing units')
    af.set_title('Cosmos region (* p < .05, Bonferroni)', pad=4)
    for j, g in enumerate(GR):
        af.text(0.02, 0.99 - 0.12 * j, f'{g} (n = {share["real", g]["n"]:,})', color=C[g], ha='left', va='top',
                transform=af.transAxes, fontsize=7)
    clean(af)
    letter(fig, af, 'h', dx=-0.06, dy=0.03)
    share['test', 'rate_stratified'] = rt
    extra['f'] = {f'{nm}|{g}': v for (nm, g), v in share.items()}

    # ---- i: does anatomical region predict held-out latency? Fig 5h partner test
    PT = json.load(open(HS / 'heldout_lr_partner.json'))
    PZd = np.load(HS / 'heldout_lr_partner.npz')
    ag = fig.add_subplot(r3[2])
    p_ = ag.get_position()                                  # lift i slightly
    ag.set_position([p_.x0, p_.y0 + 0.012, p_.width, p_.height])
    bins = np.arange(-0.2, 1.0, 0.01)
    hmax = 0
    for g in GR:                                             # r on x; partner draws as histograms
        for key in ('beryl_other_probe', 'cosmos'):
            h, _ = np.histogram(PZd[f'{g}|{key}'], bins)
            hmax = max(hmax, h.max())
    yr = hmax / 0.42                                         # histograms fill the lower part
    for g in GR:
        o = PT[g]
        ag.hist(PZd[f'{g}|beryl_other_probe'], bins=bins, color=C[g], alpha=0.35, lw=0)
        ag.hist(PZd[f'{g}|beryl_other_probe'], bins=bins, color=C[g], histtype='step', lw=0.7)
        ag.hist(PZd[f'{g}|cosmos'], bins=bins, color=C[g], histtype='step', lw=0.7, ls='--')
        ag.plot([o['real_r']] * 2, [0, 0.45 * yr], color=C[g], lw=1.4)
        sig = max(o[k_]['p'] for k_ in ('beryl_other_probe', 'cosmos')) < .05
        ag.text(o['real_r'], 0.48 * yr, f'{o["real_r"]:.2f}' + ('*' if sig else ''), color=C[g], ha='center',
                va='bottom', fontsize=7.5)
    ag.set_ylim(0, yr)
    ag.set_xlim(-0.2, 1.0), ag.set_xticks([0, 0.5, 1])
    ag.set_yticks([])
    ag.set_xlabel('Q1 vs Q3 peak r', labelpad=1)
    ag.set_ylabel('partner draws', labelpad=2)
    ag.set_title('region barely predicts latency', pad=4)
    ag.legend(handles=[plt.Line2D([], [], color='0.3', lw=1.4, label='same unit'),
                       plt.Line2D([], [], color='0.3', lw=0.7, label='partner: same Beryl, other probe'),
                       plt.Line2D([], [], color='0.3', lw=0.7, ls='--', label='partner: same Cosmos')],
              frameon=False, loc='upper left', bbox_to_anchor=(0.0, 1.0), fontsize=6.5, handlelength=1.6,
              borderaxespad=0, labelspacing=0.25)
    clean(ag)
    ag.spines['left'].set_visible(False)
    letter(fig, ag, 'i', dx=-0.04, dy=0.03)
    extra['g'] = PT

    fig.savefig(OUT / 'fig_sparse_dense_summary.png', dpi=300)
    fig.savefig(OUT / 'fig_sparse_dense_summary.pdf')
    json.dump(extra, open(OUT / 'fig_extra.json', 'w'), indent=1)
    print(json.dumps({k: extra[k] for k in ('pct_pass_LLL_or_RRR', 'c', 'e')}, indent=1))


if __name__ == '__main__':
    main()
