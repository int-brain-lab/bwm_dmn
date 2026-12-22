#!/usr/bin/env python3
"""Fig. 5: brain-wide, within-region stimulus-locked temporal tiling (dense and sparse),
validated on held-out trials (183 x 186 mm, 9-panel 2+3+2+2 layout for one A4 page).

a, b  Whole-stack Rastermap (54,569 neurons) on odd (train) and even (test) trials,
      20-row raw z-score averaging before PowerNorm(0.5, 0, 1.5) with data-stage
      interpolation; sidebars mark dense (clusters 21-28) and sparse (25 clusters).
c     Example late-peaking sparse / dense pair (held-out quarter-split design):
      Q0, Q2 PETHs used for selection (grey 75-150 ms) and Q1, Q3 PETHs used for
      measurement after equalising trials and spikes (Ari Fig. 1d).
d     Held-out Q1 + Q3 stimulus-aligned rasters of passing sparse (4.5%) and dense
      (42.0%) units in L_sL_cL_b,s and R_sR_cR_b,s, sorted by Q0 + Q2 peak (Ari Fig. 1c).
e     Stimulus vs movement locking, SNR-free normalized covariance rho between fast-
      and slow-RT PETHs split within contrast (Ari Fig. 1e).
f     Held-out response width of late-peaking units (Q0 + Q2 peak 75-150 ms):
      left, Q1 x Q3 cross-correlogram (L_sL_cL_b,s + R_sR_cR_b,s); right, dense - sparse
      half-width gap vs dense - dense null across three rate/thinning controls (Ari Fig. 1f).
g     Cosmos regional shares of passing sparse and dense units, * p < .05 Bonferroni
      within firing-rate bins (Ari Fig. 1h).
h     Held-out peak latency across 87 Beryl regions with >= 20 reliable neurons
      (within-region IQR ribbon vs between-region median curve).
i     Anatomical region identity barely predicts single-neuron latency (same neuron vs
      same Beryl region on another probe vs same Cosmos division).

Helpers group_pies, single_pie, cortex_rate_panel, region_rate_panel, shuffle_panel,
noise_panels, and save remain exported for si/make_latency_tiling_controls.py.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEQ_DIR = HERE.parent / "sequence_analysis"
ARI_OUT = SEQ_DIR / "heldout_results"
if not ARI_OUT.exists():
    ARI_OUT = Path(os.environ.get("DMN_DATA", Path.home() / "dmn")) / "heldout_results"
sys.path.insert(0, str(SEQ_DIR))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

from seq_common import use_private_base  # noqa: E402
import ari_controls  # noqa: E402
import latency_tiling_groups  # noqa: E402
import seq_rasters  # noqa: E402

sys.path.insert(0, str(HERE.parent / "fig_anatomy"))
import regenerate_from_data as fig_anatomy  # noqa: E402

FIG_SI = HERE.parent / "fig_si"
sys.path.insert(0, str(FIG_SI))
import make_cortex_rate as cortex_rate  # noqa: E402

MM = 1 / 25.4
ROW_BLOCK = 5
RM_BIN = 20  # consecutive stack rows averaged in raw z-score space before PowerNorm
COL_SPARSE = "#1f77b4"
COL_DENSE = "#ff7f0e"
GROUPS = {"sparse": (latency_tiling_groups.SPARSE, COL_SPARSE),
          "dense": (latency_tiling_groups.DENSE, COL_DENSE)}
C_MAP = {"sparse": COL_SPARSE, "dense": COL_DENSE}
QC = ["#8c8c8c", "#e6a700", "#bdbdbd", "#7b3294"]  # Q0, Q1, Q2, Q3
N_PIE_LABELS = 10
PIE_NMIN = 50
STIM6 = ["block_change_s", "stimLbLcL", "stimLbRcL", "stimRbRcR", "stimRbLcR", "mistake_s"]
COSMOS = ["Isocortex", "HPF", "OLF", "CTXsp", "CNU", "TH", "HY", "MB", "HB", "CB"]
TYPE_SUB = {
    "chg": r"$\mathrm{change_b,s}$",
    "LLL": r"$\mathrm{L_sL_cL_b,s}$",
    "LRL": r"$\mathrm{L_sL_cR_b,s}$",
    "RRR": r"$\mathrm{R_sR_cR_b,s}$",
    "RLR": r"$\mathrm{R_sR_cL_b,s}$",
    "mis": r"$\mathrm{mistake,s}$",
    "LLL+RRR": r"$\mathrm{L_sL_cL_b,s} + \mathrm{R_sR_cR_b,s}$",
}
RASTER_NORM = PowerNorm(gamma=0.5, vmin=0.0, vmax=1.5)


def thresholded(X, q=80, gamma=0.5):
    med = np.median(X, 1, keepdims=True)
    hi = np.percentile(X, 99, 1, keepdims=True)
    R = np.clip((X - med) / (hi - med + 1e-6), 0, 1)
    return np.where(R >= np.percentile(R, q, 1, keepdims=True), R, 0) ** gamma


def to_image(M):
    n = M.shape[0] // ROW_BLOCK * ROW_BLOCK
    M = M[:n].reshape(-1, ROW_BLOCK, M.shape[1]).mean(1)
    return np.repeat((1 - M)[..., None], 3, axis=2)


cluster_bounds = latency_tiling_groups.cluster_bounds


def runs(clusters):
    out, cl = [], sorted(clusters)
    for c in cl:
        if out and c == out[-1][1] + 1:
            out[-1] = (out[-1][0], c)
        else:
            out.append((c, c))
    return out


def bracket(ax, lo, hi, color, text=None, x=1.02, text_dx=0.025):
    trans = blended_transform_factory(ax.transAxes, ax.transData)
    ax.plot([x, x], [lo, hi], color=color, lw=2.2, transform=trans,
            clip_on=False, solid_capstyle="butt")
    if text:
        ax.text(x + text_dx, (lo + hi) / 2, text, color=color, rotation=90, ha="left",
                va="center", fontsize=5, transform=trans)


def group_pies(fig, cell, r, title_y=1.18, wspace=0.35):
    """Beryl composition of dense and sparse as vector pies (shared label scaling)."""
    br = fig_anatomy.BrainRegions()
    regs = np.asarray(br.id2acronym(np.asarray(r["ids"]), mapping="Beryl")).astype(str)
    keep = ~np.isin(np.char.lower(regs), ["root", "void"])
    total = fig_anatomy.Counter(regs[keep])
    canonical = list(br.id2acronym(np.load(Path(fig_anatomy.iblatlas.__file__).parent / "beryl.npy"),
                                   mapping="Beryl"))
    G = latency_tiling_groups.group_indices(r)
    data = []
    for g, name in (("dense", "dense"), ("sparse", "sparse")):
        idx = G[g][keep[G[g]]]
        counts = fig_anatomy.Counter(regs[idx])
        order = [x for x in canonical if x in counts and total[x] >= PIE_NMIN]
        order += sorted(x for x in counts if x not in set(order) and total[x] >= PIE_NMIN)
        w = np.array([counts[x] / total[x] for x in order])
        data.append((name, order, w / w.sum(), G[g].size))
    top = [np.sort(f)[::-1][:N_PIE_LABELS] for _, _, f, _ in data]
    f_lo, f_hi = min(float(t.min()) for t in top), max(float(t.max()) for t in top)
    sg = cell.subgridspec(1, 2, wspace=wspace)
    labels, titles, axes = [], [], []
    for k, (name, order, frac, n) in enumerate(data):
        ax = fig.add_subplot(sg[0, k], projection="polar")
        edges = np.r_[0.0, 2 * np.pi * np.cumsum(frac)]
        colors = fig_anatomy.region_colors(br, order)
        ax.bar(edges[:-1], np.ones(len(frac)), width=np.diff(edges), bottom=0.0,
               align="edge", color=colors, edgecolor=colors, linewidth=0.15)
        ax.set_ylim(0, fig_anatomy.PIE_RMAX)
        ax.set_axis_off()
        titles.append(ax.text(0.5, title_y, f"{name} (n = {n:,})", transform=ax.transAxes, ha="center",
                              va="bottom", fontsize=5.8, color=GROUPS[name][1], fontweight="bold"))
        for i in np.argsort(-frac)[:N_PIE_LABELS]:
            ax.bar(edges[i], 1.0, width=edges[i + 1] - edges[i], bottom=0.0, align="edge",
                   fill=False, edgecolor="white", linewidth=0.5, zorder=3)
            mid = edges[i] + np.pi * frac[i]
            size = 3.5 + 3.0 * (frac[i] - f_lo) / (f_hi - f_lo)
            t = ax.text(mid, 1.06, order[i], rotation_mode="anchor", va="center",
                        fontsize=size, color=colors[i], clip_on=False)
            fig_anatomy.orient_radially(t, mid)
            t.wedge_mid = mid
            labels.append(t)
        axes.append(ax)
    fig_anatomy.separate_labels(fig, labels, titles)
    fig_anatomy.check_labels_centred(fig, labels)
    return axes


def single_pie(fig, cell, r, which="dense", title_y=1.18):
    br = fig_anatomy.BrainRegions()
    regs = np.asarray(br.id2acronym(np.asarray(r["ids"]), mapping="Beryl")).astype(str)
    keep = ~np.isin(np.char.lower(regs), ["root", "void"])
    total = fig_anatomy.Counter(regs[keep])
    canonical = list(br.id2acronym(np.load(Path(fig_anatomy.iblatlas.__file__).parent / "beryl.npy"),
                                   mapping="Beryl"))
    G = latency_tiling_groups.group_indices(r)
    data = {}
    for g, name in (("dense", "dense"), ("sparse", "sparse")):
        idx = G[g][keep[G[g]]]
        counts = fig_anatomy.Counter(regs[idx])
        order = [x for x in canonical if x in counts and total[x] >= PIE_NMIN]
        order += sorted(x for x in counts if x not in set(order) and total[x] >= PIE_NMIN)
        w = np.array([counts[x] / total[x] for x in order])
        data[g] = (name, order, w / w.sum(), G[g].size)
    top = [np.sort(v[2])[::-1][:N_PIE_LABELS] for v in data.values()]
    f_lo, f_hi = min(float(t.min()) for t in top), max(float(t.max()) for t in top)

    name, order, frac, n = data[which]
    ax = fig.add_subplot(cell, projection="polar")
    edges = np.r_[0.0, 2 * np.pi * np.cumsum(frac)]
    colors = fig_anatomy.region_colors(br, order)
    ax.bar(edges[:-1], np.ones(len(frac)), width=np.diff(edges), bottom=0.0,
           align="edge", color=colors, edgecolor=colors, linewidth=0.15)
    ax.set_ylim(0, fig_anatomy.PIE_RMAX)
    ax.set_axis_off()
    titles = [ax.text(0.5, title_y, f"{name} (n = {n:,})", transform=ax.transAxes, ha="center",
                      va="bottom", fontsize=6, color=GROUPS[name][1])]
    labels = []
    for i in np.argsort(-frac)[:N_PIE_LABELS]:
        ax.bar(edges[i], 1.0, width=edges[i + 1] - edges[i], bottom=0.0, align="edge",
               fill=False, edgecolor="white", linewidth=0.5, zorder=3)
        mid = edges[i] + np.pi * frac[i]
        size = 3.5 + 3.5 * (frac[i] - f_lo) / (f_hi - f_lo)
        t = ax.text(mid, 1.06, order[i], rotation_mode="anchor", va="center",
                    fontsize=size, color=colors[i], clip_on=False)
        fig_anatomy.orient_radially(t, mid)
        t.wedge_mid = mid
        labels.append(t)
    fig_anatomy.separate_labels(fig, labels, titles)
    fig_anatomy.check_labels_centred(fig, labels)
    return ax


def cortex_rate_panel(ax, letter="g"):
    R = np.load(FIG_SI / "results/cortex_rate.npz", allow_pickle=True)
    cl = R["rm_cluster"].astype(int)
    col = np.where(np.isin(cl, latency_tiling_groups.SPARSE), GROUPS["sparse"][1],
                   np.where(np.isin(cl, latency_tiling_groups.DENSE), GROUPS["dense"][1], "0.6"))
    o = np.argsort(col != "0.6", kind="stable")
    cortex_rate.scatter_clusters(ax, R["rm_med"][o], R["rm_ctx"][o], R["rm_n"][o], R["base_ctx"],
                                 colors=col[o], size=(0.8, 7))
    k = int(np.argmax(R["rm_ctx"]))
    x, y = np.log10(R["rm_med"][k]), R["rm_ctx"][k]
    ax.annotate(f"Rastermap cluster {cl[k]}", (x, y), xytext=(x + 0.35, y + 0.12), fontsize=5,
                arrowprops=dict(arrowstyle="-", lw=0.4, color="0.3"), va="bottom")
    ax.set_ylim(0, 0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0.98, 0.19, "sparse", color=GROUPS["sparse"][1], transform=ax.transAxes,
            ha="right", fontsize=4.6)
    ax.text(0.98, 0.08, "dense", color=GROUPS["dense"][1], transform=ax.transAxes,
            ha="right", fontsize=4.6)
    ax.text(-0.3, 1.06, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")


def region_rate_panel(ax, letter="h", lx=-0.18):
    R = np.load(FIG_SI / "results/cortex_rate.npz", allow_pickle=True)
    cortex_rate.panel_region_scatter(ax, R, cortex_rate.beryl_colors(R["reg_names"]))
    ax.spines[["top", "right"]].set_visible(False)
    if letter:
        ax.text(lx, 1.06, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")


def shuffle_panel(fig, cell, letter):
    A = np.load(SEQ_DIR / "results/ari_controls.npz", allow_pickle=True)
    ax = fig.add_subplot(cell)
    ari_controls.draw_shuffle(ax, A, "shuffle_odd", stim_labels(),
                              "dense, neurons shuffled\nper type, own fit (odd trials)")
    ax.text(-0.2, 1.1, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")


def stim_labels():
    return [seq_rasters.dmn_bwm.peth_dictm[t] for t in STIM6]


def noise_panels(fig, cells, letters):
    D = np.load(SEQ_DIR / "results/degrade_tornado.npz", allow_pickle=True)
    for k, (key, half) in enumerate((("noisy_odd", "odd (train)"), ("noisy_even", "even (test)"))):
        ax = fig.add_subplot(cells[k])
        ax.imshow(to_image(thresholded(D[key]))[..., 0], cmap="gray", vmin=0, vmax=1,
                  aspect="auto", interpolation="antialiased", rasterized=True)
        for b in range(1, 6):
            ax.axvline(72 * b, color="0.5", lw=0.3, ls=":")
        ax.set_xticks([72 * b + 36 for b in range(6)], stim_labels(), rotation=40, fontsize=4.3)
        ax.set_yticks([])
        ax.set_title(f"dense + noise, own fit\n{half}", fontsize=5.5)
        L, x1 = 0.05 * seq_rasters.dmn_bwm.c_sec, ax.get_xlim()[1]
        tr = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
        ax.plot([x1 - L, x1], [1.015, 1.015], color="k", lw=1.0, transform=tr,
                clip_on=False, solid_capstyle="butt")
        ax.text(x1 - L - 4, 1.015, "50 ms", ha="right", va="center", fontsize=4.5, transform=tr)
        ax.text(-0.22, 1.06, letters[k], transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
    ax = fig.add_subplot(cells[2])
    names = ["sparse", "dense + noise", "dense"]
    colors = [COL_SPARSE, "0.45", COL_DENSE]
    metrics = ["median reliability", "fraction r ≥ 0.3", "xval lag-0 corr", "peak-time ρ"]
    S, CI = D["stats"], D["stats_ci"]
    for j in range(3):
        x = np.arange(4) + 0.27 * (j - 1)
        ax.bar(x, S[j], width=0.26, color=colors[j], label=names[j])
        ax.errorbar(x, S[j], yerr=[S[j] - CI[j][:, 0], CI[j][:, 1] - S[j]], fmt="none", ecolor="k",
                    elinewidth=0.5, capsize=1.2)
    ax.set_xticks(range(4), metrics, fontsize=5)
    ax.set_title("noise alone turns dense into sparse statistics", fontsize=6)
    ax.legend(frameon=False, fontsize=4.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(-0.1, 1.06, letters[2], transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")


def save(fig, stem):
    """PDF (300 dpi crisp data-stage raster), PNG, and lossless FlateDecode /printer PDF."""
    fig.savefig(stem.with_suffix(".pdf"), dpi=300, facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    plt.close(fig)
    subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER", "-sDEVICE=pdfwrite",
                    "-dCompatibilityLevel=1.5", "-dPDFSETTINGS=/printer",
                    "-dDownsampleColorImages=false", "-dDownsampleGrayImages=false",
                    "-dAutoFilterColorImages=false", "-dColorImageFilter=/FlateEncode",
                    "-dAutoFilterGrayImages=false", "-dGrayImageFilter=/FlateEncode",
                    f"-sOutputFile={stem}_printer.pdf", str(stem.with_suffix(".pdf"))], check=True)
    print(f"Saved {stem}.pdf/.png and {stem.name}_printer.pdf")


def bin_rows(X, block=RM_BIN):
    n = X.shape[0]
    nb = -(-n // block)
    pad = np.full((nb * block - n, X.shape[1]), np.nan, np.float32)
    return np.nanmean(np.vstack([X.astype(np.float32), pad]).reshape(nb, block, -1), axis=1)


def raster(ax, axb, img_binned, r, cut, title, show_ylabel):
    """Whole-stack Rastermap panel using data-stage interpolation and 20-row z-score binning."""
    ax.set_facecolor("0.4")
    n_bins = sum(r["len"].values())
    ax.imshow(img_binned, cmap="gray_r", norm=RASTER_NORM, aspect="auto",
              interpolation="antialiased", interpolation_stage="data",
              alpha=0.95, rasterized=True)
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    start = 0
    for seg, n in r["len"].items():
        ax.text(start + n / 2, 1.02, r["peth_dict"][seg], transform=trans,
                rotation=60, ha="left", va="bottom", rotation_mode="anchor",
                fontsize=5.4, clip_on=False)
        start += n
        if start < n_bins:
            ax.axvline(start, color="grey", lw=0.35, ls="--", zorder=6)
    e = cut / RM_BIN - 0.5
    for y in e[1:-1]:
        ax.axhline(y, color="0.72", lw=0.12, zorder=5)
    tk = np.arange(0, len(e) - 1, 10)
    ax.set_yticks((e[tk] + e[tk + 1]) / 2, [str(v) for v in tk])
    ax.tick_params(axis="y", labelsize=5.2, length=1.5, pad=1)
    ax.set_xlim(0, n_bins)
    ax.set_xticks([])
    ax.set_ylim(e[-1], e[0])
    if show_ylabel:
        ax.set_ylabel("Rastermap cluster", fontsize=5.8, labelpad=1.5)
    for sp_ in ax.spines.values():
        sp_.set_visible(True)
        sp_.set_linewidth(0.4)
    ax.set_title(title, fontsize=6.2, pad=34)
    L = 0.2 * seq_rasters.dmn_bwm.c_sec
    ax.plot([n_bins - L, n_bins], [e[-1] * 1.024] * 2, color="k", lw=0.9, clip_on=False)
    ax.text(n_bins - L / 2, e[-1] * 1.042, "200 ms", ha="center", va="top", fontsize=5.2)

    axb.set_ylim(e[-1], e[0])
    axb.set_xlim(0, 1)
    axb.axis("off")
    for g in ("sparse", "dense"):
        cl, col = GROUPS[g]
        for c in cl:
            axb.add_patch(Rectangle((0.1, e[c]), 0.45, e[c + 1] - e[c], color=col, lw=0))
    axb.text(0.75, (e[44] + e[55]) / 2, "sparse", rotation=90, va="center", ha="left",
             fontsize=6.2, color=COL_SPARSE)
    axb.text(0.75, (e[21] + e[29]) / 2, "dense", rotation=90, va="center", ha="left",
             fontsize=6.2, color=COL_DENSE)
    return ax


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def _scale_rows(X):
    lo, hi = X.min(1, keepdims=True), X.max(1, keepdims=True)
    return (X - lo) / np.where(hi > lo, hi - lo, 1.0)


def _pick_example_pair(EX, pop_prof, T_grid):
    """Same selection criterion as fig_heldout_schematic.pick."""
    K = 60
    grid = np.arange(7.0, 143.0 + 1e-9, 1.0)
    N = len(grid)
    ov = N - np.abs(np.arange(-K, K + 1))

    def cc(a, b):
        x, y = np.interp(grid, T_grid, a), np.interp(grid, T_grid, b)
        c = np.correlate(y - y.mean(), x - x.mean(), "full")[N - 1 - K:N + K] / ov
        return (c + c[::-1]) / 2

    best, j0 = np.inf, None
    for j in range(len(EX["peak"])):
        if not 95 <= EX["peak"][j] <= 125:
            continue
        err = 0.0
        for i, g in enumerate(("sparse", "dense")):
            odd = EX["q0"][j, i] + EX["q2"][j, i]
            ev = EX["q1"][j, i] + EX["q3"][j, i]
            c = cc(EX["q1"][j, i], EX["q3"][j, i])
            if abs(T_grid[odd.argmax()] - T_grid[ev.argmax()]) > 12.5 or not c[K] > 0:
                err = np.inf
                break
            pr = np.array(pop_prof[g])
            m = len(pr) // 2
            err += np.sum((c[K - 40:K + 41] / c[K] - pr[m - 40:m + 41]) ** 2)
        if err < best:
            best, j0 = err, j
    return j0


def draw_example_pair(fig, spec, pop, letter="c"):
    """Panel c: compact quarter-split strip on top + example late-peaking sparse / dense pair."""
    EX = np.load(ARI_OUT / "oddeven_summary" / "heldout_schematic_example.npz")
    col_starts = np.array([25 * j + 4 * k for j in range(12) for k in range(6)]) * 0.5
    T_grid = col_starts[:67] + 6.25
    jx = _pick_example_pair(EX, {g: pop["A"]["LLL+RRR"][f"profile_{g}"] for g in ("sparse", "dense")}, T_grid)

    outer = spec.subgridspec(2, 1, height_ratios=[0.22, 1.0], hspace=0.42)
    # Compact quarter-split schematic strip on top (as Fig. S8a, shortened)
    as_ = fig.add_subplot(outer[0, 0])
    as_.set_xlim(0, 1)
    as_.set_ylim(0, 1)
    as_.axis("off")
    n_tiles = 8
    x0, tw = 0.02, 0.86 / n_tiles
    for i in range(n_tiles):
        k = i % 4
        as_.add_patch(Rectangle((x0 + i * tw + 0.004, 0.24), tw - 0.008, 0.56, color=QC[k], lw=0))
        as_.text(x0 + (i + 0.5) * tw, 0.52, f"Q{k}", ha="center", va="center", fontsize=4.3,
                 fontweight="bold", color="w" if k in (1, 3) else "k")
    as_.annotate("", xy=(x0 + n_tiles * tw + 0.10, 0.52), xytext=(x0 + n_tiles * tw + 0.008, 0.52),
                 arrowprops=dict(arrowstyle="->", lw=0.7, color="0.3"))
    as_.text(0.50, 0.88, "trials in order → quarter (mod 4)", ha="center", va="bottom",
             fontsize=4.8, color="0.25")

    sub = outer[1, 0].subgridspec(2, 2, wspace=0.22, hspace=0.22)
    exa = {}
    for col, (ks, ttl) in enumerate((((0, 2), "select"), ((1, 3), "measure"))):
        for i, g in enumerate(("sparse", "dense")):
            ax = fig.add_subplot(sub[i, col])
            for k in ks:
                ax.plot(T_grid, EX[f"q{k}"][jx, i], color=QC[k], lw=0.75)
            if col == 0:
                ax.axvspan(75, 150, color="0.93", zorder=-1, lw=0)
                ax.set_ylabel(g, color=C_MAP[g], fontsize=5.8, fontweight="bold", labelpad=2)
            ax.axvline(EX["peak"][jx], color=C_MAP[g], lw=0.55, ls=":")
            ax.set_xlim(0, 150)
            ax.set_ylim(bottom=0)
            ax.set_yticks([])
            ax.set_xticks([0, 75, 150], ["0", "75", "150"] if i == 1 else [])
            ax.tick_params(labelsize=5.0, length=1.8, pad=1)
            if i == 0:
                ax.set_title(ttl, fontsize=5.3, pad=5.8)
                for q_, k in enumerate(ks):
                    ax.text(0.5 + (q_ - 0.5) * 0.44, 1.03, f"Q{k}", transform=ax.transAxes,
                            color=QC[k], fontsize=5.0, ha="center", va="bottom", fontweight="bold")
            _clean(ax)
            exa[i, col] = ax
    mid_x = (exa[1, 0].get_position().x0 + exa[1, 1].get_position().x1) / 2
    fig.text(mid_x, exa[1, 0].get_position().y0 - 0.024, "time from stimulus (ms)",
             ha="center", va="top", fontsize=5.4)
    bb = as_.get_position()
    fig.text(0.025, bb.y1 + 0.018, letter, fontsize=8, fontweight="bold", va="bottom")
    return exa


def draw_heldout_rasters(fig, spec, letter="d"):
    """Panel d: held-out Q1 + Q3 rasters of passing sparse and dense units in LLL and RRR."""
    HS = ARI_OUT / "heldout_select"
    PJ = json.load(open(HS / "heldout_panels.json"))
    PZ = np.load(HS / "heldout_panels.npz")
    EX_J = json.load(open(ARI_OUT / "oddeven_summary" / "fig_extra.json"))
    pct = EX_J["pct_pass_LLL_or_RRR"]
    n_pass = {g: int(EX_J["c"][g]["n"]) for g in ("sparse", "dense")}

    sub = spec.subgridspec(2, 2, wspace=0.10, hspace=0.12)
    axes = {}
    for i_, g in enumerate(("sparse", "dense")):
        for k, ty in enumerate(("LLL", "RRR")):
            ax = fig.add_subplot(sub[i_, k])
            X = PZ[f"a|{ty}|real|{g}"].astype(float)
            ax.imshow(_scale_rows(X), aspect="auto", cmap="Greys", interpolation="none",
                      vmin=0, vmax=1, origin="lower", extent=(0, 150, 0, len(X)), rasterized=True)
            ax.set_yticks([])
            last = i_ == 1
            ax.set_xticks([0, 75, 150] if last else [],
                          (["0", "75", "150"] if k == 0 else ["", "75", "150"]) if last else [])
            ax.tick_params(labelsize=4.8, pad=1, length=1.8)
            if i_ == 0:
                ax.set_title(TYPE_SUB[ty], fontsize=5.8, pad=3)
            d = PJ["a"][f"{ty}|real|{g}"]
            ax.text(0.03, 0.96, f"{d['n']:,}\nr = {d['r']:.2f}", transform=ax.transAxes,
                    ha="left", va="top", fontsize=4.5, color=C_MAP[g],
                    bbox=dict(fc="w", ec="none", pad=0.3, alpha=0.88), linespacing=1.05)
            if k == 0:
                ax.set_ylabel(f"{g} {pct[g]:.1f}%\n(n = {n_pass[g]:,})", color=C_MAP[g], fontweight="bold",
                              fontsize=5.2, labelpad=2)
            for sp_ in ax.spines.values():
                sp_.set_linewidth(0.4)
            axes[i_, k] = ax
    mid_x = (axes[0, 0].get_position().x0 + axes[1, 1].get_position().x1) / 2
    fig.text(mid_x, axes[1, 0].get_position().y0 - 0.024,
             "time from stimulus (ms)", ha="center", va="top", fontsize=5.2)
    bb = axes[0, 0].get_position()
    fig.text(bb.x0 - 0.052, bb.y1 + 0.018, letter, fontsize=8, fontweight="bold", va="bottom")
    return axes


def draw_rt_locking(fig, spec, letter="e"):
    """Panel e: SNR-free fast vs slow RT normalized covariance rho (within contrast)."""
    RL = json.load(open(ARI_OUT / "heldout_select" / "heldout_rt_lock.json"))
    ax = fig.add_subplot(spec)
    bw = 0.36
    rows = [("sparse", "sparse", COL_SPARSE), ("dense", "dense", COL_DENSE)]
    for k_, (key, lab_, col) in enumerate(rows):
        o = RL[f"{key}|by_contrast"]
        for j_, (rk, hatch) in enumerate((("stim", None), ("move", "////"))):
            x_ = k_ + (j_ - 0.5) * bw
            v_, ci_ = o[f"rho_{rk}"], o[f"ci_rho_{rk}"]
            ax.bar(x_, v_, bw, color=col if hatch is None else "w", edgecolor=col,
                   hatch=hatch, lw=0.8)
            ax.errorbar(x_, v_, yerr=[[v_ - ci_[0]], [ci_[1] - v_]], color="k",
                        lw=0.75, capsize=1.4)
        if o["p_SL_gt0_boot"] < 0.05:
            top_ = max(o["ci_rho_stim"][1], o["ci_rho_move"][1]) + 0.06
            ax.plot([k_ - bw / 2, k_ - bw / 2, k_ + bw / 2, k_ + bw / 2],
                    [top_ - 0.03, top_, top_, top_ - 0.03], color="k", lw=0.6)
            ax.text(k_, top_ - 0.01, "*", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(1.0, color="0.5", lw=0.5, ls=":")
    ax.set_xticks([0, 1], ["sparse", "dense"], fontsize=5.2)
    ax.set_ylim(0, 1.38)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlim(-0.55, 1.55)
    ax.tick_params(labelsize=4.8, length=2, pad=1.5)
    ax.set_ylabel("fast vs slow RT\ncovariance (norm.), ρ", fontsize=5.1, labelpad=1.2)
    ax.set_title("stim.- or move.-locked?", fontsize=5.4, pad=10.0)
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc="0.4", ec="0.4", label="stim."),
                       Rectangle((0, 0), 1, 1, fc="w", ec="0.4", hatch="////", label="move.")],
              frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              fontsize=4.7, handlelength=0.95, columnspacing=0.65, borderaxespad=0)
    _clean(ax)
    bb = ax.get_position()
    fig.text(bb.x0 - 0.056, bb.y1 + 0.018, letter, fontsize=8, fontweight="bold", va="bottom")
    return ax


def draw_width_curve(fig, spec, pop, letter="f"):
    """Panel f: Q1 x Q3 population cross-correlogram (late-peak width, 75-150 ms)."""
    o = pop["A"]["LLL+RRR"]
    ax = fig.add_subplot(spec)
    for j, (pr, w, col, lb) in enumerate((
        (o["profile_sparse"], o["raw"]["sparse"], COL_SPARSE, "sparse"),
        (o["profile_dense"], o["raw"]["dense"], COL_DENSE, "dense, thinned"),
    )):
        pr = np.asarray(pr)
        lag = np.arange(len(pr)) - len(pr) // 2
        ax.plot(lag, pr, color=col, lw=1.0)
        ax.text(0.04, 0.04 + 0.13 * (1 - j), f"{lb}\n{w:.1f} ms" if j == 1 else f"{lb} {w:.1f} ms",
                transform=ax.transAxes, color=col, fontsize=4.6, va="bottom", linespacing=1.05)
    ax.axhline(0.5, color="0.7", lw=0.45)
    ax.set_xlim(0, 60)
    ax.set_xticks([0, 30, 60])
    ax.set_ylim(-0.45, 1.05)
    ax.set_yticks([0, 0.5, 1.0])
    ax.tick_params(labelsize=4.8, length=2, pad=1.5)
    ax.set_xlabel("lag (ms)", fontsize=5.2, labelpad=1.5)
    ax.set_ylabel("Q1 × Q3 corr. / lag 0", fontsize=5.1, labelpad=1.2)
    ax.set_title("late-peak width\n(75–150 ms)", fontsize=5.3, pad=3.5)
    _clean(ax)
    bb = ax.get_position()
    fig.text(bb.x0 - 0.052, bb.y1 + 0.018, letter, fontsize=8, fontweight="bold", va="bottom")
    return ax


def draw_width_forest(fig, spec, pop, lw, letter="g"):
    """Panel g: 3-row dense - sparse half-width gap forest plot vs dense - dense null."""
    ax = fig.add_subplot(spec)
    blocks = [
        ("after", pop["A"]["LLL+RRR"], "thinned\nafter select."),
        ("before", pop["B"]["LLL+RRR"], "thinned\nbefore select."),
        ("lowrate", lw["LLL+RRR"]["A"], "≤ 8 Hz\nnatural rate"),
    ]
    yt, yl = [], []
    for bi, (_, D, lbl) in enumerate(blocks):
        y = 2 - bi
        xr = D["raw"]
        lo_, hi_ = np.percentile(xr["null_gaps"], [2.5, 97.5])
        ax.add_patch(Rectangle((lo_, y - 0.25), hi_ - lo_, 0.5, color="0.85", lw=0))
        ax.plot([np.median(xr["null_gaps"])] * 2, [y - 0.25, y + 0.25], color="0.5", lw=0.75)
        ax.plot(xr["ci_gap"], [y, y], color="k", lw=0.9)
        ax.scatter([xr["gap"]], [y], s=9, color="k", zorder=3)
        if xr["p_vs_null"] < 0.05:
            ax.text(xr["ci_gap"][1] + 0.6, y, "*", va="center", ha="left", fontsize=7.5)
        ax.text(1.03, y, f"{xr['sparse']:.1f} / {xr['dense']:.1f}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=4.7)
        yt.append(y)
        yl.append(lbl)
    ax.set_yticks(yt, yl)
    ax.tick_params(axis="y", labelsize=4.7, length=0, pad=2)
    ax.tick_params(axis="x", labelsize=4.8, length=2, pad=1.5)
    ax.text(1.03, 2.55, "sparse / dense\n(ms)", transform=ax.get_yaxis_transform(),
            fontsize=4.4, va="bottom", color="0.3", linespacing=1.0)
    ax.axvline(0, color="k", lw=0.4)
    ax.set_xlim(-10, 15)
    ax.set_xticks([-10, 0, 10])
    ax.set_ylim(-0.55, 2.55)
    ax.set_xlabel("dense − sparse half-width (ms)", fontsize=5.1, labelpad=1.5)
    ax.set_title("gap vs dense − dense null", fontsize=5.4, pad=4)
    _clean(ax)
    ax.spines["left"].set_visible(False)
    bb = ax.get_position()
    fig.text(0.025, bb.y1 + 0.015, letter, fontsize=8, fontweight="bold", va="bottom")
    return ax


def passing_group_pies(fig, cell, r, title_y=1.08, wspace=0.22, n_labels=8, letter="h", y_letter=None):
    """Panel h: Beryl region fractions of held-out passing dense & sparse units (Fig. 5d)."""
    br = fig_anatomy.BrainRegions()
    regs = np.asarray(br.id2acronym(np.asarray(r["ids"]), mapping="Beryl")).astype(str)
    keep = ~np.isin(np.char.lower(regs), ["root", "void"])
    total = fig_anatomy.Counter(regs[keep])
    canonical = list(br.id2acronym(np.load(Path(fig_anatomy.iblatlas.__file__).parent / "beryl.npy"),
                                   mapping="Beryl"))
    hs = np.load(ARI_OUT / "heldout_select" / "heldout_select.npz")
    pos = {u: i for i, u in enumerate(np.asarray(r["uuids"]).astype(str))}
    row = np.array([pos.get(u, -1) for u in hs["uuid"].astype(str)])

    data = []
    for g, name in (("dense", "dense"), ("sparse", "sparse")):
        m = (hs["group"] == g) & hs["passed"][:, [1, 3]].any(1) & (row >= 0)
        idx = row[m]
        idx_v = idx[keep[idx]]
        counts = fig_anatomy.Counter(regs[idx_v])
        order = [x for x in canonical if x in counts and total[x] >= PIE_NMIN]
        order += sorted(x for x in counts if x not in set(order) and total[x] >= PIE_NMIN)
        w = np.array([counts[x] / total[x] for x in order])
        data.append((name, order, w / w.sum(), int(idx_v.size)))

    top = [np.sort(f)[::-1][:n_labels] for _, _, f, _ in data]
    f_lo, f_hi = min(float(t.min()) for t in top), max(float(t.max()) for t in top)
    sg = cell.subgridspec(1, 2, wspace=wspace)
    labels, titles, axes = [], [], []
    for k, (name, order, frac, n) in enumerate(data):
        ax = fig.add_subplot(sg[0, k], projection="polar")
        edges = np.r_[0.0, 2 * np.pi * np.cumsum(frac)]
        colors = fig_anatomy.region_colors(br, order)
        ax.bar(edges[:-1], np.ones(len(frac)), width=np.diff(edges), bottom=0.0,
               align="edge", color=colors, edgecolor=colors, linewidth=0.15)
        ax.set_ylim(0, fig_anatomy.PIE_RMAX)
        ax.set_axis_off()
        titles.append(ax.text(0.5, title_y, f"{name} (n = {n:,})", transform=ax.transAxes, ha="center",
                              va="bottom", fontsize=5.3, color=GROUPS[name][1], fontweight="bold"))
        for i in np.argsort(-frac)[:n_labels]:
            ax.bar(edges[i], 1.0, width=edges[i + 1] - edges[i], bottom=0.0, align="edge",
                   fill=False, edgecolor="white", linewidth=0.45, zorder=3)
            mid = edges[i] + np.pi * frac[i]
            size = 3.6 + 2.4 * (frac[i] - f_lo) / (f_hi - f_lo)
            t = ax.text(mid, 1.06, order[i], rotation_mode="anchor", va="center",
                        fontsize=size, color=colors[i], clip_on=False)
            fig_anatomy.orient_radially(t, mid)
            t.wedge_mid = mid
            labels.append(t)
        axes.append(ax)
    fig_anatomy.separate_labels(fig, labels, titles)
    fig_anatomy.check_labels_centred(fig, labels)
    bb0 = axes[0].get_position()
    yl = y_letter if y_letter is not None else bb0.y1 + 0.008
    fig.text(bb0.x0 - 0.018, yl, letter, fontsize=8, fontweight="bold", va="bottom")
    return axes


def draw_cosmos_panel(fig, spec, letter="i"):
    """Panel i: Cosmos regional shares of passing sparse and dense units (rate-stratified test)."""
    CR = json.load(open(ARI_OUT / "heldout_select" / "heldout_cosmos_rate.json"))
    rt = CR["region_test"]["rate_stratified"]
    ax = fig.add_subplot(spec)
    x = np.arange(len(COSMOS))
    for j, g in enumerate(("sparse", "dense")):
        vals = [CR["observed_pct"][g][c] for c in COSMOS]
        ax.bar(x + (j - 0.5) * 0.38, vals, 0.36, color=C_MAP[g])
    for i, c in enumerate(COSMOS):
        if rt[c]["p_bonf"] < 0.05:
            v = max(CR["observed_pct"][g][c] for g in ("sparse", "dense"))
            ax.text(i, v + 0.4, "*", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x, COSMOS, rotation=45, ha="right", rotation_mode="anchor", fontsize=4.8)
    ax.set_xlim(-0.6, len(COSMOS) - 0.4)
    ax.set_ylim(0, 29)
    ax.set_yticks([0, 10, 20, 30])
    ax.tick_params(axis="y", labelsize=4.8, length=2, pad=1.5)
    ax.set_ylabel("% of passing units", fontsize=5.2, labelpad=1.2)
    ax.set_title("Cosmos region (* p < .05, Bonf.)", fontsize=5.4, pad=4)
    for j, g in enumerate(("sparse", "dense")):
        ax.text(0.03, 0.98 - 0.14 * j, f"{g} (n = {CR['n'][g]:,})",
                color=C_MAP[g], ha="left", va="top", transform=ax.transAxes, fontsize=4.8)
    _clean(ax)
    bb = ax.get_position()
    fig.text(bb.x0 - 0.044, bb.y1 + 0.015, letter, fontsize=8, fontweight="bold", va="bottom")
    return ax


def main():
    seq_rasters.configure_style()
    d = use_private_base()
    r = d.regional_group("rm", vers="concat", cv=True)
    order, labels = latency_tiling_groups.load_fit(r)
    _, cut = cluster_bounds(labels[order])

    pop = json.load(open(ARI_OUT / "heldout_width" / "heldout_popac.json"))
    lw = json.load(open(ARI_OUT / "heldout_width" / "heldout_lowrate.json"))["sets"]

    # 11-panel 2 + 4 + 3 + 2 layout on 183 x 168.5 mm (full page width + full caption on one A4 page)
    H = 168.5
    R0 = (14.5, 62.7)    # a, b: whole-stack Rastermap (48.2 mm tall)
    R1 = (73.2, 100.7)   # c, d, e, f: quarter strip + pair, rasters, RT locking, width curve (27.5 mm)
    R2 = (111.2, 131.0)  # g, h, i: width gap forest, passing Beryl pies, Cosmos shares (19.8 mm)
    R3 = (141.0, 163.0)  # j, k: 87-region IQR ribbon, 4-group latency predictability (22.0 mm)

    fig = plt.figure(figsize=(183 * MM, H * MM))

    # Row 0 (a, b): whole-stack Rastermap in Ari's crisp proportions
    g0 = fig.add_gridspec(1, 5, width_ratios=[1, 0.08, 0.13, 1, 0.08], wspace=0.0,
                          left=0.070, right=0.975, top=1 - R0[0] / H, bottom=1 - R0[1] / H)
    for k, (key, title, col) in enumerate((
        ("concat_z_train", "train: odd trials, sorted by their Rastermap fit", 0),
        ("concat_z", "test: even trials, same order as odd trials (i.e. cross-validated)", 3),
    )):
        img_b = bin_rows(np.asarray(r[key], np.float32)[order])
        ax = raster(fig.add_subplot(g0[0, col]), fig.add_subplot(g0[0, col + 1]),
                    img_b, r, cut, title, show_ylabel=(k == 0))
        seq_rasters.label(fig, ax, "ab"[k], dx=-0.048, dy=0.040 * 180 / H)

    # Row 1 (c, d, e, f): example pair, half-width rasters, half-width RT locking, half-width width curve
    t1, b1 = 1 - R1[0] / H, 1 - R1[1] / H
    draw_example_pair(fig, fig.add_gridspec(1, 1, left=0.068, right=0.295, top=t1, bottom=b1)[0, 0],
                      pop, letter="c")
    draw_heldout_rasters(fig, fig.add_gridspec(1, 1, left=0.365, right=0.562, top=t1, bottom=b1)[0, 0],
                         letter="d")
    draw_rt_locking(fig, fig.add_gridspec(1, 1, left=0.648, right=0.758, top=t1, bottom=b1)[0, 0],
                    letter="e")
    draw_width_curve(fig, fig.add_gridspec(1, 1, left=0.835, right=0.975, top=t1, bottom=b1)[0, 0],
                     pop, letter="f")

    # Row 2 (g, h, i): half-width gap forest, passing Beryl pies, Cosmos shares
    t2, b2 = 1 - R2[0] / H, 1 - R2[1] / H
    draw_width_forest(fig, fig.add_gridspec(1, 1, left=0.118, right=0.258, top=t2, bottom=b2)[0, 0],
                      pop, lw, letter="g")
    passing_group_pies(fig, fig.add_gridspec(1, 1, left=0.352, right=0.655,
                                             top=t2 + 0.001, bottom=b2 - 0.020)[0, 0],
                       r, title_y=1.10, wspace=0.22, n_labels=8, letter="h", y_letter=t2 + 0.015)
    draw_cosmos_panel(fig, fig.add_gridspec(1, 1, left=0.720, right=0.975, top=t2, bottom=b2)[0, 0],
                      letter="i")

    # Row 3 (j, k): within-region IQR ribbon and 4-group latency predictability
    g3 = fig.add_gridspec(1, 2, width_ratios=[1.42, 1.0], wspace=0.28,
                          left=0.070, right=0.975, top=1 - R3[0] / H, bottom=1 - R3[1] / H)
    sys.path.insert(0, str(HERE / "si"))
    import region_latency_order as RLO  # noqa: E402
    rlo_res, rlo_reg20, rlo_meta = RLO.load_cached()
    rlo_colors = RLO.beryl_colors(rlo_reg20["region"].to_numpy())
    RLO.draw_panel_c(fig.add_subplot(g3[0, 0]), rlo_reg20, rlo_meta, rlo_colors,
                     letter="j", compact=True, lx=-0.12)
    RLO.draw_panel_a(fig.add_subplot(g3[0, 1]), rlo_res, letter="k", compact=True, lx=-0.17)

    save(fig, HERE / "latency_tiling")


if __name__ == "__main__":
    main()
