#!/usr/bin/env python3
"""Build all 4 draft figures cleanly without overwriting production manuscript figures:
  1. Fig. 4 draft: response_correlations_draft_v2.pdf/.png
  2. Fig. S2 draft (a-c only): specialization_metric_comparison_draft_abc.pdf/.png
  3. Fig. S5 draft (a-e, adding firing-rate scatter with dot size by n): cortical_subcortical_composition_draft_5p.pdf/.png
  4. Fig. S6 draft (a-i, 2-panel bottom row): latency_tiling_controls_draft_no_h.pdf/.png
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.patches import Ellipse
import numpy as np
from scipy.stats import entropy, mannwhitneyu, spearmanr
from scipy.spatial.distance import pdist, squareform

REPO = Path(__file__).resolve().parents[4]
MM = 1 / 25.4
DIV_DIR = REPO / "fig_response_correlations/si"
div_cache = DIV_DIR / "regional_diversity_fullspace_rand.npz"

# =============================================================================
# 1. DRAFT FIG. 4
# =============================================================================
FIG4_DIR = REPO / "fig_response_correlations/si/mixed_selectivity/si_figure"
sys.path.insert(0, str(FIG4_DIR.parent))
import make_figure as MF
sys.path.insert(0, str(REPO / "fig_response_correlations/si/neuron_correlation"))
import make_panel as XC
sys.path.insert(0, str(REPO / "sequence_analysis"))
import latency_tiling_groups as LTG

MF.style()
R_json = json.loads((FIG4_DIR.parent / "cache" / "results.json").read_text())
A_arr = np.load(FIG4_DIR.parent / "cache" / "arrays.npz")
FA = np.load(FIG4_DIR.parent / "cache" / "full_space_angles.npz")
FS = json.loads((FIG4_DIR.parent / "cache" / "full_space_epairs.json").read_text())["epairs"]
XK = json.loads((FIG4_DIR.parent / "cache" / "extra_panels_cd.json").read_text())
XA = np.load(FIG4_DIR.parent / "cache" / "extra_panels_cd.npz")
EX = json.loads((FIG4_DIR.parent / "cache" / "extra_nulls.json").read_text())["epairs"]
RR = json.loads((FIG4_DIR.parent / "cache" / "rrr_epairs.json").read_text())["epairs"]

NC_RES = REPO / "fig_response_correlations/si/neuron_correlation/results"
CM_real = np.load(NC_RES / "xcorr_clusters.npz")
XR_real = np.load(NC_RES / "xcorr.npz")
GM = np.load(NC_RES / "gauss_cov_matched.npz")
CA = np.load(NC_RES / "corr_vs_anatomy.npz")
DIV_D = np.load(DIV_DIR / "regional_diversity_fullspace_data.npz")
DIV_R = np.load(div_cache)

W4, H4 = 183.0, 128.0
R_ = lambda x, top, w, h: [x / W4, (H4 - top - h) / H4, w / W4, h / H4]

fig = plt.figure(figsize=(W4 * MM, H4 * MM))
VMAX = 0.4
top1, s1 = 10.5, 50.0

# Panel a: real correlation matrix (100 k-means clusters, no zoom box)
N_tot = int(XR_real["N"])
med_r, cut_r = LTG.cluster_bounds(XR_real["labels"])
axa = fig.add_axes(R_(10.5, top1, s1, s1))
edges_r = CM_real["cut"].astype(float)
pcm = axa.pcolormesh(edges_r, edges_r, CM_real["mean"], cmap="RdBu_r", vmin=-VMAX, vmax=VMAX,
                     rasterized=True, linewidth=0)
axa.set_xlim(0, N_tot); axa.set_ylim(N_tot, 0); axa.set_aspect("equal")
ticks10 = list(range(0, 100, 10))
axa.set_yticks(med_r[ticks10]); axa.set_yticklabels(ticks10)
axa.set_xticks(med_r[ticks10]); axa.set_xticklabels(ticks10)
axa.set_ylabel("k-means cluster"); axa.set_xlabel("k-means cluster")
axa.set_title("real neurons (odd vs even)", fontsize=5.8, pad=5)
MF.letter(axa, "a", x=-0.19)

# Panel b: Gaussian (cov-matched) correlation matrix (100 k-means clusters, same scale)
med_g, cut_g = LTG.cluster_bounds(GM["labels_gauss"])
axb = fig.add_axes(R_(70.5, top1, s1, s1))
edges_g = GM["cut_gauss"].astype(float)
axb.pcolormesh(edges_g, edges_g, GM["mean_gauss"], cmap="RdBu_r", vmin=-VMAX, vmax=VMAX,
               rasterized=True, linewidth=0)
axb.set_xlim(0, N_tot); axb.set_ylim(N_tot, 0); axb.set_aspect("equal")
axb.set_yticks(med_g[ticks10]); axb.set_yticklabels(ticks10)
axb.set_xticks(med_g[ticks10]); axb.set_xticklabels(ticks10)
axb.set_xlabel("k-means cluster")
axb.set_title("Gaussian, cov.-matched (odd vs even)", fontsize=5.8, pad=5)
MF.letter(axb, "b", x=-0.16)

# Shared horizontal colorbar centered below a & b
cax = fig.add_axes(R_(49.0, top1 + s1 + 9.5, 34.0, 2.3))
cb = fig.colorbar(pcm, cax=cax, orientation="horizontal")
cb.set_ticks([-VMAX, 0, VMAX]); cb.set_ticklabels([f"−{VMAX:g}", "0", f"{VMAX:g}"])
cb.set_label("r (cluster mean)", labelpad=1, fontsize=5.2)
cb.ax.tick_params(labelsize=4.8, length=1.5, pad=1)
cb.outline.set_linewidth(0.4)

# Panel c: Side-by-side real vs Gaussian (cov-matched) rasters (same 100 k-means order)
seg_lens = GM["seg_lens"]
n_bins = int(seg_lens.sum())
phase_counts = [4, 6, 7, 2, 2]
phase_names = ["pre", "stim", "pre-mv", "mv", "fb"]
seg_cum = np.r_[0, np.cumsum(seg_lens)]
ph_edges = seg_cum[np.r_[0, np.cumsum(phase_counts)]]
RNORM = PowerNorm(gamma=0.5, vmin=0.0, vmax=1.5)

raster_specs = [
    (132.5, GM["raster_real_even"], med_r, "real\n(even trials)", True),
    (157.5, GM["raster_gauss_even"], med_g, "Gaussian\n(cov.-matched)", False),
]
for k_r, (x_mm, img, med_y, ttl, is_left) in enumerate(raster_specs):
    axr = fig.add_axes(R_(x_mm, top1, 22.5, s1))
    axr.set_facecolor("0.4")
    axr.imshow(img, cmap="gray_r", norm=RNORM, aspect="auto", interpolation="antialiased",
               alpha=0.95, rasterized=True, extent=(0, n_bins, N_tot, 0))
    for pe in ph_edges[1:-1]:
        axr.axvline(pe, color="0.45", lw=0.35, ls=(0, (2, 2)), zorder=5)
    mids_ph = 0.5 * (ph_edges[:-1] + ph_edges[1:])
    axr.set_xticks(mids_ph)
    axr.set_xticklabels(phase_names, rotation=45, ha="right", fontsize=4.2, rotation_mode="anchor")
    axr.tick_params(axis="x", length=1.2, pad=1.0)
    if is_left:
        axr.set_yticks(med_y[ticks10[::2]]); axr.set_yticklabels(ticks10[::2], fontsize=4.5)
        axr.set_ylabel("k-means cluster", labelpad=1.5)
        MF.letter(axr, "c", x=-0.30)
    else:
        axr.set_yticks([])
    axr.set_title(ttl, fontsize=5.2, pad=3.5, linespacing=1.05)
    for sp in ("top", "right"):
        axr.spines[sp].set_visible(False)

# Row 2: d (silhouette), e (ePAIRS, NO tail highlight), f (AUC), g (regional diversity full-space)
top2, h2 = 83.5, 33.0
LAB = dict(gauss="Gaussian (cov.-matched)", copula="Gaussian copula", icamarg="ICA-marginal")
COL_E = dict(gauss="#2a78d6", copula="#7b4fc9", icamarg="#1baf7a")
NULLS_E = ("gauss", "copula", "icamarg")

# Panel d
axd = fig.add_axes(R_(10.5, top2, 31.0, h2))
km = R_json["kmeans"]; ks = np.array(km["PC10"]["ks"])
axd.plot(ks, km["PC10"]["real_sil"], color="k", marker="o", ms=1.4, lw=0.95, label="real")
axd.plot(ks, km["PC10"]["gauss"]["sil_mean"], color=MF.COL["gauss"], lw=0.8, label=LAB["gauss"])
for nn in ("copula", "icamarg"):
    axd.plot(ks, XK[nn]["sil_mean"], color=COL_E[nn], lw=0.8, label=LAB[nn])
axd.plot(ks, km["PC10mix25"]["real_sil"], color=MF.COL["mix"], lw=0.8, ls="--", label="25-cluster mixture")
axd.set_xscale("log")
axd.set_xticks([2, 10, 50]); axd.set_xticklabels(["2", "10", "50"])
axd.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
axd.set_xlabel("number of k-means clusters"); axd.set_ylabel("silhouette (top 10 PCs)")
mk = np.array(km["PC10mix25"]["real_sil"])
i_pk = int(np.argmax(mk[ks >= 8]) + np.flatnonzero(ks >= 8)[0])
axd.annotate("25", xy=(ks[i_pk], mk[i_pk]), xytext=(ks[i_pk], mk[i_pk] + 0.035), ha="center",
             fontsize=4.3, color=MF.COL["mix"],
             arrowprops=dict(arrowstyle="-", color=MF.COL["mix"], lw=0.45))
MF.ticks3(axd, x=False)
axd.legend(loc="upper right", handlelength=1.0, fontsize=3.7, frameon=False, labelspacing=0.20)
MF.letter(axd, "d", x=-0.27)

# Panel e (CLEAN — no tail shading)
axe = fig.add_axes(R_(52.5, top2, 31.0, h2))
bins_e = np.linspace(10, 80, 90)
MF.hist(axe, FA["real"], MF.COL["real"], "real", bins=bins_e, lw=0.95)
MF.hist(axe, FA["gauss"], MF.COL["gauss"], LAB["gauss"], bins=bins_e)
for nn in ("copula", "icamarg"):
    MF.hist(axe, XA[f"ALL_{nn}"], COL_E[nn], LAB[nn], bins=bins_e)
MF.hist(axe, FA["mix25"], MF.COL["mix"], "25-cluster mixture", ls="--", bins=bins_e)
axe.text(0.98, 0.98, "all bins", transform=axe.transAxes, ha="right", va="top", fontsize=4.3)
axe.set_xlabel("angle to 5 nearest neighbours (deg)"); axe.set_ylabel("density")
MF.ticks3(axe)
base = "PC10|xprobe|all"
ins = axe.inset_axes([0.04, 0.56, 0.36, 0.34])
b2 = np.linspace(0, 50, 60)
MF.hist(ins, A_arr[f"ang_{base}_real"], MF.COL["real"], None, bins=b2, lw=0.65)
MF.hist(ins, A_arr[f"ang_{base}_gauss"], MF.COL["gauss"], None, bins=b2, lw=0.55)
for nn in ("copula", "icamarg"):
    MF.hist(ins, XA[f"PC10_{nn}"], COL_E[nn], None, bins=b2, lw=0.55)
MF.hist(ins, A_arr["ang_PC10mix25|all|all_real"], MF.COL["mix"], None, ls="--", bins=b2, lw=0.55)
ins.set_title("top 10 PCs", fontsize=3.8, pad=1.2)
ins.set_xticks([0, 25, 50]); ins.set_yticks([])
ins.tick_params(labelsize=3.6, length=1.1, pad=0.7, width=0.3)
for sp in ("top", "right", "left"):
    ins.spines[sp].set_visible(False)
ins.spines["bottom"].set_linewidth(0.3)
MF.letter(axe, "e", x=-0.27)

# Panel f (AUC)
axf = fig.add_axes(R_(95.0, top2, 42.5, h2))
ep = R_json["epairs"]
rows = [("ALL|xprobe|all", "all\nbins"), ("ALLmix25|all|all", "mix."),
        ("PC10|xprobe|all", "10\nPCs"), ("PC10mix25|all|all", "mix."),
        ("RRRsigned|xsession|all", "signed"), ("RRRsignedmix25|all|all", "mix.")]
def src(key, nn):
    if key.startswith("RRR"): return RR
    if key.startswith("ALL"): return FS
    return ep if nn == "gauss" else EX

for i, (key, _) in enumerate(rows):
    mix = "mix" in key
    for nn, dx in zip(NULLS_E, (-0.16, 0.0, 0.16)):
        axf.plot(i + dx, src(key, nn)[key][nn]["5"]["auc"], "o", ms=2.3,
                 mfc="white" if mix else COL_E[nn], mec=COL_E[nn], mew=0.55,
                 label=LAB[nn] if i == 0 else None)
axf.axvline(1.5, color="0.7", lw=0.4, ls=":")
axf.plot([3.5, 3.5], [0.45, 0.78], color="0.7", lw=0.7, ls=":", clip_on=False)
axf.text(1.5, 0.76, "response profiles\n(our method)", ha="center", va="bottom", fontsize=4.3, linespacing=1.05)
axf.text(4.5, 0.76, "task selectivity\n(RRR, Posani et al.)", ha="center", va="bottom", fontsize=4.3, linespacing=1.05)
axf.axhline(0.5, color="0.6", lw=0.4)
axf.set_xticks(range(len(rows)))
axf.set_xticklabels([r[1] for r in rows], fontsize=4.2, linespacing=1.0)
for lab, (key, _) in zip(axf.get_xticklabels(), rows):
    if "mix" in key:
        lab.set_color("0.45"); lab.set_fontstyle("italic")
axf.set_ylim(0.45, 0.75); axf.set_yticks([0.5, 0.6, 0.7])
axf.set_ylabel("excess similarity, AUC")
axf.legend(loc="upper right", bbox_to_anchor=(1.02, 1.0), handlelength=0.7, ncol=1,
           fontsize=3.5, frameon=False, labelspacing=0.18)
MF.letter(axf, "f", x=-0.21)

# Panel g: Regional diversity in full feature space (from Fig. S2d)
axg = fig.add_axes(R_(149.0, top2, 31.5, h2))
reg_sd, km_sd, rand_sd = DIV_D["reg"], DIV_D["km"], DIV_R["rand"]
n_perm = int(DIV_R["n_perm"])
lo_g = min(km_sd.min(), reg_sd.min(), rand_sd.min())
hi_g = max(km_sd.max(), reg_sd.max(), rand_sd.max())
bins_g = np.linspace(lo_g * 0.98, hi_g * 1.02, 38)
for x_v, lab, col, w in (
    (km_sd, f"k-means ({len(km_sd)})", "#2ca02c", 1.0),
    (reg_sd, f"Beryl regions ({len(reg_sd)})", "#1f77b4", 1.0),
    (rand_sd, "random groups", "#d62728", 1.0 / n_perm),
):
    axg.hist(x_v, bins=bins_g, histtype="step", lw=0.95, color=col, label=lab,
             weights=np.full(len(x_v), w))
axg.set_xlabel("within-group s.d. (frac. of all)")
axg.set_ylabel("groups")
axg.spines[["top", "right"]].set_visible(False)
MF.ticks3(axg)
axg.legend(frameon=False, loc="upper left", fontsize=3.9, handlelength=1.0, labelspacing=0.20)

# Inset: pairwise cross-validated mean |r| by anatomical scale
ins_g = axg.inset_axes([0.16, 0.28, 0.56, 0.40])
vals_ca = CA["cat_mean_absr"]  # [same_probe, same_beryl, same_cosmos, diff_cosmos]
labs_ca = ["same\nprobe", "same\nreg.", "same\ndiv.", "diff.\ndiv."]
cols_ca = ["#404040", "#1f77b4", "#7da7d9", "#b9d0ea"]
xb = np.arange(4)
ins_g.bar(xb, vals_ca, width=0.64, color=cols_ca, edgecolor="none", linewidth=0)
for xi, yi in zip(xb, vals_ca):
    ins_g.text(xi, yi + 0.005, f"{yi:.3f}"[1:], ha="center", va="bottom", fontsize=3.2, color="0.2")
ins_g.set_title("pairwise mean |r|", fontsize=3.8, pad=1.5)
ins_g.set_xticks(xb)
ins_g.set_xticklabels(labs_ca, fontsize=3.3, linespacing=0.9)
ins_g.set_ylim(0, 0.16)
ins_g.set_yticks([0, 0.1])
ins_g.set_yticklabels(["0", "0.1"], fontsize=3.4)
ins_g.tick_params(length=1.1, pad=0.7, width=0.3)
ins_g.tick_params(axis="x", length=0, pad=1.0)
for sp in ("top", "right"):
    ins_g.spines[sp].set_visible(False)
for sp in ("bottom", "left"):
    ins_g.spines[sp].set_linewidth(0.3)
ins_g.patch.set_alpha(0.0)

MF.letter(axg, "g", x=-0.27)

for ext in ("pdf", "png"):
    fig.savefig(FIG4_DIR / f"response_correlations_draft_v2.{ext}", dpi=350, facecolor="white")
plt.close(fig)
print("Saved response_correlations_draft_v2.pdf/.png", flush=True)

# =============================================================================
# 2. DRAFT FIG. S2 (a-c only)
# =============================================================================
SRC_S2 = DIV_DIR / "specialization_metric_comparison_abc_source.pdf"
TEX_S2 = r"""\documentclass{standalone}
\usepackage{graphicx,tikz}
\usepackage{fontspec}\setmainfont{Liberation Sans}
\newcommand{\src}{SRCPATH}
\newcommand{\pan}[2]{\includegraphics[trim=#1 0 #2 0,clip]{\src}}
\begin{document}
\begin{tikzpicture}[inner sep=0]
\node[anchor=north west] (A) at (0,0) {\pan{120bp}{110bp}};
\fill[white] (147.5bp-120bp,-4.0bp) rectangle (156.5bp-120bp,-11.7bp);
\node[anchor=north west] (B) at (190bp,0) {\pan{0bp}{298bp}};
\fill[white] (190bp+6.5bp,-8.2bp) rectangle (190bp+12.7bp,-15.4bp);
\node[anchor=north west] (C) at (312bp,0) {\pan{308bp}{0bp}};
\fill[white] (312bp+1.0bp,-5.0bp) rectangle (312bp+16.0bp,-18.0bp);
\foreach \x/\l in {20bp/a, 194bp/b, 314bp/c}
  \node[anchor=north west,font=\fontsize{8}{8}\selectfont\bfseries] at (\x,-1.5bp) {\l};
\end{tikzpicture}
\end{document}
"""
tex_s2_path = DIV_DIR / "specialization_metric_comparison_draft_abc.tex"
tex_s2_path.write_text(TEX_S2.replace("SRCPATH", str(SRC_S2)))
subprocess.run([shutil.which("tectonic") or "tectonic", "-X", "compile",
                str(tex_s2_path), "--outdir", str(DIV_DIR)], check=True, capture_output=True)
subprocess.run(["pdftoppm", "-png", "-r", "250", "-singlefile",
                str(DIV_DIR / "specialization_metric_comparison_draft_abc.pdf"),
                str(DIV_DIR / "specialization_metric_comparison_draft_abc")], check=True)
print("Saved specialization_metric_comparison_draft_abc.pdf/.png", flush=True)

# =============================================================================
# 3. DRAFT FIG. S5 (a-d + e median FR vs neurons, dot size by region size)
# =============================================================================
FIG_SI = REPO / "fig_si"
sys.path.insert(0, str(FIG_SI))
import cortical_subcortical_composition as CSC
import make_cortex_rate as MCR
import cortex_rate_analysis as CR

_, df_cs, _ = CR.load()
regs, P, N_reg, ctx = CR.composition(df_cs)
n_reg = len(N_reg)
rng_cs = np.random.default_rng(0)
D_obs = CR.fisher_d(P, N_reg, ctx)
D_null = np.array([CR.fisher_d(P, N_reg, rng_cs.permutation(ctx)) for _ in range(CSC.N_PERM)])
p_D = (1 + (D_null >= D_obs).sum()) / (1 + CSC.N_PERM)
D2 = squareform(pdist(P)) ** 2
sst = D2.sum() / (2 * n_reg)
def pseudo_f(m):
    ssw = D2[np.ix_(m, m)].sum() / (2 * m.sum()) + D2[np.ix_(~m, ~m)].sum() / (2 * (~m).sum())
    return (sst - ssw) / (ssw / (n_reg - 2))
F_obs = pseudo_f(ctx); R2_obs = F_obs / (F_obs + n_reg - 2)
F_null = np.array([pseudo_f(rng_cs.permutation(ctx)) for _ in range(CSC.N_PERM)])
p_F = (1 + (F_null >= F_obs).sum()) / (1 + CSC.N_PERM)
w_cs = np.sqrt(N_reg)[:, None]
mu_cs = (P * N_reg[:, None]).sum(0) / N_reg.sum()
_, S_cs, Vt_cs = np.linalg.svd((P - mu_cs) * w_cs, full_matrices=False)
var_cs = S_cs ** 2 / (S_cs ** 2).sum()
PC_cs = (P - mu_cs) @ Vt_cs[:2].T
spec_cs = np.array([1 - entropy(p) / np.log(P.shape[1]) for p in P])
p_spec = mannwhitneyu(spec_cs[ctx], spec_cs[~ctx]).pvalue

cols_cs = CSC.CR_colors(regs)
R_rate = np.load(FIG_SI / "results/cortex_rate.npz", allow_pickle=True)
cols_rate = MCR.beryl_colors(R_rate["reg_names"])

MCR.style()
fig5 = plt.figure(figsize=(183 * MM, 118 * MM))
g_top = fig5.add_gridspec(1, 3, width_ratios=[1.25, 0.95, 0.95], wspace=0.34,
                          left=0.075, right=0.98, top=0.94, bottom=0.56)
g_bot = fig5.add_gridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.30,
                          left=0.075, right=0.98, top=0.43, bottom=0.09)

ax = fig5.add_subplot(g_top[0, 0])
for m, mk, c in ((ctx, "o", CSC.C_CTX), (~ctx, "s", CSC.C_SUB)):
    ax.scatter(PC_cs[m, 0], PC_cs[m, 1], c=cols_cs[m], marker=mk, s=7, edgecolors="none", zorder=3)
    cov = np.cov(PC_cs[m, 0], PC_cs[m, 1]); vals, vecs = np.linalg.eigh(cov)
    ang = np.degrees(np.arctan2(vecs[1, -1], vecs[0, -1]))
    ax.add_patch(Ellipse(PC_cs[m].mean(0), 2 * np.sqrt(vals[-1]), 2 * np.sqrt(vals[0]), angle=ang,
                         fill=False, ls="--", lw=0.8, color=c, zorder=4))
for i in np.argsort(N_reg)[::-1][:10]:
    ax.text(PC_cs[i, 0], PC_cs[i, 1] + 0.012, regs[i], fontsize=3.9, ha="center", color=cols_cs[i])
ax.set_xlabel(f"PC1 ({100 * var_cs[0]:.0f}%)"); ax.set_ylabel(f"PC2 ({100 * var_cs[1]:.0f}%)")
ax.locator_params(nbins=3)
ax.text(0.02, 0.97, "circles cortical, squares subcortical;\ndashed, 1 s.d.", transform=ax.transAxes,
        va="top", fontsize=4.3, color="0.3")
MCR.letter(ax, "a", -0.18)

for k, (null, obs, lab, txt, let) in enumerate((
    (D_null, D_obs, "Fisher criterion $D$", f"$D={D_obs:.2f}$\n$p={p_D:.3f}$", "b"),
    (F_null, F_obs, "PERMANOVA pseudo-$F$", f"$F={F_obs:.1f}$, $R^2={R2_obs:.3f}$\n$p={p_F:.3f}$", "c"),
)):
    ax = fig5.add_subplot(g_top[0, k + 1])
    ax.hist(null, bins=40, color="0.8", edgecolor="none")
    ax.axvline(obs, color="k", lw=1)
    ax.text(0.95, 0.72, txt, transform=ax.transAxes, ha="right", va="top", fontsize=4.8)
    ax.set_xlabel(lab); ax.set_ylabel("shuffles")
    ax.locator_params(nbins=3)
    MCR.letter(ax, let, -0.22)

ax = fig5.add_subplot(g_bot[0, 0])
bins_sp = np.linspace(0, spec_cs.max() * 1.02, 25)
for m, c, lab in ((ctx, CSC.C_CTX, "cortical"), (~ctx, CSC.C_SUB, "subcortical")):
    ax.hist(spec_cs[m], bins=bins_sp, density=True, histtype="step", color=c, lw=1,
            label=f"{lab} ({m.sum()})")
ax.text(0.97, 0.58, f"Mann–Whitney\n$p={p_spec:.2f}$", transform=ax.transAxes, ha="right", fontsize=4.8)
ax.legend(frameon=False, fontsize=4.8, loc="upper right")
ax.set_xlabel("specialization $1-H/\\log K$"); ax.set_ylabel("density"); ax.locator_params(nbins=3)
MCR.letter(ax, "d", -0.16)

ax = fig5.add_subplot(g_bot[0, 1])
med_r_hz = R_rate["reg_med"].astype(float)
n_r = R_rate["reg_n"].astype(float)
names_r = R_rate["reg_names"]
ord_sz = np.argsort(n_r)[::-1]
med_l = np.log10(med_r_hz[ord_sz])
n_l = np.log10(n_r[ord_sz])
cols_o = np.asarray(cols_rate)[ord_sz]
names_o = names_r[ord_sz]
sz = 4.0 + 38.0 * (np.sqrt(n_r[ord_sz]) - np.sqrt(n_r.min())) / (np.sqrt(n_r.max()) - np.sqrt(n_r.min()))
ax.scatter(med_l, n_l, s=sz, c=cols_o, edgecolors="white", linewidths=0.25, alpha=0.90, zorder=3)
lab_idx = set(np.argsort(med_l)[:4]) | set(np.argsort(med_l)[-4:]) | set(np.argsort(n_l)[-5:])
offsets_e = {"PO": (-12, 8), "SCm": (24, -1), "MRN": (12, 7), "CP": (-11, 7), "VISp": (-11, 0), "VISpl": (-11, -3), "LPO": (-8, 8), "SNr": (14, 1), "FN": (6, -9)}
for i in lab_idx:
    nm = str(names_o[i])
    if nm in offsets_e:
        dx, dy = offsets_e[nm]
        ax.annotate(nm, (med_l[i], n_l[i]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=4.3, ha="center", va="center", color=cols_o[i], zorder=10,
                    arrowprops=dict(arrowstyle="-", lw=0.3, color="0.55", zorder=8))
    else:
        ax.text(med_l[i], n_l[i] + 0.09, nm, fontsize=4.3, ha="center", va="bottom", color=cols_o[i])
rho_fr, _ = spearmanr(med_r_hz, n_r)
ax.text(0.03, 0.96, f"$\\rho = {rho_fr:.2f}$ (dot size $\\propto$ neurons)", transform=ax.transAxes,
        ha="left", va="top", fontsize=4.6, color="0.25")
ax.set_xlim(np.log10(0.7), np.log10(60)); MCR.log_hz_axis(ax)
ax.set_ylim(np.log10(15), np.log10(7000))
ax.set_yticks(np.log10([100, 1000])); ax.set_yticklabels(["100", "1,000"])
ax.set_xlabel("median firing rate (Hz)"); ax.set_ylabel("neurons per region")
MCR.letter(ax, "e", -0.14)

for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
    fig5.savefig(FIG_SI / f"cortical_subcortical_composition_draft_5p.{ext}", facecolor="white", **kw)
plt.close(fig5)
print("Saved cortical_subcortical_composition_draft_5p.pdf/.png", flush=True)

# =============================================================================
# 4. DRAFT FIG. S6 (a-i, 2-panel bottom row)
# =============================================================================
SI_LT = REPO / "fig_latency_tiling/si"
sys.path.insert(0, str(REPO / "fig_latency_tiling"))
import make_latency_tiling as lt
sys.path.insert(0, str(SI_LT))
import make_latency_tiling_controls as LTC
import region_latency_order as RLO

lt.seq_rasters.configure_style()
lt.use_private_base()
lh = LTC.load_latency_hierarchy()
rlo_res, rlo_reg20, rlo_meta = RLO.load_cached()
rlo_colors = RLO.beryl_colors(rlo_reg20["region"].to_numpy())
lt.seq_rasters.configure_style()

d_lt = lt.use_private_base()
r_lt = d_lt.regional_group("rm", vers="concat", cv=True)
A_tt = np.load(lt.SEQ_DIR / "results/ari_controls.npz", allow_pickle=True)

fig6 = plt.figure(figsize=(183.0 * MM, 186.0 * MM))
# Row 1 (a-d): reliability, time-time, low-rate pie, cortical fraction vs rate
g_r1 = fig6.add_gridspec(1, 4, width_ratios=[1.0, 1.05, 0.90, 1.0], wspace=0.48,
                         left=0.068, right=0.972, top=0.930, bottom=0.775)
g_r1_pie = fig6.add_gridspec(1, 1, left=0.555, right=0.720, top=0.918, bottom=0.788)
# Row 2 (e-g): noise degradation odd, even, 4-metric bar chart
g_r2 = fig6.add_gridspec(1, 4, wspace=0.44, left=0.068, right=0.972, top=0.695, bottom=0.520)
# Row 3 (h-j): rate-matched latency replication, stim vs hierarchy, move vs hierarchy
g_r3 = fig6.add_gridspec(1, 3, width_ratios=[0.88, 1.12, 1.12], wspace=0.34,
                         left=0.068, right=0.972, top=0.448, bottom=0.268)
# Row 4 (k): partner-null distributions
g_r4 = fig6.add_gridspec(1, 1, left=0.14, right=0.88, top=0.200, bottom=0.042)

# sparse_tornado draws: [0:rel -> a, 1:matched-rate -> h]
cells = [g_r1[0, 0], g_r3[0, 0], None, None, None, None, None, None]
lt.sparse_tornado.main(fig=fig6, cells=cells, letters="ah")
lt.ari_controls.draw_timetime(fig6, g_r1[0, 1], A_tt, "b")
ax_pie = lt.single_pie(fig6, g_r1_pie[0, 0], r_lt, which="sparse", title_y=1.18)
ax_pie.text(-0.50, 1.18, "c", transform=ax_pie.transAxes, fontsize=8, fontweight="bold", va="bottom")
lt.cortex_rate_panel(fig6.add_subplot(g_r1[0, 3]), letter="d")

lt.noise_panels(fig6, [g_r2[0, 0], g_r2[0, 1], g_r2[0, 2:4]], "efg")
for k, (d_lh, col, ylab, c) in enumerate(lh):
    ax = fig6.add_subplot(g_r3[0, 1 + k])
    LTC.LH.draw_panel(ax, d_lh, col, ylab, c)
    ax.text(-0.18, 1.06, "ij"[k], transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")

RLO.draw_panel_b(fig6, g_r4[0, 0], rlo_res, letter="k")

lt.save(fig6, SI_LT / "latency_tiling_controls_draft_no_h")
print("ALL 4 DRAFTS COMPLETE!", flush=True)
