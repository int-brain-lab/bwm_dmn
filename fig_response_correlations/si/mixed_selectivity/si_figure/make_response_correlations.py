#!/usr/bin/env python3
"""Draft Figure 4 (response_correlations) with panel f as a firing-rate vs near-copy-tail
scatter plot across Beryl regions (n >= 50, 158 regions), and no redundant inset histogram
(keeping only panel d).

Writes:
  response_correlations.pdf / .png
Does NOT overwrite the manuscript figure yet.
"""

import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE.parent))
import make_figure as MF  # noqa: E402
sys.path.insert(0, str(HERE.parents[1] / "neuron_correlation"))
import make_panel as XC  # noqa: E402
sys.path.insert(0, str(REPO / "fig_anatomy"))
import regenerate_from_data as fig_anatomy  # noqa: E402

MM = 1 / 25.4
T_BIN = 0.0125  # 12.5 ms bin width -> fr / T_BIN = firing rate in Hz
NULLS = ("gauss", "pcmarg")
LAB = dict(gauss="Gaussian (cov.-matched)", pcmarg="PC-marginal",
           copula="Gaussian copula", icamarg="ICA-marginal")
NULLS_E = ("gauss", "copula", "icamarg")
NULLS_SHOWN = ("gauss",)
COL_E = dict(gauss="#2a78d6", pcmarg="#eb6834", copula="#7b4fc9", icamarg="#1baf7a")
COL_TAIL = "#d62728"


def darken_if_pale(hex_or_rgb, max_lum=0.68):
    r, g, b = mpl.colors.to_rgb(hex_or_rgb)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    if lum > max_lum:
        scale = max_lum / lum
        return (r * scale, g * scale, b * scale)
    return (r, g, b)


def main():
    Z = np.load(HERE.parent / "cache" / "crosshalf_tail_draft.npz", allow_pickle=True)
    ang_cv_real = Z["ang_cv_real"]
    p5_cv = float(Z["p5_ica_rm"])
    p5_all = float(Z["p5_all_ica"])
    fr_hz = Z["fr"] / T_BIN
    beryl = Z["beryl"]
    valid = Z["valid"]
    tail_cv = ang_cv_real < p5_cv
    overall_frac = float(tail_cv.mean())

    df = pd.DataFrame(dict(beryl=beryl[valid], tail=tail_cv[valid], fr_hz=fr_hz[valid]))
    reg = df.groupby("beryl").agg(
        n=("tail", "count"),
        frac=("tail", "mean"),
        med_fr=("fr_hz", "median"),
    ).reset_index()
    reg50 = reg[reg["n"] >= 50].sort_values("n", ascending=True).reset_index(drop=True)
    dot_cols = fig_anatomy.region_colors(None, reg50["beryl"].to_numpy(), "Beryl")
    rho, pval = spearmanr(reg50["med_fr"], reg50["frac"])
    print(f"Panel f scatter: {len(reg50)} Beryl regions (n>=50), Spearman rho={rho:.3f}, p={pval:.2e}")

    MF.style()
    R = json.loads((HERE.parent / "cache" / "results.json").read_text())
    A = np.load(HERE.parent / "cache" / "arrays.npz")

    # Compact 2-row Nature double-column layout (183 x 148 mm)
    W, H = 183, 148
    fig = plt.figure(figsize=(W * MM, H * MM))

    def R_(x, top, w, h):
        return [x / W, 1 - (top + h) / H, w / W, h / H]

    # Row 1: panels a, b (unchanged geometry)
    s1, top1 = 66, 8
    sb, xb, tb = 40, 130, top1 + 30
    XC.draw(fig, R_(14, top1, s1, s1), R_(xb, tb, sb, sb),
            R_(14 + s1 * 0.2, top1 + s1 + 10, s1 * 0.6, 1.3),
            R_(xb + sb * 0.15, tb + sb + 9, sb * 0.7, 1.3),
            rect_tr=R_(100, tb, 26, sb), rect_tt=R_(xb, top1 + 2, sb, 24),
            title_a="average correlation per pair of k-means clusters", title_b="", compact=True)

    # Row 2: panels c, d, e, f cleanly across 183 mm
    top2, h2 = 102, 34

    # Panel c (k-means silhouette)
    km = R["kmeans"]
    ks = np.array(km["PC10"]["ks"])
    axc = fig.add_axes(R_(11, top2, 28, h2))
    axc.plot(ks, km["PC10"]["real_sil"], color="k", marker="o", ms=1.4, lw=0.95, label="real")
    for nn in NULLS_SHOWN:
        axc.plot(ks, km["PC10"][nn]["sil_mean"], color=MF.COL[nn], lw=0.8, label=LAB[nn])
    XK = json.loads((HERE.parent / "cache" / "extra_panels_cd.json").read_text())
    for nn in ("copula", "icamarg"):
        axc.plot(ks, XK[nn]["sil_mean"], color=COL_E[nn], lw=0.8, label=LAB[nn])
    axc.plot(ks, km["PC10mix25"]["real_sil"], color=MF.COL["mix"], lw=0.8, ls="--", label="25-cluster mixture")
    axc.set_xscale("log")
    axc.set_xticks([2, 10, 50]); axc.set_xticklabels(["2", "10", "50"])
    axc.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    axc.set_xlabel("number of k-means clusters")
    axc.set_ylabel("silhouette (top 10 PCs)")
    mk = np.array(km["PC10mix25"]["real_sil"])
    i_pk = int(np.argmax(mk[ks >= 8]) + np.flatnonzero(ks >= 8)[0])
    axc.annotate("25", xy=(ks[i_pk], mk[i_pk]), xytext=(ks[i_pk], mk[i_pk] + 0.035), ha="center",
                 fontsize=4.3, color=MF.COL["mix"],
                 arrowprops=dict(arrowstyle="-", color=MF.COL["mix"], lw=0.45))
    MF.ticks3(axc, x=False)
    axc.legend(loc="upper right", handlelength=1.0, fontsize=3.7, frameon=False, labelspacing=0.22)
    MF.letter(axc, "c", x=-0.26)

    # Panel d (ePAIRS all bins + top 10 PCs inset + shaded near-copy tail)
    axd = fig.add_axes(R_(50, top2, 31, h2))
    FA = np.load(HERE.parent / "cache" / "full_space_angles.npz")
    FS = json.loads((HERE.parent / "cache" / "full_space_epairs.json").read_text())["epairs"]
    bins = np.linspace(10, 80, 90)
    cnt, edges = np.histogram(FA["real"], bins=bins, density=True)
    mids = 0.5 * (edges[:-1] + edges[1:])
    m_tail = mids <= p5_all
    axd.fill_between(mids[m_tail], 0, cnt[m_tail], color=COL_TAIL, alpha=0.16, lw=0, zorder=1)
    axd.axvline(p5_all, color=COL_TAIL, lw=0.6, ls="--", zorder=4)
    axd.text(p5_all - 2.8, 0.004, "near-copy\ntail (f)", color=COL_TAIL, fontsize=3.7,
             ha="right", va="bottom", linespacing=1.1)

    MF.hist(axd, FA["real"], MF.COL["real"], "real", bins=bins, lw=0.95)
    for nn in NULLS_SHOWN:
        MF.hist(axd, FA[nn], MF.COL[nn], LAB[nn], bins=bins)
    XA = np.load(HERE.parent / "cache" / "extra_panels_cd.npz")
    for nn in ("copula", "icamarg"):
        MF.hist(axd, XA[f"ALL_{nn}"], COL_E[nn], LAB[nn], bins=bins)
    MF.hist(axd, FA["mix25"], MF.COL["mix"], "25-cluster mixture", ls="--", bins=bins)
    axd.text(0.98, 0.98, "all bins", transform=axd.transAxes, ha="right", va="top", fontsize=4.3)
    axd.set_xlabel("angle to 5 nearest neighbours (deg)")
    axd.set_ylabel("density")
    MF.ticks3(axd)

    base = "PC10|xprobe|all"
    ins = axd.inset_axes([0.04, 0.56, 0.36, 0.34])
    b2 = np.linspace(0, 50, 60)
    MF.hist(ins, A[f"ang_{base}_real"], MF.COL["real"], None, bins=b2, lw=0.65)
    for nn in NULLS_SHOWN:
        MF.hist(ins, A[f"ang_{base}_{nn}"], MF.COL[nn], None, bins=b2, lw=0.55)
    for nn in ("copula", "icamarg"):
        MF.hist(ins, XA[f"PC10_{nn}"], COL_E[nn], None, bins=b2, lw=0.55)
    MF.hist(ins, A["ang_PC10mix25|all|all_real"], MF.COL["mix"], None, ls="--", bins=b2, lw=0.55)
    ins.set_title("top 10 PCs", fontsize=3.8, pad=1.2)
    ins.set_xticks([0, 25, 50]); ins.set_yticks([])
    ins.tick_params(labelsize=3.6, length=1.1, pad=0.7, width=0.3)
    for sp in ("top", "right", "left"):
        ins.spines[sp].set_visible(False)
    ins.spines["bottom"].set_linewidth(0.3)
    MF.letter(axd, "d", x=-0.26)

    # Panel e (AUC summary)
    axe = fig.add_axes(R_(93, top2, 44, h2))
    ep = R["epairs"]
    EX = json.loads((HERE.parent / "cache" / "extra_nulls.json").read_text())["epairs"]
    RR = json.loads((HERE.parent / "cache" / "rrr_epairs.json").read_text())["epairs"]
    rows = [("ALL|xprobe|all", "all\nbins"), ("ALLmix25|all|all", "mix."),
            ("PC10|xprobe|all", "10\nPCs"), ("PC10mix25|all|all", "mix."),
            ("RRRsigned|xsession|all", "signed"),
            ("RRRsignedmix25|all|all", "mix.")]

    def src(key, nn):
        if key.startswith("RRR"):
            return RR
        if key.startswith("ALL"):
            return FS
        return ep if nn in NULLS else EX

    for i, (key, _) in enumerate(rows):
        mix = "mix" in key
        for nn, dx in zip(NULLS_E, (-0.16, 0.0, 0.16)):
            axe.plot(i + dx, src(key, nn)[key][nn]["5"]["auc"], "o", ms=2.3,
                     mfc="white" if mix else COL_E[nn], mec=COL_E[nn], mew=0.55,
                     label=LAB[nn] if i == 0 else None)
    axe.axvline(1.5, color="0.7", lw=0.4, ls=":")
    axe.plot([3.5, 3.5], [0.45, 0.79], color="0.7", lw=0.7, ls=":", clip_on=False)
    axe.text(1.5, 0.765, "response profiles\n(our method)", ha="center", va="bottom", fontsize=4.4, linespacing=1.05)
    axe.text(4.5, 0.765, "task selectivity\n(RRR, Posani et al.)", ha="center", va="bottom", fontsize=4.4, linespacing=1.05)
    axe.axhline(0.5, color="0.6", lw=0.4)
    axe.set_xticks(range(len(rows)))
    axe.set_xticklabels([r[1] for r in rows], fontsize=4.2, linespacing=1.0)
    for lab, (key, _) in zip(axe.get_xticklabels(), rows):
        if "mix" in key:
            lab.set_color("0.45"); lab.set_fontstyle("italic")
    axe.set_ylim(0.45, 0.75); axe.set_yticks([0.5, 0.6, 0.7])
    axe.set_ylabel("excess similarity, AUC")
    axe.legend(loc="upper right", bbox_to_anchor=(1.02, 1.0), handlelength=0.7, ncol=1,
               fontsize=3.6, frameon=False, labelspacing=0.2)
    MF.letter(axe, "e", x=-0.20)

    # Panel f — Scatter: region median firing rate (Hz) vs fraction in near-copy tail
    axf = fig.add_axes(R_(149, top2, 32, h2))
    ns = reg50["n"].to_numpy(dtype=float)
    sizes = 4.0 + 18.0 * (np.sqrt(ns) - np.sqrt(ns.min())) / (np.sqrt(ns.max()) - np.sqrt(ns.min()))
    axf.scatter(reg50["med_fr"], reg50["frac"], s=sizes, c=dot_cols,
                edgecolors="white", linewidths=0.25, alpha=0.92, zorder=3)
    axf.axhline(overall_frac, color="0.45", lw=0.5, ls="--", zorder=2)

    axf.set_xscale("log")
    axf.set_xlim(1.2, 65)
    axf.set_xticks([2, 10, 50])
    axf.set_xticklabels(["2", "10", "50"])
    axf.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    axf.set_ylim(-0.03, 0.72)
    axf.set_yticks([0.0, 0.3, 0.6])
    axf.set_xlabel("median firing rate (Hz)")
    axf.set_ylabel("fraction in near-copy tail")
    axf.spines["top"].set_visible(False)
    axf.spines["right"].set_visible(False)

    # Annotate key representative & extreme regions cleanly without collisions
    label_offsets = {
        "GRN":  (-5,  4, "right", "bottom"),
        "IP":   ( 4,  3, "left",  "bottom"),
        "SNr":  ( 3,  2, "left",  "bottom"),
        "DN":   ( 1, -6, "center","top"),
        "RT":   ( 5, -2, "left",  "center"),
        "CP":   (-6,  7, "right", "bottom"),
        "MOp":  (-10, 3, "right", "center"),
        "VISp": (-9, -3, "right", "center"),
        "ENTl": (-4, -6, "right", "top"),
        "MOB":  ( 4,  1, "left",  "center"),
    }
    reg_idx = reg50.set_index("beryl")
    col_map = dict(zip(reg50["beryl"].to_numpy(), dot_cols))
    for rname, (dx_pt, dy_pt, ha, va) in label_offsets.items():
        if rname not in reg_idx.index:
            continue
        x0 = float(reg_idx.loc[rname, "med_fr"])
        y0 = float(reg_idx.loc[rname, "frac"])
        axf.annotate(
            rname, xy=(x0, y0), xytext=(dx_pt, dy_pt), textcoords="offset points",
            fontsize=3.9, color=darken_if_pale(col_map[rname]),
            ha=ha, va=va,
            arrowprops=dict(arrowstyle="-", lw=0.3, color="0.55", shrinkA=0, shrinkB=1.5),
            zorder=5,
        )

    axf.text(0.04, 0.96, rf"$\rho = {rho:.2f}$", transform=axf.transAxes,
             ha="left", va="top", fontsize=4.3, color="0.2")
    axf.text(0.98, overall_frac + 0.015, f"{100*overall_frac:.0f}%", transform=axf.get_yaxis_transform(),
             ha="right", va="bottom", fontsize=3.8, color="0.4")
    MF.letter(axf, "f", x=-0.26)

    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"response_correlations.{ext}", dpi=400, facecolor="white")
    print("saved", HERE / "response_correlations.pdf")


if __name__ == "__main__":
    main()
