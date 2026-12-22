#!/usr/bin/env python3
"""Fig. S4:
a  Fraction of each anatomical region's neurons in each of the 25 k-means clusters
   (cluster numbers 1-25, colours matching Figs. 2-3), for all 158 regions with >= 50
   neurons in canonical Beryl order.
b  Number of response types present per region vs number of k-means clusters k
   (cache/k_robustness.npy, compute_k_robustness.py).

Writes regional_cluster_composition.pdf and .png (183 mm wide).
"""
import os
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from iblatlas.regions import BrainRegions
import iblatlas

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DMN_DATA = Path(os.environ.get("DMN_DATA", Path.home() / "dmn"))
sys.path.insert(0, str(REPO / "fig_anatomy"))
import regenerate_from_data as fa  # noqa: E402

MM = 1 / 25.4
CLUS_COUNTS = DMN_DATA / "counts/cf_Beryl_concat_cvFalse_clustkmeans_n25_nrm100_nmin50_norm1_all.npy"


def main():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 5.5,
        "pdf.fonttype": 42,
        "axes.linewidth": 0.45,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.size": 1.6,
        "ytick.major.size": 1.6,
    })

    br = BrainRegions()
    cc = np.load(CLUS_COUNTS, allow_pickle=True).flat[0]
    canonical = list(br.id2acronym(np.load(Path(iblatlas.__file__).parent / "beryl.npy"),
                                   mapping="Beryl"))
    regs = [r for r in canonical if r in cc]
    regs += sorted(r for r in cc if r not in set(regs))
    assert len(regs) == 158, f"Expected 158 regions, got {len(regs)}"

    reg_cols = fa.region_colors(br, regs)
    clus_cols = [c for _, _, c in fa.cluster_region_fractions(br)]
    x = np.arange(1, 26)

    o = np.load(HERE / "cache" / "k_robustness.npy", allow_pickle=True).flat[0]
    ks = np.array(o["ks"])
    real = np.array([np.percentile(o[k]["present"] * k, [25, 50, 75]) for k in ks])
    null = np.array([np.percentile(np.median(o[k]["null_present"], 0) * k, [25, 50, 75]) for k in ks])

    fig = plt.figure(figsize=(183 * MM, 154 * MM))

    # Panel a: 13 x 13 grid for all 158 regions
    nrow, ncol = 13, 13
    ga = fig.add_gridspec(nrow, ncol, left=0.048, right=0.992, top=0.968, bottom=0.365,
                          wspace=0.14, hspace=0.58)
    for idx, reg in enumerate(regs):
        r_, c_ = divmod(idx, ncol)
        ax = fig.add_subplot(ga[r_, c_])
        vals = np.asarray(cc[reg], float)
        ax.bar(x, vals, width=0.72, color=clus_cols, edgecolor="none", lw=0)
        ax.set_xlim(0.2, 25.8)
        ax.set_ylim(0, 0.27)
        ax.set_title(reg, fontsize=4.3, color=reg_cols[idx], pad=1.0, fontweight="bold")
        if c_ == 0:
            ax.set_yticks([0, 0.25], ["0.00", "0.25"])
            ax.tick_params(axis="y", labelsize=3.8, pad=1.0)
        else:
            ax.set_yticks([])
        # Show x-ticks on bottom-most occupied cell of each column
        is_bottom = (idx + ncol >= len(regs))
        if is_bottom:
            ax.set_xticks([1, 13, 25], ["1", "13", "25"])
            ax.tick_params(axis="x", labelsize=3.8, pad=1.0)
        else:
            ax.set_xticks([])
    fig.text(0.012, 0.978, "a", fontsize=8.5, fontweight="bold", va="top")
    fig.text(0.52, 0.336, "k-means cluster number (1–25)", ha="center", va="top", fontsize=5.8)
    fig.text(0.012, 0.67, "fraction of region's neurons", ha="center", va="center",
             rotation=90, fontsize=5.8)

    # Panel b: response types present per region vs k
    gb = fig.add_gridspec(1, 1, left=0.095, right=0.49, top=0.285, bottom=0.055)
    ax = fig.add_subplot(gb[0, 0])
    ax.plot([0, 105], [0, 105], color=".6", lw=0.5, ls=":")
    for q, col, lab in (
        (null, "tab:red", "regions of the same size,\nneurons shuffled"),
        (real, "k", "anatomical regions"),
    ):
        ax.fill_between(ks, q[:, 0], q[:, 2], color=col, alpha=0.2, lw=0)
        ax.plot(ks, q[:, 1], "o-", color=col, ms=2.5, lw=1, label=lab)
    for k, m in zip(ks, real[:, 1]):
        if k in (10, 25, 100):
            ax.annotate(f"{m:.0f}/{k}", (k, m), xytext=(-24, -10) if k == 100 else (4, -9),
                        textcoords="offset points", fontsize=5.5)
    ax.text(88, 92, "all k types", color=".5", fontsize=5, ha="right", va="bottom")
    ax.set(xlim=(0, 105), ylim=(0, 105), xticks=[0, 50, 100], yticks=[0, 50, 100],
           xlabel="number of k-means clusters k", ylabel="response types present\nper region")
    ax.tick_params(labelsize=5.2)
    ax.legend(frameon=False, loc="upper left", fontsize=5.5)
    fig.text(0.012, 0.305, "b", fontsize=8.5, fontweight="bold", va="top")

    out = HERE / "regional_cluster_composition.pdf"
    fig.savefig(out, facecolor="white")
    fig.savefig(out.with_suffix(".png"), dpi=300, facecolor="white")
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
