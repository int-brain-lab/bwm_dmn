#!/usr/bin/env python3
"""Supplementary Figure S8: quarter-split & spike-thinning schematics, bulk odd/even
reliability, Beryl anatomical pies, anatomical hierarchy, and full partner-null
distributions (183 x 192 mm, 1 A4 page).

a-d   Quarter-split held-out design (a), example late-peaking sparse / dense pair on
      Q0, Q2 (b) and equalised Q1, Q3 (c), and Q1 x Q3 cross-correlation vs all 222
      pairs (d; Ari Fig. S2a-d in manuscript colours).
e     Spike-by-spike thinning controls (thinned after vs before selection) on a second
      example pair (Ari Fig. S2e in manuscript colours).
f, g  Bulk odd/even reliability distribution (f) and cross-validated time-time
      correlation within and across trial types (g; kept from previous Fig. S7a, b).
h     Beryl anatomical-region pies for dense and sparse groups (kept from Fig. 5 / S7c).
i, j  Regional median held-out peak latency vs Harris et al. (2019) anatomical hierarchy
      after stimulus onset (i) and before movement onset (j; kept from Fig. S7i, j).
k     Full partner-null distributions for dense, other, and sparse neurons (kept from
      Fig. S7k).
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import make_latency_tiling as lt  # noqa: E402

sys.path.insert(0, str(HERE.parents[1] / "fig_si"))
import latency_hierarchy_analysis as LH  # noqa: E402

sys.path.insert(0, str(HERE))
import region_latency_order as RLO  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import numpy as np  # noqa: E402

ARI_OUT = lt.ARI_OUT
OUT_EX = ARI_OUT / "oddeven_summary"
POPAC = ARI_OUT / "heldout_width" / "heldout_popac.json"
MM = lt.MM
COL_S, COL_D = lt.COL_SPARSE, lt.COL_DENSE
C_MAP = lt.C_MAP
QC = lt.QC
S = "LLL+RRR"


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def _letter(fig, ax, s, dx=-0.042, dy=0.008):
    bb = ax.get_position()
    fig.text(bb.x0 + dx, bb.y1 + dy, s, fontsize=8, fontweight="bold", va="bottom")


def _cc(a, b, T_grid):
    K = 60
    grid = np.arange(7.0, 143.0 + 1e-9, 1.0)
    N = len(grid)
    ov = N - np.abs(np.arange(-K, K + 1))
    x, y = np.interp(grid, T_grid, a), np.interp(grid, T_grid, b)
    c = np.correlate(y - y.mean(), x - x.mean(), "full")[N - 1 - K:N + K] / ov
    return (c + c[::-1]) / 2


def draw_s2_abcd(fig, spec, pop_full):
    E = np.load(OUT_EX / "heldout_schematic_example.npz")
    pop = pop_full["A"][S]
    col_starts = np.array([25 * j + 4 * k for j in range(12) for k in range(6)]) * 0.5
    T = col_starts[:67] + 6.25
    j = lt._pick_example_pair(E, {g: pop[f"profile_{g}"] for g in ("sparse", "dense")}, T)

    gs = spec.subgridspec(2, 4, width_ratios=[1.22, 1.0, 1.0, 1.08], wspace=0.48, hspace=0.58)

    # a: quarter assignment schematic
    aa = fig.add_subplot(gs[:, 0])
    aa.set_xlim(0, 1)
    aa.set_ylim(0, 1)
    aa.axis("off")
    n = 12
    x0, w = 0.01, 0.90 / n
    for i in range(n):
        k = i % 4
        aa.add_patch(Rectangle((x0 + i * w + 0.003, 0.68), w - 0.006, 0.13, color=QC[k], lw=0))
        aa.text(x0 + (i + 0.5) * w, 0.745, f"Q{k}", ha="center", va="center", fontsize=4.3,
                color="w" if k in (1, 3) else "k")
    aa.annotate("", xy=(x0 + n * w + 0.07, 0.745), xytext=(x0 + n * w + 0.005, 0.745),
                arrowprops=dict(arrowstyle="->", lw=0.65, color="0.3"))
    aa.text(x0, 0.84, "trials of one type\n" + r"($\mathrm{L_sL_cL_b,s}$ or $\mathrm{R_sR_cR_b,s}$), in order",
            ha="left", va="bottom", fontsize=4.8)
    aa.text(x0, 0.635, "quarter = trial position mod 4", ha="left", va="top", fontsize=4.6, color="0.35")
    aa.text(x0, 0.49, "Q0 + Q2: select", fontsize=5.3, fontweight="bold", va="top", color="0.3")
    aa.text(x0, 0.40, "• shuffle test p < .05\n• Q0 & Q2 peaks within 6.25 ms\n"
                      "• for Fig. 5f,g: peak 75–150 ms;\n  pair sparse & dense by peak",
            fontsize=4.6, va="top", linespacing=1.25)
    aa.text(x0, 0.09, "Q1 + Q3: measure", fontsize=5.3, fontweight="bold", va="top", color=QC[3])
    aa.text(x0, 0.01, "never used to select", fontsize=4.6, va="top", color="0.35")
    _letter(fig, aa, "a", dx=-0.020, dy=0.006)

    # b, c: selection and measurement halves of example pair
    for col, (ks, ttl, lt_) in enumerate((((0, 2), "select: Q0, Q2", "b"), ((1, 3), "measure: Q1, Q3", "c"))):
        for i, g in enumerate(("sparse", "dense")):
            ax = fig.add_subplot(gs[i, 1 + col])
            for k in ks:
                ax.plot(T, E[f"q{k}"][j, i], color=QC[k], lw=0.8, label=f"Q{k}")
            if col == 0:
                ax.axvspan(75, 150, color="0.93", zorder=-1, lw=0)
                ax.set_ylabel(f"{g}\nrate (Hz)", color=C_MAP[g], fontsize=5.0, labelpad=1.5)
            ax.axvline(E["peak"][j], color=C_MAP[g], lw=0.55, ls=":")
            ax.set_xlim(0, 150)
            ax.set_xticks([0, 75, 150])
            ax.set_ylim(bottom=0)
            ax.tick_params(labelsize=4.6, length=1.8, pad=1.2)
            _clean(ax)
            if i == 0:
                ax.set_title(ttl, fontsize=5.4, pad=9)
                ax.legend(frameon=False, fontsize=4.6, loc="lower left", bbox_to_anchor=(0, 0.98),
                          ncol=2, handlelength=1.1, borderaxespad=0, columnspacing=0.9)
                _letter(fig, ax, lt_, dx=-0.048 if col == 0 else -0.036, dy=0.018)
            else:
                ax.set_xlabel("time from stimulus (ms)", fontsize=5.0, labelpad=1.2)
                if col == 1:
                    th = int(np.argmin(E["pk"][j]))
                    ax.set_title(f"equal trials & spikes ({('sparse', 'dense')[th]}\nthinned to {100 * E['pk'][j, th]:.0f}%)",
                                 fontsize=4.6, color="0.3", pad=2)

    # d: cross-correlation
    ad = fig.add_subplot(gs[:, 3])
    for i, g in enumerate(("sparse", "dense")):
        c = _cc(E["q1"][j, i], E["q3"][j, i], T)
        lag = np.arange(len(c)) - 60
        ad.plot(lag, c / c[60], color=C_MAP[g], lw=0.55, alpha=0.55)
        pr = np.asarray(pop[f"profile_{g}"])
        ad.plot(np.arange(len(pr)) - len(pr) // 2, pr, color=C_MAP[g], lw=1.4,
                label=f"{g}, {pop['n_pairs']:.0f} pairs")
        h = pop["raw"][g]
        ad.plot([h, h], [0.5, 0], color=C_MAP[g], lw=0.55, ls="--")
        ad.text(30, 0.90 - 0.11 * i, f"{g} {h:.1f} ms", color=C_MAP[g], fontsize=4.8, va="center")
    ad.text(30, 1.01, "half-width (at 0.5)", color="0.3", fontsize=4.8, va="center")
    ad.axhline(0, color="0.6", lw=0.45)
    ad.axhline(0.5, color="0.6", lw=0.4, ls=":")
    ad.set_xlim(0, 60)
    ad.set_xticks([0, 30, 60])
    ad.set_ylim(-0.45, 1.08)
    ad.set_yticks([0, 0.5, 1.0])
    ad.tick_params(labelsize=4.8, length=1.8, pad=1.2)
    ad.set_xlabel("lag (ms)", fontsize=5.2, labelpad=1.2)
    ad.set_ylabel("Q1 × Q3 corr. / lag 0", fontsize=5.2, labelpad=1.2)
    ad.set_title("cross-correlate Q1 with Q3", fontsize=5.4, pad=9)
    ad.plot([], [], color="0.4", lw=0.55, alpha=0.55, label="example unit")
    ad.legend(frameon=False, fontsize=4.6, loc="lower left", handlelength=1.1, borderaxespad=0)
    _clean(ad)
    _letter(fig, ad, "d", dx=-0.044, dy=0.018)


def draw_s2_e(fig, spec, pop_full):
    Z = np.load(OUT_EX / "thinning_schematic_example.npz")
    gs = spec.subgridspec(3, 5, width_ratios=[1.05, 1.0, 1.05, 1.0, 1.05], wspace=0.34, hspace=0.52)
    rows = [
        ("s", "sparse unit", COL_S),
        ("a", "dense unit,\nthinned AFTER selection", COL_D),
        ("b", "dense unit,\nthinned BEFORE selection", COL_D),
    ]
    nA, nB = pop_full["A"][S]["n_pairs"], pop_full["B"][S]["n_pairs"]
    lateA, lateB = 518, pop_full["B"][S]["n_dense_late"]

    def _raster(ax, tr, fb, trials, col):
        trials = np.asarray(trials)
        row = np.full(int(max(trials.max(), tr.max() if len(tr) else 0)) + 1, -1)
        row[trials] = np.arange(len(trials))
        m = np.isin(tr, trials)
        ax.scatter(fb[m] * 0.5, row[tr[m]], s=0.45, color=col, lw=0, marker="s", rasterized=True)
        ax.set_xlim(0, 150)
        ax.set_ylim(len(trials) - 0.5, -0.5)
        ax.set_xticks([0, 75, 150])
        ax.set_yticks([])
        ax.tick_params(labelsize=4.5, length=1.6, pad=1)
        ax.spines[["top", "right", "left"]].set_visible(False)
        return len(trials), m.sum() / len(trials) / 0.15

    first_ax = None
    for r_, (tag, name, col) in enumerate(rows):
        q = Z[f"{tag}_q"]
        lab = fig.add_subplot(gs[r_, 0])
        lab.axis("off")
        lab.text(0, 0.65, name, fontsize=5.3, color=col, va="center", fontweight="bold")
        if tag == "b":
            lab.text(0, 0.16, f"all trials thinned first:\n{100 * float(Z['pB']):.0f}% of spikes kept",
                     fontsize=4.5, va="center", color="0.3")
        elif tag == "a":
            lab.text(0, 0.16, "all spikes kept for selection", fontsize=4.5, va="center", color="0.3")
        if r_ == 0:
            first_ax = lab

        ax = fig.add_subplot(gs[r_, 1])
        odd = np.flatnonzero(q % 2 == 0)
        nt, hz = _raster(ax, Z[f"{tag}_tr"], Z[f"{tag}_fb"], odd, col)
        ax.set_ylabel(f"Q0+Q2 ({nt})", fontsize=4.5, labelpad=1)
        ax.text(1, 1.03, f"{hz:.1f} Hz", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=4.5, color="0.3")
        if r_ == 0:
            ax.set_title("what selection sees", fontsize=5.3, pad=9)
        if r_ == 2:
            ax.set_xlabel("time from stimulus (ms)", fontsize=4.8, labelpad=1)

        tx = fig.add_subplot(gs[r_, 2])
        tx.axis("off")
        ok = [lt.TYPE_SUB[s_] for s_ in ("LLL", "RRR") if bool(Z[f"{tag}_ok_{s_}"])]
        res = ("passes in " + " & ".join(ok)) if ok else "fails"
        tx.annotate("", xy=(0.98, 0.55), xytext=(0.02, 0.55), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="->", lw=0.75, color="0.4"))
        tx.text(0.5, 0.68, f"select: {res}", ha="center", va="bottom", fontsize=4.6)
        sub = {
            "s": f"Q0+Q2 peak {float(Z['s_pk']):.0f} ms",
            "a": f"{lateA} late dense pass → {nA:.0f} pairs",
            "b": f"{lateB:.0f} late dense pass → {nB:.0f} pairs",
        }[tag]
        tx.text(0.5, 0.42, sub, ha="center", va="top", fontsize=4.4, color="0.3")
        if r_ == 0:
            tx.set_title("selection on Q0 + Q2", fontsize=5.3, pad=9)

        ax2 = fig.add_subplot(gs[r_, 3])
        m = {k: Z[f"s_meas_a_{k}"] for k in ("trials", "tr", "fb", "keep")} if tag == "s" else \
            {k: Z[f"{tag}_meas_{k}"] for k in ("trials", "tr", "fb", "keep")}
        nt2, hz2 = _raster(ax2, m["tr"], m["fb"], m["trials"], col)
        ax2.set_ylabel(f"Q1+Q3 ({nt2})", fontsize=4.5, labelpad=1)
        ax2.text(1, 1.03, f"{hz2:.1f} Hz", transform=ax2.transAxes, ha="right", va="bottom",
                 fontsize=4.5, color="0.3")
        if r_ == 0:
            ax2.set_title("what is measured", fontsize=5.3, pad=9)
        if r_ == 2:
            ax2.set_xlabel("time from stimulus (ms)", fontsize=4.8, labelpad=1)

        tx2 = fig.add_subplot(gs[r_, 4])
        tx2.axis("off")
        note = {
            "s": "Q1 + Q3 as recorded\n(thinned instead if more\nspikes than partner)",
            "a": f"matched Q1/Q3 trials &\nthinned to sparse spikes:\n{100 * float(m['keep']):.0f}% kept",
            "b": f"matched Q1/Q3 trials &\nmatched to sparse spikes:\n{100 * float(m['keep']):.0f}% kept",
        }[tag]
        tx2.text(0.03, 0.55, note, ha="left", va="center", fontsize=4.5, color="0.3")
        if r_ == 0:
            tx2.set_title("then Q1 × Q3 width", fontsize=5.3, pad=9)
    _letter(fig, first_ax, "e", dx=-0.020, dy=0.015)


def main():
    lt.seq_rasters.configure_style()
    d = lt.use_private_base()
    r = d.regional_group("rm", vers="concat", cv=True)
    lh_d = LH.pd.read_csv(LH.RES / "latency_hierarchy.csv")
    lh_dm = LH.pd.read_csv(LH.RES / "latency_hierarchy_m.csv")
    lh = [
        (lh_d, "lat_eval", "peak latency after stimulus (ms)", LH.beryl_colors(lh_d.region)),
        (lh_dm, "lat", "peak latency to movement onset (ms)", LH.beryl_colors(lh_dm.region)),
    ]
    rlo_res, _, _ = RLO.load_cached()
    A = np.load(lt.SEQ_DIR / "results/ari_controls.npz", allow_pickle=True)
    pop_full = json.load(open(POPAC))
    lt.seq_rasters.configure_style()

    W, H = 183.0, 192.0
    fig = plt.figure(figsize=(W * MM, H * MM))

    # Row 0 (a-d): quarter-split schematic + example pair + cross-correlation
    g0 = fig.add_gridspec(1, 1, left=0.045, right=0.985, top=0.965, bottom=0.768)
    draw_s2_abcd(fig, g0[0, 0], pop_full)

    # Row 1 (e): thinning after vs before selection schematic
    g1 = fig.add_gridspec(1, 1, left=0.045, right=0.985, top=0.715, bottom=0.490)
    draw_s2_e(fig, g1[0, 0], pop_full)

    # Row 2 (f, g, h): bulk reliability, time-time correlation, dense & sparse Beryl pies
    g2 = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.05, 1.45], wspace=0.42,
                          left=0.065, right=0.975, top=0.405, bottom=0.238)
    import sparse_tornado  # noqa: E402
    cells = [g2[0, 0], None, None, None, None, None, None, None]
    sparse_tornado.main(fig=fig, cells=cells, letters="f")
    lt.ari_controls.draw_timetime(fig, g2[0, 1], A, "")
    # Place letter 'g' cleanly aligned with 'f' and 'h' (above the time-time subplot, below Row 1 xlabel)
    tt_top = g2[0, 1].get_position(fig)
    fig.text(tt_top.x0 - 0.045, tt_top.y1 + 0.014, "g", fontsize=8, fontweight="bold", va="bottom")
    pies = lt.group_pies(fig, g2[0, 2], r, title_y=1.16, wspace=0.45)
    pies[0].text(-0.42, 1.18, "h", transform=pies[0].transAxes, fontsize=8, fontweight="bold", va="bottom")

    # Row 3 (i, j, k): anatomical hierarchy (stim, move) and full partner-null distributions
    g3 = fig.add_gridspec(1, 3, width_ratios=[0.92, 0.92, 1.35], wspace=0.40,
                          left=0.065, right=0.975, top=0.168, bottom=0.042)
    for k, (df_, col, ylab, cols) in enumerate(lh):
        ax = fig.add_subplot(g3[0, k])
        LH.draw_panel(ax, df_, col, ylab, cols)
        ax.text(-0.27, 1.06, "ij"[k], transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
    RLO.draw_panel_b(fig, g3[0, 2], rlo_res, letter="k")

    lt.save(fig, HERE / "latency_tiling_methods_anatomy")


if __name__ == "__main__":
    main()
