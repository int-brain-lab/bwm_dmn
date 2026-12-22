#!/usr/bin/env python3
"""Supplementary Figure S7: held-out validation, temporal tiling coverage, firing-rate
control of Cosmos regional shares, and per-type half-width gaps (183 x 186 mm, 1 A4 page).

a     All six stimulus-aligned trial types (Q1 + Q3 rasters of passing sparse and dense
      units sorted by Q0 + Q2 peak; Ari Fig. S1a, manuscript subscripts & colours).
b, c  Passing and held-out-consistent sparse units in L_sL_cL_b,s or R_sR_cR_b,s vs
      200 chance draws (b) and 25 ms bin coverage across [0, 150) ms (c; Ari Fig. S1b, c).
d-g   Firing-rate controls for Fig. 5g's Cosmos contrast: firing-rate distributions (d),
      forebrain share by rate band vs all stack units (e), observed vs rate-expected
      Cosmos shares (f), and rate-matched Cosmos shares (g; Ari Fig. S1d-g).
h     Per-type held-out half-width gap forest plot (L_sL_cL_b,s, R_sR_cR_b,s, union)
      for all three rate/thinning controls (Ari Fig. S1h).
"""

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import make_latency_tiling as lt  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
import numpy as np  # noqa: E402

ARI_OUT = lt.ARI_OUT
HS = ARI_OUT / "heldout_select"
WID = ARI_OUT / "heldout_width"
MM = lt.MM
COL_S, COL_D = lt.COL_SPARSE, lt.COL_DENSE
C_MAP = lt.C_MAP
TYPES = ["chg", "LLL", "LRL", "RRR", "RLR", "mis"]
COSMOS = lt.COSMOS
BANDS = ["<2", "2–4", "4–8", "8–16", "≥16"]
EDGES = np.arange(0, 151, 25)


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def _letter(fig, ax, s, dx=-0.045, dy=0.010):
    bb = ax.get_position()
    fig.text(bb.x0 + dx, bb.y1 + dy, s, fontsize=8, fontweight="bold", va="bottom")


def _consistent(D):
    return D["pass"] & D["act"] & (np.abs(D["ho"] - D["sel"]) <= 6.25)


def _hist(D, m):
    if m.ndim == 1:
        return np.histogram(D["ho"][m], EDGES)[0]
    return np.array([np.histogram(D["ho"][k, m[k]], EDGES)[0] for k in range(m.shape[0])])


def _lr_tiling():
    summ = HS / "heldout_tiling_summary.npz"
    if summ.exists():
        z = np.load(summ)
        return dict(pass_real=int(z["pass_real"]), pass_chance=z["pass_chance"],
                    cons_real=int(z["cons_real"]), cons_chance=z["cons_chance"],
                    bins_real=z["bins_real"], bins_chance=z["bins_chance"],
                    dense_bins=z["dense_bins"], dense_cons=int(z["dense_cons"]),
                    bins_p=z["bins_p"].tolist())
    c = np.load(HS / "heldout_tiling_cache.npz")
    K, grp = int(c["K"]), c["group"]
    n = len(grp)
    keys = (("pass", bool), ("ho", float), ("sel", float), ("act", bool), ("p", float))
    R = {k: np.zeros((n, 2), dt) for k, dt in keys}
    CH = {k: np.zeros((K, n, 2), dt) for k, dt in keys}
    for j, s in enumerate(("LLL", "RRR")):
        R["pass"][:, j], R["ho"][:, j], R["sel"][:, j] = c[f"{s}_passed"], c[f"{s}_pk_ho"], c[f"{s}_pk_sel"]
        R["act"][:, j], R["p"][:, j] = c[f"{s}_act_ho"], c[f"{s}_p"]
        cu = c[f"{s}_cu"]
        CH["pass"][:, cu, j], CH["ho"][:, cu, j], CH["sel"][:, cu, j] = c[f"{s}_ch_pass"], c[f"{s}_ch_ho"], c[f"{s}_ch_sel"]
        CH["act"][:, cu, j], CH["p"][:, cu, j] = c[f"{s}_ch_act"], c[f"{s}_ch_p"]

    def pick(D):
        b = np.where(D["pass"], D["p"], np.inf).argmin(-1)[..., None]
        o = {k: np.take_along_axis(v, b, -1)[..., 0] for k, v in D.items()}
        o["pass"] = D["pass"].any(-1)
        return o

    r, ch = pick(R), pick(CH)
    sp = {k: v[grp == "sparse"] for k, v in r.items()}
    de = {k: v[grp == "dense"] for k, v in r.items()}
    chs = {k: v[:, grp == "sparse"] for k, v in ch.items()}
    mr, mk, md = _consistent(sp), _consistent(chs), _consistent(de)
    nr, nk = _hist(sp, mr), _hist(chs, mk)
    bins_p = [(1 + int(np.sum(nk[:, i] >= nr[i]))) / (K + 1) for i in range(len(nr))]
    return dict(pass_real=int(sp["pass"].sum()), pass_chance=chs["pass"].sum(1),
                cons_real=int(mr.sum()), cons_chance=mk.sum(1),
                bins_real=nr, bins_chance=nk, dense_bins=_hist(de, md),
                dense_cons=int(md.sum()), bins_p=bins_p)


def main():
    lt.seq_rasters.configure_style()
    hs = np.load(HS / "heldout_select.npz")
    PJ = json.load(open(HS / "heldout_panels.json"))
    PZ = np.load(HS / "heldout_panels.npz")
    CR = json.load(open(HS / "heldout_cosmos_rate.json"))
    POP = json.load(open(WID / "heldout_popac.json"))
    LW = json.load(open(WID / "heldout_lowrate.json"))["sets"]
    TLR = _lr_tiling()

    # Load firing rates from concat_cvTrue for panel d histogram
    dmn_data = Path(os.environ.get("DMN_DATA", Path.home() / "dmn"))
    raw = np.load(dmn_data / "concat_cvTrue.npy", allow_pickle=True).flat[0]
    su = np.asarray(raw["uuids"]).astype(str)
    fr_map = dict(zip(su, np.asarray(raw["fr"], float) / 0.0125))
    id_map = dict(zip(su, np.asarray(raw["ids"], int)))
    from iblatlas.regions import BrainRegions
    br = BrainRegions()
    uu = hs["uuid"].astype(str)
    lfr = np.array([np.log10(max(fr_map.get(u, np.nan), 1e-3)) if u in fr_map else np.nan for u in uu])
    ids = np.array([id_map.get(u, 0) for u in uu], int)
    cos = np.array(br.id2acronym(ids, mapping="Cosmos")).astype(str)
    good = np.isin(uu, su) & np.isin(cos, COSMOS)
    grp = {g: hs["group"] == g for g in ("sparse", "dense")}
    ng = {g: int(grp[g].sum()) for g in ("sparse", "dense")}
    npass_any = {g: int((hs["passed"].any(1) & grp[g]).sum()) for g in ("sparse", "dense")}

    W, H = 183.0, 186.0
    fig = plt.figure(figsize=(W * MM, H * MM))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.15, 0.92, 1.05, 1.02], hspace=0.46,
                          left=0.075, right=0.975, top=0.965, bottom=0.055)

    # ---- a: six-type held-out Q1 + Q3 rasters
    sub = gs[0].subgridspec(2, 6, wspace=0.08, hspace=0.12)
    for i_, g in enumerate(("sparse", "dense")):
        for k, ty in enumerate(TYPES):
            ax = fig.add_subplot(sub[i_, k])
            X = PZ[f"a|{ty}|real|{g}"].astype(float)
            ax.imshow(lt._scale_rows(X), aspect="auto", cmap="Greys", interpolation="none",
                      vmin=0, vmax=1, extent=(0, 150, len(X), 0), rasterized=True)
            ax.set_yticks([])
            last = i_ == 1
            ax.set_xticks([0, 75, 150] if last else [],
                          (["0", "75", "150"] if k == 0 else ["", "", ""]) if last else [])
            ax.tick_params(labelsize=4.8, pad=1, length=1.8)
            if i_ == 0:
                ax.set_title(lt.TYPE_SUB[ty], fontsize=5.8, pad=3)
            d = PJ["a"][f"{ty}|real|{g}"]
            ax.text(0.03, 0.04, f"{d['n']}\nr = {d['r']:.2f}", transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=4.6, color=C_MAP[g],
                    bbox=dict(fc="w", ec="none", pad=0.3, alpha=0.88), linespacing=1.05)
            if k == 0:
                ax.set_ylabel(f"{g}\n{100 * npass_any[g] / ng[g]:.1f}%", color=C_MAP[g],
                              fontweight="bold", fontsize=5.6, labelpad=2)
            for sp_ in ax.spines.values():
                sp_.set_linewidth(0.4)
            if i_ == 0 and k == 0:
                a00 = ax
            if last and k == 0:
                a10 = ax
            if last and k == 5:
                a15 = ax
    fig.text((a00.get_position().x0 + a15.get_position().x1) / 2, a10.get_position().y0 - 0.020,
             "time from stimulus (ms); Q1 + Q3 trials, units sorted by Q0 + Q2 peak; r: Q0 + Q2 vs Q1 + Q3 peak",
             ha="center", va="top", fontsize=5.2)
    _letter(fig, a00, "a", dx=-0.045, dy=0.012)

    # ---- b, c: passing / held-out-consistent sparse counts and 25 ms bin coverage
    r2 = gs[1].subgridspec(1, 3, width_ratios=[0.62, 1.65, 0.12], wspace=0.32)
    bc = fig.add_subplot(r2[0])
    for k, (real, ch) in enumerate(((TLR["pass_real"], TLR["pass_chance"]),
                                    (TLR["cons_real"], TLR["cons_chance"]))):
        bc.bar(k - 0.19, real, 0.36, color=COL_S)
        lo, hi = np.percentile(ch, [2.5, 97.5])
        bc.bar(k + 0.19, ch.mean(), 0.36, color="0.75")
        bc.plot([k + 0.19] * 2, [lo, hi], color="k", lw=0.75)
        bc.text(k - 0.19, real + 14, f"{real}", ha="center", fontsize=5.2, color=COL_S)
        bc.text(k + 0.19, hi + 14, f"{ch.mean():.0f}", ha="center", fontsize=5.2, color="0.3")
    bc.set_xticks([0, 1], ["passing", "held-out-\nconsistent"], fontsize=5.3)
    bc.set_xlim(-0.55, 1.55)
    bc.set_ylim(0, 680)
    bc.tick_params(axis="y", labelsize=5.0, length=2, pad=1.5)
    bc.set_ylabel("sparse units\n" + r"($\mathrm{L_sL_cL_b,s}$ or $\mathrm{R_sR_cR_b,s}$)", fontsize=5.2, labelpad=1.5)
    bc.legend(handles=[Patch(color=COL_S, label="real"),
                       Patch(color="0.75", label="chance, mean\nof 200 draws")],
              frameon=False, loc="upper right", fontsize=5.0, handlelength=1.0, borderaxespad=0)
    _clean(bc)
    _letter(fig, bc, "b", dx=-0.055, dy=0.010)

    bt = fig.add_subplot(r2[1])
    x = (EDGES[:-1] + EDGES[1:]) / 2
    nr, nk = TLR["bins_real"], TLR["bins_chance"]
    dn = TLR["dense_bins"].astype(float) * nr.sum() / TLR["dense_bins"].sum()
    bt.bar(x, nr, 22, color=COL_S, label=f"sparse, real ({int(nr.sum())})")
    lo, hi = np.percentile(nk, [2.5, 97.5], 0)
    bt.bar(x, hi - lo, 22, bottom=lo, color="0.55", alpha=0.55, label="chance, central 95%")
    bt.step(EDGES, np.r_[nk.mean(0), nk.mean(0)[-1]], where="post", color="k", lw=0.75,
            label=f"chance mean ({nk.sum(1).mean():.0f})")
    bt.step(EDGES, np.r_[dn, dn[-1]], where="post", color=COL_D, ls="--", lw=1.0,
            label=f"dense ({TLR['dense_cons']}), scaled to sparse total")
    for xx, v, p in zip(x, nr, TLR["bins_p"]):
        bt.text(xx, v + 1.5, "*" if p < 0.05 else "n.s.", ha="center", fontsize=6.0)
    bt.set_xticks(EDGES)
    bt.set_xlim(0, 150)
    bt.set_ylim(0, 72)
    bt.tick_params(labelsize=5.0, length=2, pad=1.5)
    bt.set_xlabel("Q1 + Q3 peak (ms)", fontsize=5.4, labelpad=1.5)
    bt.set_ylabel("held-out-consistent units", fontsize=5.4, labelpad=1.5)
    bt.set_title(r"$\mathrm{L_sL_cL_b,s}$ or $\mathrm{R_sR_cR_b,s}$: every 25 ms bin above chance (each p ≤ .005)",
                 fontsize=5.8, pad=4)
    bt.legend(frameon=False, loc="upper right", fontsize=4.9, handlelength=1.4, borderaxespad=0)
    _clean(bt)
    _letter(fig, bt, "c", dx=-0.052, dy=0.010)

    # ---- d-g: Cosmos rate controls
    sel = {g: grp[g] & hs["passed"][:, [1, 3]].any(1) & good for g in ("sparse", "dense")}
    r3 = gs[2].subgridspec(1, 4, width_ratios=[0.85, 0.95, 1.0, 1.0], wspace=0.48)

    ad = fig.add_subplot(r3[0])
    for g in ("sparse", "dense"):
        ad.hist(lfr[sel[g]], np.arange(-0.6, 2.4, 0.1), histtype="step", color=C_MAP[g],
                density=True, lw=0.9, label=f"{g} ({CR['median_rate_hz'][g]:.1f} Hz)")
    ad.set_xticks([0, 1, 2], ["1", "10", "100"])
    ad.tick_params(labelsize=5.0, length=2, pad=1.5)
    ad.set_xlabel("firing rate (Hz)", fontsize=5.3, labelpad=1.5)
    ad.set_ylabel("density", fontsize=5.3, labelpad=1.5)
    ad.set_ylim(0, 1.25)
    ad.legend(frameon=False, fontsize=4.6, loc="upper left", handlelength=1.0, borderaxespad=0,
              title="median", title_fontsize=4.6)
    _clean(ad)
    _letter(fig, ad, "d", dx=-0.048, dy=0.010)

    ae = fig.add_subplot(r3[1])
    xb = np.arange(len(BANDS))
    for nm, col, ls in (("sparse", COL_S, "-"), ("dense", COL_D, "-"), ("all stack", "0.5", "--")):
        key_f = "all stack units" if nm == "all stack" else nm
        F = CR["forebrain_by_rate_band"][key_f]
        ae.plot(xb, [f["pct"] for f in F], ls, color=col, marker="o", ms=2.2, lw=0.9, label=nm)
        if nm != "all stack":
            for x_, f in zip(xb, F):
                ae.annotate(str(f["n"]), (x_, f["pct"]), textcoords="offset points",
                            xytext=(2.5, 2 if nm == "sparse" else -6.5), fontsize=4.3, color=col, ha="left")
    ae.set_xticks(xb, BANDS, fontsize=4.8)
    ae.tick_params(axis="y", labelsize=5.0, length=2, pad=1.5)
    ae.set_xlabel("firing rate (Hz)", fontsize=5.3, labelpad=1.5)
    ae.set_ylabel("% forebrain", fontsize=5.3, labelpad=1.5)
    ae.set_ylim(0, 80)
    ae.legend(frameon=False, fontsize=4.6, loc="upper right", handlelength=1.3, borderaxespad=0)
    _clean(ae)
    _letter(fig, ae, "e", dx=-0.048, dy=0.010)

    y = np.arange(len(COSMOS))
    for k, (key, ttl) in enumerate((
        ("observed", "observed (bar) vs\nexpected from rate (tick)"),
        ("matched", f"rate-matched ({CR['matched_n_each']} each)\nforebrain "
                    f"{CR['matched_forebrain_pct']['sparse'][0]:.0f}% vs {CR['matched_forebrain_pct']['dense'][0]:.0f}%, p ≤ .001"),
    )):
        ax = fig.add_subplot(r3[2 + k])
        for j, g in enumerate(("sparse", "dense")):
            yy = y + (j - 0.5) * 0.38
            if key == "observed":
                ax.barh(yy, [CR["observed_pct"][g][c] for c in COSMOS], 0.36, color=C_MAP[g])
                VE = CR["vs_rate_expectation"][g]
                for c, y_ in zip(COSMOS, yy):
                    ax.plot([CR["rate_only_expected_pct"][g][c]] * 2, [y_ - 0.18, y_ + 0.18], "k", lw=0.8)
                    if VE[c]["p_bonf"] < 0.05:
                        ax.text(max(VE[c]["observed"], VE[c]["expected"]) + 0.5, y_, "*",
                                va="center", ha="left", fontsize=6.2, color=C_MAP[g])
            else:
                M = np.array([CR["matched_pct"][g][c] for c in COSMOS])
                ax.barh(yy, M[:, 0], 0.36, color=C_MAP[g],
                        xerr=[M[:, 0] - M[:, 1], M[:, 2] - M[:, 0]], error_kw=dict(lw=0.45))
                if j == 1:
                    MT = CR["matched_region_test"]
                    Ms = np.array([CR["matched_pct"]["sparse"][c] for c in COSMOS])
                    for i, c in enumerate(COSMOS):
                        if MT[c]["p_bonf"] < 0.05:
                            ax.text(max(Ms[i, 2], M[i, 2]) + 0.5, y[i], "*",
                                    va="center", ha="left", fontsize=6.2)
        ax.set_yticks(y, COSMOS if k == 0 else [], fontsize=4.8)
        ax.invert_yaxis()
        ax.set_xlim(0, 27)
        ax.tick_params(axis="x", labelsize=5.0, length=2, pad=1.5)
        ax.set_xlabel("% of passing units", fontsize=5.2, labelpad=1.5)
        ax.set_title(ttl, fontsize=5.3, pad=3)
        _clean(ax)
        _letter(fig, ax, "fg"[k], dx=-0.048 if k == 0 else -0.020, dy=0.010)

    # ---- h: per-type held-out width gap forest plot
    ah = fig.add_subplot(gs[3].subgridspec(1, 3, width_ratios=[0.42, 1.0, 0.85])[1])
    src = {"after": POP["A"], "before": POP["B"], "lowrate": {s_: LW[s_]["A"] for s_ in LW}}
    blocks = [
        ("after", "dense thinned after selection"),
        ("before", "dense thinned before selection"),
        ("lowrate", "dense at ≤ 8 Hz natural rate"),
    ]
    sets = ("LLL", "RRR", "LLL+RRR")
    step = len(sets) + 1
    top = (len(blocks) - 1) * step + len(sets) - 1
    yt, yl = [], []
    for bi, (bk, btxt) in enumerate(blocks):
        D = src[bk]
        for si, s_ in enumerate(sets):
            xr = D[s_]["raw"]
            y_ = top - bi * step - si
            lo_, hi_ = np.percentile(xr["null_gaps"], [2.5, 97.5])
            ah.add_patch(Rectangle((lo_, y_ - 0.28), hi_ - lo_, 0.56, color="0.85", lw=0))
            ah.plot([np.median(xr["null_gaps"])] * 2, [y_ - 0.28, y_ + 0.28], color="0.5", lw=0.75)
            ah.plot(xr["ci_gap"], [y_, y_], color="k", lw=0.9)
            ah.scatter([xr["gap"]], [y_], s=9, color="k", zorder=3)
            p = xr["p_vs_null"]
            ptxt = "   " + ("≤ .01" if p < 0.0100001 else f"{p:.3f}"[1:])
            ah.text(1.03, y_, f"{xr['sparse']:.1f} / {xr['dense']:.1f}" + ptxt,
                    transform=ah.get_yaxis_transform(), va="center", fontsize=4.9)
            yt.append(y_)
            yl.append(lt.TYPE_SUB[s_])
        ah.text(-0.52, top - bi * step + 0.72, btxt, ha="left", va="bottom", fontsize=5.0,
                style="italic", transform=ah.get_yaxis_transform())
    ah.set_yticks(yt, yl)
    ah.tick_params(axis="y", labelsize=4.8, length=0, pad=2)
    ah.tick_params(axis="x", labelsize=5.0, length=2, pad=1.5)
    ah.text(1.03, top + 0.90, "sparse / dense (ms)   p", transform=ah.get_yaxis_transform(),
            fontsize=4.9, va="bottom", color="0.3")
    ah.axvline(0, color="k", lw=0.4)
    ah.set_xlim(-10, 15)
    ah.set_ylim(-0.6, top + 1.4)
    ah.set_xlabel("dense − sparse half-width (ms)", fontsize=5.4, labelpad=1.5)
    ah.set_title("held-out width per type: gap (dot, 95% CI) vs dense − dense null (grey)",
                 fontsize=5.8, pad=8)
    _clean(ah)
    ah.spines["left"].set_visible(False)
    _letter(fig, ah, "h", dx=-0.16, dy=0.010)

    lt.save(fig, HERE / "latency_tiling_controls")


if __name__ == "__main__":
    main()
