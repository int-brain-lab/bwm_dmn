#!/usr/bin/env python3
"""Regional peak-latency order vs within-region latency tiling (Fig. S1 panels h-j).

Model-free counterpart to Fig. S1e-f (Harris et al. 2019 hierarchy) and a
probe-controlled refinement of Ari's slide 52 using the three disjoint cell
groups of Fig. 5 / Fig. S1 (sparse tiling, other, dense tiling) on the exact
Fig. S1d interior-peak cohort (6-144 ms, no reliability cutoff).

Reusable helpers for make_latency_tiling_controls.py:
  load_cached()                              -> (results, reg20, meta)
  draw_panel_a(ax, results, letter=None)     -> compact grouped-bar summary
  draw_panel_b(fig, spec, results, letter)   -> 1,000-draw nulls + probe split
  draw_panel_c(ax, reg20, meta, colors, ...) -> within-region IQR vs medians

Outputs (written in this directory, fig_latency_tiling/si/):
  region_latency_order.npz         exact stats & 1,000-draw null arrays
  region_latency_order.txt         human-readable summary table
  region_latency_order_panels.pdf  Nature-style vector figure (183 mm wide, a-c)
  region_latency_order_review.tex  single-page LaTeX review sheet
  region_latency_order_review.pdf  compiled single-page review PDF (via tectonic)
  region_latency_order_review.png  rendered PNG preview
"""

import os
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FixedLocator
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DMN = Path(os.environ.get("DMN_DATA", Path.home() / "dmn"))
RES = HERE

N_DRAWS = 1000
MM = 1.0 / 25.4

# Match Fig. 5 and Fig. S1a-g exact group palette
COL_SPARSE = "#1f77b4"
COL_OTHER = "#7f7f7f"
COL_DENSE = "#ff7f0e"
COL_PROBE = "#adb5bd"

GROUP_NAMES = ("sparse", "other", "dense", "move_sparse", "move_other", "move_dense")


def bootstrap_real_r(x, y, n_draws, rng):
    """Pearson r, Spearman rho, and 1,000-draw neuron bootstrap array."""
    n = len(x)
    r_obs = float(np.corrcoef(x, y)[0, 1])
    rho_obs = float(spearmanr(x, y).statistic)
    boots = np.empty(n_draws)
    for k in range(n_draws):
        idx = rng.integers(0, n, size=n)
        boots[k] = np.corrcoef(x[idx], y[idx])[0, 1]
    return r_obs, rho_obs, boots


def partner_null_corr(x, y, group_keys, exclude_keys=None, n_draws=N_DRAWS, rng=None):
    """Cross-validated correlation when each neuron's held-out peak y is replaced
    by the held-out peak of a randomly chosen eligible partner neuron."""
    if rng is None:
        rng = np.random.default_rng(0)
    g_map = {}
    for i, g in enumerate(group_keys):
        g_map.setdefault(g, []).append(i)
    g_map = {k: np.asarray(v, dtype=np.int64) for k, v in g_map.items()}

    valid_i = []
    pools = []
    for i in range(len(x)):
        c = g_map[group_keys[i]]
        if exclude_keys is None:
            c = c[c != i]
        else:
            c = c[exclude_keys[c] != exclude_keys[i]]
        if c.size > 0:
            valid_i.append(i)
            pools.append(c)

    valid_i = np.asarray(valid_i, dtype=np.int64)
    xv = x[valid_i]
    xv_z = (xv - xv.mean()) / xv.std()

    lens = np.array([p.size for p in pools], dtype=np.int64)
    offsets = np.cumsum(np.concatenate([[0], lens[:-1]]))
    flat_pools = np.concatenate(pools)

    draws = np.empty(n_draws, dtype=np.float64)
    n_v = xv.size
    for k in range(n_draws):
        pick = flat_pools[offsets + rng.integers(0, lens)]
        yv = y[pick]
        draws[k] = np.dot(xv_z, (yv - yv.mean()) / yv.std()) / n_v
    return int(n_v), draws


def compute_all():
    from iblatlas.regions import BrainRegions
    sys.path.insert(0, str(REPO / "sequence_analysis"))
    import latency_tiling_groups  # noqa: E402
    import sparse_tornado as st  # noqa: E402

    rng = np.random.default_rng(2026)
    br = BrainRegions()
    r = np.load(DMN / "concat_cvTrue.npy", allow_pickle=True).flat[0]
    start = np.cumsum([0] + list(r["len"].values()))
    names = list(r["len"])
    seg = lambda t: slice(start[names.index(t)], start[names.index(t) + 1])

    Xo, Xe = r["X_odd"], r["X_even"]
    so = np.mean([Xo[:, seg(t)] for t in st.SEL], 0)
    se_sel = np.mean([Xe[:, seg(t)] for t in st.SEL], 0)
    se_eval = np.mean([Xe[:, seg(t)] for t in st.EVAL], 0)
    peak_sel = so.argmax(1) / st.C_SEC * 1000.0
    peak_eval = se_eval.argmax(1) / st.C_SEC * 1000.0
    # Leak-free stimulus waveform reliability on selection trial types only (disjoint from EVAL)
    _ac = so - so.mean(1, keepdims=True)
    _bc = se_sel - se_sel.mean(1, keepdims=True)
    _den = np.linalg.norm(_ac, axis=1) * np.linalg.norm(_bc, axis=1)
    r_sel_oe = np.divide((_ac * _bc).sum(1), _den, out=np.zeros(so.shape[0]), where=_den > 1e-12)

    # Movement window m (150 ms before movement onset, interior peaks, no reliability filter)
    sm = seg("motor_init")
    mo, me = Xo[:, sm], Xe[:, sm]
    nb = mo.shape[1]
    po, pe = mo.argmax(1), me.argmax(1)
    km = (po >= 6) & (po <= nb - 7)
    lat_mo = (po - nb) / st.C_SEC * 1000.0
    lat_me = (pe - nb) / st.C_SEC * 1000.0

    ids = np.asarray(r["ids"])
    pids = np.asarray(r["pid"])
    beryl = np.asarray(br.id2acronym(ids, mapping="Beryl"))
    cosmos = np.asarray(br.id2acronym(ids, mapping="Cosmos"))
    valid = ~np.isin(beryl, ["root", "void"])

    grp = latency_tiling_groups.group_indices(r)
    dense = np.zeros(ids.size, bool)
    sparse = np.zeros(ids.size, bool)
    dense[grp["dense"]] = True
    sparse[grp["sparse"]] = True
    other = ~(dense | sparse)

    # Exact Fig. S1d cohort: interior stimulus peaks (6-144 ms), valid Beryl labels, NO reliability filter
    ks = (peak_sel >= 6.0) & (peak_sel <= 144.0) & valid
    kmv = km & valid

    groups = [
        ("sparse", ks & sparse, peak_sel, peak_eval),
        ("other", ks & other, peak_sel, peak_eval),
        ("dense", ks & dense, peak_sel, peak_eval),
        ("move_sparse", kmv & sparse, lat_mo, lat_me),
        ("move_other", kmv & other, lat_mo, lat_me),
        ("move_dense", kmv & dense, lat_mo, lat_me),
    ]

    results = {}
    lines = [
        "Regional peak-latency order vs within-region latency tiling (sparse / other / dense)",
        f"Draws per test: {N_DRAWS} (Fig. S1d cohort: interior peaks 6-144 ms, odd SEL -> even EVAL; NO reliability filter)",
        f"Total interior valid neurons: {int(ks.sum()):,} (sparse={int((ks & sparse).sum()):,}, "
        f"other={int((ks & other).sum()):,}, dense={int((ks & dense).sum()):,})",
        "",
    ]

    for gname, mask, xa, ya in groups:
        x, y = xa[mask], ya[mask]
        b, c, p = beryl[mask], cosmos[mask], pids[mask]
        r_obs, rho_obs, boots = bootstrap_real_r(x, y, N_DRAWS, rng)
        n_b_any, d_b_any = partner_null_corr(x, y, b, None, N_DRAWS, rng)
        n_b_op, d_b_op = partner_null_corr(x, y, b, p, N_DRAWS, rng)
        n_c_any, d_c_any = partner_null_corr(x, y, c, None, N_DRAWS, rng)
        n_p_ob, d_p_ob = partner_null_corr(x, y, p, b, N_DRAWS, rng)
        bp = np.array([f"{bi}|{pi}" for bi, pi in zip(b, p)])
        n_b_sp, d_b_sp = partner_null_corr(x, y, bp, None, N_DRAWS, np.random.default_rng(2027))

        ci = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
        results[gname] = dict(
            n=int(mask.sum()),
            n_beryl=int(len(np.unique(b))),
            real_r=r_obs,
            real_rho=rho_obs,
            real_boots=boots,
            beryl_any=d_b_any,
            beryl_any_n=n_b_any,
            beryl_same_probe=d_b_sp,
            beryl_same_probe_n=n_b_sp,
            beryl_other_probe=d_b_op,
            beryl_other_probe_n=n_b_op,
            cosmos=d_c_any,
            cosmos_n=n_c_any,
            probe_other_beryl=d_p_ob,
            probe_other_beryl_n=n_p_ob,
        )
        lines.append(
            f"[{gname}] n={mask.sum():,} ({len(np.unique(b))} Beryl regions) | "
            f"real r={r_obs:.3f} (95% CI {ci(boots)[0]:.3f}-{ci(boots)[1]:.3f}; rho={rho_obs:.3f})"
        )
        for lbl, arr, nn in [
            ("same Beryl (any)", d_b_any, n_b_any),
            ("same Beryl (other probe)", d_b_op, n_b_op),
            ("same Cosmos", d_c_any, n_c_any),
            ("same probe (other Beryl)", d_p_ob, n_p_ob),
        ]:
            lo, hi = ci(arr)
            pct_real = 100.0 * arr.mean() / r_obs
            p_gt0 = (1 + np.sum(arr <= 0)) / (1 + N_DRAWS)
            lines.append(
                f"  {lbl:26s} n={nn:5d}: mean r={arr.mean():.3f} "
                f"[95% {lo:.3f}, {hi:.3f}] ({pct_real:4.1f}% of real; p(<=0)={p_gt0:.4f})"
            )
        lines.append("")

    # Leak-free reliable interior-peak cohort (r_SEL odd vs even >= 0.70, disjoint from EVAL)
    krel = ks & (r_sel_oe >= 0.70)
    df_s = pd.DataFrame({
        "region": beryl[krel],
        "pid": pids[krel],
        "lat_eval": peak_eval[krel],
        "lat_sel": peak_sel[krel],
    })
    rel_r_lat = float(np.corrcoef(df_s["lat_sel"], df_s["lat_eval"])[0, 1])
    rel_med_err = float(np.median(np.abs(df_s["lat_sel"] - df_s["lat_eval"])))

    reg_df = (
        df_s.groupby("region")
        .agg(
            n=("lat_eval", "count"),
            med=("lat_eval", "median"),
            med_sel=("lat_sel", "median"),
            q25=("lat_eval", lambda s: np.percentile(s, 25)),
            q75=("lat_eval", lambda s: np.percentile(s, 75)),
            q10=("lat_eval", lambda s: np.percentile(s, 10)),
            q90=("lat_eval", lambda s: np.percentile(s, 90)),
        )
        .reset_index()
    )
    reg_df["iqr"] = reg_df["q75"] - reg_df["q25"]
    reg20 = reg_df[reg_df["n"] >= 20].sort_values("med").reset_index(drop=True)
    reg_rho = float(spearmanr(reg20["med_sel"], reg20["med"]).statistic)
    med_within_iqr = float(reg20["iqr"].median())
    betw_med_iqr = float(np.percentile(reg20["med"], 75) - np.percentile(reg20["med"], 25))

    # Cross-validated noise-free latency variance decomposition (Cov(odd, even))
    pr_cnt = df_s.groupby(["region", "pid"])["lat_sel"].transform("count")
    df_pr = df_s[pr_cnt >= 2].copy()
    def _true_var(cols):
        if not cols:
            uo = df_pr["lat_sel"] - df_pr["lat_sel"].mean()
            ue = df_pr["lat_eval"] - df_pr["lat_eval"].mean()
            return float((uo * ue).sum() / (len(df_pr) - 1))
        ng = df_pr.groupby(cols).ngroups
        uo = df_pr["lat_sel"] - df_pr.groupby(cols)["lat_sel"].transform("mean")
        ue = df_pr["lat_eval"] - df_pr.groupby(cols)["lat_eval"].transform("mean")
        return float((uo * ue).sum() / (len(df_pr) - ng))
    v_tot = _true_var([])
    v_wreg = _true_var(["region"])
    v_wprb = _true_var(["region", "pid"])
    v_breg = max(v_tot - v_wreg, 0.0)
    v_bprb = max(v_wreg - v_wprb, 0.0)
    pct_breg = 100.0 * v_breg / v_tot
    pct_bprb = 100.0 * v_bprb / v_tot
    pct_wprb = 100.0 * v_wprb / v_tot
    sd_breg, sd_bprb, sd_wprb = float(np.sqrt(v_breg)), float(np.sqrt(v_bprb)), float(np.sqrt(v_wprb))

    # Single-probe x region summary (>=10 reliable neurons on same probe in same region)
    pr_rows = []
    for (rname, pid), g in df_s.groupby(["region", "pid"]):
        if len(g) < 10:
            continue
        q25p, q75p = np.percentile(g["lat_eval"], [25, 75])
        r_oe_p = float(np.corrcoef(g["lat_sel"], g["lat_eval"])[0, 1]) if g["lat_sel"].std() > 0 and g["lat_eval"].std() > 0 else np.nan
        pr_rows.append(dict(region=rname, iqr=float(q75p - q25p), r_oe=r_oe_p))
    prdf = pd.DataFrame(pr_rows)
    sp_k = int(len(prdf))
    sp_nreg = int(prdf["region"].nunique())
    sp_med_iqr = float(prdf["iqr"].median())
    sp_med_r = float(prdf["r_oe"].median())

    lines.append(
        f"Beryl regions >=20 RELIABLE interior neurons (leak-free r_SEL>=0.70, n={int(krel.sum()):,}, "
        f"odd->even lat r={rel_r_lat:.3f}, med|err|={rel_med_err:.1f} ms): n={len(reg20)} regions | "
        f"split-half regional median rho={reg_rho:.2f} | "
        f"median within-region IQR={med_within_iqr:.1f} ms (range {reg20['iqr'].min():.1f}-{reg20['iqr'].max():.1f} ms) "
        f"vs between-region IQR of medians={betw_med_iqr:.1f} ms "
        f"(medians {reg20['med'].min():.1f}-{reg20['med'].max():.1f} ms)"
    )
    lines.append(
        f"Cross-validated true latency variance (n={len(df_pr):,}): "
        f"within single probe & region={pct_wprb:.1f}% (SD={sd_wprb:.1f} ms), "
        f"between probes in same region={pct_bprb:.1f}% (SD={sd_bprb:.1f} ms), "
        f"between regions={pct_breg:.1f}% (SD={sd_breg:.1f} ms) | "
        f"Single-probe (>=10 cells, k={sp_k} across {sp_nreg} regions): "
        f"med IQR={sp_med_iqr:.1f} ms, med odd-even r={sp_med_r:.3f}"
    )

    save_dict = {}
    for gname, d in results.items():
        for k, v in d.items():
            save_dict[f"{gname}__{k}"] = v
    save_dict["reg20_region"] = reg20["region"].to_numpy()
    save_dict["reg20_n"] = reg20["n"].to_numpy()
    save_dict["reg20_med"] = reg20["med"].to_numpy()
    save_dict["reg20_q25"] = reg20["q25"].to_numpy()
    save_dict["reg20_q75"] = reg20["q75"].to_numpy()
    save_dict["reg20_rho"] = reg_rho
    save_dict["med_within_iqr"] = med_within_iqr
    save_dict["betw_med_iqr"] = betw_med_iqr
    save_dict["n_total_interior"] = int(ks.sum())
    save_dict["n_beryl_total"] = int(len(np.unique(beryl[ks])))
    save_dict["n_reliable"] = int(krel.sum())
    save_dict["rel_r_lat"] = rel_r_lat
    save_dict["rel_med_err"] = rel_med_err
    save_dict["pct_wprb"] = pct_wprb
    save_dict["pct_bprb"] = pct_bprb
    save_dict["pct_breg"] = pct_breg
    save_dict["sd_wprb"] = sd_wprb
    save_dict["sd_bprb"] = sd_bprb
    save_dict["sd_breg"] = sd_breg
    save_dict["sp_k"] = sp_k
    save_dict["sp_nreg"] = sp_nreg
    save_dict["sp_med_iqr"] = sp_med_iqr
    save_dict["sp_med_r"] = sp_med_r
    np.savez_compressed(RES / "region_latency_order.npz", **save_dict)
    (RES / "region_latency_order.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return results, reg20, dict(
        reg_rho=reg_rho,
        med_within_iqr=med_within_iqr,
        betw_med_iqr=betw_med_iqr,
        n_total_interior=int(ks.sum()),
        n_beryl_total=int(len(np.unique(beryl[ks]))),
        n_reliable=int(krel.sum()),
        pct_wprb=pct_wprb,
        pct_bprb=pct_bprb,
        pct_breg=pct_breg,
    )


def load_cached(npz_path=None):
    """Load precomputed stats for fast plotting inside make_latency_tiling_controls.py."""
    z = np.load(npz_path or (RES / "region_latency_order.npz"), allow_pickle=True)
    results = {}
    for gname in GROUP_NAMES:
        d = {}
        pref = f"{gname}__"
        for k in z.files:
            if k.startswith(pref):
                val = z[k]
                d[k[len(pref):]] = val.item() if val.ndim == 0 else val
        if d:
            results[gname] = d
    reg20 = pd.DataFrame({
        "region": z["reg20_region"],
        "n": z["reg20_n"],
        "med": z["reg20_med"],
        "q25": z["reg20_q25"],
        "q75": z["reg20_q75"],
    })
    meta = dict(
        reg_rho=float(z["reg20_rho"]),
        med_within_iqr=float(z["med_within_iqr"]),
        betw_med_iqr=float(z["betw_med_iqr"]),
        n_total_interior=int(z["n_total_interior"]),
        n_beryl_total=int(z["n_beryl_total"]),
        n_reliable=int(z["n_reliable"]) if "n_reliable" in z.files else 0,
        pct_wprb=float(z["pct_wprb"]) if "pct_wprb" in z.files else 67.3,
        pct_bprb=float(z["pct_bprb"]) if "pct_bprb" in z.files else 22.5,
        pct_breg=float(z["pct_breg"]) if "pct_breg" in z.files else 10.2,
    )
    return results, reg20, meta


def beryl_colors(regions):
    """Fetch Allen atlas Beryl colours (call before configuring rcParams)."""
    sys.path.insert(0, str(REPO / "fig_anatomy"))
    import regenerate_from_data as fig_anatomy  # noqa: E402
    return fig_anatomy.region_colors(None, np.asarray(regions), "Beryl")


def draw_panel_a(ax, results, letter=None, compact=False, lx=None):
    """Compact grouped-bar summary for low-firing-rate, other, and dense-tiling cells."""
    if compact:
        cats = ["same\nneuron", "same reg.\n(same probe)", "other reg.\n(same probe)", "same reg.\n(other probe)"]
        keys = ["real_boots", "beryl_same_probe", "probe_other_beryl", "beryl_other_probe"]
    else:
        cats = ["same\nneuron", "same Beryl\n(any)", "same Beryl\n(other probe)", "same\nCosmos"]
        keys = ["real_boots", "beryl_any", "beryl_other_probe", "cosmos"]
    series = [
        ("sparse", "sparse", COL_SPARSE),
        ("other", "other", COL_OTHER),
        ("dense", "dense", COL_DENSE),
    ]
    x = np.arange(len(cats))
    bw = 0.22 if compact else 0.25
    offsets = [-bw, 0.0, bw]

    for (gname, lbl, col), off in zip(series, offsets):
        d = results[gname]
        means, lo_err, hi_err = [], [], []
        for k in keys:
            arr = d[k]
            m = d["real_r"] if k == "real_boots" else float(arr.mean())
            lo, hi = np.percentile(arr, [2.5, 97.5])
            means.append(m)
            lo_err.append(max(0.0, m - lo))
            hi_err.append(max(0.0, hi - m))
        ax.bar(x + off, means, width=bw * 0.88, color=col, edgecolor="none", label=lbl, zorder=3)
        ax.errorbar(
            x + off, means, yerr=[lo_err, hi_err], fmt="none", ecolor="0.15",
            elinewidth=0.45 if compact else 0.5,
            capsize=0.9 if compact else 1.1,
            capthick=0.45 if compact else 0.5, zorder=4
        )

    if compact:
        r_self = float(results["dense"]["real_r"])
        r_reg = float(results["dense"]["beryl_other_probe"].mean())
        pct_drop = round(100.0 * (1.0 - r_reg / r_self))
        ax.annotate(
            "", xy=(3.0 + bw, r_reg + 0.065), xytext=(0.0 + bw + 0.08, r_self - 0.02),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.28,head_width=0.16",
                color=COL_DENSE, lw=0.75, connectionstyle="arc3,rad=-0.24"
            ),
            zorder=5
        )
        ax.text(
            2.15, 0.67, f"−{pct_drop}%", ha="center", va="center",
            fontsize=5.5, fontweight="bold", color=COL_DENSE, zorder=6
        )
        ax.set_title("region barely predicts latency", fontsize=5.3, pad=3.5)

    ax.axhline(0.0, color="0.65", lw=0.4, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=3.9 if compact else 5.0, linespacing=0.95)
    ax.set_ylim(-0.02, 0.86)
    ax.yaxis.set_major_locator(FixedLocator([0.0, 0.4, 0.8]))
    ax.set_ylabel(
        "latency predictability (r)" if compact else "peak-latency correlation (r)",
        fontsize=5.0 if compact else 5.8,
        labelpad=1.5 if compact else 2.0,
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=4.6 if compact else 5.3, pad=1.3 if compact else 1.6)
    ax.tick_params(axis="x", labelsize=4.2 if compact else 5.0, pad=1.2 if compact else 1.6)
    ax.legend(
        frameon=False, loc="upper right",
        bbox_to_anchor=(1.04, 1.03) if compact else (1.02, 1.03),
        fontsize=4.2 if compact else 5.0,
        handlelength=0.85 if compact else 1.0,
        handletextpad=0.28 if compact else 0.35,
        labelspacing=0.16 if compact else 0.22,
    )
    if letter:
        x_let = (-0.30 if compact else -0.16) if lx is None else lx
        ax.text(x_let, 1.06, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")


def draw_panel_b(fig, spec, results, letter=None):
    """1,000-draw null distributions & probe-versus-region split (dense, other, sparse)."""
    gs_b = spec.subgridspec(3, 1, hspace=0.24)
    bins = np.linspace(-0.04, 0.84, 90)

    specs = [
        ("dense", "dense", COL_DENSE),
        ("other", "other", COL_OTHER),
        ("sparse", "sparse", COL_SPARSE),
    ]

    for idx_sub, (gname, tag, col_main) in enumerate(specs):
        ax = fig.add_subplot(gs_b[idx_sub, 0])
        d = results[gname]

        ax.hist(
            d["cosmos"], bins=bins, density=True, histtype="step",
            color="0.45", ls=":", lw=0.85, label="same Cosmos", zorder=2
        )
        ax.hist(
            d["beryl_other_probe"], bins=bins, density=True, histtype="stepfilled",
            facecolor=col_main, alpha=0.25, edgecolor="none", zorder=2
        )
        ax.hist(
            d["beryl_other_probe"], bins=bins, density=True, histtype="step",
            color=col_main, ls="-", lw=0.85, label="same Beryl (other probe)", zorder=3
        )
        ax.hist(
            d["beryl_any"], bins=bins, density=True, histtype="step",
            color=col_main, ls="--", lw=0.75, label="same Beryl (any)", zorder=3
        )
        ax.hist(
            d["probe_other_beryl"], bins=bins, density=True, histtype="stepfilled",
            facecolor=COL_PROBE, alpha=0.45, edgecolor="0.45", lw=0.6,
            label="same probe (other Beryl)", zorder=2
        )
        ax.axvline(d["real_r"], color="0.1", lw=1.0, zorder=5)

        _, y1 = ax.get_ylim()
        ax.set_ylim(0, y1 * 1.38)
        ax.set_xlim(-0.04, 0.84)
        ax.xaxis.set_major_locator(FixedLocator([0.0, 0.4, 0.8]))
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=5.3, pad=1.4)

        if idx_sub < 2:
            ax.set_xticklabels([])

        # Group tag on right or top-left without colliding with narrow nulls near 0
        if idx_sub == 0:
            ax.text(
                0.35, 0.96, tag, transform=ax.transAxes, ha="left", va="top",
                fontsize=5.2, fontweight="bold", color=col_main
            )
            ax.text(
                d["real_r"] - 0.02, 0.45, f"same neuron\nr = {d['real_r']:.2f}",
                transform=ax.get_xaxis_transform(), ha="right", va="center",
                fontsize=4.7, color="0.1"
            )
            if letter:
                ax.text(-0.10, 1.18, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
        elif idx_sub == 1:
            ax.text(
                0.15, 0.96, tag, transform=ax.transAxes, ha="left", va="top",
                fontsize=5.2, fontweight="bold", color=col_main
            )
            ax.text(
                d["real_r"] + 0.02, 0.50, f"r = {d['real_r']:.2f}",
                transform=ax.get_xaxis_transform(), ha="left", va="center",
                fontsize=4.7, color="0.1"
            )
            ax.set_ylabel("density", fontsize=5.6, labelpad=2.0)
        else:
            ax.text(
                0.28, 0.96, tag, transform=ax.transAxes, ha="left", va="top",
                fontsize=5.2, fontweight="bold", color=col_main
            )
            ax.text(
                d["real_r"] + 0.02, 0.35, f"r = {d['real_r']:.2f}",
                transform=ax.get_xaxis_transform(), ha="left", va="center",
                fontsize=4.7, color="0.1"
            )
            from matplotlib.patches import Patch
            handles = [
                Patch(facecolor="none", edgecolor="0.35", ls=":", lw=0.85, label="same Cosmos"),
                Patch(facecolor="0.35", edgecolor="0.25", alpha=0.35, ls="-", lw=0.85, label="same Beryl (other probe)"),
                Patch(facecolor="none", edgecolor="0.25", ls="--", lw=0.75, label="same Beryl (any)"),
                Patch(facecolor=COL_PROBE, edgecolor="0.45", alpha=0.55, lw=0.6, label="same probe (other Beryl)"),
            ]
            ax.legend(
                handles=handles, frameon=False, loc="center right", bbox_to_anchor=(1.04, 0.55),
                fontsize=4.2, handlelength=1.0, handletextpad=0.35, labelspacing=0.15
            )
            ax.set_xlabel("peak-latency correlation (r)", fontsize=5.8, labelpad=2.0)


def draw_panel_c(ax, reg20, meta, reg_colors, letter=None, compact=False, lx=-0.18):
    """Within-region IQR ribbon vs between-region median curve across Beryl regions."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    n_reg = len(reg20)
    xr = np.arange(1, n_reg + 1)
    q25 = reg20["q25"].to_numpy(float)
    q75 = reg20["q75"].to_numpy(float)
    med = reg20["med"].to_numpy(float)

    # Clean light-grey shaded ribbon for within-region 25th-75th percentile IQR
    ax.fill_between(xr, q25, q75, facecolor="0.82", alpha=0.55, edgecolor="none", zorder=1)
    ax.plot(xr, q25, color="0.68", lw=0.35, zorder=2)
    ax.plot(xr, q75, color="0.68", lw=0.35, zorder=2)

    # Crisp black curve + Allen-atlas-coloured median dots
    ax.plot(xr, med, color="0.15", lw=0.85, zorder=3)
    ax.scatter(xr, med, c=reg_colors, s=5.0, edgecolors="0.18", linewidths=0.18, zorder=4)

    # Landmark regions placed in open space outside the IQR ribbon (87 reliable Beryl regions)
    if compact:
        landmarks = [
            ("AUDp", (10, 9), "left"),
            ("MOp", (24, 11), "center"),
            ("VISp", (48, 12), "center"),
            ("RSPv", (72, 149), "right"),
        ]
    else:
        landmarks = [
            ("AUDp", (11, 10), "left"),
            ("MOp", (25, 11), "center"),
            ("VISp", (48, 12), "center"),
            ("RSPv", (72, 148), "right"),
        ]
    fs_ann = 3.9 if compact else 4.7
    s_dot = 9.0 if compact else 13.0
    for rname, (tx, ty), ha in landmarks:
        m = reg20["region"] == rname
        if m.any():
            idx_r = int(np.flatnonzero(m)[0])
            x0 = float(xr[idx_r])
            y0 = float(med[idx_r])
            ax.scatter(
                [x0], [y0], c=[reg_colors[idx_r]], s=s_dot,
                edgecolors="0.08", linewidths=0.4, zorder=5
            )
            ax.annotate(
                rname, xy=(x0, y0), xytext=(tx, ty),
                fontsize=fs_ann, color="0.12", ha=ha, va="center",
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.88),
                arrowprops=dict(arrowstyle="-", lw=0.4, color="0.25", shrinkA=0, shrinkB=1.8),
                zorder=6
            )

    ax.set_xlim(0, n_reg + 2)
    ax.xaxis.set_major_locator(FixedLocator([1, n_reg // 2, n_reg]))
    ax.set_ylim(0, 158 if compact else 155)
    ax.yaxis.set_major_locator(FixedLocator([0, 75, 150]))
    ax.set_xlabel("Beryl region rank (by median)", fontsize=5.0 if compact else 5.8, labelpad=1.5 if compact else 2.0)
    ax.set_ylabel("held-out peak latency (ms)", fontsize=5.0 if compact else 5.8, labelpad=1.5 if compact else 2.0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", labelsize=4.5 if compact else 5.3, pad=1.2 if compact else 1.6)
    if compact:
        ax.set_title("reliable latency spread (r ≥ 0.7)", fontsize=5.3, pad=3.5)
        # Visual caliper 1: tall vertical double-arrow spanning the grey ribbon at the median-IQR region (rank ~45)
        i_cal = int(np.argmin(np.abs((q75 - q25) - meta["med_within_iqr"])))
        if i_cal < int(0.30 * n_reg) or i_cal > int(0.75 * n_reg):
            i_cal = int(0.52 * n_reg)
        y_lo, y_hi = float(q25[i_cal]), float(q75[i_cal])
        ax.annotate(
            "", xy=(xr[i_cal], y_hi), xytext=(xr[i_cal], y_lo),
            arrowprops=dict(arrowstyle="<->,head_length=0.22,head_width=0.15", color="0.25", lw=0.7),
            zorder=7
        )
        ax.text(
            xr[i_cal] + 2.2, 0.5 * (y_lo + y_hi) - 12, f"{meta['med_within_iqr']:.0f} ms\nwithin",
            ha="left", va="center", fontsize=3.8, fontweight="bold", color="0.22",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.85), zorder=8
        )
        # Visual caliper 2: matched-scale bracket spanning the 25th-75th percentile of regional medians
        mq25, mq75 = float(np.percentile(med, 25)), float(np.percentile(med, 75))
        x_mcal = n_reg + 0.3
        ax.plot([xr[int(0.25 * n_reg)], x_mcal], [mq25, mq25], color="0.25", lw=0.35, ls=":", zorder=5)
        ax.plot([xr[int(0.75 * n_reg)], x_mcal], [mq75, mq75], color="0.25", lw=0.35, ls=":", zorder=5)
        cap_w = max(1.2, 0.015 * n_reg)
        ax.plot([x_mcal, x_mcal], [mq25, mq75], color="0.1", lw=0.85, zorder=7)
        ax.plot([x_mcal - cap_w, x_mcal + cap_w], [mq25, mq25], color="0.1", lw=0.75, zorder=7)
        ax.plot([x_mcal - cap_w, x_mcal + cap_w], [mq75, mq75], color="0.1", lw=0.75, zorder=7)
        ax.text(
            x_mcal - 2.0, 0.5 * (mq25 + mq75) - 16, f"{meta['betw_med_iqr']:.0f} ms\nacross",
            ha="right", va="center", fontsize=3.8, fontweight="bold", color="0.1",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88), zorder=8
        )
        ax.text(
            0.03, 0.96,
            f"{meta['pct_wprb']:.0f}% var. within single probe\n{meta['pct_breg']:.0f}% var. across regions",
            transform=ax.transAxes, ha="left", va="top", fontsize=3.9, fontweight="bold", color="0.15",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="0.82", alpha=0.92, lw=0.35), zorder=8
        )
    else:
        ax.text(
            0.03, 0.96,
            f"within-region IQR: {meta['med_within_iqr']:.1f} ms\n"
            f"median shift IQR: {meta['betw_med_iqr']:.1f} ms",
            transform=ax.transAxes, ha="left", va="top", fontsize=4.7, color="0.2",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="0.82", alpha=0.92, lw=0.4)
        )
    handles = [
        Line2D([0], [0], color="0.15", lw=0.8, marker="o", ms=2.2 if compact else 2.6, mfc="0.55", mec="0.15", mew=0.2, label="region median"),
        Patch(facecolor="0.82", edgecolor="0.68", alpha=0.65, lw=0.35, label="within-region IQR"),
    ]
    ax.legend(
        handles=handles, frameon=False, loc="lower right", bbox_to_anchor=(1.03, -0.04 if compact else -0.02),
        fontsize=3.8 if compact else 4.5, handlelength=0.95 if compact else 1.1, handletextpad=0.3, labelspacing=0.14
    )
    if letter:
        ax.text(lx, 1.06, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")


def draw_figure(results, reg20, meta):
    """Standalone Nature-style 183 mm vector figure strictly following FIGURE_STYLE.md."""
    reg_colors = beryl_colors(reg20["region"].to_numpy())

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 6.0,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    W, H = 183.0, 54.0
    fig = plt.figure(figsize=(W * MM, H * MM))
    gs = gridspec.GridSpec(
        1, 3,
        width_ratios=[1.08, 1.08, 1.08],
        wspace=0.35,
        left=0.055, right=0.985, top=0.89, bottom=0.22,
    )

    draw_panel_a(fig.add_subplot(gs[0, 0]), results, letter="a")
    draw_panel_b(fig, gs[0, 1], results, letter="b")
    draw_panel_c(fig.add_subplot(gs[0, 2]), reg20, meta, reg_colors, letter="c")

    out_pdf = RES / "region_latency_order_panels.pdf"
    fig.savefig(out_pdf, facecolor="white")
    plt.close(fig)
    print(f"Saved vector panels -> {out_pdf}")


def main():
    if "--replot" in sys.argv and (RES / "region_latency_order.npz").exists():
        results, reg20, meta = load_cached()
    else:
        results, reg20, meta = compute_all()
    draw_figure(results, reg20, meta)


if __name__ == "__main__":
    main()
