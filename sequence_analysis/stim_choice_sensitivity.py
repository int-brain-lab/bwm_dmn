#!/usr/bin/env python3
"""Compute per-Rastermap-cluster stimulus-side and choice sensitivity using
Ari's population excess-distance method (prior-mech-analysis/scripts/fig45_sensitivity.py),
applied across all 515 BWM insertions in ~/dmn/concat/*.npy + bwm_tables/trials.pqt.

Analyses (12.5 ms overlapping bins, 2 ms stride -> 6 sub-bins/bin; NRAND = 2000):
  S_stim       stimOn [0, 80] ms (42 bins)   stim L vs R    strata: act-kernel block (2 pairs)
  S_stim_cb    stimOn [0, 150] ms (72 bins)  stim L vs R    strata: choice x act block (4 pairs)
  S_stim_cb80  stimOn [0, 80] ms (42 bins)   stim L vs R    strata: choice x act block (4 pairs)
  choice_stim  stimOn [0, 150] ms (72 bins)  choice L vs R  strata: stim x act block (4 pairs)
  choice_move  move  [-150, 0] ms (72 bins)  choice L vs R  strata: stim x act block (4 pairs)

Per pair and cluster:
  obs_sq  = sum_{active cells in cluster} (mean_A - mean_B)^2   (shape T)
  ctrl_sq = sum_{active cells in cluster} (mean_A_shuf - mean_B_shuf)^2  (shape NRAND, T)
Summed across all insertions where min(n_A, n_B) >= 5, then per pair normalized:
  d_k = sqrt(obs_sq / T_BIN / n_active_total)
  c_k = sqrt(ctrl_sq / T_BIN / n_active_total)
Averaged across pairs to yield (md, sc).
  p_mean      = mean([md.mean(), *sc.mean(1)] >= md.mean())
  q_bh        = Benjamini-Hochberg adjusted p_mean over the 100 clusters
  peak_excess = max_t (md(t) - sc.mean(0)(t))
  mean_excess = mean_t (md(t) - sc.mean(0)(t))

Saves results/stim_choice_sensitivity.npz and results/stim_choice_sensitivity.csv.
"""
from __future__ import annotations

import glob
import os
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from statsmodels.stats.multitest import multipletests

ROOT = Path(os.environ.get("DMN_DATA", Path.home() / "dmn"))
CONCAT_DIR = ROOT / "concat"
TRIALS_PQT = Path.home() / "Downloads/ONE/bwm_tables/trials.pqt"
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(exist_ok=True)

T_BIN = 0.0125
NRAND = 2000
MIN_TRIALS = 5
ALPHA_AK = 0.2
N_CLUSTERS = 100
SEED = 0

STIM_KEYS = ["block_change_s", "stimLbLcL", "stimLbRcL", "stimRbRcR", "stimRbLcR", "mistake_s"]
MOVE_KEYS = ["block_change_m", "sLbLchoiceL", "sLbRchoiceL", "sRbRchoiceR", "sRbLchoiceR", "mistake_m"]

ANALYSES = {
    "S_stim":      dict(align="stim", nbins=42, contrast="s", strata=("b",)),
    "S_stim_cb":   dict(align="stim", nbins=72, contrast="s", strata=("c", "b")),
    "choice_stim": dict(align="stim", nbins=72, contrast="c", strata=("s", "b")),
    "choice_move": dict(align="move", nbins=72, contrast="c", strata=("s", "b")),
}


def action_kernel_binary(actions: np.ndarray, alpha: float = ALPHA_AK) -> np.ndarray:
    """Ari's action-kernel prior over the full session choice sequence -> binary {0.8, 0.2}."""
    prior = 0.5
    priors = np.empty(len(actions), dtype=np.float64)
    priors[0] = prior
    for t in range(len(actions) - 1):
        a = actions[t]
        if np.isfinite(a) and a != 0.0:
            prior = alpha * float(a > 0) + (1.0 - alpha) * prior
        priors[t + 1] = prior
    return np.where(priors >= 0.5, 0.8, 0.2)


def gather_aligned_trials(d: dict, keys: list[str], ak_prior: np.ndarray):
    """Deduplicate trials across the 6 trial-type keys for one alignment, drop true pLeft == 0.5,
    and return (ws [N_tr, N_cells, 72], stim_L, choice_L, block_L) boolean vectors."""
    tname_to_i = {n: i for i, n in enumerate(d["trial_names"])}
    seen = {}
    ws_parts = []
    s_list, c_list, b_list = [], [], []
    for k in keys:
        if k not in tname_to_i:
            continue
        meta = d["trial_meta"][k]
        tidx = np.asarray(meta["trial_index"], dtype=np.int64)
        if tidx.size == 0:
            continue
        p_true = np.asarray(meta["block_probLeft"], dtype=np.float64)
        keep_rows = []
        for row_i, ti in enumerate(tidx):
            ti_int = int(ti)
            if ti_int in seen:
                continue
            if np.isclose(p_true[row_i], 0.5):
                seen[ti_int] = False
                continue
            seen[ti_int] = True
            keep_rows.append(row_i)
        if not keep_rows:
            continue
        kr = np.asarray(keep_rows, dtype=np.int64)
        w = np.asarray(d["ws"][tname_to_i[k]][kr], dtype=np.float32)
        ws_parts.append(w)
        # stim side: L if contrastLeft not NaN (equivalently stim_side == 'L')
        cL = np.asarray(meta["contrastLeft"], dtype=np.float64)[kr]
        cR = np.asarray(meta["contrastRight"], dtype=np.float64)[kr]
        ch = np.asarray(meta["choice"], dtype=np.float64)[kr]
        ak = ak_prior[tidx[kr]]
        s_list.append((~np.isnan(cL), ~np.isnan(cR)))
        c_list.append((ch == 1.0, ch == -1.0))
        b_list.append((ak == 0.8, ak == 0.2))
    if not ws_parts:
        return None, None
    ws = np.concatenate(ws_parts, axis=0)
    fm = {
        "s": {"L": np.concatenate([x[0] for x in s_list]), "R": np.concatenate([x[1] for x in s_list])},
        "c": {"L": np.concatenate([x[0] for x in c_list]), "R": np.concatenate([x[1] for x in c_list])},
        "b": {"L": np.concatenate([x[0] for x in b_list]), "R": np.concatenate([x[1] for x in b_list])},
    }
    return ws, fm


def pairs_of(spec: dict):
    out = []
    for vals in product("LR", repeat=len(spec["strata"])):
        st = dict(zip(spec["strata"], vals))
        key = "_".join(f"{k}{v}" for k, v in sorted(st.items()))
        out.append((key, st))
    return out


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    # Load Rastermap labels for all neurons from concat_cvTrue.npy
    cv = np.load(ROOT / "concat_cvTrue.npy", allow_pickle=True).flat[0]
    uu_to_rm = dict(zip(np.asarray(cv["uuids"]).tolist(), np.asarray(cv["rm_labels"], dtype=np.int32).tolist()))
    print(f"Loaded {len(uu_to_rm)} neurons across {N_CLUSTERS} RM clusters.", flush=True)

    # Precompute action-kernel binary priors per session from trials.pqt
    tpqt = pd.read_parquet(TRIALS_PQT, columns=["eid", "choice"])
    ak_by_eid = {}
    for eid, grp in tpqt.groupby("eid", sort=False):
        ak_by_eid[eid] = action_kernel_binary(grp["choice"].to_numpy(dtype=np.float64))
    print(f"Precomputed action-kernel priors for {len(ak_by_eid)} sessions.", flush=True)

    # Accumulators: acc[analysis][pair_key] = dict(n=(100,), dist=(100, T), ctrl=(100, NRAND, T))
    acc = {}
    for name, spec in ANALYSES.items():
        T = spec["nbins"]
        acc[name] = {}
        for pkey, _ in pairs_of(spec):
            acc[name][pkey] = {
                "n": np.zeros(N_CLUSTERS, dtype=np.int64),
                "dist": np.zeros((N_CLUSTERS, T), dtype=np.float64),
                "ctrl": np.zeros((N_CLUSTERS, NRAND, T), dtype=np.float64),
            }

    files = sorted(glob.glob(str(CONCAT_DIR / "*.npy")))
    rng = np.random.default_rng(SEED)
    torch_gen = torch.Generator(device=device)
    torch_gen.manual_seed(SEED)

    n_used = 0
    for fi, fpath in enumerate(files):
        eid = Path(fpath).stem.rsplit("_", 1)[0]
        if eid not in ak_by_eid:
            continue
        ak_prior = ak_by_eid[eid]
        d = np.load(fpath, allow_pickle=True).flat[0]
        uu = np.asarray(d["uuids"]).tolist()
        rm = np.array([uu_to_rm.get(u, -1) for u in uu], dtype=np.int32)
        valid_cell = rm >= 0
        if not valid_cell.any():
            continue
        n_used += 1
        rm_v = rm[valid_cell]
        uniq_c = np.unique(rm_v)
        # Cluster indicator matrix M_cl: (n_uniq_c, n_valid_cells)
        M_cl_np = (rm_v[None, :] == uniq_c[:, None]).astype(np.float32)

        ws_stim, fm_stim = gather_aligned_trials(d, STIM_KEYS, ak_prior)
        ws_move, fm_move = gather_aligned_trials(d, MOVE_KEYS, ak_prior)
        aligned = {"stim": (ws_stim, fm_stim), "move": (ws_move, fm_move)}

        for name, spec in ANALYSES.items():
            ws_full, fm = aligned[spec["align"]]
            if ws_full is None:
                continue
            T = spec["nbins"]
            ws_sub = ws_full[:, valid_cell, :T]  # (N_tr, N_v, T)
            M_cl_t = torch.from_numpy(M_cl_np).to(device)  # (U, N_v)

            for pkey, st in pairs_of(spec):
                base = np.ones(ws_sub.shape[0], dtype=bool)
                for sk, sv in st.items():
                    base &= fm[sk][sv]
                ma = base & fm[spec["contrast"]]["L"]
                mb = base & fm[spec["contrast"]]["R"]
                n0, n1 = int(ma.sum()), int(mb.sum())
                if min(n0, n1) < MIN_TRIALS:
                    continue

                A = ws_sub[ma]  # (n0, N_v, T)
                B = ws_sub[mb]  # (n1, N_v, T)
                active = (A.sum(axis=(0, 2)) + B.sum(axis=(0, 2))) > 0
                if not active.any():
                    continue
                act_idx = np.flatnonzero(active)
                M_act = M_cl_t[:, act_idx]  # (U, N_act)
                n_act_c = M_act.sum(dim=1).cpu().numpy().astype(np.int64)

                # Observed diff^2 summed by cluster
                A_t = torch.from_numpy(A[:, act_idx, :]).to(device)  # (n0, N_act, T)
                B_t = torch.from_numpy(B[:, act_idx, :]).to(device)  # (n1, N_act, T)
                diff = A_t.mean(dim=0) - B_t.mean(dim=0)  # (N_act, T)
                obs_c = (M_act @ (diff * diff)).cpu().numpy().astype(np.float64)  # (U, T)

                # Null shuffles: C = concat(A, B) reshaped to (n0+n1, N_act*T)
                ntot = n0 + n1
                C = torch.cat([A_t, B_t], dim=0).reshape(ntot, -1)  # (ntot, N_act*T)
                N_act = len(act_idx)
                ctrl_c = np.empty((len(uniq_c), NRAND, T), dtype=np.float64)
                chunk = 500
                for lo in range(0, NRAND, chunk):
                    k = min(chunk, NRAND - lo)
                    perm = torch.argsort(torch.rand((k, ntot), generator=torch_gen, device=device), dim=1)
                    W = torch.full((k, ntot), -1.0 / n1, dtype=torch.float32, device=device)
                    W.scatter_(1, perm[:, :n0], 1.0 / n0)
                    D = (W @ C).reshape(k, N_act, T)
                    D2 = D * D  # (k, N_act, T)
                    # Sum over active cells per cluster: einsum('un,knt->ukt', M_act, D2)
                    S = torch.einsum("un,knt->ukt", M_act, D2)
                    ctrl_c[:, lo:lo + k, :] = S.cpu().numpy()

                slot = acc[name][pkey]
                slot["n"][uniq_c] += n_act_c
                slot["dist"][uniq_c] += obs_c
                slot["ctrl"][uniq_c] += ctrl_c

        if (fi + 1) % 100 == 0 or fi + 1 == len(files):
            print(f"  processed {fi + 1}/{len(files)} insertions ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Compute traces, excess distances, p_mean, BH q over 100 clusters
    def summarize_analysis(acc_dict, nbins_slice=None):
        pkeys = sorted(acc_dict.keys())
        T = acc_dict[pkeys[0]]["dist"].shape[1] if nbins_slice is None else nbins_slice
        md_all = np.full((N_CLUSTERS, T), np.nan)
        sc_mean_all = np.full((N_CLUSTERS, T), np.nan)
        p_mean = np.full(N_CLUSTERS, np.nan)
        peak_excess = np.full(N_CLUSTERS, np.nan)
        mean_excess = np.full(N_CLUSTERS, np.nan)
        n_cells = np.zeros(N_CLUSTERS, dtype=np.int64)
        for c in range(N_CLUSTERS):
            ds, cs, ns = [], [], []
            for pk in pkeys:
                nc = acc_dict[pk]["n"][c]
                if nc <= 0:
                    continue
                d_k = np.sqrt(acc_dict[pk]["dist"][c, :T] / T_BIN / nc)
                c_k = np.sqrt(acc_dict[pk]["ctrl"][c, :, :T] / T_BIN / nc)
                ds.append(d_k)
                cs.append(c_k)
                ns.append(nc)
            if not ds:
                continue
            n_cells[c] = int(np.max(ns))
            md = np.mean(ds, axis=0)
            sc = np.mean(cs, axis=0)
            md_all[c] = md
            sc_mean_all[c] = sc.mean(axis=0)
            all_m = np.concatenate([[md.mean()], sc.mean(axis=1)])
            p_mean[c] = float(np.mean(all_m >= all_m[0]))
            ex = md - sc.mean(axis=0)
            peak_excess[c] = float(np.max(ex))
            mean_excess[c] = float(np.mean(ex))
        q_bh = np.full(N_CLUSTERS, np.nan)
        ok = ~np.isnan(p_mean)
        if ok.any():
            q_bh[ok] = multipletests(p_mean[ok], method="fdr_bh")[1]
        return dict(
            md=md_all, sc_mean=sc_mean_all, p_mean=p_mean, q_bh=q_bh,
            peak_excess=peak_excess, mean_excess=mean_excess, n_cells=n_cells,
        )

    res = {}
    for name in ANALYSES:
        res[name] = summarize_analysis(acc[name])
    res["S_stim_cb80"] = summarize_analysis(acc["S_stim_cb"], nbins_slice=42)

    # Also compute combined choice (max of choice_stim and choice_move, BH per window)
    rows = []
    for c in range(N_CLUSTERS):
        row = {"cluster": c}
        for name, r in res.items():
            row[f"{name}_p"] = r["p_mean"][c]
            row[f"{name}_q"] = r["q_bh"][c]
            row[f"{name}_peak_excess"] = r["peak_excess"][c]
            row[f"{name}_mean_excess"] = r["mean_excess"][c]
            row[f"{name}_n"] = r["n_cells"][c]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "stim_choice_sensitivity.csv", index=False)

    npz_payload = {"n_insertions": n_used, "nrand": NRAND}
    for name, r in res.items():
        for k, v in r.items():
            npz_payload[f"{name}__{k}"] = v
    np.savez_compressed(OUT_DIR / "stim_choice_sensitivity.npz", **npz_payload)

    print(f"\nDone in {time.perf_counter() - t0:.1f}s ({n_used} insertions). Summary (BH q <= 0.01):")
    for name in ["S_stim", "S_stim_cb", "S_stim_cb80", "choice_stim", "choice_move"]:
        sig = np.flatnonzero(res[name]["q_bh"] <= 0.01)
        mx = np.nanmax(np.where(res[name]["q_bh"] <= 0.01, res[name]["peak_excess"], np.nan))
        print(f"  {name:12s}: {len(sig):2d} sig clusters (max peak_excess={mx:.3f}): {sig.tolist()}")

    # Combined choice (sig if choice_stim OR choice_move q <= 0.01; peak = max of sig ones)
    cs_sig = res["choice_stim"]["q_bh"] <= 0.01
    cm_sig = res["choice_move"]["q_bh"] <= 0.01
    c_any = cs_sig | cm_sig
    c_peak = np.where(
        c_any,
        np.fmax(
            np.where(cs_sig, res["choice_stim"]["peak_excess"], np.nan),
            np.where(cm_sig, res["choice_move"]["peak_excess"], np.nan),
        ),
        np.nan,
    )
    print(f"  {'choice_any':12s}: {int(c_any.sum()):2d} sig clusters (max peak_excess={np.nanmax(c_peak):.3f}): {np.flatnonzero(c_any).tolist()}")


if __name__ == "__main__":
    main()
