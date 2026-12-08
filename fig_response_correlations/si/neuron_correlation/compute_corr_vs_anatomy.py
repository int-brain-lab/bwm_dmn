#!/usr/bin/env python3
"""Compute exact cross-validated pairwise correlation |r| by anatomical relationship
(same probe; diff probe same Beryl region; diff probe same Cosmos division; diff Cosmos division),
by 3D distance, and anatomical distribution of top-5 cross-probe functional nearest neighbors.

Output: results/corr_vs_anatomy.npz
"""
import os
import time
from pathlib import Path

import numpy as np
import torch
from iblatlas.regions import BrainRegions

HERE = Path(__file__).resolve().parent
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def unit_rows(X):
    Xc = X - X.mean(1, keepdims=True)
    n = np.linalg.norm(Xc, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (Xc / n).astype(np.float32)


def main():
    t0 = time.time()
    DATA = Path(os.environ.get("DMN_DATA", Path.home() / "dmn"))
    f = np.load(DATA / "concat_cvTrue.npy", allow_pickle=True).flat[0]

    Xo = np.asarray(f["concat_z_train"], dtype=np.float32)
    Xe = np.asarray(f["concat_z"], dtype=np.float32)
    xyz = np.asarray(f["xyz"], dtype=np.float32)
    ids = np.asarray(f["ids"], dtype=np.int64)
    pids = np.asarray(f["pid"])
    N = Xo.shape[0]

    br = BrainRegions()
    beryl_ids = br.remap(ids, source_map="Allen", target_map="Beryl")
    cosmos_ids = br.remap(ids, source_map="Allen", target_map="Cosmos")
    beryl_acr = br.id2acronym(beryl_ids)
    cosmos_acr = br.id2acronym(cosmos_ids)
    valid = (~np.isin(beryl_acr, ["void", "root"])) & (~np.isin(cosmos_acr, ["void", "root"]))

    _, pid_code = np.unique(pids, return_inverse=True)
    _, beryl_code = np.unique(beryl_ids, return_inverse=True)
    _, cosmos_code = np.unique(cosmos_ids, return_inverse=True)

    xyz_mm = xyz * 1e3 if np.ptp(xyz, axis=0).max() < 0.05 else xyz
    xyz_uni = xyz_mm.copy()
    xyz_uni[:, 0] = np.abs(xyz_uni[:, 0])

    Zo = torch.from_numpy(unit_rows(Xo)).to(DEV)
    Ze = torch.from_numpy(unit_rows(Xe)).to(DEV)
    xyz_t = torch.from_numpy(xyz_mm).to(DEV)
    xyz_u_t = torch.from_numpy(xyz_uni).to(DEV)
    pid_t = torch.from_numpy(pid_code).to(DEV)
    beryl_t = torch.from_numpy(beryl_code).to(DEV)
    cosmos_t = torch.from_numpy(cosmos_code).to(DEV)
    valid_t = torch.from_numpy(valid).to(DEV)

    cat_names = np.array([
        "same_probe",
        "diff_probe_same_beryl",
        "diff_probe_same_cosmos",
        "diff_probe_diff_cosmos",
    ])
    cat_cnt = np.zeros(4, dtype=np.int64)
    cat_sum_absr = np.zeros(4, dtype=np.float64)
    cat_sum_r = np.zeros(4, dtype=np.float64)
    cat_sum_r2 = np.zeros(4, dtype=np.float64)

    dbins = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 20.0], dtype=np.float32)
    nb = len(dbins) - 1
    dbins_t = torch.from_numpy(dbins).to(DEV)
    du_cnt = np.zeros(nb, dtype=np.int64)
    du_absr = np.zeros(nb, dtype=np.float64)

    nn_same_beryl = 0
    nn_same_cosmos = 0
    nn_total = 0
    nn_dist_raw = []
    nn_dist_uni = []
    nn_r_vals = []

    BS = 1024
    for i0 in range(0, N, BS):
        i1 = min(N, i0 + BS)
        R = 0.5 * (Zo[i0:i1] @ Ze.T + Ze[i0:i1] @ Zo.T)
        same_p = pid_t[i0:i1, None] == pid_t[None, :]
        same_b = beryl_t[i0:i1, None] == beryl_t[None, :]
        same_c = cosmos_t[i0:i1, None] == cosmos_t[None, :]
        v_pair = valid_t[i0:i1, None] & valid_t[None, :]

        rows = torch.arange(i0, i1, device=DEV)[:, None]
        cols = torch.arange(N, device=DEV)[None, :]
        ut = (cols > rows) & v_pair
        absR = R.abs()

        masks = [
            ut & same_p,
            ut & (~same_p) & same_b,
            ut & (~same_p) & (~same_b) & same_c,
            ut & (~same_p) & (~same_c),
        ]
        for k, m in enumerate(masks):
            c = int(m.sum().item())
            if c > 0:
                vals = R[m]
                cat_cnt[k] += c
                cat_sum_absr[k] += absR[m].double().sum().item()
                cat_sum_r[k] += vals.double().sum().item()
                cat_sum_r2[k] += (vals.double() ** 2).sum().item()

        dp = ut & (~same_p)
        D_raw = torch.cdist(xyz_t[i0:i1], xyz_t)
        D_uni = torch.cdist(xyz_u_t[i0:i1], xyz_u_t)
        for b in range(nb):
            mbu = dp & (D_uni >= dbins_t[b]) & (D_uni < dbins_t[b + 1])
            cu = int(mbu.sum().item())
            if cu > 0:
                du_cnt[b] += cu
                du_absr[b] += absR[mbu].double().sum().item()

        R_nn = R.clone()
        R_nn[same_p] = -1e9
        R_nn[:, ~valid_t] = -1e9
        top_v, top_idx = torch.topk(R_nn, k=5, dim=1)
        v_row = valid_t[i0:i1]
        if v_row.any():
            ti = top_idx[v_row]
            tv = top_v[v_row]
            b_src = beryl_t[i0:i1][v_row][:, None]
            c_src = cosmos_t[i0:i1][v_row][:, None]
            nn_same_beryl += int((b_src == beryl_t[ti]).sum().item())
            nn_same_cosmos += int((c_src == cosmos_t[ti]).sum().item())
            nn_total += int(ti.numel())
            row_idx_local = torch.arange(i1 - i0, device=DEV)[v_row][:, None].expand_as(ti)
            nn_dist_raw.append(D_raw[row_idx_local, ti].cpu().numpy())
            nn_dist_uni.append(D_uni[row_idx_local, ti].cpu().numpy())
            nn_r_vals.append(tv.cpu().numpy())

    nn_dist_raw = np.concatenate(nn_dist_raw).ravel()
    nn_dist_uni = np.concatenate(nn_dist_uni).ravel()
    nn_r_vals = np.concatenate(nn_r_vals).ravel()

    rng = np.random.default_rng(0)
    vi = np.where(valid)[0]
    s1 = rng.choice(vi, 500000)
    s2 = rng.choice(vi, 500000)
    m = pid_code[s1] != pid_code[s2]
    rand_raw_med = float(np.median(np.linalg.norm(xyz_mm[s1[m]] - xyz_mm[s2[m]], axis=1)))
    rand_uni_med = float(np.median(np.linalg.norm(xyz_uni[s1[m]] - xyz_uni[s2[m]], axis=1)))

    tot_dp = cat_cnt[1] + cat_cnt[2] + cat_cnt[3]
    out = HERE / "results" / "corr_vs_anatomy.npz"
    np.savez(
        out,
        cat_names=cat_names,
        cat_cnt=cat_cnt,
        cat_mean_absr=cat_sum_absr / cat_cnt,
        cat_rms_r=np.sqrt(cat_sum_r2 / cat_cnt),
        cat_mean_r=cat_sum_r / cat_cnt,
        dbins=dbins,
        du_cnt=du_cnt,
        du_mean_absr=du_absr / np.maximum(du_cnt, 1),
        n_valid=int(valid.sum()),
        n_beryl=int(len(np.unique(beryl_ids[valid]))),
        n_cosmos=int(len(np.unique(cosmos_ids[valid]))),
        n_pids=int(len(np.unique(pids))),
        nn_median_r=float(np.median(nn_r_vals)),
        nn_frac_same_beryl=float(nn_same_beryl / nn_total),
        nn_frac_same_cosmos=float(nn_same_cosmos / nn_total),
        chance_same_beryl=float(cat_cnt[1] / tot_dp),
        chance_same_cosmos=float((cat_cnt[1] + cat_cnt[2]) / tot_dp),
        nn_dist_raw_med=float(np.median(nn_dist_raw)),
        nn_dist_uni_med=float(np.median(nn_dist_uni)),
        rand_dist_raw_med=rand_raw_med,
        rand_dist_uni_med=rand_uni_med,
    )
    print(f"Saved {out} in {time.time()-t0:.1f}s")
    print("mean |r|:", np.round(cat_sum_absr / cat_cnt, 4))


if __name__ == "__main__":
    main()
