#!/usr/bin/env python3
"""Generate a joint odd/even covariance-matched Gaussian synthetic population (54,569 neurons)
and apply the exact same 100-cluster k-means ordering + cross-validated cluster-mean correlation
pipeline as Fig. 4a (kmeans_order.py + compute_cluster_means.py), plus save compact even-trial
feature-vector rasters for real and Gaussian populations in their respective k-means orders.

Output: results/gauss_cov_matched.npz
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kmeans_order  # noqa: E402
from compute_xcorr import unit_rows  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
K = 100
SEED = 0
ROW_BLOCK = 20  # 54569 // 20 = 2728 rows -> ultra-clean raster for a 35mm-wide panel


def _unit(X):
    X = X - X.mean(1, keepdims=True)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1
    return X / n


def cluster_corr_matrix(Zo, Ze, L, K=100):
    o = torch.as_tensor(Zo, dtype=torch.float64, device=DEV)
    e = torch.as_tensor(Ze, dtype=torch.float64, device=DEV)
    lab = torch.as_tensor(L, device=DEV)
    n = torch.bincount(lab, minlength=K).double()
    so = torch.zeros(K, o.shape[1], dtype=torch.float64, device=DEV).index_add_(0, lab, o)
    se = torch.zeros_like(so).index_add_(0, lab, e)
    tot = 0.5 * (so @ se.T + se @ so.T)
    diag = torch.zeros(K, dtype=torch.float64, device=DEV).index_add_(0, lab, (o * e).sum(1))
    npair = torch.outer(n, n)
    tot.diagonal().sub_(diag)
    npair.diagonal().sub_(n)
    return (tot / npair).cpu().numpy(), n.cpu().numpy()


def downsample_raster(X_ordered, block=ROW_BLOCK):
    n = (X_ordered.shape[0] // block) * block
    return X_ordered[:n].reshape(-1, block, X_ordered.shape[1]).mean(axis=1).astype(np.float32)


def main():
    t0 = time.time()
    f = np.load(Path(os.environ.get("DMN_DATA", Path.home() / "dmn")) / "concat_cvTrue.npy",
                allow_pickle=True).flat[0]
    Xo = np.asarray(f["concat_z_train"], dtype=np.float32)
    Xe = np.asarray(f["concat_z"], dtype=np.float32)
    N, T = Xo.shape
    print(f"Loaded {N} x {T} odd/even z-scored stacks ({time.time()-t0:.1f}s)", flush=True)

    # 1. Sample exact joint (odd, even) covariance-matched Gaussian on GPU
    Z = torch.from_numpy(np.concatenate([Xo, Xe], axis=1)).to(DEV, dtype=torch.float64)  # (N, 2T)
    mu = Z.mean(dim=0, keepdim=True)
    Zc = Z - mu
    cov = (Zc.T @ Zc) / (N - 1)
    evals, evecs = torch.linalg.eigh(cov)
    evals = torch.clamp(evals, min=0.0)
    gen = torch.Generator(device=DEV).manual_seed(SEED)
    G = torch.randn((N, 2 * T), generator=gen, device=DEV, dtype=torch.float64)
    Zs = mu + (G * torch.sqrt(evals).unsqueeze(0)) @ evecs.T
    So = Zs[:, :T].cpu().numpy().astype(np.float32)
    Se = Zs[:, T:].cpu().numpy().astype(np.float32)
    del Z, Zc, cov, evals, evecs, G, Zs
    torch.cuda.empty_cache()

    # Row z-score synthetic halves (just like real concat_z_train / concat_z)
    So = (So - So.mean(1, keepdims=True)) / (So.std(1, keepdims=True) + 1e-6)
    Se = (Se - Se.mean(1, keepdims=True)) / (Se.std(1, keepdims=True) + 1e-6)
    print(f"Sampled joint odd/even Gaussian ({time.time()-t0:.1f}s)", flush=True)

    # Check mean pairwise |r| & odd/even reliability match
    Zo_r, _ = unit_rows(Xo); Ze_r, _ = unit_rows(Xe)
    Zo_s, _ = unit_rows(So); Ze_s, _ = unit_rows(Se)
    rel_r = np.median((Zo_r * Ze_r).sum(1))
    rel_s = np.median((Zo_s * Ze_s).sum(1))
    # Sample 4000 pairs for mean |r| check
    rng = np.random.default_rng(0)
    idx_chk = rng.choice(N, 3000, replace=False)
    Cr = 0.5 * (Zo_r[idx_chk] @ Ze_r[idx_chk].T + Ze_r[idx_chk] @ Zo_r[idx_chk].T)
    Cs = 0.5 * (Zo_s[idx_chk] @ Ze_s[idx_chk].T + Ze_s[idx_chk] @ Zo_s[idx_chk].T)
    off = ~np.eye(len(idx_chk), dtype=bool)
    print(f"Real  odd/even rel med={rel_r:.3f}, mean|r|={np.abs(Cr[off]).mean():.4f}")
    print(f"Gauss odd/even rel med={rel_s:.3f}, mean|r|={np.abs(Cs[off]).mean():.4f}", flush=True)

    # 2. Fit KMeans(100) on So (exact same procedure as kmeans_order.py)
    # Run MiniBatch/KMeans on GPU or sklearn KMeans(100, random_state=0) — exact sklearn matches Panel a!
    km = KMeans(n_clusters=K, random_state=0, n_init=10).fit(So.astype(np.float64))
    lab0 = km.labels_.astype(int)
    cen = np.stack([So[lab0 == k].mean(0) for k in range(K)])
    d = pdist(cen, metric="correlation")
    Z_link = optimal_leaf_ordering(linkage(d, method="average"), d)
    leaf = leaves_list(Z_link)

    # Match global orientation to Panel a (real centroids: cluster 15 = pre-stim, cluster 88 = move/fb)
    real_ord, real_lab = kmeans_order.get_order(f)
    real_cen = np.load(HERE / "results" / "kmeans100_order.npz")["centroids"]
    # Compare correlation of ordered centroids with real centroids along index 0..99
    c_fwd = cen[leaf]
    # Check whether late (feedback) activity sits at high cluster index as in Panel a
    lens = list(f["len"].values())
    fb_start = sum(lens[:-2])
    pre_end = sum(lens[:4])
    score_fwd = (c_fwd[-20:, fb_start:].mean() - c_fwd[:20, fb_start:].mean())
    if score_fwd < 0:
        leaf = leaf[::-1]
        print("Reversed Gaussian cluster leaf order to match Panel a orientation (pre-stim top, move/fb bottom)")

    new = np.empty(K, int)
    new[leaf] = np.arange(K)
    labels_s = new[lab0]
    cen_s = cen[leaf]
    U_s, Cu_s = _unit(So), _unit(cen_s)
    order_s = []
    for k in range(K):
        idx = np.flatnonzero(labels_s == k)
        nxt = U_s[idx] @ Cu_s[min(k + 1, K - 1)] if k < K - 1 else np.zeros(idx.size)
        prv = U_s[idx] @ Cu_s[max(k - 1, 0)] if k > 0 else np.zeros(idx.size)
        order_s.append(idx[np.argsort(nxt - prv, kind="stable")])
    order_s = np.concatenate(order_s)
    L_s = labels_s[order_s]
    cut_s = np.r_[0, np.flatnonzero(np.diff(L_s)) + 1, L_s.size]

    # Exact cross-validated cluster-mean correlation matrix for Gaussian
    M_s, counts_s = cluster_corr_matrix(Zo_s[order_s], Ze_s[order_s], L_s, K=K)
    print(f"Gauss {K} clusters; mean r range [{M_s.min():.3f}, {M_s.max():.3f}]; "
          f"diag median {np.median(np.diag(M_s)):.3f}; size range {int(counts_s.min())}-{int(counts_s.max())}", flush=True)

    # Save downsampled even-trial rasters in their respective 100-cluster k-means orders
    raster_real_even = downsample_raster(Xe[real_ord], ROW_BLOCK)
    raster_gauss_even = downsample_raster(Se[order_s], ROW_BLOCK)

    # Also save cluster bounds & segment lengths for clean panel c drawing
    L_r = real_lab[real_ord]
    cut_r = np.r_[0, np.flatnonzero(np.diff(L_r)) + 1, L_r.size]
    seg_names = list(f["len"].keys())
    seg_lens = np.array(list(f["len"].values()), dtype=int)

    out_path = HERE / "results" / "gauss_cov_matched.npz"
    np.savez(
        out_path,
        mean_gauss=M_s, counts_gauss=counts_s, cut_gauss=cut_s, labels_gauss=L_s,
        cut_real=cut_r, N=N,
        raster_real_even=raster_real_even,
        raster_gauss_even=raster_gauss_even,
        row_block=ROW_BLOCK,
        seg_names=np.array(seg_names),
        seg_lens=seg_lens,
        rel_real=rel_r, rel_gauss=rel_s,
        mean_abs_r_real=float(np.abs(Cr[off]).mean()),
        mean_abs_r_gauss=float(np.abs(Cs[off]).mean()),
    )
    print(f"Saved {out_path} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
