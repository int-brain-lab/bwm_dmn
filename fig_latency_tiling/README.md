# Fig. 5 (`make_latency_tiling.py`) and Figs. S7–S8 (`si/`)

Scripts reproducing the temporal-tiling main and supplementary figures:

- `make_latency_tiling.py` → `report/figures/latency_tiling.pdf` (**Fig. 5a–k**):
  odd/even cross-validated Rastermap (a, b), quarter-split filter & example pair (c),
  held-out Q1 + Q3 rasters (d), SNR-independent RT locking (e), late-peak Q1 × Q3
  response width & gap controls (f, g), passing Beryl region fraction pies (h),
  rate-controlled Cosmos division shares (i), 87-region reliable latency spread (j),
  and single-neuron latency predictability across probe/region partner nulls (k).
- `si/make_latency_tiling_controls.py` → `report/figures/latency_tiling_controls.pdf` (**Fig. S7a–h**):
  6-type held-out rasters, chance & 25 ms temporal-coverage controls, firing-rate controls
  for Cosmos shares, and per-type half-width gap breakdown.
- `si/make_latency_tiling_methods_anatomy.py` → `report/figures/latency_tiling_methods_anatomy.pdf` (**Fig. S8a–k**):
  quarter-split & spike-thinning schematics, bulk odd/even reliability, cross-validated
  time–time correlation, full-stack Beryl pies, anatomical hierarchy comparison (stimulus
  and movement), and full partner-null distributions.
- `si/region_latency_order.py` → computes and caches `region_latency_order.npz` (Fig. 5j–k, Fig. S8k).

All three figure scripts read the bundled compact outputs in `../sequence_analysis/heldout_results/`
plus `$DMN_DATA/concat_cvTrue.npy`.
