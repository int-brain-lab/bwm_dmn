# Sequence / temporal-tiling analyses (Figs. 5, S7, S8)

- `latency_tiling_groups.py`: canonical dense (clusters 21–28, 4,251 neurons) and sparse
  (25 clusters, 11,621 neurons) Rastermap cluster definitions on `concat_cvTrue.npy`.
- `seq_common.py`, `seq_rasters.py`: shared figure style and Rastermap display helpers.
- `ari_controls.py`: cross-validated odd vs. even time–time population correlations
  (Fig. S8g).
- `sparse_tornado.py`: bulk odd/even reliability distributions (Fig. S8f).
- `heldout/`: single-trial quarter-split held-out pipeline (Q0 + Q2 selection, untouched
  Q1 + Q3 measurement, SNR-free RT locking, Q1 × Q3 response width, rate-controlled Cosmos
  shares, and schematic caches; see `heldout/README.md`).
- `heldout_results/`: bundled compact summary outputs (~4.7 MB) from `heldout/`, allowing
  Figs. 5, S7 and S8 to rebuild directly from `concat_cvTrue.npy` without raw spikes.
