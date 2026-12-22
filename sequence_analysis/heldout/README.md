# Quarter-split held-out temporal-tiling pipeline

These scripts recompute the single-trial quarter-split held-out analyses feeding
**Fig. 5c–i**, **Fig. S7a–h**, and **Fig. S8a–e** from raw IBL single-trial spikes.

Compact summary outputs (`~4.7 MB`) are already bundled in `../heldout_results/`, so
`report/build.sh --figures` rebuilds Figs. 5, S7 and S8 directly from `concat_cvTrue.npy`
without re-running the 2,000-shuffle single-trial pipeline.

## Recomputing from raw spikes

1. Export per-trial 0.5 ms spikes (`seq_trial_spikes.npz`) and circular-shift p-value
   caches (`seq_detect.npz`, `seq_detect_move.npz`) from local ONE `passingSpikes.table.pqt`
   and `trials.pqt` tables (`build_base_caches.py`).
2. Run the held-out selection, RT-locking, width, and rate-controlled Cosmos analyses:
   - `seq_heldout_select.py` → `heldout_select.npz`
   - `seq_heldout_panels.py` → `heldout_panels.{json,npz}`
   - `seq_heldout_tiling.py` → `heldout_tiling_cache.npz` (summarised to `heldout_tiling_summary.npz`)
   - `seq_heldout_rt_lock.py` → `heldout_rt_lock.json`
   - `seq_heldout_popac.py --nb 100` → `heldout_popac.json`
   - `seq_heldout_lowrate.py` → `heldout_lowrate.json`
   - `seq_heldout_cosmos_rate.py` → `heldout_cosmos_rate.json`
   - `seq_heldout_consistent_cosmos.py --cache heldout_tiling_cache.npz` → `heldout_consistent_cosmos.json`
     (runs without `--cache` from the bundled unit list `heldout_consistent_units.npz`)
   - `fig_sparse_dense_summary.py` → `fig_extra.json`
   - `fig_heldout_schematic.py` → `heldout_schematic_example.npz`
   - `fig_thinning_schematic.py` → `thinning_schematic_example.npz`
