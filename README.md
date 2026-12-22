# Response types and latency tiling broadly dispersed across brain regions: a brain-wide Neuropixels study

Concise code and manuscript repository to reproduce:

> Schartner, M., Liu, A., International Brain Laboratory, & Fiete, I. *Response types and
> latency tiling broadly dispersed across brain regions: a brain-wide Neuropixels study*.
> Earlier bioRxiv versions: *Broadcast, structured, and sequence-dominated: brain-wide
> computation at cellular resolution in mice*
> ([10.1101/2025.07.30.667641](https://www.biorxiv.org/content/10.1101/2025.07.30.667641v2);
> archived v1 and v2 PDFs in `report/old_manuscript_versions/`).

The latest compiled manuscript PDF is in [`report/main.pdf`](report/main.pdf).

Built on the IBL Brain-Wide Map dataset: https://www.nature.com/articles/s41586-025-09235-0
Data access: https://docs.internationalbrainlab.org/notebooks_external/data_structure.html

## Rebuilding the manuscript

From the IBL data up (each step skips what already exists):

```bash
conda env create -f environment.yml && conda activate bwm_dmn
export DMN_DATA=~/dmn            # data, stacks and caches (default ~/dmn)
pipeline/run_all.sh              # download -> stacks -> caches -> check -> figures -> report/main.pdf
pipeline/run_all.sh --from 5     # only figures + manuscript, from existing stacks
# without the raw data: download the intermediate data release (~2.8 GB) from
# https://drive.google.com/drive/folders/1ZZyRx_j2f1ltPZX_RWSiwpO07rrlIgCZ
# install it, then build from step 3
python pipeline/install_intermediate.py /path/to/release && pipeline/run_all.sh --from 3
report/build.sh                  # only compile, with the figure PDFs in report/figures
```

- `pipeline/`: `01_bundles.py` (ONE download, per-insertion PETH bundles for the
  515 insertions in `insertions.csv`), `02_stacks.py` (all-trial and odd/even CV stacks
  with the canonical Rastermap fit), `03_caches.py` (25-cluster k-means, region/cluster
  counts), `check_stacks.py` (neuron counts against the published build).
- Small external inputs (`bwm_decoding/*_stage2.pqt`, `rrr_selectivity_rank5_l275.npz`, and
  the compact held-out summary outputs in `sequence_analysis/heldout_results/` for Figs. 5,
  S7 and S8; see `DATA_REQUIREMENTS.md`) are included directly in the repository so
  `pipeline/run_all.sh` rebuilds the entire manuscript with no manual downloads. Full
  recomputation of `heldout_results/` from single-trial spikes is in
  `sequence_analysis/heldout/`.

## Layout

Figure folders are named by content, not by manuscript number. **`FIGURES.md`** maps every
main figure (Figs. 1–5) and supplementary figure (Figs. S1–S8) to its script and PDF.

| Folder | Figures / Content |
|---|---|
| `fig_task_intro/` | Fig. 1 (task, recordings, feature vectors) |
| `fig_response_types/` | Fig. 2 (k-means response types) |
| `fig_anatomy/` | Fig. 3 (response types across regions) |
| `fig_response_correlations/si/` | Fig. 4 (neuron–neuron correlations vs. Gaussian null, tests beyond pairwise correlations, full-space regional diversity), Fig. S2 (specialization metrics a–c), and `build_4_drafts.py` (final layout for Figs. 4, S2, S5) |
| `fig_latency_tiling/` (+ `si/`) | Fig. 5 (dense and sparse stimulus-locked temporal tiling, quarter-split validation, RT locking, response width, Beryl/Cosmos anatomy, within-region latency spread & predictability), Fig. S7 (6-type held-out validation, temporal coverage, rate-controlled Cosmos shares, per-type widths), Fig. S8 (quarter-split & thinning schematics, bulk reliability, time–time correlation, full-stack Beryl pies, anatomical hierarchy, partner nulls) |
| `wheel_movement_onset_review/` | Fig. S3 (subthreshold wheel motion and RT overlap) |
| `fig_si/` | Fig. S4 (`k_robustness/`), Fig. S5 (cortical–subcortical composition and regional firing rate), and shared analyses (`cortex_rate_analysis.py`, `latency_hierarchy_analysis.py`) |
| `lorenzo/manuscript_comparison_figure/` | Fig. S6 (comparison with the RRR model of Posani et al.) |
| `sequence_analysis/` | Latency-tiling helpers (`latency_tiling_groups.py`, `ari_controls.py`, `sparse_tornado.py`), quarter-split single-trial pipeline (`heldout/`), and compact summary caches (`heldout_results/`) feeding Figs. 5, S7 and S8 |
| `report/` | LaTeX manuscript (`main.tex`, `supp_figs.tex`), compiled PDF (`main.pdf`), `build.sh`, and included figure PDFs (including static Fig. S1 `structure_tree.pdf`) |

## Requirements

Python 3.10+ (`environment.yml`): `numpy`, `scipy`, `pandas`, `matplotlib`, `scikit-learn`,
`torch`, `umap-learn`, `rastermap`, `iblatlas`, `brainbox`, `one.api`. Ghostscript, Inkscape
(Fig. 1) and tectonic (manuscript).
