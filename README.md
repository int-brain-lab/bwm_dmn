# Response types and latency tiling broadly dispersed across brain regions: a brain-wide Neuropixels study

Analysis code and manuscript for:

> Schartner, M., Liu, A., International Brain Laboratory, & Fiete, I. *Response types and
> latency tiling broadly dispersed across brain regions: a brain-wide Neuropixels study*.
> Earlier bioRxiv versions: *Broadcast, structured, and sequence-dominated: brain-wide
> computation at cellular resolution in mice*
> ([10.1101/2025.07.30.667641](https://www.biorxiv.org/content/10.1101/2025.07.30.667641v2);
> archived PDFs of v1 and v2 in `old_manuscript_versions/`).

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
# without the raw data: install the intermediate data release, then build from step 3
python pipeline/install_intermediate.py /path/to/release && pipeline/run_all.sh --from 3
report/build.sh                  # only compile, with the figure PDFs in report/figures
```

- `pipeline/`: `01_bundles.py` (ONE download, per-insertion PETH bundles for the
  515 insertions in `insertions.csv`; hours), `02_stacks.py` (all-trial and odd/even CV
  stacks with the canonical Rastermap fit), `03_caches.py` (25-cluster k-means,
  region/cluster counts), `check_stacks.py` (neuron counts etc. against the published build).
- Small external inputs (`bwm_decoding/*_stage2.pqt` and `rrr_selectivity_rank5_l275.npz`,
  for Fig. 3h,j and Fig. 4f; see `DATA_REQUIREMENTS.md`) are included directly in the
  repository, so `pipeline/run_all.sh` can rebuild the entire manuscript from public IBL data
  with no manual file downloads. An optional intermediate data release (~2.8 GB,
  `pipeline/install_intermediate.py`) skips the raw ONE download and stack build.

## Layout

Figure folders are named by content, not by manuscript number. **`FIGURES.md`** maps every
main and supplementary figure to its folder, script and manuscript PDF.

| Folder | Figures / Content |
|---|---|
| `fig_task_intro/` | Fig. 1 (task, recordings, feature vectors) |
| `fig_response_types/` | Fig. 2 (k-means response types) |
| `fig_anatomy/` | Fig. 3 (response types across regions) |
| `fig_response_correlations/si/` | Fig. 4 (neuron–neuron correlations vs. Gaussian null, tests beyond pairwise correlations, full-space regional diversity), Fig. S2 (specialization metrics a–c), and `build_4_drafts.py` (final layout for Figs. 4, S2, S5, S7) |
| `fig_latency_tiling/` (+ `si/`) | Fig. 5 (stimulus-locked latency tiling, stimulus-side/choice sensitivity, within- vs. between-region order), Fig. S7 (latency-tiling controls) |
| `wheel_movement_onset_review/` | Fig. S3 (subthreshold wheel motion and RT overlap; needs wheel objects in the ONE cache or release) |
| `fig_si/` | Fig. S4 (`k_robustness/`), Fig. S5 (cortical–subcortical composition and regional firing rate), and analyses feeding Fig. S5e and S7 |
| `lorenzo/manuscript_comparison_figure/` | Fig. S6 (comparison with the RRR model of Posani et al.) |
| `sequence_analysis/` | latency-tiling, stimulus/choice sensitivity, noise-degradation, and RT-split analyses used by Figs. 5 and S7 |
| `report/` | the LaTeX manuscript (`main.tex`, `supp_figs.tex`), compiled PDF (`main.pdf`), and included figure PDFs (including static Fig. S1 `structure_tree.pdf`) |
| `old_manuscript_versions/` | archived bioRxiv PDFs (v1 and v2) |
| `auxiliary_analyses/` | analyses not used in the manuscript |

Each figure folder rebuilds its figure from the data stacks with `dmn_bwm.py` functions and
keeps its caches in its own `cache/`; see each folder's README. Figure style defaults:
`FIGURE_STYLE.md`. Fig. 4 and parts of other figures use PyTorch on a CUDA GPU (validated
against NumPy / scikit-learn).

## Requirements

Python 3.10+ (`environment.yml`): `numpy`, `scipy`, `pandas`, `matplotlib`, `scikit-learn`,
`torch`, `umap-learn`, `rastermap`, `iblatlas`, `brainbox`, `one.api`. Ghostscript, Inkscape
(Fig. 1) and tectonic (manuscript).
