# Figure index

Figure folders are named by content, not by manuscript number. This table maps the current
manuscript figures (Figs. 1–5 and Figs. S1–S8) to their folders, scripts, and PDFs in
`report/figures/`. `report/build.sh --figures` runs the scripts in order and compiles
`report/main.pdf`.

## Main figures

| Fig. | Content | Folder | Script | Manuscript PDF |
|---|---|---|---|---|
| 1 | Task, recordings, feature vectors | `fig_task_intro/` | `make_task_intro.py` | `task_data_intro.pdf` |
| 2 | Response types (k-means, 25 clusters) | `fig_response_types/` | `make_response_types.py` | `functional_response_structure.pdf` |
| 3 | Response types across regions (anatomy) | `fig_anatomy/` | `regenerate_from_data.py` | `anatomy_function_correspondence.pdf` |
| 4 | Correlations between neurons, tests beyond pairwise correlations, and regional diversity | `fig_response_correlations/si/` (`neuron_correlation/`, `mixed_selectivity/`) | `mixed_selectivity/si_figure/build_4_drafts.py` | `response_correlations.pdf` |
| 5 | Brain-wide, within-region stimulus-locked temporal tiling across dense and sparse neurons (a–k) | `fig_latency_tiling/` (feeds from `sequence_analysis/heldout_results/`, `sequence_analysis/latency_tiling_groups.py`, `fig_latency_tiling/si/region_latency_order.py`) | `make_latency_tiling.py` | `latency_tiling.pdf` |

## Supplementary figures

| Fig. | Content | Folder | Script | Manuscript PDF |
|---|---|---|---|---|
| S1 | Anatomical hierarchy of recorded regions | (static) | | `structure_tree.pdf` |
| S2 | Specialization metrics across cluster numbers and anatomical hierarchy (a–c) | `fig_response_correlations/si/` | `mixed_selectivity/si_figure/build_4_drafts.py` | `specialization_metric_comparison.pdf` |
| S3 | Wheel motion before movement onset and window overlap (a–c) | `wheel_movement_onset_review/` | `analyze_wheel_movement_onset.py`, `make_panel_overlap.py` | `movement_onset_subthreshold_wheel.pdf` |
| S4 | Cluster composition per region, types vs k (a–b) | `fig_si/k_robustness/` | `make_regional_cluster_composition.py` | `regional_cluster_composition.pdf` |
| S5 | Cortical–subcortical composition and regional firing rate (a–e) | `fig_si/` | `fig_response_correlations/si/mixed_selectivity/si_figure/build_4_drafts.py` | `cortical_subcortical_composition.pdf` |
| S6 | RRR (Posani et al.) vs PETH selectivity (a–g) | `lorenzo/manuscript_comparison_figure/` | `compose_si_lorenzo_native.py` (from saved tables; full recomputation `reproduce_all.py`) | `rrr_peth_selectivity_comparison.pdf` |
| S7 | Held-out validation across all 6 trial types, temporal coverage, rate-controlled Cosmos composition, and per-type width controls (a–h) | `fig_latency_tiling/si/` (feeds from `sequence_analysis/heldout_results/`) | `make_latency_tiling_controls.py` | `latency_tiling_controls.pdf` |
| S8 | Quarter-split & spike-thinning schematics, bulk reliability, time–time correlation, full-stack Beryl pies, anatomical hierarchy, and partner-null distributions (a–k) | `fig_latency_tiling/si/` (feeds from `sequence_analysis/heldout_results/`, `sequence_analysis/sparse_tornado.py`, `sequence_analysis/ari_controls.py`, `fig_si/latency_hierarchy_analysis.py`, `fig_latency_tiling/si/region_latency_order.py`) | `make_latency_tiling_methods_anatomy.py` | `latency_tiling_methods_anatomy.pdf` |
