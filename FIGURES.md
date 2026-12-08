# Figure index

Figure folders are named by content, not by manuscript number, because the numbers change
between revisions. This table maps the current manuscript numbers
(2026-12-08) to folders, scripts and the PDF in `report/figures/`.
`report/build.sh --figures` runs the scripts in order. Update this table when the numbering changes.

Folder renames on 2026-11-04: `fig1` → `fig_task_intro`, `fig2` → `fig_response_types`,
`fig3` → `fig_anatomy`, `fig4` → `fig_response_correlations`, `fig5` → `fig_latency_tiling`
(`fig_si` unchanged). Numbered scripts and modules were renamed with them (e.g.
`make_figure5.py` → `make_latency_tiling.py`, `fig3_common.py` → `anatomy_common.py`,
`sequence_analysis/fig5_groups.py` → `latency_tiling_groups.py`).

## Main figures

| Fig. | Content | Folder | Script | Manuscript PDF |
|---|---|---|---|---|
| 1 | Task, recordings, feature vectors | `fig_task_intro/` | `make_task_intro.py` | `task_data_intro.pdf` (= `task_intro_printer.pdf`) |
| 2 | Response types (k-means, 25 clusters) | `fig_response_types/` | `make_response_types.py` | `functional_response_structure.pdf` |
| 3 | Response types across regions (anatomy) | `fig_anatomy/` | `regenerate_from_data.py` | `anatomy_function_correspondence.pdf` |
| 4 | Correlations between neurons, tests beyond pairwise correlations, and regional diversity | `fig_response_correlations/si/`: a–c `neuron_correlation/` (`kmeans_order.py`, `compute_xcorr.py`, `compute_cluster_means.py`, `compute_gauss_cov_matched.py`, `compute_corr_vs_anatomy.py`, `group_anatomy.py`); d–f `mixed_selectivity/` (`selectivity_test.py`, `extra_nulls.py`, `full_space_epairs.py`, `extra_panels_cd.py`, `rrr_epairs.py`, `knn_sweep.py`); g full-space regional diversity (`make_regional_diversity_fullspace.py`) | `mixed_selectivity/si_figure/build_4_drafts.py` (assembles a–g; see also `make_response_correlations.py`) | `response_correlations.pdf` |
| 5 | Stimulus-locked latency tiling (within-region order, stim-side/choice sensitivity) | `fig_latency_tiling/` (feeds from `sequence_analysis/latency_tiling_groups.py`, `ari_controls.py`, `stim_choice_sensitivity.py`, `fig_latency_tiling/si/region_latency_order.py`) | `make_latency_tiling.py` | `latency_tiling.pdf` |

## Supplementary figures

| Fig. | Content | Folder | Script | Manuscript PDF |
|---|---|---|---|---|
| S1 | Anatomical hierarchy of regions | (static) | | `structure_tree.pdf` |
| S2 | Specialization metrics across cluster numbers and anatomical hierarchy (a–c) | `fig_response_correlations/si/` | `mixed_selectivity/si_figure/build_4_drafts.py` (a–c layout; see also `make_specialization_metrics.py`) | `specialization_metric_comparison.pdf` |
| S3 | Wheel motion before movement onset | `wheel_movement_onset_review/` | `analyze_wheel_movement_onset.py` (ONE wheel data), `make_panel_overlap.py` | `movement_onset_subthreshold_wheel.pdf` |
| S4 | Cluster composition per region, types vs k | `fig_si/k_robustness/` | `make_regional_cluster_composition.py` | `regional_cluster_composition.pdf` |
| S5 | Cortical–subcortical composition and regional firing rate (a–e) | `fig_si/` | `fig_response_correlations/si/mixed_selectivity/si_figure/build_4_drafts.py` (a–e layout; see also `cortical_subcortical_composition.py`) | `cortical_subcortical_composition.pdf` |
| S6 | RRR (Posani et al.) vs PETH selectivity | `lorenzo/manuscript_comparison_figure/` | `compose_si_lorenzo_native.py` (from saved tables; full recomputation `reproduce_all.py`, see its README) | `rrr_peth_selectivity_comparison.pdf` (= `figs/si_lorenzo_panels.pdf`) |
| S7 | Latency-tiling controls (low-firing-rate clusters, noise degradation, rate-matched replication, hierarchy, partner nulls) | `fig_latency_tiling/si/` (feeds from `sequence_analysis/degrade_tornado.py`, `sparse_tornado.py`, `rt_split_latency.py`, `ari_controls.py`, `region_latency_order.py`) | `fig_response_correlations/si/mixed_selectivity/si_figure/build_4_drafts.py` (a–k layout; see also `make_latency_tiling_controls.py`) | `latency_tiling_controls.pdf` |

## Not in the current manuscript

- `fig_response_correlations/`: the former mixed-selectivity Fig. 4
  (`make_structured_mixed_selectivity.py`) and its 40-cluster version
  (`si/make_mixed_selectivity_k40.py`). Its `compute_synthetic.py` and `compute()` are still
  used by S4 and S5.
- `fig_si/`: the cortex firing-rate figure (`make_cortex_rate.py`; analysis
  `cortex_rate_analysis.py` feeds S5e and S7d) and `latency_hierarchy_analysis.py` (feeds S7i, j).
