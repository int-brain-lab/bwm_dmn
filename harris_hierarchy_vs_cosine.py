"""
Compare DMN-derived region-pair functional similarity to the actual Harris
et al. 2019 anatomical HIERARCHY score (not raw connection strength).

The hierarchy score is a per-area scalar (Supplementary Table 9,
41586_2019_1716_MOESM10_ESM.xlsx, sheet 'all area hr scores_Cre + WT'),
derived from an iterative optimization over feedforward/feedback-labelled
connections so that feedforward connections consistently point from
low- to high-ranked areas. It is not a pairwise connectivity score, so
for each area pair we use the absolute difference in hierarchy score as
the "anatomical hierarchy distance".

Column and region-set choice, matched to the actual DMN manuscript
(/home/mic/dmn/manuscript/IBL_supersession_paper_resubmission_
compressed_printer.pdf -- NOT the Posani/Wang et al. paper being
reproduced in lorenzo/, a different, related project). That manuscript
states: "we directly plot functional specialization scores against a
structural hierarchy score obtained for a subset of brain regions via
tract-tracing (Fig. 6d in (39))", ref (39) = Harris et al. 2019. Fig.
6d of Harris et al. is captioned "37 cortical areas and 24 thalamic
nuclei rank ordered by their CC+TC+CT hierarchy scores" (confidence-
weighted, Cre-line data) -- i.e. the whole-brain hierarchy (cortex +
thalamus), not a cortex-only one. We therefore use the
'Cre_conf CC+TC+CT' column and keep both cortical and thalamic areas.

  x axis: cosine similarity of per-region mean DMN feature vectors
          (concat_cvTrue.npy, 'concat_z' PETH)
  y axis: |hierarchy score(area_a) - hierarchy score(area_b)|
          (Cre_conf CC+TC+CT column: cortex + thalamus, confidence-
          weighted Cre-line data, 61 areas -- Harris et al. Fig. 6d)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics.pairwise import cosine_similarity

from iblatlas.regions import BrainRegions

DMN_BASE = Path.home() / 'dmn'
HIERARCHY_XLS = DMN_BASE / 'lorenzo' / '41586_2019_1716_MOESM10_ESM.xlsx'
HIERARCHY_COL = 'Cre_conf CC+TC+CT'
MIN_NEURONS = 5

# Harris et al. use lowercase-i agranular insular labels; Beryl capitalizes
# the "I" (AId/AIv/AIp). Everything else matches directly.
AREA_ALIASES = {'Aid': 'AId', 'Aiv': 'AIv', 'Aip': 'AIp'}


def get_area_feature_vectors(feat_key='concat_z'):
    """Mean feature vector per Beryl area from concat_cvTrue.npy."""
    r = np.load(DMN_BASE / 'concat_cvTrue.npy', allow_pickle=True).flat[0]
    br = BrainRegions()
    acronyms = np.array(br.id2acronym(r['ids'], mapping='Beryl'))
    X = np.asarray(r[feat_key])

    areas, vecs, counts = [], [], []
    for ac in np.unique(acronyms):
        if ac in ('root', 'void'):
            continue
        mask = acronyms == ac
        n = int(mask.sum())
        if n < MIN_NEURONS:
            continue
        areas.append(ac)
        vecs.append(X[mask].mean(axis=0))
        counts.append(n)

    return pd.DataFrame({'area': areas, 'n_neurons': counts}), np.array(vecs)


def get_hierarchy_scores():
    df = pd.read_excel(HIERARCHY_XLS, sheet_name='all area hr scores_Cre + WT')
    df = df[['Area', HIERARCHY_COL]].dropna()
    df['Area'] = df['Area'].replace(AREA_ALIASES)
    return dict(zip(df['Area'], df[HIERARCHY_COL]))


def main():
    area_df, vecs = get_area_feature_vectors()
    cos = cosine_similarity(vecs)
    hierarchy = get_hierarchy_scores()

    areas = area_df['area'].tolist()
    rows = []
    for i in range(len(areas)):
        for j in range(i + 1, len(areas)):
            a, b = areas[i], areas[j]
            if a not in hierarchy or b not in hierarchy:
                continue
            rows.append({
                'area_a': a, 'area_b': b,
                'cosine_sim': cos[i, j],
                'hierarchy_a': hierarchy[a], 'hierarchy_b': hierarchy[b],
                'hierarchy_dist': abs(hierarchy[a] - hierarchy[b]),
            })

    res = pd.DataFrame(rows)
    res.to_csv(DMN_BASE / 'harris_hierarchy_vs_cosine.csv', index=False)

    r_p, p_p = pearsonr(res['cosine_sim'], res['hierarchy_dist'])
    r_s, p_s = spearmanr(res['cosine_sim'], res['hierarchy_dist'])
    print(f'{len(res)} area pairs with both a cosine similarity and hierarchy scores '
          f'(out of {len(areas)} DMN areas with >= {MIN_NEURONS} neurons, '
          f'{len(hierarchy)} areas with a Harris hierarchy score)')
    print(f'Pearson  r = {r_p:.3f}, p = {p_p:.2e}')
    print(f'Spearman r = {r_s:.3f}, p = {p_s:.2e}')

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.scatter(res['cosine_sim'], res['hierarchy_dist'], s=8, alpha=0.4,
               color='k', edgecolors='none')
    m, b = np.polyfit(res['cosine_sim'], res['hierarchy_dist'], 1)
    xs = np.linspace(res['cosine_sim'].min(), res['cosine_sim'].max(), 100)
    ax.plot(xs, m * xs + b, color='r', lw=1.5)
    ax.set_xlabel('cosine similarity of mean PETH\n(per-area, DMN neural activity)')
    ax.set_ylabel('Harris et al. 2019 hierarchy distance\n|H(area a) - H(area b)| (CC+TC+CT, Fig. 6d)')
    ax.set_title(f'r = {r_p:.2f}, p = {p_p:.1e}, n = {len(res)} area pairs',
                 fontsize=9)
    fig.tight_layout()
    out = DMN_BASE / 'harris_hierarchy_vs_cosine.png'
    fig.savefig(out, dpi=200)
    print(f'saved figure to {out}')


if __name__ == '__main__':
    main()
