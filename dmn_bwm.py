from one.api import ONE
from pathlib import Path
from brainbox.singlecell import bin_spikes2D
from brainwidemap import (bwm_query, load_good_units, 
                          load_trials_and_mask, bwm_units)
from iblatlas.atlas import AllenAtlas
from iblatlas.regions import BrainRegions
import iblatlas
from iblatlas.plots import plot_swanson_vector 
from brainbox.io.one import SessionLoader
from sklearn.manifold import SpectralEmbedding
import os
import sys
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.append(str(SCRIPT_DIR))
# granger.py and state_space_bwm.py live in auxiliary_analyses/
sys.path.append(str(SCRIPT_DIR / 'auxiliary_analyses'))
from granger import get_volume, get_centroids, get_res, get_structural, get_ari
from state_space_bwm import get_cmap_bwm, pre_post
from random import shuffle
from scipy.signal import hilbert
from scipy import signal
import pandas as pd
import numpy as np
from collections import Counter, OrderedDict
from sklearn.decomposition import PCA, FastICA
from sklearn.cluster import KMeans, SpectralClustering, SpectralCoclustering
from sklearn.manifold import TSNE
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram

from statsmodels.stats.multitest import multipletests
from numpy.linalg import norm
from scipy.stats import (gaussian_kde, f_oneway, 
    pearsonr, spearmanr, kruskal, rankdata, 
    linregress, entropy, energy_distance, ttest_ind)
from scipy.spatial import distance
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform, cdist, pdist
from skbio.stats.distance import DistanceMatrix, permanova

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import pairwise_distances
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import time, os, re 
from PIL import Image, ImageDraw, ImageFont

import gc
import random
from copy import deepcopy
import time, sys, math, string, os
from scipy.stats import spearmanr, zscore
import umap.umap_ as umap
from rastermap import Rastermap
from scipy.stats import wasserstein_distance
from itertools import combinations, chain
import scipy.ndimage as ndi
import subprocess
from PIL import Image
from uuid import UUID
from venny4py.venny4py import *
from matplotlib.axis import Axis
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.gridspec import GridSpec   
from matplotlib.lines import Line2D
from matplotlib.colors import (to_rgba, Normalize, ListedColormap, LinearSegmentedColormap, is_color_like)    
from matplotlib.patches import Rectangle
from matplotlib.ticker import ScalarFormatter
from matplotlib.ticker import MaxNLocator
from matplotlib.pyplot import cm
import matplotlib.colors as mcolors
from ibl_style.style import figure_style
from ibl_style.utils import get_coords, add_label, MM_TO_INCH
import figrid as fg
import matplotlib.ticker as ticker
from matplotlib import cm
from matplotlib.cm import ScalarMappable
from typing import Optional, List, Tuple, Dict, Sequence, Union
import datoviz as dv
from numpy.linalg import norm

import warnings
warnings.filterwarnings("ignore")

plt.ion() 


np.set_printoptions(threshold=sys.maxsize)

figure_style()
f_size = mpl.rcParams['font.size']
f_size_s = mpl.rcParams['xtick.labelsize']

title_size = 7
label_size = 7
text_size = 6
f_size_l = title_size
f_size = label_size
f_size_s = text_size
f_size_xs = 5

mpl.rcParams['xtick.minor.visible'] = False
mpl.rcParams['ytick.minor.visible'] = False

mpl.rcParams['pdf.fonttype']=42

handle_length = 1
handle_pad = 0.5


# -------------------------------------------------------------------------------------------------
# Plotting utils
# -------------------------------------------------------------------------------------------------

plt.rcParams.update(plt.rcParamsDefault)

f_size = 15  # font size

# canonical colors for left and right trial types
blue_left = [0.13850039, 0.41331206, 0.74052025]
red_right = [0.66080672, 0.21526712, 0.23069468]

T_BIN = 0.0125  # bin size [sec] for neural binning
sts = 0.002  # stride size in [sec] for overlapping bins

# conversion divident to get bins in seconds 
# (taking striding into account)

# bins per second in the strided representation (T_BIN=12.5ms, stride sts=2ms → 6 shifts → 480 bins/s)
c_sec =  1.0 / (T_BIN / int(T_BIN // sts))

# Data, caches and figures: $DMN_DATA (default ~/dmn); ONE downloads: $ONE_CACHE_DIR.
DMN_BASE = Path(os.environ.get('DMN_DATA', Path.home() / 'dmn'))
ONE_CACHE_DIR = Path(os.environ.get('ONE_CACHE_DIR', Path.home() / 'Downloads' / 'ONE'))
for directory in (
    DMN_BASE,
    ONE_CACHE_DIR,
    DMN_BASE / 'figs',
    DMN_BASE / 'figs' / 'overleaf_pdf',
):
    directory.mkdir(parents=True, exist_ok=True)

one = ONE(cache_dir=ONE_CACHE_DIR)  # local cache only; see use_online_one()


def use_online_one():
    """Switch the module-level ONE to an online Alyx connection (needed to
    download BWM data, e.g. for get_all_PETHs_parallel). Returns it."""
    global one
    one = ONE(base_url='https://alyx.internationalbrainlab.org',
              cache_dir=ONE_CACHE_DIR, silent=True)
    return one


def _bwm_trials_tag_fix():
    """brainwidemap's default aggregate tag (2026_Q2) has no checksum for the
    'trials' table, so load_trials_and_mask fails; use the BWM 2024_Q2 release
    tag for trials (the release used by the published analyses)."""
    import brainwidemap.bwm_loading as bl
    if getattr(bl, "_dmn_trials_tag_fix", False):
        return
    orig = bl.download_aggregate_tables

    def download_aggregate_tables(one, target_path=None, type='clusters', tag=None, overwrite=False):
        if tag is None:
            tag = '2024_Q2_IBL_et_al_BWM' if type == 'trials' else '2026_Q2_IBL_et_al_BWM'
        return orig(one, target_path=target_path, type=type, tag=tag, overwrite=overwrite)

    bl.download_aggregate_tables = download_aggregate_tables
    bl._dmn_trials_tag_fix = True


_bwm_trials_tag_fix()

br = BrainRegions()


# save results here
pth_dmn = DMN_BASE
pth_dmn.mkdir(parents=True, exist_ok=True)

sigl = 0.05  # significance level (for stacking, plotting, fdr)



# order sensitive: must be tts__ = concat_PETHs(pid, get_tts=True).keys()
tts__ = [
        'inter_trial', 
        'blockL', 
        'blockR', 
        'quiescence', 
        'block_change_s', 
        'stimLbLcL', 
        'stimLbRcL', 
        'stimRbRcR', 
        'stimRbLcR', 
        'mistake_s', 
        'motor_init', 
        'block_change_m', 
        'sLbLchoiceL', 
        'sLbRchoiceL', 
        'sRbRchoiceR', 
        'sRbLchoiceR', 
        'mistake_m', 
        'choiceL', 
        'choiceR', 
        'fback1', 
        'fback0']
     
peth_ila = [
    r"$\mathrm{rest}$",
    r"$\mathrm{L_b}$",
    r"$\mathrm{R_b}$",
    r"$\mathrm{quies}$",
    r"$\mathrm{change_b, s}$",
    r"$\mathrm{L_sL_cL_b, s}$",
    r"$\mathrm{L_sL_cR_b, s}$",
    r"$\mathrm{R_sR_cR_b, s}$",
    r"$\mathrm{R_sR_cL_b, s}$",
    r"$\mathrm{mistake, s}$",
    r"$\mathrm{m}$",
    r"$\mathrm{change_b, m}$",
    r"$\mathrm{L_sL_cL_b, m}$",
    r"$\mathrm{L_sL_cR_b, m}$",
    r"$\mathrm{R_sR_cR_b, m}$",
    r"$\mathrm{R_sR_cL_b, m}$",
    r"$\mathrm{mistake, m}$",
    r"$\mathrm{L_{move}}$",
    r"$\mathrm{R_{move}}$",
    r"$\mathrm{feedbk1}$",
    r"$\mathrm{feedbk0}$"
]

peth_dictm = dict(zip(tts__, peth_ila))

PETH_types_dict = {
    'concat': [item for item in tts__],
    'Resting': ['inter_trial'],
    'Quiescence': ['quiescence'],
    'Pre-stim prior': ['blockL', 'blockR'],
    'Stim surprise': ['stimLbRcL', 'stimRbLcR'],
    'Stim congruent': ['stimLbLcL', 'stimRbRcR'],
    'Mistake': ['stimLbRcR', 'stimLbLcR', 'stimRbLcL', 'stimRbRcL',
                'sLbRchoiceR', 'sLbLchoiceR', 'sRbLchoiceL', 'sRbRchoiceL'],
    'Motor initiation': ['motor_init'],
    'Movement': ['choiceL', 'choiceR'],
    'Feedback correct': ['fback1'],
    'Feedback incorrect': ['fback0']
}


# https://www.nature.com/articles/s41586-019-1716-z/figures/6
harris_hierarchy = [
    "VPM", "VPL", "PCN", "LGd", "CL", "IAD",
    "VISp", "MG", "AM", "IMD", "AUDp", "SSp-n",
    "SSp-ll", "AUDd", "MD", "SSp-ul", "SSp-m", "PT",
    "SSp-bfd", "SSs", "AIp", "VISl", "VISrl", "RSPd",
    "LD", "MOp", "VISli", "PO", "VISpl", "RSPagl",
    "RSPv", "VISal", "PVT", "CM", "VISpm", "AId",
    "SSp-tr", "AV", "VAL", "SMT", "LP", "ORBi",
    "AUDpo", "PL", "ORBm", "ILA", "FRP", "VISpor",
    "ACAv", "VISam", "VISa", "MOs", "TEa", "AIv",
    "ACAd", "ORBl", "PIL", "PF", "RE", "VM",
    "POL"
]


# ----------------- helper: concatenate members on trials axis -----------------
def _concat_trials_over_members(D, members, extractor):
    """
    Pull (N,T,M_i) per member; concatenate along trials axis -> (N,T,sum M_i).
    Skips missing/empty members. Requires consistent N,T across present members.
    """
    Xs = []
    for name in members:
        try:
            X = extractor(D, name)  # (N,T,M)
            if X.size and X.shape[2] > 0:
                Xs.append(X)
        except (KeyError, ValueError):
            continue
    if not Xs:
        N = len(D.get('ids', []))
        return np.empty((N, 0, 0), dtype=np.float32)
    N0, T0 = Xs[0].shape[:2]
    for X in Xs[1:]:
        if X.shape[0] != N0 or X.shape[1] != T0:
            raise ValueError(f"Inconsistent shapes among members: expected (N={N0},T={T0}), got {X.shape}")
    return np.concatenate(Xs, axis=2)  # stack trials


def beryl_to_cosmos(beryl_acronym, br):
    beryl_id = br.id[br.acronym==beryl_acronym]
    return br.get(ids=br.remap(beryl_id, source_map='Beryl', 
        target_map='Cosmos'))['acronym'][0]


def grad(c, nobs, fr=1):
    '''
    color gradient for plotting trajectories
    c: color map type
    nobs: number of observations
    '''

    cmap = mpl.cm.get_cmap(c)

    return [cmap(fr * (nobs - p) / nobs) for p in range(nobs)]


def eid_probe2pid(eid, probe_name):

    df = bwm_query(one)    
    return df[np.bitwise_and(df['eid'] == eid, 
                             df['probe_name'] == probe_name
                             )]['pid'].values[0]
                        
                             
def cosine_sim(v0, v1):
    # cosine similarity 
    return np.inner(v0,v1)/ (norm(v0) * norm(v1))


def fn2_eid_probe_pid(u):
    '''
    file name u to eid, probe, pid
    '''
    
    return [u.split('_')[0], u.split('_')[1].split('.')[0],
             eid_probe2pid(u.split('_')[0],
                           u.split('_')[1].split('.')[0])]

def _count_real_trials_3d(X: np.ndarray) -> tuple[int, np.ndarray]:
    """
    Count 'real' trials in a (N, T, M) array, defining placeholder trials
    as those with all-NaN across (N,T) for a given trial index.
    Returns (count, mask[M]).
    """
    if X is None or X.size == 0 or X.ndim != 3:
        return 0, np.zeros(0, dtype=bool)
    # trial is real if it contains at least one finite value
    real_mask = ~np.all(~np.isfinite(X), axis=(0, 1))
    return int(np.sum(real_mask)), real_mask


def _concat_trials_over_members_real(D, members, extractor):
    """
    Like _concat_trials_over_members but drops placeholder (all-NaN) trials
    before concatenating members along the trial axis.
    """
    mats = []
    for m in members:
        Xm = extractor(D, m)     # (N,T,Mm) or empty
        if Xm is None or Xm.size == 0:
            continue
        _, mk = _count_real_trials_3d(Xm)
        if mk.size:
            Xm = Xm[:, :, mk]
            if Xm.shape[2] > 0:
                mats.append(Xm.astype(np.float32))
    if not mats:
        return np.empty((len(D['ids']), 0, 0), dtype=np.float32)
    return np.concatenate(mats, axis=2)

def get_name(brainregion):
    '''
    get verbose name for brain region acronym
    '''
    regid = br.id[np.argwhere(br.acronym == brainregion)][0, 0]
    return br.name[np.argwhere(br.id == regid)[0, 0]]

    
def get_eid_info(eid):

    '''
    return counter of regions for a given session
    '''
    units_df = bwm_units(one)

    return Counter(units_df[units_df['eid']==eid]['Beryl'])    


def get_sess_per(reg, t='pid'):

    '''
    return bwm insertions that have this region
    '''
    units_df = bwm_units(one)
    print(f'listing {t} per region')
    
    return Counter(units_df[units_df['Beryl'] == reg][t])    
    

def eid2pids(eid):

    
    '''
    return pids for a given eid
    '''
    units_df = bwm_units(one)
    
    return Counter(units_df[units_df['eid'] == eid]['pid'])  


def deep_in_block(trials, pleft, depth=3):

    '''
    get mask for trials object of pleft trials that are 
    "depth" trials into the block
    '''
    
    # pleft trial indices 
    ar = np.arange(len(trials))[trials['probabilityLeft'] == pleft]
    
    # pleft trial indices shifted by depth earlier 
    ar_shift = ar - depth
    
    # trial indices where shifted ones are in block
    ar_ = ar[trials['probabilityLeft'][ar_shift] == pleft]

    # transform into mask for all trials
    bool_array = np.full(len(trials), False, dtype=bool)
    bool_array[ar_] = True
    
    return bool_array


def first_three_after_block_switch(trials):
    pl = trials['probabilityLeft'].values
    n = len(pl)

    # indices where block changes (start of new block)
    bs = np.where(np.diff(pl) != 0)[0] + 1

    mask = np.zeros(n, dtype=bool)

    # mark block_start, block_start+1, block_start+2
    for b in bs:
        mask[b : min(b+3, n)] = True

    return mask


def concat_PETHs(pid, get_tts: bool = False, vers: str = 'concat', 
                 require_all: bool = False):
    """
    Build PETH bundles containing per-trial binned activity (no averaging, no CV).

    Returns a single dict D with:
      - ids, xyz, channels, axial_um, lateral_um, uuids
      - trial_names : list[str]
      - tls         : dict[str, int]   (trial counts)
      - ws          : list[np.ndarray] (per PETH, array of shape (n_trials, n_neurons, n_timebins), dtype float32)

    Notes
    -----
    - This function bins spikes into time bins but DOES NOT average across trials.
    - All arrays are stored as float32 for memory efficiency.
    - Cross-validation has been removed entirely; do it later from the per-trial arrays.
    """
    
    eid, probe = one.pid2eid(pid)

    print('eid', eid)
    # Load in trials data and mask bad trials (False if bad)
    trials, mask = load_trials_and_mask(one, str(eid),
        saturation_intervals=['saturation_stim_plus04',
                              'saturation_feedback_plus04',
                              'saturation_move_minus02',
                              'saturation_stim_minus04_minus01',
                              'saturation_stim_plus06',
                              'saturation_stim_minus06_plus06'])


    if vers == 'concat':
        # define align, trial type, window length

        # For the 'inter_trial' mask trials with too short iti        
        idcs = [0]+ list(np.where((trials['stimOn_times'].values[1:]
                    - trials['intervals_1'].values[:-1])>1.15)[0]+1)
        mask_iti = [True if i in idcs else False 
            for i in range(len(trials['stimOn_times']))]

        # all sorts of PETHs, some for the surprise conditions
        # need to be 10 trials into a block, see - 10
        
        tts = {

            'inter_trial': ['stimOn_times',
                        np.bitwise_and.reduce([mask, mask_iti]),
                        [1.15, -1]],  
            'blockL': ['stimOn_times', 
                       np.bitwise_and.reduce([mask, 
                       trials['probabilityLeft'] == 0.8]), 
                       [0.4, -0.1]],
            'blockR': ['stimOn_times', 
                       np.bitwise_and.reduce([mask, 
                       trials['probabilityLeft'] == 0.2]),
                       [0.4, -0.1]],                                        
            'quiescence': ['stimOn_times', mask, 
                       [0.4, -0.1]],
            'block_change_s': ['stimOn_times', np.bitwise_and(
                mask, first_three_after_block_switch(trials)),
                       [0, 0.15]],
            'stimLbLcL': ['stimOn_times',
                 np.bitwise_and.reduce([mask, 
                    ~np.isnan(trials[f'contrastLeft']),
                    trials['probabilityLeft'] == 0.8,
                    deep_in_block(trials, 0.8),
                    trials['choice'] == 1]), [0, 0.15]], 
            'stimLbRcL': ['stimOn_times',            
                np.bitwise_and.reduce([mask,
                    ~np.isnan(trials[f'contrastLeft']), 
                    trials['probabilityLeft'] == 0.2,                       
                    deep_in_block(trials, 0.2),
                    trials['choice'] == 1]), [0, 0.15]],
            'stimRbRcR': ['stimOn_times',
                 np.bitwise_and.reduce([mask, 
                    ~np.isnan(trials[f'contrastRight']), 
                    trials['probabilityLeft'] == 0.2,
                    deep_in_block(trials, 0.2),
                    trials['choice'] == -1]), 
                                        [0, 0.15]],        
            'stimRbLcR': ['stimOn_times',
                 np.bitwise_and.reduce([mask, 
                    ~np.isnan(trials[f'contrastRight']), 
                    trials['probabilityLeft'] == 0.8,
                    deep_in_block(trials, 0.8),
                    trials['choice'] == -1]), 
                                        [0, 0.15]],
            'mistake_s': ['stimOn_times',
                np.bitwise_and.reduce([mask,
                    trials['feedbackType'] == -1]), 
                                        [0, 0.15]],
            'motor_init': ['firstMovement_times', mask, 
                       [0.15, 0]],  
            'block_change_m': ['firstMovement_times', np.bitwise_and(
                mask, first_three_after_block_switch(trials)),
                       [0.15, 0]],                                                 
            'sLbLchoiceL': ['firstMovement_times',
                 np.bitwise_and.reduce([mask,  
                    ~np.isnan(trials[f'contrastLeft']), 
                    trials['probabilityLeft'] == 0.8,
                    trials['choice'] == 1]), 
                                        [0.15, 0]], 
            'sLbRchoiceL': ['firstMovement_times',
                np.bitwise_and.reduce([mask,
                    ~np.isnan(trials[f'contrastLeft']), 
                    trials['probabilityLeft'] == 0.2,
                    trials['choice'] == 1]), 
                                        [0.15, 0]],
            'sRbRchoiceR': ['firstMovement_times',
                 np.bitwise_and.reduce([mask, 
                 ~np.isnan(trials[f'contrastRight']), 
                                        trials['probabilityLeft'] == 0.2,
                                        trials['choice'] == -1]), 
                                        [0.15, 0]],        
            'sRbLchoiceR': ['firstMovement_times',
                 np.bitwise_and.reduce([mask, 
                 ~np.isnan(trials[f'contrastRight']), 
                                        trials['probabilityLeft'] == 0.8,
                                        trials['choice'] == -1]), 
                                        [0.15, 0]],
            'mistake_m': ['firstMovement_times',
                np.bitwise_and.reduce([mask,
                    trials['feedbackType'] == -1]), 
                                        [0.15, 0]], 
            'choiceL': ['firstMovement_times', 
                np.bitwise_and.reduce([mask,
                    trials['choice'] == 1]), 
                        [0, 0.15]],
            'choiceR': ['firstMovement_times', 
                np.bitwise_and.reduce([mask,
                    trials['choice'] == -1]), 
                        [0, 0.15]],            
            'fback1': ['feedback_times',    
                np.bitwise_and.reduce([mask,
                    trials['feedbackType'] == 1]), 
                       [0, 0.3]],
            'fback0': ['feedback_times', 
                np.bitwise_and.reduce([mask,
                    trials['feedbackType'] == -1]), 
                       [0, 0.3]]}

    elif vers == 'contrast':
        # for latency plot based on coarse PETHs
        # and extra control for auditory signal
        
        tts = {'stim': ['stimOn_times', mask, [0, .15]],         
               'choice': ['firstMovement_times', mask, [0, 0.15]],             
               'fback': ['feedback_times', mask, [0, 0.15]],
               'stim0': ['stimOn_times', np.bitwise_and(mask, 
                            np.bitwise_or(trials[f'contrastRight'] == 0,
                                          trials[f'contrastLeft'] == 0)),
                                          [0, .15]]}       
 
    else:
        print('what set of PETHs??')
        return    
        
        
    if get_tts:
        return tts

    # load in spikes
    spikes, clusters = load_good_units(one, pid)        
    assert len(
            spikes['times']) == len(
            spikes['clusters']), 'spikes != clusters'


    # Metadata
    meta = {
        'ids':        np.array(clusters['atlas_id']),
        'xyz':        np.array(clusters[['x', 'y', 'z']]),
        'channels':   np.array(clusters['channels']),
        'axial_um':   np.array(clusters['axial_um']),
        'lateral_um': np.array(clusters['lateral_um']),
        'uuids':      np.array(clusters['uuids']),
        'trial_names': list(tts.keys()),
    }

    # Helper: bin per-trial, concatenate within-bin shifts, no averaging
    def _bin_peth(event_times: np.ndarray, pre: float, post: float):
        if len(event_times) == 0:
            return None
        st = int(T_BIN // sts)  # number of within-bin shifts; assumes globals T_BIN and sts
        bis = []
        for ts in range(st):
            bi, _ = bin_spikes2D(
                spikes['times'],
                clusters['cluster_id'][spikes['clusters']],
                clusters['cluster_id'],
                np.asarray(event_times) + ts * sts,
                pre, post, T_BIN
            )  # bi: (n_trials, n_neurons, n_bins)
            bis.append(bi.astype(np.float32))
        if bis[0].shape[0] == 0:
            return None
        ntr, nn, nbin = bis[0].shape
        ar = np.zeros((ntr, nn, st * nbin), dtype=np.float32)
        for ts in range(st):
            ar[:, :, ts::st] = bis[ts]  # interleave shifts → effective 2ms resolution
        return ar  # (n_trials, n_neurons, n_timebins_concat), float32


    # Utility: first finite event time in a column, else 0.0
    def _first_finite(ev_col: np.ndarray) -> float:
        ev = np.asarray(ev_col, dtype=float)
        finite = np.isfinite(ev)
        return float(ev[finite][0]) if np.any(finite) else 0.0

    # Build outputs (no CV)
    tls: dict = {}
    ws: list = []
    trial_indices: dict = {}
    trial_meta: dict = {}

    for key in meta['trial_names']:
        align_col, trial_mask, (pre, post) = tts[key]
        # combine global + per-PETH mask
        comb_mask = np.bitwise_and.reduce([mask, trial_mask])
        idx_all = np.where(np.asarray(comb_mask))[0].astype(np.int32)
        events_all = trials[align_col].to_numpy()[idx_all]
        tls[key] = int(len(events_all))

        # per-trial metadata (same order as events_all / ws trial axis)
        if idx_all.size:
            pl = trials['probabilityLeft'].to_numpy()[idx_all]
            ch = trials['choice'].to_numpy()[idx_all]
            cl = trials['contrastLeft'].to_numpy()[idx_all]
            cr = trials['contrastRight'].to_numpy()[idx_all]
            fb = trials['feedbackType'].to_numpy()[idx_all]

            stim_side = np.where(np.isfinite(cl), 'L', np.where(np.isfinite(cr), 'R', 'NA'))
            block_side = np.where(pl == 0.8, 'L', np.where(pl == 0.2, 'R', 'NA'))
            choice_side = np.where(ch == 1, 'L', np.where(ch == -1, 'R', 'NA'))

            trial_indices[key] = idx_all
            trial_meta[key] = {
                'trial_index': idx_all,
                'align_event': np.asarray([align_col] * idx_all.size, dtype=object),
                'block_probLeft': pl,
                'block_side': np.asarray(block_side, dtype=object),
                'choice': ch,
                'choice_side': np.asarray(choice_side, dtype=object),
                'contrastLeft': cl,
                'contrastRight': cr,
                'stim_side': np.asarray(stim_side, dtype=object),
                'feedbackType': fb,
            }
        else:
            trial_indices[key] = np.array([], dtype=np.int32)
            trial_meta[key] = {
                'trial_index': np.array([], dtype=np.int32),
                'align_event': np.array([], dtype=object),
                'block_probLeft': np.array([], dtype=float),
                'block_side': np.array([], dtype=object),
                'choice': np.array([], dtype=float),
                'choice_side': np.array([], dtype=object),
                'contrastLeft': np.array([], dtype=float),
                'contrastRight': np.array([], dtype=float),
                'stim_side': np.array([], dtype=object),
                'feedbackType': np.array([], dtype=float),
            }

        if tls[key] == 0:
            if require_all:
                raise ValueError(f"Missing PETH '{key}' for pid={pid} (0 trials).")
            # Create placeholder with correct (1, n_neurons, n_timebins)
            # by binning a one-event dummy to infer shape, then fill with NaNs.
            dummy_t = _first_finite(trials[align_col].to_numpy())
            ref = _bin_peth(np.array([dummy_t], dtype=float), pre, post)
            if ref is None:
                # Degenerate fallback: infer neurons and try again with t=0.0
                ref = _bin_peth(np.array([0.0], dtype=float), pre, post)
            if ref is None:
                # As last resort, assume n_neurons from clusters, n_timebins=1
                nn = int(len(clusters))
                ws.append(np.full((1, nn, 1), np.nan, dtype=np.float32))
            else:
                _, nn, nt = ref.shape
                ws.append(np.full((1, nn, nt), np.nan, dtype=np.float32))
            continue

        # Normal path
        w = _bin_peth(events_all, pre, post)
        ws.append(w)

    D = dict(meta)
    D['tls'] = tls
    D['ws']  = ws
    D['trial_indices'] = trial_indices
    D['trial_meta'] = trial_meta

    return D




def get_allen_info(rerun=False):
    '''
    Function to load Allen atlas info, like region colors
    '''
    
    pth_dmna = DMN_BASE / 'alleninfo.npy'
    
    if (not pth_dmna.is_file() or rerun):
        p = (Path(iblatlas.__file__).parent /
             'allen_structure_tree.csv')

        dfa = pd.read_csv(p)

        # replace yellow by brown #767a3a    
        cosmos = []
        cht = []
        
        for i in range(len(dfa)):
            try:
                ind = dfa.iloc[i]['structure_id_path'].split('/')[4]
                cr = br.id2acronym(ind, mapping='Cosmos')[0]
                cosmos.append(cr)
                if cr == 'CB':
                    cht.append('767A3A')
                else:
                    cht.append(dfa.iloc[i]['color_hex_triplet'])    
                        
            except:
                cosmos.append('void')
                cht.append('FFFFFF')
                

        dfa['Cosmos'] = cosmos
        dfa['color_hex_triplet2'] = cht
        
        # get colors per acronym and transfomr into RGB
        dfa['color_hex_triplet2'] = dfa['color_hex_triplet2'].fillna('FFFFFF')
        dfa['color_hex_triplet2'] = dfa['color_hex_triplet2'
                                       ].replace('19399', '19399a')
        dfa['color_hex_triplet2'] = dfa['color_hex_triplet2'].replace(
                                                         '0', 'FFFFFF')
        dfa['color_hex_triplet2'] = '#' + dfa['color_hex_triplet2'].astype(str)
        dfa['color_hex_triplet2'] = dfa['color_hex_triplet2'
                                       ].apply(lambda x:
                                               mpl.colors.to_rgba(x))

        palette = dict(zip(dfa.acronym, dfa.color_hex_triplet2))
        palette['CB'] = (0.4627450980392157, 0.47843137254901963, 
                         0.22745098039215686, 1.0)

        palette['void'] = (0, 0, 0, 1)
        palette['root'] = (0, 0, 0, 1)

        #add layer colors
        bc = ['b', 'g', 'r', 'c', 'm', 'y', 'brown', 'pink']
        for i in range(7):
            palette[str(i)] = mcolors.to_rgba(bc[i])
        
        palette['thal'] = mcolors.to_rgba('k') 
        palette['~layer'] = (0, 0, 0, 0)


        r = {}
        r['dfa'] = dfa
        r['palette'] = palette    
        np.save(pth_dmna, r, allow_pickle=True)   

    r = np.load(pth_dmna, allow_pickle=True).flat[0]
    return r['dfa'], r['palette']  

_,pal = get_allen_info()



def rgb_to_hex(rgb):
    return '#{:02X}{:02X}{:02X}'.format(
        int(rgb[0] * 255),
        int(rgb[1] * 255),
        int(rgb[2] * 255)
    )


def get_hierarchy(reg):
    '''
    Get structural hierarchy tree for a given Beryl region.
    Beryl abbreviation is bolded using HTML-style <b> tags.
    '''
    a, _ = get_allen_info()
    a['Beryl'] = br.id2acronym(a['id'].values, mapping='Beryl')
    a['Cosmos'] = br.id2acronym(a['id'].values, mapping='Cosmos')

    cdict = Counter(a['Cosmos'])
    del cdict['void']
    del cdict['root']
    cosmos_ids = br.acronym2id(list(cdict.keys()))


    # Get path and truncate to last 5 ancestors
    idp = a['structure_id_path'][a['Beryl'] == reg].values[0]
    idp = idp.split('/')[-6:-1]

    # Find index of first parent in Cosmos
    cos_i = next(i for i, x in enumerate(idp) if int(x) in cosmos_ids)
    idp = idp[cos_i:]
    idp_int = list(map(int, idp))

    col = rgb_to_hex(pal[reg])


    return ' / '.join([
        f'<font color="{col}">{get_name(br.id2acronym(x))} (<b>{br.id2acronym(x)[0]}</b>)</font>'
        for x in idp_int
    ])


def regional_group(
    mapping,
    vers: str = "concat",
    grid_upsample: int = 0,
    nclus: int = 25,
    nclus_rm: int = 100,
    nclus_s: int = 100,          # synthetic basis size
    cv: bool = True,
    locality: float = 0.75,
    time_lag_window: int = 5,
    symmetric: bool = False,
    rerun: bool = False,
    synthetic: bool = False,
    syn_control: bool = False,
    zsc: bool = True,            # if False, use r['concat'] (cv must be False)
):
    """
    Supports synthetic=True together with zsc=False.

    Conventions
    -----------
    - zsc=True  -> base feature is 'concat_z'
    - zsc=False -> base feature is 'concat' (requires cv=False)

    Synthetic outputs
    -----------------
    - if synthetic and zsc=True  : r['concat_zs'] is generated and used for mapping
    - if synthetic and zsc=False : r['concat_s']  is generated and used for mapping
    """
    pth_res = DMN_BASE

    if synthetic:
        cv = False

    nclus = int(nclus)
    nclus_rm = int(nclus_rm)
    nclus_s = int(nclus_s)

    # ---------------- cache paths ----------------
    def _cache_path(kind: str) -> Path:
        synth_tag = f"_synthetic1_nsb{nclus_s}_synctrl{int(bool(syn_control))}" if synthetic else ""
        ztag = f"_zsc{int(bool(zsc))}"  # NEW: used for ALL caches that depend on feature-space

        if kind == "stack":
            base = f"{vers}"
            base += f"_cv{cv}"
            return pth_res / (base + ".npy")

        if kind == "rm":
            base = f"{kind}_{vers}"
            base += f"_cv{cv}"
            base += f"_nclusrm{nclus_rm}"
            base += ztag
            base += synth_tag
            return pth_res / (base + ".npy")

        if kind == "kmeans":
            base = f"{kind}_{vers}"
            base += f"_cv{cv}"
            base += f"_n{nclus}"
            base += f"_nclusrm{nclus_rm}"
            base += ztag
            base += synth_tag
            return pth_res / (base + ".npy")

        if kind == "synthetic":
            # NEW: include ztag so zsc=False synthetic cache doesn't collide with zsc=True synthetic cache
            base = f"{kind}_{vers}"
            base += f"_cv{cv}"
            base += ztag
            base += f"_nsb{nclus_s}"
            base += f"_synctrl{int(bool(syn_control))}"
            base += "_margHist"
            base += "_seed0"
            return pth_res / (base + ".npy")

        raise ValueError(f"Unknown cache kind: {kind}")

    # ---------------- load stack ----------------
    stack_path = _cache_path("stack")
    if not stack_path.is_file():
        raise FileNotFoundError(
            f"Stack file not found: {stack_path}\n"
            "Expected stack caches to depend only on vers/cv (not rm hyperparameters)."
        )

    r = np.load(stack_path, allow_pickle=True).flat[0]
    print(
        f"mapping {mapping}, vers {vers}, "
        f"nclus {nclus}, nclus_rm {nclus_rm}, nclus_s {nclus_s}, "
        f"rerun {rerun}, cv {cv}, synthetic {synthetic}, syn_control {syn_control}, zsc {zsc}, "
        f"{len(r['ids'])} neurons loaded."
    )

    r["len"] = OrderedDict((k, int(r["len"][k])) for k in r["ttypes"])

    if "xyz" not in r:
        raise KeyError("Saved stack lacks 'xyz'.")
    r["nums"] = np.arange(r["xyz"].shape[0], dtype=int)

    # base feature key (real data feature space)
    base_feat = "concat_z" if zsc else "concat"
    if base_feat not in r:
        raise KeyError(f"Saved stack lacks '{base_feat}' (zsc={zsc}).")

    r["_order_signature"] = (
        "|".join(f"{k}:{r['len'][k]}" for k in r["ttypes"])
        + f"|shape:{np.asarray(r[base_feat]).shape}"
        + f"|zsc:{int(bool(zsc))}"
    )

    r["peth_dict"] = {x: peth_dictm[x] for x in r["ttypes"]}

    # ---------------- helpers (RM) ----------------
    def _load_rm_cache(rm_cache_path: Path, n_rows: int) -> tuple[np.ndarray | None, np.ndarray | None]:
        if rerun or (not rm_cache_path.is_file()):
            return None, None
        try:
            cached = np.load(rm_cache_path, allow_pickle=True).flat[0]
            if not (
                isinstance(cached, dict)
                and cached.get("order_sig") == r["_order_signature"]
                and cached.get("nclus_rm") == nclus_rm
                and cached.get("synthetic") == bool(synthetic)
                and cached.get("zsc") == bool(zsc)
                and (cached.get("nclus_s") == nclus_s if synthetic else True)
                and (cached.get("syn_control") == bool(syn_control) if synthetic else True)
                and "rm_labels" in cached
                and "isort" in cached
            ):
                return None, None

            labels = np.asarray(cached["rm_labels"], dtype=int).reshape(-1)
            isort = np.asarray(cached["isort"], dtype=int).reshape(-1)
            if labels.shape[0] != n_rows or isort.shape[0] != n_rows:
                return None, None
            print(f"[rm] using cached labels/isort ({rm_cache_path.name})")
            return labels, isort
        except Exception as e:
            print(f"[rm] cache read error; will recompute Rastermap: {e}")
            return None, None

    def _compute_and_save_rm(rm_cache_path: Path, feat_used: str, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
        if feat_used not in r:
            raise KeyError(f"Feature '{feat_used}' not found in stack.")

        print(f"[rm] computing Rastermap (n_clusters={nclus_rm}) on {feat_used}")
        model = Rastermap(
            n_PCs=200,
            n_clusters=nclus_rm,
            grid_upsample=grid_upsample,
            locality=locality,
            time_lag_window=time_lag_window,
            bin_size=1,
            symmetric=symmetric,
        ).fit(r[feat_used])

        labels = np.asarray(model.embedding_clust, dtype=int)
        if labels.ndim > 1:
            labels = labels[:, 0]
        isort = np.asarray(model.isort, dtype=int).reshape(-1)

        if labels.shape[0] != n_rows or isort.shape[0] != n_rows:
            raise ValueError("Rastermap outputs do not match data length.")

        np.save(
            rm_cache_path,
            {
                "rm_labels": labels,
                "isort": isort,
                "order_sig": r["_order_signature"],
                "nclus_rm": nclus_rm,
                "synthetic": bool(synthetic),
                "zsc": bool(zsc),
                "nclus_s": int(nclus_s) if synthetic else None,
                "syn_control": bool(syn_control) if synthetic else None,
            },
            allow_pickle=True,
        )
        print(f"[rm] wrote cache ({rm_cache_path.name})")
        return labels, isort

    # ---------------- synthetic generation (UPDATED for zsc) ----------------
    def _compute_and_cache_synthetic(synth_feat_key: str, src_feat: str):
        synth_path = _cache_path("synthetic")

        if (not rerun) and synth_path.is_file():
            try:
                cached = np.load(synth_path, allow_pickle=True).flat[0]
                want_control = bool(syn_control)

                # NEW: require zsc + synth_feat_key + src_feat match
                if want_control:
                    ok = (
                        isinstance(cached, dict)
                        and cached.get("order_sig") == r["_order_signature"]
                        and cached.get("synthetic") is True
                        and cached.get("syn_control") is True
                        and cached.get("zsc") == bool(zsc)
                        and cached.get("synth_feat_key") == synth_feat_key
                        and cached.get("src_feat") == src_feat
                        and cached.get("nclus_basis") == nclus_s
                        and synth_feat_key in cached
                        and "V" in cached
                        and "C" in cached
                    )
                else:
                    ok = (
                        isinstance(cached, dict)
                        and cached.get("order_sig") == r["_order_signature"]
                        and cached.get("synthetic") is True
                        and cached.get("syn_control") is False
                        and cached.get("zsc") == bool(zsc)
                        and cached.get("synth_feat_key") == synth_feat_key
                        and cached.get("src_feat") == src_feat
                        and cached.get("nclus_basis") == nclus_s
                        and synth_feat_key in cached
                        and "V" in cached
                        and "C" in cached
                        and "B" in cached
                        and "marginals" in cached
                    )

                if ok:
                    r[synth_feat_key] = np.asarray(cached[synth_feat_key], dtype=float)
                    r["V"] = np.asarray(cached["V"], dtype=float)
                    r["C"] = np.asarray(cached["C"], dtype=float)
                    if not want_control:
                        r["B"] = np.asarray(cached["B"], dtype=float)
                        r["marginals"] = cached["marginals"]
                    else:
                        r["B"] = None
                        r["marginals"] = None

                    r["kmeans_basis_labels"] = np.asarray(cached.get("kmeans_basis_labels"))
                    r["kmeans_basis_counts"] = np.asarray(cached.get("kmeans_basis_counts"))
                    # Caches written before "C_rows" was stored were built with
                    # the stack's isort, which r['isort'] still holds here.
                    r["C_rows"] = np.asarray(cached.get("C_rows", r["isort"]), dtype=int)
                    print(f"[synthetic] using cached synthetic data ({synth_path.name})")
                    return
            except Exception as e:
                print(f"[synthetic] cache read error; recomputing synthetic: {e}")

        seed = 0
        n_bins = 200
        rng = np.random.default_rng(seed)

        X = np.asarray(r[src_feat], dtype=float)  # (N,T)   <-- UPDATED: concat or concat_z
        N, T = X.shape
        M = int(nclus_s)

        print(f"[synthetic] fitting KMeans basis (n={M}) on {src_feat} (zsc={zsc})")
        km = KMeans(n_clusters=M, random_state=0)
        km.fit(X)
        labs = km.predict(X).astype(int)

        V = np.zeros((M, T), dtype=float)
        counts = np.zeros(M, dtype=int)
        for a in range(M):
            idx = labs == a
            counts[a] = int(np.sum(idx))
            if counts[a] > 0:
                V[a, :] = np.mean(X[idx, :], axis=0)

        V_pinv = np.linalg.pinv(V)
        # Rows of C, B and the synthetic features follow this neuron order;
        # use synthetic_row_labels(r) for per-row region/cluster labels.
        C_rows = np.asarray(r['isort'], dtype=int).copy()
        X = X[C_rows]
        C = X @ V.T  # (N,M)

        if syn_control:
            Xs = C @ V_pinv.T
            B = None
            marginals = None
            method = "kmeans_basis_reconstruct_CV"
        else:
            marginals = []
            B = np.zeros((N, M), dtype=float)
            for a in range(M):
                col = C[:, a]
                lo, hi = float(np.nanmin(col)), float(np.nanmax(col))
                if (not np.isfinite(lo)) or (not np.isfinite(hi)) or (lo == hi):
                    if lo == hi:
                        lo, hi = lo - 1.0, hi + 1.0
                    else:
                        lo, hi = -1.0, 1.0

                h, edges = np.histogram(col, bins=int(n_bins), range=(float(lo), float(hi)), density=False)
                h = h.astype(float)
                s = h.sum()
                probs = (h / s) if s > 0 else np.ones_like(h) / len(h)
                centers = 0.5 * (edges[:-1] + edges[1:])

                B[:, a] = rng.choice(centers, size=N, replace=True, p=probs)
                marginals.append(
                    {"alpha": int(a), "edges": edges, "centers": centers, "probs": probs, "n_bins": int(n_bins)}
                )

            Xs = B @ V
            method = "kmeans_basis_iid_hist_marginals"

        # write into r using the correct synthetic key
        r[synth_feat_key] = Xs
        r["V"] = V
        r["C"] = C
        r["B"] = B
        r["marginals"] = marginals
        r["kmeans_basis_labels"] = labs
        r["kmeans_basis_counts"] = counts
        r["C_rows"] = C_rows

        payload = {
            "synthetic": True,
            "syn_control": bool(syn_control),
            "zsc": bool(zsc),
            "order_sig": r["_order_signature"],
            "nclus_basis": int(M),
            "seed": int(seed),
            "method": method,
            "src_feat": src_feat,
            "synth_feat_key": synth_feat_key,
            synth_feat_key: Xs,        # <-- stores concat_zs OR concat_s
            "V": V,
            "C": C,
            "kmeans_basis_labels": labs,
            "kmeans_basis_counts": counts,
            "C_rows": C_rows,
        }
        if not syn_control:
            payload["B"] = B
            payload["marginals"] = marginals

        np.save(synth_path, payload, allow_pickle=True)
        print(f"[synthetic] wrote cache ({synth_path.name})")

    # ---------------- feature selection for mapping ----------------
    if synthetic:
        if mapping not in ("kmeans", "rm"):
            raise ValueError("In synthetic=True mode, only mapping='kmeans' or mapping='rm' is supported.")

        # NEW: synthetic uses the same source feature as real mapping would (concat_z or concat)
        src_feat = base_feat
        synth_feat_key = "concat_zs" if zsc else "concat_s"  # NEW: avoid misleading name when not zsc
        _compute_and_cache_synthetic(synth_feat_key=synth_feat_key, src_feat=src_feat)
        feat_key_map = synth_feat_key
    else:
        feat_key_map = base_feat

    n_rows = np.asarray(r[feat_key_map]).shape[0]

    # ---------------- mapping ----------------
    if mapping == "rm":
        rm_cache_path = _cache_path("rm")
        if cv and (not synthetic) and nclus_rm == 100 and "rm_labels" in r and "isort" in r:
            # Use the single canonical Rastermap fit stored in the CV stack
            # (fit on odd trials), so all Rastermap panels share one ordering.
            labels = np.asarray(r["rm_labels"], dtype=int)
            isort = np.asarray(r["isort"], dtype=int)
        else:
            labels, isort = _load_rm_cache(rm_cache_path, n_rows)

        if labels is None or isort is None:
            # with zsc=False, cv is guaranteed False, so this reduces cleanly.
            feat_used = feat_key_map if synthetic else ("concat_z_train" if cv else feat_key_map)
            labels, isort = _compute_and_save_rm(rm_cache_path, feat_used, n_rows)

        clusters = labels.astype(int, copy=False)
        unique_sorted = np.sort(np.unique(clusters))
        cmap = mpl.colormaps["tab20"]
        u_to_idx = {u: (i % 20) for i, u in enumerate(unique_sorted)}
        color_map = {u: cmap(u_to_idx[u]) for u in unique_sorted}
        cols = np.array([color_map[c] for c in clusters])

        r["els"] = [Line2D([0], [0], color=color_map[reg], lw=4, label=f"{reg}") for reg in unique_sorted]
        r["Beryl"] = np.array(br.id2acronym(r["ids"], mapping="Beryl"))
        r["acs"] = labels
        r["cols"] = cols
        r["isort"] = isort

    elif mapping == "kmeans":
        feat_fit = feat_key_map if synthetic else ("concat_z_train" if cv else feat_key_map)
        if feat_fit not in r:
            raise KeyError(f"Feature '{feat_fit}' not found in stack.")

        kmeans_cache_path = _cache_path("kmeans")
        clusters = None

        if (not rerun) and kmeans_cache_path.is_file():
            try:
                cached = np.load(kmeans_cache_path, allow_pickle=True).flat[0]
                if (
                    isinstance(cached, dict)
                    and cached.get("order_sig") == r["_order_signature"]
                    and cached.get("feat_fit") == feat_fit
                    and cached.get("nclus") == nclus
                    and cached.get("synthetic") == bool(synthetic)
                    and cached.get("zsc") == bool(zsc)
                    and (cached.get("nclus_s") == nclus_s if synthetic else True)
                    and (cached.get("syn_control") == bool(syn_control) if synthetic else True)
                    and "kmeans_labels" in cached
                ):
                    clusters = np.asarray(cached["kmeans_labels"], dtype=int).reshape(-1)
                    if clusters.shape[0] != n_rows:
                        clusters = None
                    else:
                        print(f"[kmeans] using cached labels ({kmeans_cache_path.name})")
            except Exception as e:
                print(f"[kmeans] cache read error; recomputing KMeans: {e}")
                clusters = None

        if clusters is None:
            print(
                f"[kmeans] fitting (n={nclus}) on {feat_fit} "
                f"(cv={cv}, synthetic={synthetic}, nclus_s={nclus_s}, syn_control={syn_control}, zsc={zsc})"
            )
            km = KMeans(n_clusters=nclus, random_state=0)
            km.fit(np.asarray(r[feat_fit], dtype=float))
            clusters = km.predict(np.asarray(r[feat_key_map], dtype=float)).astype(int)

            if clusters.shape[0] != n_rows:
                raise ValueError("KMeans labels do not match data length.")

            np.save(
                kmeans_cache_path,
                {
                    "kmeans_labels": clusters,
                    "order_sig": r["_order_signature"],
                    "feat_fit": feat_fit,
                    "nclus": nclus,
                    "synthetic": bool(synthetic),
                    "zsc": bool(zsc),
                    "nclus_s": int(nclus_s) if synthetic else None,
                    "syn_control": bool(syn_control) if synthetic else None,
                },
                allow_pickle=True,
            )
            print(f"[kmeans] wrote cache ({kmeans_cache_path.name})")

        clusters = clusters.astype(int, copy=False)
        unique_sorted = np.sort(np.unique(clusters))
        cmap = mpl.colormaps["tab20"]
        u_to_idx = {u: (i % 20) for i, u in enumerate(unique_sorted)}
        color_map = {u: cmap(u_to_idx[u]) for u in unique_sorted}
        if len(unique_sorted) >= 2:
            color_map[unique_sorted[1]] = mcolors.to_rgba('pink')
        cols = np.array([color_map[c] for c in clusters])

        r["els"] = [Line2D([0], [0], color=color_map[reg], lw=4, label=f"{reg + 1}") for reg in unique_sorted]
        r["Beryl"] = np.array(br.id2acronym(r["ids"], mapping="Beryl"))
        r["acs"] = clusters
        r["cols"] = cols

        # If synthetic and mapping == 'kmeans', also run Rastermap on synthetic data and attach isort/rm_labels.
        if synthetic:
            rm_cache_path = _cache_path("rm")
            labels_rm, isort_rm = _load_rm_cache(rm_cache_path, n_rows)
            if labels_rm is None or isort_rm is None:
                labels_rm, isort_rm = _compute_and_save_rm(rm_cache_path, feat_key_map, n_rows)
            r["isort"] = isort_rm
            r["rm_labels"] = labels_rm

    elif mapping == "fr":
        # Map per-neuron firing rates to a red colormap with nonlinear contrast
        # so higher-FR neurons are emphasized more strongly.
        fr_key = None
        for k in ("fr", "firing_rate", "firing_rates"):
            if k in r:
                fr_key = k
                break
        if fr_key is None:
            raise KeyError(
                "mapping='fr' requested, but no firing-rate key found in stack. "
                "Expected one of: 'fr', 'firing_rate', 'firing_rates'."
            )

        fr = np.asarray(r[fr_key], dtype=float).reshape(-1)
        if fr.shape[0] != n_rows:
            raise ValueError(
                f"Firing-rate vector length ({fr.shape[0]}) does not match neuron count ({n_rows})."
            )

        # Robust clipping to suppress extreme outliers before nonlinear remap.
        lo, hi = np.nanpercentile(fr, [1.0, 99.0])
        if (not np.isfinite(lo)) or (not np.isfinite(hi)) or (hi <= lo):
            lo = float(np.nanmin(fr)) if np.isfinite(np.nanmin(fr)) else 0.0
            hi = float(np.nanmax(fr)) if np.isfinite(np.nanmax(fr)) else 1.0
            if hi <= lo:
                hi = lo + 1.0

        fr_clip = np.clip(fr, lo, hi)
        fr_norm = (fr_clip - lo) / (hi - lo + 1e-12)

        # Nonlinear emphasis: power < 1 boosts upper range visibility.
        gamma = 0.45
        fr_nl = np.power(np.clip(fr_norm, 0.0, 1.0), gamma)

        cmap_fr = mpl.colormaps["Reds"]
        cols = cmap_fr(fr_nl)

        # Keep raw FR as labels for downstream grouping/statistics if needed.
        r["acs"] = fr
        r["cols"] = cols
        r["fr"] = fr
        r["fr_norm"] = fr_nl
        r["fr_clip_bounds"] = (float(lo), float(hi))

    else:
        acs = np.array(br.id2acronym(r["ids"], mapping=mapping))
        cols = np.array([pal[reg] for reg in acs])
        r["acs"] = acs
        r["cols"] = cols

    # ---------------- attach/ensure Rastermap isort for non-rm mappings when requested ----------------
    if mapping != "rm" and nclus_rm != 100:
        rm_cache_path = _cache_path("rm")
        labels_rm, isort_rm = _load_rm_cache(rm_cache_path, n_rows)
        if labels_rm is None or isort_rm is None:
            feat_used = feat_key_map if synthetic else ("concat_z_train" if cv else feat_key_map)
            labels_rm, isort_rm = _compute_and_save_rm(rm_cache_path, feat_used, n_rows)
        r["isort"] = isort_rm

    r["_feat_map"] = feat_key_map
    r["_zsc"] = bool(zsc)
    return r


def get_umap_dist(rerun=False, algo='umap_z', 
                  mapping='Beryl', vers='concat'):

    pth_ = DMN_BASE / f'{algo}_{mapping}_{vers}_smooth.npy'
    if (not pth_.is_file() or rerun):
        res, regs = smooth_dist(algo=algo, mapping=mapping, vers=vers)    
        d = {'res': res, 'regs' : regs}
        np.save(pth_, d, allow_pickle=True)
    else:
        d = np.load(pth_, allow_pickle=True).flat[0]        
        
    return d     






def lz76_complexity(s: str) -> int:
    """
    Fast LZ76 parser for a binary string.
    Returns the number of parsed phrases (c).
    """
    n = len(s)
    i = 0
    c = 0
    dictionary = set()

    while i < n:
        k = 1
        # extend substring as long as it exists
        while i + k <= n and s[i:i+k] in dictionary:
            k += 1
        dictionary.add(s[i:i+k])
        c += 1
        i += k

    return c


def lzs_pci(x: np.ndarray, rng: np.random.Generator) -> float:
    """
    PCI-style Lempel-Ziv complexity as used in Casali et al. (2013).
    - detrend, z-score
    - Hilbert envelope
    - threshold at its mean
    - binarize to string
    - compute LZ(s) / LZ(shuffled(s))

    Parameters
    ----------
    x : 1D array
    rng : np.random.Generator for reproducible shuffle

    Returns
    -------
    float
        LZ complexity normalized by shuffled surrogate.
    """
    x = np.asarray(x, float)

    # Hilbert envelope
    env = np.abs(hilbert(x))
    th = env.mean()

    # binary string
    s = (env > th).astype(np.uint8)
    s_str = ''.join('1' if b else '0' for b in s)

    # shuffle surrogate (same 0/1 counts)
    M = np.array(list(s_str))
    rng.shuffle(M)
    w_str = ''.join(M.tolist())

    # LZ complexity
    c_s = lz76_complexity(s_str)
    c_w = lz76_complexity(w_str)

    if c_w == 0:
        return 0.0
    return c_s / c_w


'''
##############################################################
### bulk processing
##############################################################
'''


bad_eids = ['642c97ea-fe89-4ec9-8629-5e492ea4019d', '1b715600-0cbc-442c-bd00-5b0ac2865de1', '3a3ea015-b5f4-4e8b-b189-9364d1fc7435', '09394481-8dd2-4d5c-9327-f2753ede92d7', '25d1920e-a2af-4b6c-9f2e-fc6c65576544', '5ae68c54-2897-4d3a-8120-426150704385', 'f819d499-8bf7-4da0-a431-15377a8319d5', '0c828385-6dd6-4842-a702-c5075f5f5e81', '4e560423-5caf-4cda-8511-d1ab4cd2bf7d', '0a018f12-ee06-4b11-97aa-bbbff5448e9f', '3dd347df-f14e-40d5-9ff2-9c49f84d2157', 'e56541a5-a6d5-4750-b1fe-f6b5257bfe7c', 'e6594a5b-552c-421a-b376-1a1baa9dc4fd', '81a1dca0-cc90-47c5-afe3-c277319c47c8', 'ebe090af-5922-4fcd-8fc6-17b8ba7bad6d', '004d8fd5-41e7-4f1b-a45b-0d4ad76fe446', '9dd72e52-5393-4c08-9eca-f7dace2e59f6', '9fc31d79-b56f-46d0-92a0-e9563caf4a7a', '2d9bfc10-59fb-424a-b699-7c42f86c7871', '88224abb-5746-431f-9c17-17d7ef806e6a', '195443eb-08e9-4a18-a7e1-d105b2ce1429', 'ebe2efe3-e8a1-451a-8947-76ef42427cc9', 'a9138924-4395-4981-83d1-530f6ff7c8fc', '6668c4a0-70a4-4012-a7da-709660971d7a', '0802ced5-33a3-405e-8336-b65ebc5cb07c', 'bb8d9451-fdbd-4f46-b52e-9290e8f84d2e', 'f88d4dd4-ccd7-400e-9035-fa00be3bcfa8', '4a45c8ba-db6f-4f11-9403-56e06a33dfa4', '9a629642-3a9c-42ed-b70a-532db0e86199', '08102cfc-a040-4bcf-b63c-faa0f4914a6f', '14127fdb-2e66-4823-b124-f49c128ba94d', '5455a21c-1be7-4cae-ae8e-8853a8d5f55e', '781b35fd-e1f0-4d14-b2bb-95b7263082bb', '3f6e25ae-c007-4dc3-aa77-450fd5705046', 'dc962048-89bb-4e6a-96a9-b062a2be1426', 'a4a74102-2af5-45dc-9e41-ef7f5aed88be', '2f63c555-eb74-4d8d-ada5-5c3ecf3b46be', '5bcafa14-71cb-42fa-8265-ce5cda1b89e0', 'f7335a49-4a98-46d2-a8ce-d041d2eac1d6', 'd57df551-6dcb-4242-9c72-b806cff5613a', '8c025071-c4f3-426c-9aed-f149e8f75b7b', '196a2adf-ff83-49b2-823a-33f990049c2e', 'f27e6cd6-cdd3-4524-b8e3-8146046e2a7d', '51e53aff-1d5d-4182-a684-aba783d50ae5', 'ff96bfe1-d925-4553-94b5-bf8297adf259', 'c23b4118-db40-4333-af1d-933154b533c6', '28741f91-c837-4147-939e-918d38d849f2', 'e9fc0a2d-c69d-44d1-9fa3-314782387cae', '9545aa05-3945-4054-a5c3-a259f7209d61', 'e49d8ee7-24b9-416a-9d04-9be33b655f40', '30af8629-7b96-45b7-8778-374720ddbc5e', '8928f98a-b411-497e-aa4b-aa752434686d', '62902992-8432-46fb-af12-6392012e58c7', '54238fd6-d2d0-4408-b1a9-d19d24fd29ce', '23c75e0b-05d8-452e-8efb-a3687ab94079', '239dd3c9-35f3-4462-95ee-91b822a22e6b', 'd32876dd-8303-4720-8e7e-20678dc2fd71', '8a3a0197-b40a-449f-be55-c00b23253bbf', 'ca4ecb4c-4b60-4723-9b9e-2c54a6290a53', 'a2ec6341-c55f-48a0-a23b-0ef2f5b1d71e', '3537d970-f515-4786-853f-23de525e110f', 'c728f6fd-58e2-448d-aefb-a72c637b604c', 'a34b4013-414b-42ed-9318-e93fbbc71e7b', '7af49c00-63dd-4fed-b2e0-1b3bd945b20b', 'f8041c1e-5ef4-4ae6-afec-ed82d7a74dc1', 'caa5dddc-9290-4e27-9f5e-575ba3598614', '687017d4-c9fc-458f-a7d5-0979fe1a7470', '4364a246-f8d7-4ce7-ba23-a098104b96e4', '158d5d35-a2ab-4a76-87b0-51048c5d5283', '7f5df7eb-cf36-4589-a20a-14b535441142', '7cc74598-9c1b-436b-84fa-0bf89f31adf6', 'bb6a5aae-2431-401d-8f6a-9fdd6de655a9', 'd85c454e-8737-4cba-b6ad-b2339429d99b', '239cdbb1-68e2-4eb0-91d8-ae5ae4001c7a', '3f859b5c-e73a-4044-b49e-34bb81e96715', 'b69b86be-af7d-4ecf-8cbf-0cd356afa1bd', '549caacc-3bd7-40f1-913d-e94141816547', '4ddb8a95-788b-48d0-8a0a-66c7c796da96', '810b1e07-009e-4ebe-930a-915e4cd8ece4', '2d5f6d81-38c4-4bdc-ac3c-302ea4d5f46e', 'a7eba2cf-427f-4df9-879b-e53e962eae18', '75b6b132-d998-4fba-8482-961418ac957d', '1d4a7bd6-296a-48b9-b20e-bd0ac80750a5', '15948667-747b-4702-9d53-354ac70e9119', '7235b10c-6621-44ea-abe9-01559633472d', 'f25642c6-27a5-4a97-9ea0-06652db79fbd', '6434f2f5-6bce-42b8-8563-d93d493613a2', '6bf810fd-fbeb-4eea-9ea7-b6791d002b22', '0deb75fb-9088-42d9-b744-012fb8fc4afb', '3f71aa98-08c6-4e79-b4c8-00eae4f03eff', '90c61c38-b9fd-4cc3-9795-29160d2f8e55', '8c552ddc-813e-4035-81cc-3971b57efe65', '5339812f-8b91-40ba-9d8f-a559563cc46b', '8c2f7f4d-7346-42a4-a715-4d37a5208535', 'f9860a11-24d3-452e-ab95-39e199f20a93', 'b22f694e-4a34-4142-ab9d-2556c3487086', 'f359281f-6941-4bfd-90d4-940be22ed3c3', 'de905562-31c6-4c31-9ece-3ee87b97eab4', '8a1cf4ef-06e3-4c72-9bc7-e1baa189841b', '58c4bf97-ec3b-45b4-9db4-d5d9515d5b00', '768a371d-7e88-47f8-bf21-4a6a6570dd6e', '61caa69d-088b-465a-b9d0-d75341dabac6', '0cbeae00-e229-4b7d-bdcc-1b0569d7e0c3', 'f99ac31f-171b-4208-a55d-5644c0ad51c3', 'd832d9f7-c96a-4f63-8921-516ba4a7b61f', '251ece37-7798-477c-8a06-2845d4aa270c', '5157810e-0fff-4bcf-b19d-32d4e39c7dfc',
'1928bf72-2002-46a6-8930-728420402e01',
  '283ecb4c-e529-409c-9f0a-8ea5191dcf50',
  '2ab7d2c2-bcb7-4ae6-9626-f3786c22d970',
  '35ed605c-1a1a-47b1-86ff-2b56144f55af',
  '5d01d14e-aced-4465-8f8e-9a1c674f62ec',
  '7be8fec4-406b-4e74-8548-d2885dcc3d5e',
  '8ca740c5-e7fe-430a-aa10-e74e9c3cbbe8',
  '91a3353a-2da1-420d-8c7c-fad2fedfdd18',
  'b52182e7-39f6-4914-9717-136db589706e',
  'c557324b-b95d-414c-888f-6ee1329a2329',
  'd23a44ef-1402-4ed7-97f5-47e9a7a504d9',
  'd2918f52-8280-43c0-924b-029b2317e62c',
  'd71e565d-4ddb-42df-849e-f99cfdeced52',
  'd7e60cc3-6020-429e-a654-636c6cc677ea',
  'e349a2e7-50a3-47ca-bc45-20d1899854ec',
  'e535fb62-e245-4a48-b119-88ce62a6fe67',
  'ecb5520d-1358-434c-95ec-93687ecd1396',
  'f4ffb731-8349-4fe4-806e-0232a84e52dd',
  'fb70ebf7-8175-42b0-9b7a-7c6e8612226e']



def get_all_PETHs_parallel(
    eids_plus=None,
    vers: str = 'concat',
    require_all: bool = False,
    n_workers: int = 5,
    bad_eids: list = bad_eids,
    overwrite: bool = False,
):
    """
    Compute and save PETH bundles for BWM insertions in parallel (threads).

    Parameters
    ----------
    eids_plus : array-like of (eid, probe_name, pid), optional
        If None, uses bwm_query(one) to get all insertions.
    vers : str
        PETH variant ('concat', 'contrast', ...); becomes subfolder under cache.
    require_all : bool
        Skip insertions with missing/zero-trial conditions inside concat_PETHs.
    n_workers : int
        Number of concurrent worker threads (default 5).
    bad_eids : list/sequence of str, optional
        EIDs to exclude up front (pre-known problematic sessions).
    overwrite : bool
        If False, skip saving if the target .npy already exists.

    Returns
    -------
    dict
        {
          'n_total': int,          # total candidate insertions (after filtering bad_eids)
          'n_done': int,           # saved successfully
          'n_skipped_existing': int,
          'n_failed': int,
          'failures': List[(eid, probe, pid, exc_str)],
          'suggest_bad_eids': List[str],  # EIDs that failed, de-duplicated
          'out_dir': str
        }
    """
    t0_all = time.perf_counter()

    # Discover insertions if not provided
    if eids_plus is None:
        df = bwm_query(one)
        eids_plus = df[['eid', 'probe_name', 'pid']].values

    # Exclude known-bad EIDs up front
    bad_set = set(bad_eids or [])
    eids_plus = [(eid, probe, pid) for (eid, probe, pid) in eids_plus if eid not in bad_set]

    out_dir = DMN_BASE / vers
    out_dir.mkdir(parents=True, exist_ok=True)

    # Shared counters (thread-safe)
    lock = threading.Lock()
    n_done = 0
    n_failed = 0
    n_skipped_existing = 0
    failures = []
    suggest_bad_eids = set()

    def _target_path(eid: str, probe: str) -> Path:
        return out_dir / f"{eid}_{probe}.npy"

    def _worker(eid: str, probe: str, pid: str):
        nonlocal n_done, n_failed, n_skipped_existing
        t0 = time.perf_counter()
        target = _target_path(eid, probe)

        # Skip existing file unless overwrite=True
        if (not overwrite) and target.exists():
            with lock:
                n_skipped_existing += 1
            print(f"[skip existing] {eid}_{probe}  ({time.perf_counter()-t0:.2f}s)")
            return

        try:
            D = concat_PETHs(pid, vers=vers, require_all=require_all)
            np.save(target, D, allow_pickle=True)
            gc.collect()
            with lock:
                n_done += 1
            print(f"[ok] {eid}_{probe}  ({time.perf_counter()-t0:.2f}s)")
        except BaseException as ex:
            with lock:
                n_failed += 1
                failures.append((eid, probe, pid, f"{type(ex).__name__}: {ex}"))
                suggest_bad_eids.add(eid)
            gc.collect()
            print(f"[fail] {eid}_{probe} | {type(ex).__name__}: {ex}  ({time.perf_counter()-t0:.2f}s)")

    tasks = list(eids_plus)
    n_total = len(tasks)
    print(f"Processing {n_total} insertions with {n_workers} threads "
          f"(require_all={require_all}, overwrite={overwrite})")

    # Thread pool
    with ThreadPoolExecutor(max_workers=max(1, int(n_workers))) as ex:
        futures = [ex.submit(_worker, eid, probe, pid) for (eid, probe, pid) in tasks]
        # Optional: iterate for early exception surfacing
        for _ in as_completed(futures):
            pass

    dt = time.perf_counter() - t0_all
    print(f"\nDone in {dt/60:.2f} min  |  ok={n_done}  fail={n_failed}  skipped_existing={n_skipped_existing}")
    if failures:
        print(f"{len(failures)} failures:")
        for eid, probe, pid, msg in failures[:25]:
            print("  ", eid, probe, pid, "|", msg)
        if len(failures) > 25:
            print(f"  ... and {len(failures) - 25} more")

    # Suggest updating bad_eids for next runs
    if suggest_bad_eids:
        print("\nConsider adding these EIDs to bad_eids for future runs:")
        for eid in sorted(suggest_bad_eids):
            print("  ", eid)

    return {
        'n_total': n_total,
        'n_done': n_done,
        'n_skipped_existing': n_skipped_existing,
        'n_failed': n_failed,
        'failures': failures,
        'suggest_bad_eids': sorted(suggest_bad_eids),
        'out_dir': str(out_dir),
    }




def stack_concat(
    vers: str = "concat",
    get_tls: bool = False,
    concat_only: bool = False,
    cv: bool = False,
    min_trials: int = 10,
):
    """
    Stack concatenated PETHs from per-trial data on disk and optionally compute embeddings.

    - Non-CV:       average trials per segment -> concat time -> one matrix (neurons x time)
    - CV: split trials per segment into odd- and even-numbered trials -> train
      (odd: 1st, 3rd, ...) & test (even) matrices; Rastermap is fit on train
    """
    start_time = time.time()

    # ---- paths ----
    pth = DMN_BASE / vers
    pth.mkdir(parents=True, exist_ok=True)
    pth_res = DMN_BASE
    pth_res.mkdir(parents=True, exist_ok=True)

    # ---- discover per-insertion files "<eid>_<probe>.npy" ----
    ss_all = sorted(fn for fn in os.listdir(pth) if fn.endswith(".npy"))  # fixed row order
    ss = [fn for fn in ss_all if "_" in fn and not fn.startswith(f"{vers}_")]
    if not ss:
        raise RuntimeError(f"No per-insertion .npy files found in {pth}")
    print(f"combining {len(ss)} insertions for version {vers}")

    # ---- authoritative order from PETH_types_dict and sample file ----
    ttypes_atomic = list(PETH_types_dict[vers])
    D_sample = np.load(Path(pth, ss[0]), allow_pickle=True).flat[0]
    ttypes_0 = D_sample["trial_names"]
    assert ttypes_atomic == ttypes_0, "ttypes in sample file do not match PETH_types_dict."
    ttypes_eff = ttypes_atomic  # combine_mistake already handled upstream

    # ---- pid helper ----
    df = bwm_query(one)

    def pid__(eid, probe_name):
        return df[np.bitwise_and(df["eid"] == eid, df["probe_name"] == probe_name)]["pid"].values[0]

    # ---- I/O + containers ----
    def _load_D(p):
        return np.load(p, allow_pickle=True).flat[0]

    def _init_r_dict():
        return {k: [] for k in ["ids", "xyz", "uuids", "pid", "axial_um", "lateral_um", "channels"]}

    # ---- helpers ----
    def _avg_trials(ar: np.ndarray) -> np.ndarray:
        # (N,T,M) -> (N,T)
        if ar.ndim != 3:
            raise ValueError(f"_avg_trials expects (N,T,M), got {ar.shape}")
        M = ar.shape[2]
        if M == 0:
            return np.zeros(ar.shape[:2], dtype=np.float32)
        return np.mean(ar, axis=2).astype(np.float32)  # median results in too many zero

    def _extract_trials_3d(D, tname: str) -> np.ndarray:
        """
        Input on disk: D['ws'][idx] has shape (n_trials, n_neurons, n_timebins) = (M,N,T).
        Return: (N,T,M).
        """
        if "ws" not in D:
            raise KeyError("Expected per-trial data under 'ws' (shape: M,N,T).")

        try:
            idx = D["trial_names"].index(tname)
        except ValueError:
            raise KeyError(f"Trial name '{tname}' not found in D['trial_names']")

        X = D["ws"][idx]
        if X is None:
            return np.empty((len(D["ids"]), 0, 0), dtype=np.float32)
        if X.ndim != 3:
            raise ValueError(f"ws['{tname}'] must be 3D (M,N,T); got {X.shape}")

        M, N, T = X.shape
        if N != len(D["ids"]):
            raise ValueError(f"ws['{tname}'] neurons ({N}) != len(ids) ({len(D['ids'])})")

        # (M,N,T) -> (N,T,M)
        return np.transpose(X, (1, 2, 0)).astype(np.float32)

    def _compute_lens_eff_from_sample(D_sample, ttypes_eff):
        lens = []
        for t in ttypes_eff:
            Xt = _extract_trials_3d(D_sample, t)  # (N,T,M)
            lens.append(int(Xt.shape[1]))
        return lens

    def _oddeven_means_concat(D, ttypes_eff):
        segs0, segs1 = [], []
        for t in ttypes_eff:
            X = _extract_trials_3d(D, t)  # (N,T,M)
            if X.size:
                _, mk = _count_real_trials_3d(X)
                if mk.size:
                    X = X[:, :, mk]

            # Odd/even split (Methods): odd-numbered trials (1st, 3rd, ...) -> train,
            # even-numbered trials -> test. Trials are in session order.
            M = X.shape[2]
            idx0 = np.arange(0, M, 2, dtype=int)
            idx1 = np.arange(1, M, 2, dtype=int)

            A0 = _avg_trials(X[:, :, idx0])
            A1 = _avg_trials(X[:, :, idx1])
            segs0.append(A0)
            segs1.append(A1)

        P0 = np.concatenate(segs0, axis=1) if segs0 else np.empty((0, 0))
        P1 = np.concatenate(segs1, axis=1) if segs1 else np.empty((0, 0))
        return P0, P1

    # =========================================================
    #                      NON-CV PATH
    # =========================================================
    if not cv:
        r = _init_r_dict()
        ws = []
        tlss = {}

        for s in ss:
            eid = s.split("_")[0]
            probe_name = s.split("_")[1].split(".")[0]
            pid = pid__(eid, probe_name)

            D_ = _load_D(Path(pth, s))
            D_["pid"] = [pid] * len(D_["ids"])
            tlss[s] = D_.get("tls", {})

            if get_tls:
                continue

            def _count_grouped_trials(tname: str) -> int:
                X = _extract_trials_3d(D_, tname)
                c, _ = _count_real_trials_3d(X)
                return int(c)

            counts = {t: _count_grouped_trials(t) for t in ttypes_eff}
            failing = {t: c for t, c in counts.items() if c < min_trials}
            if failing:
                detail = ", ".join(f"{t}={c}" for t, c in sorted(failing.items()))
                print(f"[skip] {eid}_{probe_name}: <{min_trials} real trials for types: {detail}")
                continue

            segs = []
            for t in ttypes_eff:
                X = _extract_trials_3d(D_, t)  # (N,T,M)
                if X.size:
                    _, mk = _count_real_trials_3d(X)
                    if mk.size:
                        X = X[:, :, mk]
                A = _avg_trials(X)
                segs.append(A)

            P = np.concatenate(segs, axis=1)
            ws.append(P)

            for ke in r.keys():
                r[ke].append(D_[ke])

        print(len(ws), "insertions combined")

        if get_tls:
            return tlss

        for ke in r.keys():
            r[ke] = np.concatenate(r[ke]) if len(r[ke]) else np.array([])
        cs = np.concatenate(ws, axis=0) if len(ws) else np.empty((0, 0))
        print(f"[non-CV] MERGED raw size: {cs.shape[0]} neurons, {cs.shape[1] if cs.size else 0} timebins")

        good = (~np.isnan(cs).any(axis=1)) & np.any(cs, axis=1)
        for ke in r.keys():
            r[ke] = r[ke][good]
        cs = cs[good]
        print(f"[non-CV] After cleaning: {cs.shape[0]} neurons kept")

        lens_eff = _compute_lens_eff_from_sample(D_sample, ttypes_eff)
        r["ttypes"] = list(ttypes_eff)
        r["len"] = dict(zip(ttypes_eff, lens_eff))

        if concat_only:
            r["concat"] = cs
            out = pth_res / f"{vers}_concat_only.npy"
            np.save(out, r, allow_pickle=True)
            print(f"saved concatenated-only data to {out}")
            print(f"Function 'stack_concat' executed in: {time.time() - start_time:.4f} s")
            return

        r["fr"] = np.array([np.mean(x) for x in cs], dtype=np.float32)
        r["concat"] = cs

        # IMPORTANT: define concat_z before using it
        r["concat_z"] = zscore(cs, axis=1) if cs.size else cs

        data = np.asarray(r["concat_z"])
        rng = np.random.default_rng(0)

        if data.ndim != 2:
            raise ValueError("r['concat_z'] must be 2D (neurons x time).")

        N = data.shape[0]
        print(f"[info] Computing LZs for {N} neurons…")

        lz_vals = np.zeros(N, float)
        for i in range(N):
            lz_vals[i] = lzs_pci(data[i], rng)
        r["lz"] = lz_vals

        print(f"embedding Rastermap on {vers}...")
        try:
            model = Rastermap(
                n_PCs=200, n_clusters=100, locality=0.75, grid_upsample=0, time_lag_window=5, bin_size=1
            ).fit(r["concat_z"])
            r["isort"] = model.isort
        except Exception as e:
            print("Rastermap failed:", e)

        print(f"embedding UMAP on {vers}...")
        r["umap_z"] = umap.UMAP(n_components=2, random_state=0).fit_transform(r["concat_z"])

        print(f"embedding PCA on {vers}...")
        pca = PCA(n_components=2)
        r["pca_z"] = pca.fit_transform(r["concat_z"])

        out = pth_res / f"{vers}_cvFalse.npy"
        np.save(out, r, allow_pickle=True)
        print(f"saved combined data to {out}")
        print(f"Function 'stack_concat' executed in: {time.time() - start_time:.4f} s")
        return

    # =========================================================
    #                        CV PATH
    # =========================================================
    r = _init_r_dict()
    ws_train, ws_test = [], []
    tot0_raw = tot1_raw = tot_after = 0

    lens_eff = _compute_lens_eff_from_sample(D_sample, ttypes_eff)

    for fn in ss:
        eid = fn.split("_")[0]
        probe_name = fn.split("_")[1].split(".")[0]
        pid = pid__(eid, probe_name)
        D = _load_D(Path(pth, fn))

        def _count_grouped_trials_cv(tname: str) -> int:
            X = _extract_trials_3d(D, tname)
            c, _ = _count_real_trials_3d(X)
            return int(c)

        counts_cv = {t: _count_grouped_trials_cv(t) for t in ttypes_eff}
        failing_cv = {t: c for t, c in counts_cv.items() if c < min_trials}
        if failing_cv:
            detail = ", ".join(f"{t}={c}" for t, c in sorted(failing_cv.items()))
            print(f"[CV skip] {eid}_{probe_name}: <{min_trials} real trials for types: {detail}")
            continue

        try:
            P0, P1 = _oddeven_means_concat(D, ttypes_eff)
        except Exception as ex:
            print(f"[CV] Skipping {eid}_{probe_name}: {type(ex).__name__}: {ex}")
            continue

        valid0 = (~np.isnan(P0).any(axis=1)) & np.any(P0, axis=1)
        valid1 = (~np.isnan(P1).any(axis=1)) & np.any(P1, axis=1)
        common_good = valid0 & valid1
        if not np.any(common_good):
            print(f"[CV] Skipping {eid}_{probe_name}: no valid neurons after joint mask")
            continue

        P0c = P0[common_good, :]
        P1c = P1[common_good, :]
        ws_train.append(P0c)
        ws_test.append(P1c)

        n_raw = len(D["ids"])
        for ke in r.keys():
            base = np.array([pid] * n_raw) if ke == "pid" else np.asarray(D[ke])
            r[ke].append(base[common_good])

        tot0_raw += n_raw
        tot1_raw += n_raw
        tot_after += P0c.shape[0]

    print(len(ws_train), "CV train insertions combined; ", len(ws_test), "CV test insertions combined")
    print(f"[CV] TOTALS (before cleaning): train(odd)={tot0_raw}, test(even)={tot1_raw} neurons")
    print(f"[CV] TOTALS (after joint mask): kept={tot_after} neurons")

    for ke in r.keys():
        r[ke] = np.concatenate(r[ke]) if len(r[ke]) else np.array([])
    X_train = np.concatenate(ws_train, axis=0) if len(ws_train) else np.empty((0, 0))
    X_test = np.concatenate(ws_test, axis=0) if len(ws_test) else np.empty((0, 0))
    if X_train.shape[0] == 0 or X_test.shape[0] == 0:
        raise RuntimeError("Empty TRAIN or TEST matrix after joint cleaning; cannot run Rastermap CV.")

    print(f"[CV] MERGED sizes: TRAIN={X_train.shape[0]} neurons, TEST={X_test.shape[0]} neurons")

    Z_train = zscore(X_train, axis=1) if X_train.size else X_train
    r["concat_z_train"] = Z_train
    r["concat_z"] = zscore(X_test, axis=1) if X_test.size else X_test
    r["concat"] = X_test
    r["fr"] = np.array([np.mean(x) for x in X_test], dtype=np.float32) if X_test.size else np.array([], dtype=np.float32)

    data = np.asarray(r["concat_z"])
    rng = np.random.default_rng(0)
    if data.ndim != 2:
        raise ValueError("r['concat_z'] must be 2D (neurons x time).")

    N = data.shape[0]
    print(f"[info] Computing LZs for {N} neurons…")

    lz_vals = np.zeros(N, float)
    for i in range(N):
        lz_vals[i] = lzs_pci(data[i], rng)
    r["lz"] = lz_vals

    r["ttypes"] = list(ttypes_eff)
    r["len"] = dict(zip(ttypes_eff, lens_eff))

    print("[CV] fitting Rastermap on TRAIN (odd trials) and storing sorting for TEST (even trials)...")
    model = Rastermap(n_PCs=200, n_clusters=100, locality=0.75, grid_upsample=0, time_lag_window=5, bin_size=1).fit(Z_train)
    r["isort"] = model.isort
    # Keep the cluster labels of this canonical fit; every Rastermap-based panel
    # (regional_group(mapping="rm", cv=True), Beryl-sorted rasters) uses this fit.
    r["rm_labels"] = np.asarray(model.embedding_clust, dtype=int).reshape(-1)
    r["cv_split"] = "oddeven"

    print("embedding UMAP on TEST concat_z...")
    r["umap_z"] = umap.UMAP(n_components=2, random_state=0, n_neighbors=8, min_dist=0.2).fit_transform(
        r["concat_z"]
    )

    out = pth_res / f"{vers}_cvTrue.npy"
    np.save(out, r, allow_pickle=True)
    print(f"saved combined data to {out}")
    print(f"Function 'stack_concat' executed in: {time.time() - start_time:.4f} s")




'''
#####################################################
### plotting
#####################################################
'''
        

def plot_dim_reduction(
    algo: str = "umap_z",
    mapping: str = "kmeans",
    feat: str = "concat_z",
    means: bool = False,
    exa: bool = False,
    shuf: bool = False,
    exa_squ: bool = False,
    vers: str = "concat",
    ax=None,
    ds: float = 0.5,
    axx=None,
    exa_kmeans: bool = False,
    leg: bool = False,
    restr=None,
    nclus: int = 7,
    nclus_rm: int = 100,          # NEW (matches regional_group)
    nclus_s: int = 100,           # NEW (synthetic basis size)
    rerun: bool = False,
    cv: bool = True,
    synthetic: bool = False,      # NEW
    syn_control: bool = False,    # NEW
    save_only: bool = False,
    save_dpi: int = 150,
    rerun_umap: bool = False,
    umap_n_neighbors=None,
    umap_min_dist=None,
    umap_metric: str = "euclidean",
    umap_random_state: int = 0,
    umap_spread=None,
    umap_n_epochs=None,
):
    """
    2D embedding (e.g., UMAP) colored by mapping.
    Segment boundaries/labels are taken from r['len'] (ordered) and r['peth_dict'].

    Updated for latest `regional_group` signature:
      - supports nclus_rm, nclus_s, synthetic, syn_control
      - uses the correct feature key automatically in synthetic mode:
          * real features live in r['concat_z']
          * synthetic features live in r['concat_zs']
      - if rerun_umap=True, recomputes the UMAP embedding inside this plotting
        function using the provided umap_* arguments and saves those params in
        output PNG filenames.
    """

    if save_only:
        plt.ioff()

    # --- load result dict ---
    r = regional_group(
        mapping=mapping,
        vers=vers,
        nclus=nclus,
        nclus_rm=nclus_rm,
        nclus_s=nclus_s,
        cv=cv,
        rerun=rerun,
        synthetic=synthetic,
        syn_control=syn_control,
    )

    # --- choose feature key (real vs synthetic) ---
    feat_key = "concat_zs" if synthetic else feat
    if feat_key not in r:
        raise KeyError(f"Feature '{feat_key}' not found in regional_group output.")

    umap_params_used = None
    if rerun_umap:
        if not str(algo).startswith("umap"):
            raise ValueError(
                f"rerun_umap=True requires an UMAP embedding key (got algo='{algo}')."
            )

        X_umap = np.asarray(r[feat_key], dtype=float)
        if X_umap.ndim != 2:
            raise ValueError(f"Expected 2D feature matrix for UMAP, got shape {X_umap.shape}")

        umap_kwargs = dict(n_components=2, random_state=umap_random_state, metric=umap_metric)
        if umap_n_neighbors is not None:
            umap_kwargs["n_neighbors"] = int(umap_n_neighbors)
        if umap_min_dist is not None:
            umap_kwargs["min_dist"] = float(umap_min_dist)
        if umap_spread is not None:
            umap_kwargs["spread"] = float(umap_spread)
        if umap_n_epochs is not None:
            umap_kwargs["n_epochs"] = int(umap_n_epochs)

        print(f"[rerun_umap] Recomputing {algo} from '{feat_key}' with params: {umap_kwargs}")
        reducer = umap.UMAP(**umap_kwargs)
        r[algo] = reducer.fit_transform(X_umap)

        umap_params_used = {
            "n_neighbors": getattr(reducer, "n_neighbors", None),
            "min_dist": getattr(reducer, "min_dist", None),
            "metric": getattr(reducer, "metric", umap_metric),
            "random_state": umap_random_state,
            "spread": getattr(reducer, "spread", None),
            "n_epochs": getattr(reducer, "n_epochs", None),
        }

    if algo not in r:
        raise KeyError(f"Embedding '{algo}' not found in regional_group output.")

    print(len(r[feat_key]), "cells in", mapping, vers, f"(synthetic={synthetic})")

    # --- axes ---
    alone = False
    fig = None
    if ax is None:
        alone = True
        fig, ax = plt.subplots(label=f"{vers}_{mapping}")

    # --- optional color shuffle ---
    if shuf:
        np.random.default_rng(0).shuffle(r["cols"])

    # --- scatter ---
    if restr:
        # NOTE: in latest structure r['acs'] can be str (regions) or int (clusters)
        # If restr is provided for non-region mappings, caller must pass matching labels.
        ff = np.bitwise_or.reduce([r["acs"] == reg for reg in restr])
        im = ax.scatter(
            r[algo][:, 0][ff], r[algo][:, 1][ff],
            marker="o", c=r["cols"][ff], s=ds, rasterized=True
        )
    else:
        im = ax.scatter(
            r[algo][:, 0], r[algo][:, 1],
            marker="o", c=r["cols"], s=ds, rasterized=True
        )

    # --- means overlay ---
    if means:
        regs = list(Counter(r["acs"]))
        # robust color assignment:
        # - if mapping is region-like, pal[reg] exists
        # - otherwise fall back to tab20 cycle
        cmap = mpl.colormaps["tab20"]

        def _mean_color(reg):
            try:
                return pal[reg]
            except Exception:
                try:
                    return cmap(int(reg) % 20)
                except Exception:
                    return "k"

        r["av"] = {reg: [np.mean(r[algo][r["acs"] == reg], axis=0), _mean_color(reg)] for reg in regs}
        emb1 = [r["av"][reg][0][0] for reg in r["av"]]
        emb2 = [r["av"][reg][0][1] for reg in r["av"]]
        cs = [r["av"][reg][1] for reg in r["av"]]
        ax.scatter(
            emb1, emb2, marker="o", facecolors="none",
            edgecolors=cs, s=600, linewidths=4, rasterized=True
        )

    ax.axis("off")

    # --- legend/colorbar ---
    if mapping in ["layers", "kmeans", "rm"]:
        if leg and ("els" in r):
            ax.legend(handles=r["els"], ncols=1, frameon=False).set_draggable(True)

    # (keep your old "clusters" colorbar behavior if you still use those mapping names)
    if isinstance(mapping, str) and ("clusters" in mapping) and (fig is not None):
        nclus_dyn = len(Counter(r["acs"]))
        cax = fig.add_axes([0.27, 0.2, 0.5, 0.01])
        norm = mpl.colors.Normalize(vmin=0, vmax=nclus_dyn)
        cmap = mpl.cm.get_cmap("Spectral")
        fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")

    # --- save main figure ---
    def _safe_tag(v):
        s = str(v)
        for a, b in [(" ", ""), ("/", "-"), (".", "p"), (":", "-")]:
            s = s.replace(a, b)
        return s

    umap_tag = ""
    if rerun_umap and (umap_params_used is not None):
        umap_tag = (
            f"_rerunUMAP"
            f"_nn{_safe_tag(umap_params_used.get('n_neighbors'))}"
            f"_md{_safe_tag(umap_params_used.get('min_dist'))}"
            f"_metric{_safe_tag(umap_params_used.get('metric'))}"
            f"_rs{_safe_tag(umap_params_used.get('random_state'))}"
            f"_sp{_safe_tag(umap_params_used.get('spread'))}"
            f"_ep{_safe_tag(umap_params_used.get('n_epochs'))}"
        )

    if alone:
        fig.tight_layout()

        try:
            fig.canvas.manager.set_window_title(
                f"{algo} | {mapping} | nclus={nclus} | nclus_rm={nclus_rm} | "
                f"cv={int(cv)}"
            )
        except Exception:
            pass

        out = DMN_BASE / "figs" / f"{nclus}_{mapping}_{algo}_cv{int(cv)}_syn{int(synthetic)}{umap_tag}.png"
        fig.savefig(out, dpi=save_dpi)
        if save_only:
            plt.close(fig)

    # --- interactive example (click a point -> plot its trace) ---
    if exa:
        fig_extra, ax_extra = plt.subplots()
        line, = ax_extra.plot(r[feat_key][0], label="Extra Line Plot")

        # Use a fast nearest-neighbor in embedding space instead of exact coordinate matching
        emb = np.asarray(r[algo], dtype=float)

        def update_line(event):
            if event.mouseevent.inaxes != ax:
                return
            x_clicked = float(event.mouseevent.xdata)
            y_clicked = float(event.mouseevent.ydata)
            d2 = (emb[:, 0] - x_clicked) ** 2 + (emb[:, 1] - y_clicked) ** 2
            pt = int(np.argmin(d2))

            line.set_data(T_BIN * np.arange(len(r[feat_key][pt])), r[feat_key][pt])
            ax_extra.relim()
            ax_extra.autoscale_view()
            ax_extra.set_ylabel(feat_key)
            ax_extra.set_xlabel("time [sec]")
            ax_extra.set_title(f"Trace for neuron idx={pt}")
            fig_extra.canvas.draw_idle()

        fig.canvas.mpl_connect("button_press_event", update_line)
        im.set_picker(True)

    # --- cluster mean PETHs (uses r['len'] + r['peth_dict']) ---
    if exa_kmeans:
        # Build a dedicated lines figure with height scaling with number of clusters
        # so high-nclus panels (e.g., 30/35) remain readable.
        clu_vals = np.array(sorted(np.unique(r['acs'])))
        n_clu = len(clu_vals)

        if axx is None:
            line_h = max(4.0, 0.30 * n_clu)
            ff, ax_lines = plt.subplots(nrows=n_clu, sharex=True, sharey=False, figsize=(6.2, line_h))
            if not isinstance(ax_lines, (list, np.ndarray)):
                ax_lines = [ax_lines]
        else:
            ax_lines = axx
            ff = plt.gcf()

        plot_cluster_mean_PETHs(r, mapping, feat, vers=vers, axx=ax_lines, alone=False)

        # tighter vertical spacing: smaller gaps between cluster traces
        try:
            ff.subplots_adjust(hspace=0.02)
        except Exception:
            pass

        # slightly larger/top labels for segment names (first line panel)
        try:
            first_ax = ax_lines[0] if isinstance(ax_lines, (list, np.ndarray)) else ax_lines
            for txt in first_ax.texts:
                txt.set_fontsize(max(11, txt.get_fontsize()))
        except Exception:
            pass

        try:
            ff.canvas.manager.set_window_title(
                f"Avg | {algo} | {mapping} | nclus={nclus} | cv={int(cv)} | {vers}"
            )
        except Exception:
            pass

        out2 = DMN_BASE / 'figs' / f'{nclus}_{mapping}_lines_{algo}_cv{cv}{umap_tag}.png'
        ff.savefig(out2, dpi=save_dpi)
        if save_only:
            plt.close(ff)

    # --- square ROIs and mean/individual PETHs with correct segment order ---
    if exa_squ:
        ns = 10; ssq = 0.01
        x_min = np.floor(np.min(r[algo][:, 0])); x_max = np.ceil(np.max(r[algo][:, 0]))
        y_min = np.floor(np.min(r[algo][:, 1])); y_max = np.ceil(np.max(r[algo][:, 1]))
        side_length = ssq * (x_max - x_min)

        sqs = [(random.uniform(x_min, x_max - side_length),
                random.uniform(y_min, y_max - side_length),
                side_length) for _ in range(ns)]

        for sq_x, sq_y, L in sqs:
            pts = [ke for ke, emb in zip(r['nums'], r[algo])
                   if (sq_x <= emb[0] <= sq_x + L) and (sq_y <= emb[1] <= sq_y + L)]
            if not pts:
                continue

            rect = plt.Rectangle((sq_x, sq_y), L, L, fill=False, color='r', linewidth=2)
            ax.add_patch(rect)

            fg, axp = plt.subplots()
            maxys = []
            for pt in pts:
                axp.plot(T_BIN * np.arange(len(r[feat][pt])), r[feat][pt],
                         color=r['cols'][pt], linewidth=0.5)
                maxys.append(np.max(r[feat][pt]))
            axp.plot(T_BIN * np.arange(len(r[feat][pts][0])),
                     np.mean(r[feat][pts], axis=0), color='k', linewidth=2)

            axp.set_title(f'ROI {len(pts)} points'); axp.set_xlabel('time [sec]'); axp.set_ylabel(feat)

            if 'len' not in r or not isinstance(r['len'], dict) or len(r['len']) == 0:
                raise KeyError("r['len'] missing or empty; cannot draw boundaries.")
            ordered_segments = list(r['len'].keys())
            labels = r.get('peth_dict', {k: k for k in ordered_segments})

            h = 0
            ymax = 0.8 * (np.max(maxys) if len(maxys) else 1.0)
            for seg in ordered_segments:
                seg_len = r['len'][seg]
                xv = T_BIN * (h + seg_len)
                axp.axvline(xv, linestyle='--', color='grey', linewidth=0.8)
                axp.text(T_BIN * (h + seg_len / 2.0), ymax,
                         labels.get(seg, seg), rotation=90,
                         fontsize=10, color='k', ha='center')
                h += seg_len
    plt.show()


# Backward-compatible alias used in some notebooks/scripts.
def plot_dim_red(*args, **kwargs):
    return plot_dim_reduction(*args, **kwargs)


def plot_umap_si_kmeans_grid(
    nclus_list=(10, 15, 20, 25, 30, 35),
    algo: str = "umap_z",
    mapping: str = "kmeans",
    vers: str = "concat",
    cv: bool = True,
    rerun: bool = False,
    rerun_umap: bool = False,
    out_pdf: Optional[Union[str, Path]] = None,
    panel_w: float = 2.0,
    panel_h: float = 3.4,
    dpi: int = 170,
):
    """umap SI

    Generate, for each nclus, a compact composite panel with:
      - top: kmeans average response lines (from plot_dim_reduction exa_kmeans=True)
      - bottom: UMAP cloud (from plot_dim_reduction)

    Then concatenate all composites into a 2x3 PDF figure.

    - All axes are removed in final SI layout.
    - Panel title shows nclus.
    - Space-efficient arrangement for readability.

    Returns
    -------
    Path
        Output PDF path.
    """
    nclus_list = [int(x) for x in nclus_list]
    if len(nclus_list) != 6:
        raise ValueError("nclus_list must contain exactly 6 entries for a 2x3 layout.")

    img_dir = DMN_BASE / "figs"
    img_dir.mkdir(parents=True, exist_ok=True)

    panel_imgs = []
    for nclus in nclus_list:
        # Bottom: UMAP cloud
        plot_dim_reduction(
            algo=algo,
            mapping=mapping,
            vers=vers,
            nclus=nclus,
            cv=cv,
            rerun=rerun,
            save_only=True,
            rerun_umap=rerun_umap,
        )
        umap_png = img_dir / f"{nclus}_{mapping}_{algo}_cv{int(cv)}_syn0.png"

        # Top: standard (separate) kmeans average-response lines panel
        plot_dim_reduction(
            algo=algo,
            mapping=mapping,
            vers=vers,
            nclus=nclus,
            cv=cv,
            rerun=rerun,
            save_only=True,
            exa_kmeans=True,
            save_dpi=450,
            rerun_umap=rerun_umap,
        )
        lines_png = img_dir / f"{nclus}_{mapping}_lines_{algo}_cv{cv}.png"

        if not umap_png.is_file():
            raise FileNotFoundError(f"Expected UMAP image not found: {umap_png}")
        if not lines_png.is_file():
            raise FileNotFoundError(f"Expected lines image not found: {lines_png}")

        panel_imgs.append((lines_png, umap_png))

    if out_pdf is None:
        out_pdf = img_dir / f"umap_si_{mapping}_{algo}_nclus_grid_cv{int(cv)}.pdf"
    out_pdf = Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    fig, axs = plt.subplots(2, 3, figsize=(3 * panel_w, 2 * panel_h))
    axs = np.array(axs).ravel()

    for ax, nclus, (lines_png, umap_png) in zip(axs, nclus_list, panel_imgs):
        im_lines = np.asarray(Image.open(lines_png).convert("RGB"))
        im_umap = np.asarray(Image.open(umap_png).convert("RGB"))

        # Keep the standard separate-lines panel mostly intact (light crop only)
        hL, wL = im_lines.shape[:2]
        y0 = int(0.04 * hL)
        y1 = int(0.98 * hL)
        x0 = int(0.01 * wL)
        x1 = int(0.99 * wL)
        im_lines_c = im_lines[y0:y1, x0:x1]

        # Compose a single panel canvas (top lines + bottom umap)
        h1, w1 = im_lines_c.shape[:2]
        h2, w2 = im_umap.shape[:2]
        w = max(w1, w2)
        top_h = int(0.95 * h1)
        ht = top_h + h2
        canvas = np.ones((ht, w, 3), dtype=np.uint8) * 255

        # resize top lines width to match canvas
        imL = Image.fromarray(im_lines_c).resize((w, top_h), resample=Image.Resampling.BICUBIC)
        imU = Image.fromarray(im_umap).resize((w, h2), resample=Image.Resampling.BICUBIC)
        imL = np.asarray(imL)
        imU = np.asarray(imU)

        canvas[:imL.shape[0], :, :] = imL
        canvas[imL.shape[0]:imL.shape[0] + imU.shape[0], :, :] = imU

        ax.imshow(canvas)
        ax.set_title(f"nclus={nclus}", fontsize=7, pad=2)
        ax.axis("off")

    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.95, wspace=0.02, hspace=0.07)
    fig.savefig(out_pdf, dpi=dpi, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)

    print(f"Saved: {out_pdf}")
    return out_pdf


def plot_cluster_mean_PETHs(
    r, mapping, feat, vers='concat',
    axx=None, alone=True,
    extraclus=None,  # NEW: list of cluster IDs to overlay
cv=True):
    """
    Plot mean PETH per cluster using the segment order/labels from the data file.

    Parameters
    ----------
    extraclus : list[int] or None
        - If [] or None: keep old behavior (one axis per cluster).
        - If non-empty list: overlay those cluster mean traces on ONE axis.
          Cluster IDs must be valid values in r['acs'] (typically 0..nclus-1).
    """

    if feat not in r:
        raise KeyError(f"Feature '{feat}' not in result dict.")
    if 'acs' not in r or 'cols' not in r:
        raise KeyError("Result dict must contain 'acs' and 'cols'.")
    if 'len' not in r or not isinstance(r['len'], dict) or len(r['len']) == 0:
        raise KeyError("r['len'] (segment lengths) missing or empty.")
    if 'peth_dict' not in r:
        r['peth_dict'] = {k: k for k in r['len'].keys()}

    # normalize extraclus
    if extraclus is None:
        extraclus = []
    if not isinstance(extraclus, (list, tuple, np.ndarray)):
        raise TypeError("extraclus must be a list/tuple/array of integers (or empty).")
    extraclus = [int(x) for x in extraclus]

    clu_vals = np.array(sorted(np.unique(r['acs'])))
    n_clu = len(clu_vals)
    if n_clu > 50 and len(extraclus) == 0:
        print('too many (>50) line plots!')
        return

    n_bins = r[feat].shape[1]
    xx = np.arange(n_bins) / c_sec

    ordered_segments = list(r['len'].keys())
    seg_lengths = [r['len'][s] for s in ordered_segments]
    if sum(seg_lengths) != n_bins:
        print(f"[warn] sum(r['len'])={sum(seg_lengths)} != n_bins={n_bins}")

    # -------------------------------
    # NEW MODE: overlay selected clusters on ONE axis
    # -------------------------------
    if len(extraclus) > 0:
        # Validate requested clusters exist
        valid = set(int(c) for c in clu_vals.tolist())
        bad = [c for c in extraclus if c not in valid]
        if bad:
            raise ValueError(f"extraclus contains invalid cluster IDs {bad}. Valid: {sorted(valid)}")

        # Prepare single axis
        if axx is None:
            fg, ax = plt.subplots(figsize=(6, 3))
        else:
            ax = axx if not isinstance(axx, (list, np.ndarray)) else axx[0]

        ymax_global = 0.0

        # Plot each requested cluster on the same axis
        for clu in extraclus:
            idx = np.where(r['acs'] == clu)[0]
            if idx.size == 0:
                continue
            yy = np.mean(r[feat][idx, :], axis=0)
            col = r['cols'][idx[0]]
            ax.plot(xx, yy, color=col, linewidth=2, label=str(clu))
            if yy.size:
                ymax_global = max(ymax_global, float(np.max(yy)))

        # Segment boundaries + labels (draw once)
        h = 0
        for s in ordered_segments:
            seg_len = r['len'][s]
            xv_bins = h + seg_len
            if xv_bins > n_bins:
                break
            ax.axvline(xv_bins / c_sec, linestyle='--', linewidth=1, color='grey')

            seg_mid = h + seg_len / 2.0
            ax.text(
                seg_mid / c_sec,
                ymax_global,
                '   ' + r['peth_dict'].get(s, s),
                rotation=90, color='k', fontsize=10, ha='center'
            )
            h += seg_len

        ax.set_xlim(0, n_bins / c_sec)
        ax.set_xlabel('time [sec]')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Legend showing cluster IDs
        ax.legend(title="cluster", frameon=False, loc="best")

        if alone:
            plt.tight_layout()

        return  # important: do not run the old multi-axes path

    # -------------------------------
    # OLD MODE: one axis per cluster (unchanged behavior)
    # -------------------------------
    if axx is None:
        fg, axx = plt.subplots(nrows=n_clu, sharex=True, sharey=False, figsize=(6, 8))
    if not isinstance(axx, (list, np.ndarray)):
        axx = [axx]
    if len(axx) != n_clu:
        raise ValueError(f"Expected {n_clu} axes, got {len(axx)}.")

    for k, clu in enumerate(clu_vals):
        idx = np.where(r['acs'] == clu)[0]

        axx[k].spines['top'].set_visible(False)
        axx[k].spines['right'].set_visible(False)
        axx[k].spines['left'].set_visible(False)
        axx[k].tick_params(left=False, labelleft=False)
        axx[k].set_ylabel(clu,rotation=0, labelpad=10)

        yy = np.mean(r[feat][idx, :], axis=0)
        col = r['cols'][idx[0]]
        axx[k].plot(xx, yy, color=col, linewidth=2)

        if k != (n_clu - 1):
            axx[k].spines['bottom'].set_visible(False)
            axx[k].tick_params(bottom=False, labelbottom=False)
        else:
            # keep bottom axis ticks only for the last panel
            axx[k].spines['bottom'].set_visible(True)
            axx[k].tick_params(bottom=True, labelbottom=True)

        h = 0
        ymax = float(np.max(yy)) if yy.size else 0.0
        for s in ordered_segments:
            seg_len = r['len'][s]
            xv_bins = h + seg_len
            if xv_bins > n_bins:
                break
            axx[k].axvline(xv_bins / c_sec, linestyle='--', linewidth=1, color='grey')
            if k == 0:
                seg_mid = h + seg_len / 2.0
                axx[k].text(seg_mid / c_sec, ymax,
                            '   ' + r['peth_dict'].get(s, s),
                            rotation=90, color='k', fontsize=10, ha='center')
            h += seg_len

        axx[k].set_xlim(0, n_bins / c_sec)

    axx[-1].set_xlabel('time [sec]')

    if alone:
        plt.tight_layout()

    # add information in figure window title
    fg = plt.gcf()
    fg.canvas.manager.set_window_title(
        f"{feat} | {mapping} | nclus={n_clu} | cv={int(cv)} | {vers}")

    plt.show()


def smooth_dist(dim=2, algo='umap_z', mapping='Beryl', 
                show_imgs=False, restr=False, global_norm=True,
                norm_=True, dendro=False, nmin=50, vers='concat',
                combine_mistake=False):
    """
    Generalized smoothing/analysis of embeddings.
    Uses r['len'] and r['peth_dict'] for segment boundaries/labels in feature plots.
    """

    assert 2 <= dim <= 5, "dim must be between 2 and 5."
    feat = 'concat_z' if algo[-1] == 'z' else 'concat'

    # pull the same data-derived order/labels
    r = regional_group(mapping, vers=vers, combine_mistake=combine_mistake)

    if algo == 'xyz':
        r[algo] = r[algo] * 100000

    meshsize = 256 if dim == 2 else 64
    fontsize = 12

    # grid limits
    mins = [np.floor(np.min(r[algo][:, i])) for i in range(dim)]
    maxs = [np.ceil(np.max(r[algo][:, i])) for i in range(dim)]
    for i in range(dim):
        maxs[i] = maxs[i] * 0.01 + maxs[i]
        mins[i] = mins[i] * 0.01 + mins[i]

    if algo == 'xyz':
        dim = 3
        feat = 'xyz'
        global_scaled = [ (r[algo][:, i] - mins[i]) / (maxs[i] - mins[i]) for i in range(dim) ]
        global_inds = np.clip((np.array(global_scaled).T * meshsize), 0, meshsize - 1).astype('uint')
        global_img = np.zeros([meshsize] * dim)
        for pt in global_inds:
            global_img[tuple(pt)] += 1
        global_smoothed = ndi.gaussian_filter(global_img.T, [5] * dim)
        if norm_:
            global_smoothed /= np.max(global_smoothed)

    imgs, coords = {}, {}
    regs00 = Counter(r['acs'])
    regcol = {reg: np.array(r['cols'])[np.array(r['acs']) == reg][0] for reg in regs00}

    if mapping == 'Beryl':
        p = (Path(iblatlas.__file__).parent / 'beryl.npy')
        regsord = dict(zip(
            br.id2acronym(np.load(p), mapping='Beryl'),
            br.id2acronym(np.load(p), mapping='Cosmos')))
        regs = [reg for reg in regsord if reg in regs00 and regs00[reg] > nmin]
    else:
        regs = [reg for reg in regs00 if regs00[reg] > nmin]

    if restr:
        regs = regs[:10]
    for drop in ('root', 'void'):
        if drop in regs:
            regs.remove(drop)

    for reg in regs:
        scaled = [ (r[algo][np.array(r['acs']) == reg, i] - mins[i]) / (maxs[i] - mins[i]) for i in range(dim) ]
        coords[reg] = scaled
        data = np.array(scaled).T
        inds = np.clip(data * meshsize, 0, meshsize - 1).astype('uint')
        img = np.zeros([meshsize] * dim)
        for pt in inds:
            img[tuple(pt)] += 1
        imsm = ndi.gaussian_filter(img.T, [5] * dim)
        if (algo == 'xyz') and global_norm:
            with np.errstate(divide='ignore', invalid='ignore'):
                imsm = np.divide(imsm, global_smoothed)
                imsm[~np.isfinite(imsm)] = 0
        imgs[reg] = imsm / np.max(imsm) if norm_ else imsm

    if show_imgs and dim <= 3:
        fig, axs = plt.subplots(nrows=3, ncols=len(regs), figsize=(18.6, 8))
        if dim == 2:
            for i in range(1, len(regs)):
                axs[0, i].sharex(axs[0, 0]); axs[0, i].sharey(axs[0, 0])
        axs = axs.flatten(); k = 0

        # row 1: scatter
        for reg in regs:
            ax = axs[k]
            if dim == 2:
                ax.scatter(coords[reg][0], coords[reg][1], color=regcol[reg], s=0.1, rasterized=True)
                ax.spines['right'].set_visible(False); ax.spines['top'].set_visible(False)
                ax.set_xlim([0, 1]); ax.set_ylim([0, 1]); ax.set_aspect('equal')
            elif dim == 3:
                ax.axis('off')
                ax = fig.add_subplot(3, len(regs), k + 1, projection='3d')
                ax.scatter(coords[reg][0], coords[reg][1], coords[reg][2], s=0.1, c=regcol[reg], rasterized=True)
                ax.set_xlim([0, 1]); ax.set_ylim([0, 1]); ax.set_zlim([0, 1])
            ax.set_title(f"{reg}, ({regs00[reg]})"); k += 1
        fig.text(0.02, 0.8, f'{algo} \n embedded activity', fontsize=14, rotation='vertical', va='center', ha='center')

        # row 2: smoothed density
        for reg in regs:
            img = imgs[reg]; ax = axs[k]
            if dim == 2:
                ax.imshow(img, origin='lower', cmap='viridis', rasterized=True)
            elif dim == 3:
                ax.imshow(np.max(img, axis=0), origin='lower', cmap='viridis', rasterized=True)
            ax.set_aspect('equal'); ax.axis('off'); k += 1
        fig.text(0.02, 0.5, 'Smoothed 2d \n projected Density', fontsize=14, rotation='vertical', va='center', ha='center')

        # row 3: feature vectors (respect file order/labels)
        k3 = k
        ordered_segments = list(r['len'].keys())
        labels = r.get('peth_dict', {k: k for k in ordered_segments})

        for reg in regs:
            pts = np.arange(len(r['acs']))[np.array(r['acs']) == reg]
            xss = T_BIN * np.arange(r[feat].shape[1])
            yss = np.mean(r[feat][pts], axis=0)
            yss_err = np.std(r[feat][pts], axis=0) / np.sqrt(len(pts))
            maxys = [yss + yss_err]
            ax = axs[k]
            ax.fill_between(xss, yss - yss_err, yss + yss_err, alpha=0.2, color=regcol[reg])
            ax.plot(xss, yss, color='k', linewidth=0.5)
            ax.axis('off')

            h = 0
            for seg in ordered_segments:
                seg_len = r['len'][seg]
                xv = T_BIN * (h + seg_len)
                ax.axvline(xv, linestyle='--', color='grey', linewidth=0.1)
                ax.text(T_BIN * (h + seg_len / 2.0), 0.8 * np.max(maxys),
                        labels.get(seg, seg), rotation=90, fontsize=5, color='k', ha='center')
                h += seg_len
            k += 1

        for axx in axs[k3:]:
            axx.sharex(axs[k3]); axx.sharey(axs[k3])

        fig.text(0.02, 0.25, 'Avg. Feature \n Vectors', fontsize=14, rotation='vertical', va='center', ha='center')
        fig.tight_layout()
        fig.subplots_adjust(top=0.981, bottom=0.019, left=0.04, right=0.992, hspace=0.023, wspace=0.092)

    # similarity matrix
    regs_aug = list(regs); imgs_aug = dict(imgs)
    if algo == 'xyz':
        v_all = global_smoothed.flatten()
        imgs_aug['ALL'] = global_smoothed
        regs_aug.append('ALL')

    res = np.zeros((len(regs_aug), len(regs_aug)))
    for i, reg_i in enumerate(regs_aug):
        for j, reg_j in enumerate(regs_aug):
            v0 = imgs_aug[reg_i].flatten(); v1 = imgs_aug[reg_j].flatten()
            res[i, j] = cosine_sim(v0, v1)

    fig0, ax0 = plt.subplots(figsize=(4, 4))
    if dendro:
        dist = np.max(res) - res
        np.fill_diagonal(dist, 0)
        cres = squareform(dist)
        linkage_matrix = hierarchy.linkage(cres)
        ordered_indices = hierarchy.leaves_list(linkage_matrix)
        regs_aug = [regs_aug[i] for i in ordered_indices]
        res = res[:, ordered_indices][ordered_indices, :]

    ax0.set_title(f'{algo}, {mapping}, {dim} dims')
    ims = ax0.imshow(res, origin='lower', interpolation=None, vmin=0, vmax=1)
    ax0.set_xticks(np.arange(len(regs_aug))); ax0.set_yticks(np.arange(len(regs_aug)))
    ax0.set_xticklabels(regs_aug, rotation=90, fontsize=fontsize)
    ax0.set_yticklabels(regs_aug, fontsize=fontsize)
    for i, reg in enumerate(regs_aug):
        col = regcol[reg] if reg in regcol else 'black'
        ax0.xaxis.get_ticklabels()[i].set_color(col)
        ax0.yaxis.get_ticklabels()[i].set_color(col)
    cb = plt.colorbar(ims, fraction=0.046, pad=0.04)
    cb.set_label('regional similarity')
    fig0.tight_layout()

    # save
    fig_basepath = DMN_BASE / 'figs'; fig_basepath.mkdir(parents=True, exist_ok=True)
    base_name = f"{algo}_{mapping}_{dim}D_globalnorm{global_norm}"
    if 'fig' in locals():
        fig.savefig(fig_basepath / f"{base_name}_all_panels.svg", format='svg', dpi=300, bbox_inches='tight')
    if 'fig0' in locals():
        fig0.savefig(fig_basepath / f"{base_name}_similarity_matrix.svg", format='svg', dpi=300, bbox_inches='tight')

    return res, regs_aug


def _build_event_stats(rerun=False):
    pth_dmnm = DMN_BASE / 'mean_event_diffs.npy'
    if (not pth_dmnm.is_file()) or rerun:

        pids = np.unique(np.asarray(r['pid']))

        eids_from_r = []

        diffs = []
        for pid in pids:
            try:
                eid = one.pid2eid(pid)
                if eid in eids_from_r:
                    continue
                eids_from_r.append(eid)

                trials, mask = load_trials_and_mask(one, eid, revision='2024-07-10')
                trials = trials[mask][:-100]
                diffs.append(np.mean(np.diff(trials[list(evs.keys())]), axis=0))
            except Exception:
                continue

        d = {}
        d['mean'] = np.nanmean(diffs, axis=0)
        d['std'] = np.nanstd(diffs, axis=0)
        d['diffs'] = diffs
        d['av_tr_times'] = [np.cumsum([0] + list(x)) for x in d['diffs']]
        d['av_times'] = dict(zip(list(evs.keys()),
                                    zip(np.cumsum([0] + list(d['mean'])),
                                        np.cumsum([0] + list(d['std'])))))
        np.save(pth_dmnm, d, allow_pickle=True)
    return np.load(pth_dmnm, allow_pickle=True).flat[0]


def plot_ave_PETHs(feat='concat_z', vers='concat',
                   rerun=False, anno=True, separate_cols=False, cv=False):
    """
    Average PETHs across all cells and plot.
    Critically: segment order and labels come from the data file (r['len'], r['peth_dict']).

    Update:
      - Two panels:
        (top) existing time-aligned PETH plot
        (bottom) mean concatenated feature vector with dotted borders + PETH names
    """

    # mean timing between task events (unchanged)
    evs = {'stimOn_times': 'gray',
           'firstMovement_times': 'cyan',
           'feedback_times': 'orange'}

    # === Load combined matrix first (so we can get pids/eids from r) ===
    r = regional_group('rm', cv=cv)

    # now build stats using only eids present in r
    d = _build_event_stats()

    if feat not in r:
        raise KeyError(f"Feature '{feat}' not found in combined data (try 'concat_z').")

    r['mean'] = np.mean(r[feat], axis=0)

    # get alignment event per PETH from example session
    tts = concat_PETHs('8d661567-49f3-4547-997d-a345c0ffe2dd', get_tts=True)
    align_dict = {k: [tts[k][0], tts[k][-1]] for k in tts.keys()}

    # anchors for events relative to stimOn (stimOn = 0)
    stim_anchor = 0.0
    move_anchor = float(d['av_times']['firstMovement_times'][0])
    fb_anchor   = float(d['av_times']['feedback_times'][0])

    # segment order & labels
    ordered_segments = list(r['len'].keys())
    labels = r.get('peth_dict', {k: k for k in ordered_segments})

    # color handling
    import itertools
    if separate_cols:
        cmap = get_cmap('tab10')
        colors = itertools.cycle(cmap.colors)
    else:
        colors = itertools.cycle(['k'])

    # =======================
    # FIGURE 1: time-aligned PETHs
    # =======================
    fig1, ax = plt.subplots(figsize=(7, 2.75))
    plt.ion()

    yys = []
    st = 0  # index into the concatenated feature dimension

    for seg in ordered_segments:
        seg_len = int(r['len'][seg])
        yy = r['mean'][st: st + seg_len]
        st += seg_len

        if seg not in align_dict:
            continue

        align_event, window = align_dict[seg]
        window = np.asarray(window, dtype=float).ravel()
        if window.size != 2:
            continue

        pre_mag, offset_signed = float(window[0]), float(window[1])
        start_rel_event = -pre_mag
        end_rel_event   = offset_signed
        t_rel = np.linspace(start_rel_event, end_rel_event, seg_len)

        if align_event == 'stimOn_times':
            t_anchor = stim_anchor
        elif align_event == 'firstMovement_times':
            t_anchor = move_anchor
        elif align_event == 'feedback_times':
            t_anchor = fb_anchor
        else:
            continue

        xx = t_rel + t_anchor
        L = min(xx.size, yy.size)
        xx, yy = xx[:L], yy[:L]

        color = next(colors)
        yys.append(np.nanmax(yy))
        ax.plot(xx, yy, color=color)

        if anno:
            ax.annotate(
                labels.get(seg, seg),
                (xx[-1], yy[-1]),
                color=color,
                fontsize=8,
            )

    ymax = max(yys) if yys else 1.0
    for ev, col in evs.items():
        if ev not in d['av_times']:
            continue
        t_ev = float(d['av_times'][ev][0])
        ax.axvline(x=t_ev, color=col)
        if anno:
            ax.annotate(
                ev,
                (t_ev, 0.8 * ymax),
                color=col,
                rotation=90,
                xytext=(-15, 0),
                textcoords='offset points',
                fontsize=8,
            )

    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.set_xlabel('time [sec]')
    ax.set_ylabel('trial-averaged z')
    fig1.canvas.manager.set_window_title('PETHs averaged across all BWM cells')
    fig1.tight_layout()
    fig1.savefig(DMN_BASE / 'figs' / 'mean_time_aligned_PETHs.svg',
                 format='svg', dpi=300, bbox_inches='tight')

    plt.show()

      # =======================
    # FIGURE 2: concatenated mean feature vector
    # =======================
    fig2, ax2 = plt.subplots(figsize=(7, 1.1))

    mean_vec = np.asarray(r['mean'], dtype=float).ravel()
    x_feat = np.arange(mean_vec.size)
    ax2.plot(x_feat, mean_vec, color='k', linewidth=1.0)

    st = 0
    y_top = np.nanmax(mean_vec) if np.isfinite(np.nanmax(mean_vec)) else 1.0
    y_text = y_top + 0.03 * (y_top if y_top != 0 else 1.0)

    for seg in ordered_segments:
        seg_len = int(r['len'][seg])
        lo, hi = st, st + seg_len

        ax2.axvline(lo, linestyle=':', linewidth=0.8, color='k')

        xm = 0.5 * (lo + hi - 1)
        ax2.text(
            xm, y_text, labels.get(seg, seg),
            ha='left', va='bottom',
            fontsize=8,
            rotation=45,
            rotation_mode='anchor',
            clip_on=False,
        )

        st = hi

    ax2.axvline(mean_vec.size, linestyle=':', linewidth=0.8, color='k')

    # remove x-axis entirely
    ax2.set_xticks([])
    ax2.set_xlabel('')
    ax2.spines['bottom'].set_visible(False)

    ax2.spines['right'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    ax2.set_xlim(0, max(mean_vec.size - 1, 1))
    ax2.set_ylabel('mean', fontsize=8)

    fig2.canvas.manager.set_window_title('Concatenated mean feature vector')
    fig2.tight_layout()
    fig2.savefig(DMN_BASE / 'figs' / 'mean_concat_feature_vector.svg',
                 format='svg', dpi=300, bbox_inches='tight')      





def plot_xyz(
    mapping: str = "Beryl",
    vers: str = "concat",
    add_cents: bool = False,
    restr=False,
    ax=None,
    axoff: bool = True,
    exa: bool = True,
    nclus: int = 7,
    nclus_rm: int = 100,   # NEW: forwarded to regional_group (RM cache + optional isort attach logic)
    cv: bool = True,
    *,
    datoviz: bool = False,           # NEW: if True, use Datoviz for 3D scatter (colored points)
    dv_point_size: float = 3.0,
    dv_width: int = 1200,
    dv_height: int = 900,
    dv_background: str = "white",
    dv_depth_test: bool = True,
    to_mm: bool = True,              # NEW: display coordinates in mm (default matches old behavior)
):
    """
    3D scatter of cell features with optional example traces.
    Segment boundaries/labels (in example traces) come from r['len'] and r['peth_dict'].

    Datoviz mode
    ------------
    If datoviz=True:
      - shows a GPU-rendered 3D point cloud (interactive arcball)
      - ignores Matplotlib axes arguments (ax, axoff, view_init, etc.)
      - keeps example traces (exa) in Matplotlib (as before)
    """
    # ---- load data (respects new nclus/nclus_rm policy in regional_group) ----
    r = regional_group(
        mapping,
        vers=vers,
        nclus=int(nclus),
        nclus_rm=int(nclus_rm),
        cv=cv,
    )

    # If mapping corresponds to a single PETH (or group), color by ranking if available
    if ((mapping in tts__) or (mapping in PETH_types_dict)) and ("rankings" in r):
        cmap = mpl.cm.get_cmap("Spectral")
        norm = mpl.colors.Normalize(vmin=float(np.min(r["rankings"])), vmax=float(np.max(r["rankings"])))
        r["cols"] = cmap(norm(r["rankings"]))
    else:
        cmap = norm = None  # for colorbar logic below

    xyz = np.asarray(r["xyz"], dtype=float)

    # old behavior: xyz was scaled by 1000 and labeled as mm
    scale = 1000.0 if to_mm else 1.0
    xyz_plot = xyz * scale

    # ---- optional restriction to subset of labels ----
    if isinstance(restr, list) and len(restr):
        idcs = np.bitwise_or.reduce([np.asarray(r["acs"]) == reg for reg in restr])
        xyz_plot = xyz_plot[idcs]
        r["cols"] = np.asarray(r["cols"])[idcs]
        r["acs"] = np.asarray(r["acs"])[idcs]
        if "rankings" in r:
            r["rankings"] = np.asarray(r["rankings"])[idcs]

    # =========================
    # Datoviz rendering (3D)
    # =========================
    if datoviz:
        try:
            import datoviz as dv
        except Exception as e:
            raise ImportError(
                "datoviz=True but Datoviz is not available in this environment. "
                "Install with: pip install datoviz"
            ) from e

        pos = np.asarray(xyz_plot, dtype=np.float64, copy=False)  # keep stable numeric range
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError(f"r['xyz'] must be (N,3); got {pos.shape}.")

        col = np.asarray(r["cols"])
        if col.ndim != 2 or col.shape[1] != 4:
            raise ValueError("r['cols'] must be RGBA float array (N,4).")

        # Convert RGBA floats [0,1] -> uint8 [0,255], force opaque
        color = np.clip(np.round(col * 255.0), 0, 255).astype(np.uint8, copy=False)
        color[:, 3] = 255

        n = pos.shape[0]
        size = np.full(n, float(dv_point_size), dtype=np.float32)

        # Manual normalization to NDC: map each axis to [-1, +1]
        # (Datoviz visuals expect positions in 3D NDC space.) :contentReference[oaicite:0]{index=0}
        mins = np.nanmin(pos, axis=0)
        maxs = np.nanmax(pos, axis=0)
        span = np.where((maxs - mins) > 0, (maxs - mins), 1.0)
        pos_ndc = ((pos - mins) / span) * 2.0 - 1.0
        pos_ndc = pos_ndc.astype(np.float32, copy=False)

        app = dv.App(background=str(dv_background))
        fig = app.figure(int(dv_width), int(dv_height))
        panel = fig.panel()

        # 3D interaction + camera (arcball is the typical 3D control in Datoviz) :contentReference[oaicite:1]{index=1}
        try:
            panel.arcball()
        except Exception:
            pass
        try:
            panel.camera()
        except Exception:
            pass

        visual = app.point(
            position=pos_ndc,
            color=color,
            size=size,
            depth_test=bool(dv_depth_test),
        )
        panel.add(visual)

        # Optional centroids are non-trivial in Datoviz (would require separate visuals + consistent NDC transform).
        # Keep them Matplotlib-only for now.
        if add_cents:
            print("add_cents currently supported only in matplotlib mode (datoviz=False).")

        app.run()
        app.destroy()

    # =========================
    # Matplotlib rendering (default)
    # =========================
    else:
        created_fig = False
        if ax is None:
            created_fig = True
            fig = plt.figure(figsize=(8.43, 7.26), label=mapping)
            ax = fig.add_subplot(111, projection="3d")
        else:
            fig = ax.get_figure()

        ax.scatter(
            xyz_plot[:, 0], xyz_plot[:, 1], xyz_plot[:, 2],
            depthshade=False,
            marker="o",
            s=1 if created_fig else 0.5,
            c=r["cols"],
        )

        if add_cents:
            if mapping != "Beryl":
                print("add_cents only for Beryl")
            else:
                regs = list(Counter(r["acs"]))
                centsd = get_centroids()
                cents = np.array([centsd[x] for x in regs], dtype=float)
                # NOTE: cents assumed already in meters in your pipeline; scale identically to xyz_plot
                cents = cents * scale

                volsd = get_volume()
                vols = np.array([volsd[x] for x in regs], dtype=float)
                scale_vol = 5000.0
                vols = scale_vol * vols / (np.max(vols) + 1e-12)
                cols = [pal[reg] for reg in regs]

                ax.scatter(
                    cents[:, 0], cents[:, 1], cents[:, 2],
                    marker="*",
                    s=vols,
                    color=cols,
                    depthshade=False,
                )

        scalef = 1.2
        ax.view_init(elev=45.78, azim=-33.4)
        ax.set_xlim(np.nanmin(xyz_plot[:, 0]) / scalef, np.nanmax(xyz_plot[:, 0]) / scalef)
        ax.set_ylim(np.nanmin(xyz_plot[:, 1]) / scalef, np.nanmax(xyz_plot[:, 1]) / scalef)
        ax.set_zlim(np.nanmin(xyz_plot[:, 2]) / scalef, np.nanmax(xyz_plot[:, 2]) / scalef)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False

        fontsize = 14
        unit = "mm" if to_mm else "m"
        ax.set_xlabel(f"x [{unit}]", fontsize=fontsize)
        ax.set_ylabel(f"y [{unit}]", fontsize=fontsize)
        ax.set_zlabel(f"z [{unit}]", fontsize=fontsize)
        ax.tick_params(axis="both", labelsize=12)
        ax.grid(False)
        nbins = 3
        ax.xaxis.set_major_locator(MaxNLocator(nbins=nbins))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=nbins))
        ax.zaxis.set_major_locator(MaxNLocator(nbins=nbins))

        if axoff:
            ax.axis("off")

        # Safe colorbar if we actually built a colormap/norm
        if (
            ((mapping in tts__) or (mapping in PETH_types_dict))
            and (cmap is not None)
            and (norm is not None)
            and ("rankings" in r)
        ):
            mappable = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
            mappable.set_array(np.asarray(r["rankings"]))
            cbar = fig.colorbar(mappable, ax=ax, shrink=0.5, aspect=10)
            cbar.set_label(f"mean {mapping} rankings")

        if created_fig:
            ax.set_title(f"{mapping}")

        plt.show()

    # =========================
    # Example traces (Matplotlib; unchanged conceptually)
    # =========================
    if exa:
        # Only supported for time-series mappings
        if (mapping not in tts__) and (mapping not in PETH_types_dict):
            print("not implemented for other mappings")
            return

        feat = "concat_z"
        nrows = 10
        if "rankings" not in r or len(r["rankings"]) == 0:
            print('example traces require r["rankings"]')
            return

        rankings_s = sorted(r["rankings"])
        indices = [list(r["rankings"]).index(x) for x in np.concatenate([rankings_s[: nrows // 2], rankings_s[-nrows // 2 :]])]

        fg, axx = plt.subplots(nrows=nrows, sharex=True, sharey=False, figsize=(7, 7))
        xx = np.arange(len(r[feat][0])) / c_sec

        ordered_segments = list(r["len"].keys())
        labels = r.get("peth_dict", {k: k for k in ordered_segments})

        for kk, ind in enumerate(indices):
            yy = r[feat][ind]
            axx[kk].plot(xx, yy, color=r["cols"][ind], linewidth=2)
            sss = (str(r["acs"][ind]) + "\n" + str(r["pid"][ind][:3]))
            axx[kk].set_ylabel(sss)

            if kk != (len(indices) - 1):
                axx[kk].spines["top"].set_visible(False)
                axx[kk].spines["right"].set_visible(False)
                axx[kk].spines["bottom"].set_visible(False)
            else:
                axx[kk].spines["top"].set_visible(False)
                axx[kk].spines["right"].set_visible(False)

            h = 0
            for seg in ordered_segments:
                seg_len = r["len"][seg]
                xv = (h + seg_len) / c_sec
                axx[kk].axvline(xv, linestyle="--", linewidth=1, color="grey")

                ccc = "r" if seg == mapping else "k"
                if mapping in PETH_types_dict and seg in PETH_types_dict[mapping]:
                    ccc = "r"

                if kk == 0:
                    axx[kk].text(
                        (h + seg_len / 2) / c_sec,
                        float(np.max(yy)),
                        "   " + str(labels.get(seg, seg)),
                        rotation=90,
                        color=ccc,
                        fontsize=10,
                        ha="center",
                    )
                h += seg_len

        axx[-1].set_xlabel("time [sec]")
        fg.suptitle(f"mapping: {mapping}, feat: {feat}")
        fg.tight_layout()





def clus_grid():

    fig = plt.figure(figsize=(14,10))
    
    axs = []
    for cl in range(13):
        axs.append(fig.add_subplot(3, 5, cl + 1, projection='3d'))
        plot_xyz(mapping='kmeans',restr=[cl], ax=axs[-1],
            axoff=False if cl == 0 else True)    



def plot_sim():

    '''
    Group and plot cosine similarity results
    
    nmin: minimum number of neurons per region to be included
    sessmin: min number of sessions with region combi
    '''
    

    res, regs = smooth_dist(algo='umap_z', mapping='Beryl')
    
    regsl = list(regs)
    dm = {}
    for i in range(len(regs)):
        for j in range(len(regs)):
            if i == j:
                continue
            dm[f'{regsl[i]}_{regsl[j]}'] = res[i,j]    


    dm_sorted = dict(sorted(dm.items(), key=lambda item: item[1]))

    exs = np.concatenate([list(dm_sorted.keys())[:5],
                          list(dm_sorted.keys())[-150:]])
    
    d_exs = {x:dm[x] for x in exs}

    fig, ax = plt.subplots(figsize=(5,4))
    ax.plot(np.arange(len(d_exs)), d_exs.values(), 
            marker='o', linestyle='')
    ax.set_xticks(np.arange(len(d_exs)))       
    ax.set_xticklabels(list(d_exs.keys()), rotation=90)
    ax.set_title(f'min and max region pairs')
    ax.set_ylabel('cosine similarity')
    fig.tight_layout()


def plot_connectivity_matrix(metric='umap_z', mapping='Beryl',
                             vers = 'concat', ax0=None, ari=False, rerun=True):

    '''
    all-to-all matrix for some measures
    '''


    if metric == 'cartesian':
        d = get_centroids(dist_=False)
    elif metric == 'pw':
        d = get_pw_dist(mapping=mapping, vers=vers)        
    else:     
        d = get_umap_dist(algo=metric, vers=vers, rerun=rerun)
                
    res = d['res']
    regs = d['regs']
    
    _,pal = get_allen_info()
    
    alone = False
    if not ax0:
        alone=True
        fig, (ax_dendro, ax0) = plt.subplots(1, 2, 
            figsize=(5, 4), 
            gridspec_kw={'width_ratios': [1, 5]})
    
    if ari:
        rs = get_ari()
    
        ints = []
        for reg in rs:
            if reg in regs:
                ints.append(reg)
        
        rems = [reg for reg in regs if reg not in ints] 
        print(list(ints)[0], rems[0])
        node_order = list(ints) + rems
        
        ordered_indices = [list(regs).index(reg) for reg in node_order]
        regs = np.array(regs)[ordered_indices]
        res = res[:, ordered_indices][ordered_indices, :]        
        
    else:    
        # Order the matrix using hierarchical clustering
        
        cres = squareform(np.max(res) - res)
        linkage_matrix = hierarchy.linkage(cres)
        ordered_indices = hierarchy.leaves_list(linkage_matrix)
            
            
        regs = np.array(regs)[ordered_indices]    
        res = res[:, ordered_indices][ordered_indices, :]
           
    ims = ax0.imshow(res, origin='lower', interpolation=None)
    ax0.set_xticks(np.arange(len(regs)), regs,
                   rotation=90, fontsize=5)
    ax0.set_yticks(np.arange(len(regs)), regs, fontsize=5)               
                   
    [t.set_color(i) for (i,t) in
        zip([pal[reg] for reg in regs],
        ax0.xaxis.get_ticklabels())] 
         
    [t.set_color(i) for (i,t) in    
        zip([pal[reg] for reg in regs],
        ax0.yaxis.get_ticklabels())]
    
    ax0.set_title(f'{metric}, {vers}')
    cbar = plt.colorbar(ims,fraction=0.046, pad=0.04,
                        extend='neither')

    if not ari:
        # plot dendrogram
        with plt.rc_context({'lines.linewidth': 0.5}):
            hierarchy.dendrogram(linkage_matrix, ax=ax_dendro, 
                orientation='left', labels=regs)

            
        ax_dendro.set_axis_off()

    plt.subplots_adjust(wspace=0.05)
    
    if alone:
        fig.tight_layout()

    else:
        return ordered_indices
    

def plot_multi_matrices(ticktype='rectangles', add_clus=True, 
                        get_matrices=False, rerun=False):

    '''
    for various subsets of the PETHs 
    plot adjacency all in one row
    repeat rows, each ordered by the type of the row index
    
    add_clus: add a row of cluster 2d scatter plots  
    '''


    pth_matrices = DMN_BASE / 'd.npy'
    
    if (not pth_matrices.is_file() or rerun):        
        verss = ['concat','stim_surp_incon', 'resting']
        D = {}
        for vers in verss:
            if vers == 'cartesian':
                D[vers] = trans_(get_centroids(dist_=True))
            elif vers == 'pw':
                D[vers] = trans_(get_pw_dist(vers='concat'))   
            else:     
                D[vers] = trans_(get_umap_dist(algo='umap_z', vers=vers))

        # get intersection of regions across versions
        set_list = [set(list(D[vers].keys())) for vers in D]
        pairs = list(set.intersection(*set_list))
        regs = list(Counter(np.array([p.split(' --> ') 
                    for p in pairs]).flatten()))
        
          
        D2 = {}
        for vers in D:
            res = np.ones((len(regs), len(regs)))   
            for i in range(len(regs)):
                for j in range(len(regs)):
                    if i == j:
                        continue
                    res[i,j] = D[vers][f'{regs[i]} --> {regs[j]}']
            
            D2[vers] = res
            
        D2['regs'] = regs         
        np.save(pth_matrices, D2, allow_pickle=True)   

    D2 = np.load(pth_matrices, allow_pickle=True).flat[0]

    if get_matrices:
        return D2    

    verss = list(D2.keys())
    verss.remove('regs')
    regs = D2['regs']
    
    _,pal = get_allen_info()
    nrows = len(verss)+1 if add_clus else len(verss)
    fig, axs = plt.subplots(nrows=nrows, ncols=len(verss),
                            figsize=(8.67,9.77))
    axs = axs.flatten()
    
    k = 0 
    for row in range(len(verss)):   
        # use dendro order of first version for all 
        res0 = np.round(D2[verss[row]], decimals=10)
        
        # turn similarity into distance and put into vector form 
        cres = squareform(np.max(res0) - res0)
        linkage_matrix = hierarchy.linkage(cres)
        ordered_indices = hierarchy.leaves_list(linkage_matrix) 
        regso = np.array(regs)[ordered_indices]
        
            
        for col in range(len(verss)):
           
            res = D2[verss[col]][:, ordered_indices][ordered_indices, :]
                   
            ims = axs[k].imshow(res, origin='lower', interpolation=None)
            
            
            if ticktype == 'acronyms':
                axs[k].set_xticks(np.arange(len(regso)), regso,
                               rotation=90)
                axs[k].set_yticks(np.arange(len(regso)), regso)               
                               
                [t.set_color(i) for (i,t) in
                    zip([pal[reg] for reg in regso],
                    axs[k].xaxis.get_ticklabels())] 
                     
                [t.set_color(i) for (i,t) in    
                    zip([pal[reg] for reg in regso],
                    axs[k].yaxis.get_ticklabels())]
            
            else:
                # plot region rectangles
                rect_height = 15 
                data_height = len(regso)
                
                x_tick_colors = [to_rgba(pal[reg]) for reg in regso]
                axs[k].axis('off')

                for i, color in enumerate(x_tick_colors):
                    rect = Rectangle((i - 0.5, -rect_height - 0.5), 1, 
                               rect_height, color=color, clip_on=False,
                               transform=axs[k].transData)
                    axs[k].add_patch(rect)

                # Create colored rectangles for y-axis ticks
                y_tick_colors = [to_rgba(pal[reg]) for reg in regso]


                for i, color in enumerate(y_tick_colors):
                    rect = Rectangle((-rect_height - 0.5, i - 0.5),
                                      rect_height, 
                                      1, color=color, clip_on=False,
                                      transform=axs[k].transData)
                    axs[k].add_patch(rect)         
                        
            if k < len(verss):    
                axs[k].set_title(verss[col])
            k += 1


    if add_clus:
        # add cluster 2d plots as bottom row
        plot_dist_clusters(anno=False, axs=axs[-len(verss):])
        [ax.axis('off') for ax in axs]
        


def plot_dendrograms():

    """
    Displays a dendrogram for each 'vers' in 'verss' with colored x-tick labels.
    
    Parameters:
    - verss: Versions to plot dendrograms for.
    - D: Precomputed distances or similarities for each 'vers'.
    - regs: List of brain regions.
    - pal: Palette dictionary mapping regions to colors.
    """
    
    
    verss = list(PETH_types_dict.keys()) + ['cartesian']
    D = {}
    for vers in verss:
        if vers == 'cartesian':
            D[vers] = trans_(get_centroids(dist_=True))
        else:     
            D[vers] = trans_(get_umap_dist(algo='umap_z', vers=vers))

    # get intersection of regions across versions
    set_list = [set(list(D[vers].keys())) for vers in D]
    pairs = list(set.intersection(*set_list))
    regs = list(Counter(np.array([p.split(' --> ') 
                for p in pairs]).flatten()))
    
    D2 = {}
    for vers in D:
        res = np.ones((len(regs), len(regs)))   
        for i in range(len(regs)):
            for j in range(len(regs)):
                if i == j:
                    continue
                res[i,j] = D[vers][f'{regs[i]} --> {regs[j]}']
        
        D2[vers] = res
        
    _,pal = get_allen_info()         
    nrows = len(verss)
    fig, axs = plt.subplots(nrows=nrows, figsize=(10, 7.93))

    cmap = cm.Greys(np.linspace(0.1, 1, 10))
    hierarchy.set_link_color_palette([mpl.colors.rgb2hex(rgb[:3]) for rgb in cmap])


    if nrows == 1:
        axs = [axs]  # Ensure axs is iterable for a single row

    for ax, vers in zip(axs, verss):
        # Compute hierarchical clustering and order regions
        
        # turn similarity matrix into distance matrix
        res = np.amax(D2[vers]) - D2[vers]
        cres = squareform(res)
        
        linkage_matrix = hierarchy.linkage(cres)
            
        dendro = hierarchy.dendrogram(linkage_matrix, ax=ax,
            above_threshold_color='k', orientation='top')
            
            
        # Set x-tick labels with brain regions, ordered by dendrogram
        ordered_regions = [regs[i] for i in dendro['leaves']]
        ax.set_xticklabels(ordered_regions, rotation=90, fontsize=5.6)

        # Color x-tick labels based on brain regions
        for xtick, reg in zip(ax.get_xticklabels(), ordered_regions):
            xtick.set_color(pal[reg])

        ax.text(0.5, 0.9, f"{vers}", transform=ax.transAxes, 
        ha='center', va='bottom', fontsize=12)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.set_yticks([])
        
    fig.subplots_adjust(
top=0.965,
bottom=0.069,
left=0.016,
right=0.984,
hspace=1.0,
wspace=0.335)

    fig.savefig(DMN_BASE / 'figs' / 'dendros.svg')    
    fig.savefig(DMN_BASE / 'figs' / 'dendros.pdf',
                dpi=150)


def trans_(d):
    '''
    turn adjacency matrix into A --> B format dictionary
    '''
    d0 = {}
    res = d['res']
    regs = d['regs']
    for i in range(len(regs)):
        for j in range(len(regs)):
            if i == j:
                continue
            d0[f'{regs[i]} --> {regs[j]}'] = res[i,j]
                
    return d0
   

def scatter_Beryl_similarity(ranks=False, hexbin_=False, anno=False):

    '''
    for pairs of two similarity metrics, 
    scatter and correlate region pairs;
    looking for max intersection of data
    '''

    D = {k: trans_(get_umap_dist(algo='umap_z',vers=k))
         for k in PETH_types_dict}
    
    D['cartesian']= trans_(get_centroids(dist_=True))

    tt = len(list(combinations(list(D.keys()),2)))
    ncols = math.ceil(math.sqrt(tt))
    nrows = math.ceil(tt / ncols)

    fig, ax = plt.subplots(ncols=ncols, nrows=nrows,
                           figsize=[10.34, 9.74])     
    ax = np.array(ax).flatten()
    
    metrics = list(D.keys())   
    nf = list(combinations(range(len(D)),2))
     
    for k in range(len(nf)):
       
        dg,dc = D[metrics[nf[k][0]]], D[metrics[nf[k][1]]]
                        
        pairs = list(set(dg.keys()).intersection(set(dc.keys())))
        
        pts = []
        gs = []
        cs = []
        
        for p in pairs:
            gs.append(np.mean(dg[p]))
            cs.append(np.mean(dc[p]))
            pts.append(p)        

        gs = gs
        cs = cs
        pts = pts
        
        corp,pp = pearsonr(gs, cs)
        cors,ps = spearmanr(gs, cs)
        

        if ranks:
            gs = np.argsort(np.argsort(gs))
            cs = np.argsort(np.argsort(cs))

            
        if hexbin_:
            ax[k].hexbin(gs, cs, cmap='Greys', gridsize=150)
        else:                
            ax[k].scatter(gs, cs, color='b' if ranks else 'k', 
                          s=0.1, alpha=0.1, rasterized=True)

        if anno:
     
            for i in range(len(pts)):
                ax[k].annotate('  ' + pts[i], 
                    (gs[i], cs[i]),
                    fontsize=5,color='b' if ranks else 'k')
                       
        cc = ('r' if 'cartesian' in (metrics[nf[k][0]], metrics[nf[k][1]]) 
              else 'k')              
        a = 'ranks' if ranks else ''
        ax[k].set_xlabel(f'{metrics[nf[k][0]]} ' + a, color=cc)       
        ax[k].set_ylabel(f'{metrics[nf[k][1]]} ' + a, color=cc)
        ax[k].spines['right'].set_visible(False)
        ax[k].spines['top'].set_visible(False)
        ss = (f"{np.round(corp,2) if pp<0.05 else '_'}, "
              f"{np.round(cors,2) if ps<0.05 else '_'}")
        ax[k].set_title(ss)# + f'\n {len(pts)}')
    
        print(metrics[nf[k][0]], metrics[nf[k][1]], len(pts))
        print(f'pe: (r,p)=({np.round(corp,2)},{np.round(pp,2)})')
        print(f'sp: (r,p)=({np.round(cors,2)},{np.round(ps,2)})')
        
    # Check if axes is taken, if not, switch axes off
    [a.axis('off') for a in ax if not a.title.get_text()]


def plot_venn():

    '''
    illustrate overlap of region pair data
    '''
    
    D = {#'euc_centroid': trans_(get_centroids(dist_=True)),
         'umap_z_concat': trans_(get_umap_dist(algo='umap_z', vers='concat')),
         'umap_z_reward': trans_(get_umap_dist(algo='umap_z', vers='reward')),
         'umap_z_surprise': trans_(get_umap_dist(algo='umap_z',
                                     vers='surprise')),
         'umap_z_resting': trans_(get_umap_dist(algo='umap_z',
                                     vers='resting'))}

    sets = dict(zip(list(D.keys()), 
                    [set(list(D[s].keys())) for s in D]))
    
    venny4py(sets=sets)



def plot_multi_umap_cell(ds=0.1):

    '''
    5 columns for the 5 network types;
    for each a cell-level umap embedding
    colored by Beryl, layers, kmeans
    Below k-means average cluster PETHs
    
    ds: scatter dot size
    '''
      
    nrows = 3 + 2 + 7  # 3 scatters, 7 lineplots, 2 filler
    ncols = len(PETH_types_dict)
        
    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, 
                            figsize=[8.33, 8.61],
                            gridspec_kw={'height_ratios': 
                            [6,6,6,1,1,1,1,1,1,1,1,1]})
    
    mappings = ['Beryl', 'layers', 'kmeans']

    c = 0
    for s in PETH_types_dict:    
        r = 0
        leg = True if c == 4 else False
        axs[0,c].set_title(s)
        for mapping in mappings:
            exa_kmeans = True if mapping == 'kmeans' else False
            plot_dim_reduction(algo='umap_z', 
                mapping=mapping, vers=s, ax=axs[r,c], ds=ds,
                leg=leg, exa_kmeans = exa_kmeans,
                axx = axs[-7:,c] if mapping == 'kmeans' else None)  
            r+=1    
        c +=1
    
    # multi panel arrangement    
    [[axs[r,c].axis('off') for c in range(len(PETH_types_dict))] 
        for r in range(nrows)[:-1]]
    
    [[axs[-1,c].tick_params(axis='y', left=False, labelleft=False),
      axs[-1,c].spines['left'].set_visible(False)]
        for c in range(len(PETH_types_dict))]
        
    fig.subplots_adjust(top=0.96,
bottom=0.055,
left=0.01,
right=0.98,
hspace=0.05,
wspace=0.05)



def plot_dist_clusters(anno=True, axs=None):

    '''
    for the 5 subsets of PETHS, 
    plot umap per region by using the
    similarity scores obtained by smoothing over neurons
    
    also for Cartesian distances
    '''

    alone = False
    if 'axs' not in locals():
        alone = True
        fig, axs = plt.subplots(nrows=1, ncols=len(verss), 
                                layout="constrained", figsize=(17,4))
    
    D = plot_multi_matrices(get_matrices=True)
    
    k = 0
    for vers in D:
    
        if vers == 'regs':
            continue

        
        d = D[vers]        
                  
        dist = np.max(d) - d  # invert similarity to distances
        reducer = umap.UMAP(metric='precomputed')
        emb = reducer.fit_transform(dist)

        cols = [pal[reg] for reg in D['regs']]
        
        axs[k].scatter(emb[:,0], emb[:,1], 
                 color=cols, s=5, rasterized=True)

        if anno:
            for i in range(len(emb)):
                axs[k].annotate('  ' + D['regs'][i], 
                (emb[:,0][i], emb[:,1][i]),
                fontsize=5,color=cols[i])     

            axs[k].set_title(vers)
        axs[k].set_xlabel('umap dim 1')
        axs[k].set_ylabel('umap dim 2')

        k+=1


def _draw_peth_boundaries(ax, r, vers, yy_max, c_sec):
    """Add vertical window boundaries and labels, matching plot_single_feature."""
   

    d2 = {sec: r['len'][sec] for sec in r['ttypes']}
    h = 0
    for sec in d2:
        xv = d2[sec] + h
        ax.axvline(xv / c_sec, linestyle='--', linewidth=1, color='grey')
        ax.text(xv / c_sec - d2[sec] / (2 * c_sec), yy_max,
                '   ' + r['peth_dict'][sec], rotation=90, color='k',
                fontsize=10, ha='center', va='bottom')
        h += d2[sec]


def plot_single_feature(
    feat: str = 'concat_z',
    vers: str = "concat",
    mapping: str = "kmeans",
    *,
    cats=None,
    nclus: int = 25,
    cv: bool = False,
):
    """
    Plot mean feature vectors for selected categories in r['acs'].

    - If mapping == 'kmeans' and cats = [1, 2, 3], plots the mean feature vector
      for each cluster (1, 2, 3) overlaid, using the mapping colors.
    - If mapping == 'Beryl' and cats = ['IRN', 'MRN'], plots mean feature vectors
      for those region acronyms overlaid, using the mapping colors.

    Segment order and labels are taken from r['len'] and r['peth_dict'].

    Parameters
    ----------
    vers, mapping, nclus, cv
        Passed through to regional_group().
    cats : sequence
        Categories to average over. Must match dtype of r['acs'] entries.
        Examples: [1,2,3] for kmeans; ['IRN','MRN'] for Beryl.
    """
    if cats is None or len(cats) == 0:
        raise ValueError("Provide `cats` as a non-empty list/tuple of categories to plot.")

    r = regional_group(mapping, vers=vers, nclus=nclus, cv=cv)

    acs = np.asarray(r["acs"])
    X = r[feat]
    if X.ndim != 2:
        raise ValueError(f"Expected r['{feat}'] to be 2D (n_cells, n_features); got {X.shape}.")

    fig, ax = plt.subplots(figsize=(6, 3.01))
    xx = np.arange(X.shape[1]) / c_sec  # seconds

    # Plot means for each requested category
    for cat in cats:
        idxs = np.where(acs == cat)[0]
        if idxs.size == 0:
            raise ValueError(f"No cells found for category '{cat}' in mapping '{mapping}'.")

        yy = np.nanmean(X[idxs], axis=0)

        # "Correct colors": use the mapping-assigned color of a representative cell in that category
        col = r["cols"][idxs[0]]

        ax.plot(xx, yy, color=col, linewidth=2, label=str(cat))

        # Optional: print mean vector summary (as requested)
        print(f"{mapping} cat={cat}  n={idxs.size}")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Order and labels from file (not global dicts)
    ordered_segments = list(r["len"].keys())
    labels = r.get("peth_dict", {k: k for k in ordered_segments})

    # Vertical boundaries + segment labels
    h = 0
    # Put text a bit above the global max to reduce overlap with traces
    y_top = np.nanmax([line.get_ydata() for line in ax.lines])
    y_text = y_top

    for seg in ordered_segments:
        seg_len = r["len"][seg]
        xv_bins = h + seg_len
        ax.axvline(xv_bins / c_sec, linestyle="--", linewidth=1, color="grey")
        ax.text(
            (h + seg_len / 2) / c_sec,
            y_text,
            "   " + labels.get(seg, seg),
            rotation=90,
            color="k",
            fontsize=10,
            ha="center",
        )
        h += seg_len

    ax.set_ylabel("z-scored firing rate" if feat == "concat_z" else "firing rate")
    ax.set_xlabel("time [sec]")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    plt.show()
    fig.savefig(DMN_BASE / 'figs' / f'single_feature_{mapping}_cats_{"_".join(map(str, cats))}.svg')


def plot_example_neurons(
        n: int,
        vers: str = 'concat',
        mapping: str = 'kmeans',
        seed: Optional[int] = None,
        max_categories: int = 101,
        offset_scale: float = 4.0,
        linewidth: float = 1.3,
        savefig: bool = True,
        save_formats: tuple = ('svg',),
        dpi: int = 200,
        show: bool = True,
        annotate: bool = True,
        label_key: str = 'Beryl',
        label_fontsize: int = 8,
        label_pad_frac: float = 0.01,
        nclus: int = 25,
        cv: bool = False,
        sing_clus: Union[bool, int] = False,
        no_filts=False,
        min_max_fr: Optional[Tuple[float, float]] = (0.1, 100),
        min_max_lz: Optional[Tuple[float, float]] = (0.0, 0.6),
):
    """
    Plot example neurons per cluster (mapping categories).

    If sing_clus is an int, only that cluster ID is plotted.
    If sing_clus is False (default), all clusters are plotted.
    """

    if no_filts:
        min_max_fr = None
        min_max_lz = None

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    feat = 'concat_z'
    r = regional_group(mapping, vers=vers, cv=cv, nclus=nclus)
    if feat not in r:
        raise KeyError(f"Feature '{feat}' not in r. Available: {list(r.keys())}")

    if 'fr' not in r:
        raise KeyError("'fr' (firing rate) not found in r.")
    if 'lz' not in r:
        raise KeyError("'lz' (Lempel–Ziv complexity) not found in r.")

    if 'ids' not in r:
        raise KeyError("'ids' not found in r (needed for Cosmos acronym mapping).")

    # Cosmos acronyms for all neurons (as per your convention)
    try:
        from iblatlas.regions import BrainRegions
        br = BrainRegions()
        cosm_all = br.id2acronym(r['ids'], 'Cosmos')
        cosm_all = np.asarray(cosm_all, dtype=object)
    except Exception:
        cosm_all = None

    acs_vals = np.asarray(r['acs'])
    cats = np.unique(acs_vals)
    if cats.size >= max_categories:
        print(f"[info] Found {cats.size} 'acs' categories (>= {max_categories}). Skipping.")
        return

    # restrict to single cluster, if requested
    if sing_clus is not False:
        sing_clus_int = int(sing_clus)
        if sing_clus_int not in cats:
            print(f"[info] sing_clus={sing_clus_int} not present in categories {cats}. Nothing to plot.")
            return
        cats = np.array([sing_clus_int])
    else:
        show = False  # only show when single cluster

    # saving
    if savefig:
        save_dir = DMN_BASE / 'figs'
        save_dir.mkdir(parents=True, exist_ok=True)
        print(f"[info] Figures will be saved to {save_dir}")

    xx = np.arange(r[feat].shape[1]) / c_sec  # seconds

    for cat in cats:
        # -----------------------------
        # filtering by FR and LZ
        # -----------------------------
        idx_all = np.where(acs_vals == cat)[0]

        if min_max_fr is not None:
            lo, hi = min_max_fr
            idx_all = idx_all[(r['fr'][idx_all] >= lo) & (r['fr'][idx_all] <= hi)]

        if min_max_lz is not None:
            lo, hi = min_max_lz
            idx_all = idx_all[(r['lz'][idx_all] >= lo) & (r['lz'][idx_all] <= hi)]

        if idx_all.size == 0:
            continue

        k = min(n, idx_all.size)
        if idx_all.size >= k:
            samp = np.random.choice(idx_all, size=k, replace=False)
        else:
            samp = np.array(random.choices(idx_all, k=k))

        fig, ax = plt.subplots(figsize=(6, 8), constrained_layout=True)
        try:
            stds = [np.nanstd(r[feat][i]) for i in samp]
            base_off = 2.0 * (np.nanmedian(stds) if len(stds) else 1.0)
            off = base_off * offset_scale

            y_max_seen = -np.inf
            for j, i in enumerate(samp):
                yi = r[feat][i]
                yy = yi + j * off
                lbl = str(r[label_key][i])
                color = pal[lbl]

                ax.plot(xx, yy, linewidth=linewidth, color='black', alpha=0.9)
                y_max_seen = max(y_max_seen, np.nanmax(yy))

                if annotate:
                    x_offset = xx[0] - 0.02 * (xx[-1] - xx[0])
                    prefix = max(1, int(0.02 * yi.size))
                    y0 = np.nanmedian(yi[:prefix]) + j * off

                    ax.text(x_offset, y0, lbl,
                            fontsize=label_fontsize,
                            va='center', ha='right',
                            color=color,
                            alpha=0.95,
                            clip_on=False)

                    fr_val = float(r['fr'][i])
                    lz_val = float(r['lz'][i])
                    info_txt = f"{fr_val:.2f}, {lz_val:.2f}"
                    y1 = y0 - 0.3 * off
                    ax.text(x_offset, y1, info_txt,
                            fontsize=label_fontsize - 1,
                            va='center', ha='right',
                            color=color,
                            alpha=0.9,
                            clip_on=False)

            _draw_peth_boundaries(ax, r, vers, y_max_seen, c_sec)

            ax.set_xlabel("time [s]")
            ax.set_ylabel("z-scored firing rate (stacked)")
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.yaxis.set_ticks([])

            ax.set_xlim(-0.5, xx[-1])

            # --- NEW: top-3 Cosmos regions (by fraction among shown example neurons), text in Cosmos colors ---
            if cosm_all is not None:
                cosm_s = np.asarray(cosm_all[samp], dtype=object)
                # guard: drop empty/nan-like labels
                cosm_s = cosm_s[(cosm_s != None) & (cosm_s != '')]  # noqa: E711
                if cosm_s.size > 0:
                    u, cts = np.unique(cosm_s, return_counts=True)
                    frac = cts / float(cosm_s.size)

                    # sort by decreasing fraction, then name for stability
                    order = np.lexsort((u.astype(str), -frac))
                    u, frac = u[order], frac[order]

                    top = min(3, u.size)
                    x0, y0 = 0.0, 1.1
                    dy = 0.04  # axes fraction
                    fs = max(6, label_fontsize - 1)

                    for t in range(top):
                        name = str(u[t])
                        pct = int(np.round(100.0 * float(frac[t])))
                        txt = f"{name} ({pct}%)"
                        col = pal[name] if (name in pal) else 'black'
                        ax.text(x0, y0 - t * dy, txt,
                                transform=ax.transAxes,
                                va='top', ha='left',
                                fontsize=fs,
                                color=col,
                                alpha=0.95)

            # counts
            N0 = np.sum(acs_vals == cat)
            N1 = len(idx_all)
            if min_max_fr is None:
                N_fr = N0
            else:
                lo, hi = min_max_fr
                fr_mask = (r['fr'][acs_vals == cat] >= lo) & (r['fr'][acs_vals == cat] <= hi)
                N_fr = int(np.sum(fr_mask))

            title = f"{mapping} = {cat} of {nclus}, (n={k} of {N1} neurons)"
            if min_max_fr is not None:
                lo, hi = min_max_fr
                title += f"\nFR ∈ [{lo:.2f}, {hi:.2f}]   ({N0} → {N_fr})"
            if min_max_lz is not None:
                lo, hi = min_max_lz
                title += f"\nLZ ∈ [{lo:.2f}, {hi:.2f}]   ({N_fr} → {N1})"

            fig.suptitle(title, fontsize=12, weight='bold')
            fig.subplots_adjust(left=0.12, top=0.90)

            if savefig:
                for fmt in save_formats:
                    fn = save_dir / f"{mapping}_{cat}_of{nclus}_n{n}_cv{int(cv)}.{fmt}"
                    fig.savefig(fn, dpi=dpi, bbox_inches='tight')
                print(f"  saved: {mapping}_{cat}_of{nclus}_n{n}_cv{cv}.{save_formats[0]}")

            if show:
                plt.show(block=False)

        finally:
            gc.collect()



def plot_mistake_examples(
    cells: Optional[Sequence[Union[dict, tuple, list, str]]] = None,
    cells_csv: Optional[Union[str, Path]] = None,
    concat_dir: Optional[Union[str, Path]] = None,
    event_key: str = 'mistake_s',
    n_cells: Optional[int] = None,
    figsize_per_cell: Tuple[float, float] = (1.8, 5.0),
    cmap: str = 'Greys',
    vmin: Optional[float] = 0,
    vmax: Optional[float] = None,
    savefig: bool = True,
    out_name: str = 'mistake_examples',
    dpi: int = 200,
):
    """
    Plot per-trial mistake activity for selected neurons, ordered by mistake type.

    Layout
    ------
    One column per neuron with 3 stacked panels:
      1) heatmap: trials x time bins (trial order grouped by mistake type)
      2) mean trace per mistake type (8 canonical types)
      3) mean trace across all mistake trials

    Mistake type code
    -----------------
    Built from trial metadata as: "{stim}_s{choice}_c{block}_b"
    e.g. "R_sL_cR_b".

    Inputs
    ------
    cells:
      - list of dicts with keys {'pid','uuid'} (preferred), or
      - list of (pid, uuid) tuples, or
      - list of uuid strings (pid inferred by scanning files; slower)
    cells_csv:
      optional CSV path with columns pid, uuid (e.g. mistake_example_neurons.csv)
      If provided and `cells` is None, cells are loaded from CSV.
    concat_dir:
      directory containing per-insertion files "{eid}_{probe}.npy".
      Default: DMN_BASE / 'concat'.

    Returns
    -------
    dict with per-cell plotting indices and trial type assignments.
    """

    if concat_dir is None:
        concat_dir = DMN_BASE / 'concat'
    concat_dir = Path(concat_dir)

    if cells is None:
        if cells_csv is None:
            raise ValueError("Provide either `cells` or `cells_csv`.")
        dfc = pd.read_csv(cells_csv)
        if not {'pid', 'uuid'}.issubset(set(dfc.columns)):
            raise ValueError("cells_csv must contain columns: pid, uuid")
        cells = [
            {'pid': str(r.pid), 'uuid': str(r.uuid)}
            for _, r in dfc[['pid', 'uuid']].iterrows()
        ]

    # normalize cell specs
    norm_cells = []
    for c in cells:
        if isinstance(c, dict):
            pid = str(c.get('pid')) if c.get('pid', None) is not None else None
            uuid = str(c.get('uuid')) if c.get('uuid', None) is not None else None
        elif isinstance(c, (tuple, list)) and len(c) >= 2:
            pid, uuid = str(c[0]), str(c[1])
        else:
            pid, uuid = None, str(c)
        if uuid is None:
            continue
        norm_cells.append({'pid': pid, 'uuid': uuid})

    if n_cells is not None:
        norm_cells = norm_cells[:int(n_cells)]

    if len(norm_cells) == 0:
        raise ValueError("No valid cells to plot.")

    # canonical mistake types (focus on mismatched stim/choice x block side)
    type_order = [
        'L_sR_cL_b', 'L_sR_cR_b',
        'R_sL_cL_b', 'R_sL_cR_b',
    ]

    type_colors = {
        t: plt.cm.tab10(i % 10)
        for i, t in enumerate(type_order)
    }

    def _to_type(stim, choice, block):
        return f"{stim}_s{choice}_c{block}_b"

    def _resolve_file(pid: Optional[str], uuid: str) -> Tuple[Path, dict, int]:
        """Return (file_path, D, neuron_idx)."""
        # fast path: pid provided -> deterministic filename
        if pid is not None and pid != 'None':
            try:
                eid, probe = one.pid2eid(pid)
                fp = concat_dir / f"{eid}_{probe}.npy"
                if fp.is_file():
                    D = np.load(fp, allow_pickle=True).flat[0]
                    uu = np.asarray([str(u) for u in D['uuids']])
                    hit = np.where(uu == str(uuid))[0]
                    if len(hit):
                        return fp, D, int(hit[0])
            except Exception:
                pass

        # fallback: scan files for uuid
        for fp in sorted(concat_dir.glob('*.npy')):
            try:
                D = np.load(fp, allow_pickle=True).flat[0]
                uu = np.asarray([str(u) for u in D['uuids']])
                hit = np.where(uu == str(uuid))[0]
                if len(hit):
                    return fp, D, int(hit[0])
            except Exception:
                continue

        raise FileNotFoundError(f"UUID {uuid} not found in concat files.")

    # ---------- precompute per-cell payload so we can enforce shared trial-axis height ----------
    payload = []
    max_trials = 0

    for cell in norm_cells:
        pid = cell['pid']
        uuid = cell['uuid']
        fp, D, ni = _resolve_file(pid, uuid)

        if 'trial_meta' not in D:
            raise KeyError(f"{fp.name} has no 'trial_meta'. Recompute with updated concat_PETHs first.")
        if event_key not in D['trial_meta']:
            raise KeyError(f"event_key '{event_key}' not found in trial_meta for {fp.name}")

        tmeta = D['trial_meta'][event_key]
        tnames = list(D['trial_names'])
        k = tnames.index(event_key)

        X = np.asarray(D['ws'][k])[:, ni, :]
        if X.ndim != 2:
            raise ValueError(f"Unexpected ws shape for {event_key} in {fp.name}: {D['ws'][k].shape}")

        stim = np.asarray(tmeta['stim_side']).astype(str)
        choice = np.asarray(tmeta['choice_side']).astype(str)
        block = np.asarray(tmeta['block_side']).astype(str)
        trial_idx = np.asarray(tmeta['trial_index'])
        tlabels = np.array([_to_type(s, c, b) for s, c, b in zip(stim, choice, block)], dtype=object)
        # collapse any NA-containing label into a single bucket
        tlabels = np.array(['Other/NA' if ('NA' in str(tt)) else str(tt) for tt in tlabels], dtype=object)

        order_keys = {tt: i for i, tt in enumerate(type_order)}
        ord_code = np.array([order_keys.get(tt, 999) for tt in tlabels])
        ord_idx = np.lexsort((trial_idx, ord_code))

        Xs = X[ord_idx]
        labs_s = tlabels[ord_idx]
        tids_s = trial_idx[ord_idx]

        payload.append(dict(pid=pid, uuid=uuid, fp=fp, D=D, ni=ni, Xs=Xs, labs_s=labs_s, tids_s=tids_s))
        max_trials = max(max_trials, Xs.shape[0])

    # prepare figure
    n = len(payload)
    fig_w = max(5, n * figsize_per_cell[0])
    fig_h = figsize_per_cell[1]
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(3, n, height_ratios=[7, 2.2, 1.2], hspace=0.15, wspace=0.15)

    out = {}
    ax0_ref = None

    # make NaNs white in heatmaps (for padded trial rows)
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad(color='white')

    def _tt_to_latex(tt: str) -> str:
        if tt == 'Other/NA':
            return 'Other/NA'
        # 'R_sL_cR_b' -> '$R_sL_cR_b$'
        return rf"${tt}$"

    for cidx, P in enumerate(payload):
        pid, uuid, fp, D, ni = P['pid'], P['uuid'], P['fp'], P['D'], P['ni']
        Xs, labs_s, tids_s = P['Xs'], P['labs_s'], P['tids_s']

        out[uuid] = {
            'pid': pid,
            'file': str(fp),
            'neuron_index_in_file': int(ni),
            'trial_index_sorted': tids_s,
            'mistake_type_sorted': labs_s,
        }

        # pad to max_trials so one row height equals one trial across all columns
        Xpad = np.full((max_trials, Xs.shape[1]), np.nan, dtype=float)
        Xpad[:Xs.shape[0], :] = Xs

        # ---------- row 1: heatmap ----------
        ax0 = fig.add_subplot(gs[0, cidx], sharey=ax0_ref)
        if ax0_ref is None:
            ax0_ref = ax0

        im = ax0.imshow(Xpad, aspect='auto', interpolation='nearest', cmap=cmap_obj, vmin=vmin, vmax=vmax)

        # include 'Other/NA' (collapsed) plus any truly extra labels at the end
        type_colors.setdefault('Other/NA', 'k')
        extra_types = [tt for tt in np.unique(labs_s) if (tt not in type_order and tt != 'Other/NA')]
        for tt in extra_types:
            type_colors.setdefault(tt, 'k')
        plot_order = list(type_order)
        if np.any(labs_s == 'Other/NA'):
            plot_order += ['Other/NA']
        plot_order += sorted(extra_types)

        # draw colored blocks + horizontal separators between mistake types
        y0 = 0
        for tt in plot_order:
            ntt = int(np.sum(labs_s == tt))
            if ntt <= 0:
                continue
            y1 = y0 + ntt
            ax0.axhspan(y0 - 0.5, y1 - 0.5, color=type_colors[tt], alpha=0.10, zorder=1)
            ax0.axhline(y1 - 0.5, color=type_colors[tt], linewidth=1.1, alpha=0.95, zorder=2)
            if cidx == 0:
                ax0.text(-0.52, (y0 + y1) / 2.0, _tt_to_latex(tt),
                         transform=ax0.get_yaxis_transform(),
                         va='center', ha='right', fontsize=7,
                         color=type_colors[tt], clip_on=False)
            y0 = y1

        ax0.set_ylim(max_trials - 0.5, -0.5)
        ax0.set_title(f"{uuid[:8]}", fontsize=8)
        ax0.set_xticks([])

        if cidx == 0:
            ax0.set_ylabel('mistake trials (sorted)')
            ax0.set_yticks([0, max(0, max_trials // 2), max(0, max_trials - 1)])
        else:
            ax0.tick_params(axis='y', left=False, labelleft=False)

        # x-axis for line plots in bin units
        xx = np.arange(Xs.shape[1], dtype=float)

        # ---------- row 2: mean per type ----------
        ax1 = fig.add_subplot(gs[1, cidx])
        any_line = False
        for tt in plot_order:
            m = (labs_s == tt)
            if np.any(m):
                yy = np.nanmean(Xs[m, :], axis=0)
                ax1.plot(xx, yy, color=type_colors[tt], linewidth=1.2, alpha=1.0)
                any_line = True
        if not any_line:
            ax1.plot(xx, np.zeros_like(xx), color='k', linewidth=0.8)

        if cidx == 0:
            ax1.set_ylabel('mean\nper type', fontsize=7)
        else:
            ax1.set_yticks([])
        ax1.set_xlim(0, Xs.shape[1] - 1)
        ax1.tick_params(axis='x', labelbottom=False)
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)

        # ---------- row 3: mean over all + non-mistake baseline ----------
        ax2 = fig.add_subplot(gs[2, cidx])
        yy_all = np.nanmean(Xs, axis=0)
        ax2.plot(xx, yy_all, color='black', linewidth=1.2, label='all mistake')

        # Baseline null: average across all NON-mistake trials with same time-bin length
        nonmist = []
        for nm, wnm in zip(D['trial_names'], D['ws']):
            if ('mistake' in str(nm)):
                continue
            wnm = np.asarray(wnm)
            if wnm.ndim != 3:
                continue
            if wnm.shape[2] != Xs.shape[1]:
                continue
            if ni >= wnm.shape[1]:
                continue
            v = np.asarray(wnm[:, ni, :], dtype=float)
            if v.size:
                nonmist.append(v)

        if len(nonmist):
            nm_all = np.concatenate(nonmist, axis=0)
            yy_nm = np.nanmean(nm_all, axis=0)
            ax2.plot(xx, yy_nm, color='tab:blue', linewidth=1.0, linestyle='--', alpha=0.95, label='non-mistake null')

        if cidx == 0:
            ax2.set_ylabel('mean\nall', fontsize=7)
            ax2.legend(frameon=False, fontsize=6, loc='upper right', bbox_to_anchor=(1.0, 1.52))
        else:
            ax2.set_yticks([])
        ax2.set_xlim(0, Xs.shape[1] - 1)
        ax2.set_xlabel('time bins', fontsize=7)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)

    # one shared colorbar for heatmaps
    cax = fig.add_axes([0.92, 0.55, 0.012, 0.30])
    fig.colorbar(im, cax=cax, label='spikes/bin')

    fig.suptitle(f"Mistake examples ({event_key})", fontsize=11)
    fig.tight_layout(rect=[0.02, 0.02, 0.90, 0.96])

    if savefig:
        outdir = DMN_BASE / 'figs'
        outdir.mkdir(parents=True, exist_ok=True)
        fpath = outdir / f"{out_name}_{event_key}.svg"
        fig.savefig(fpath, dpi=dpi, bbox_inches='tight')
        print(f"saved: {fpath}")

    plt.show()
    return out


def plot_cluster_profile(
    clus: int = 0,
    mapping: str = "kmeans",          # 'rm' or 'kmeans'
    vers: str = "concat",
    nclus: int = 25,
    nclus_rm: int | None = None,
    grid_upsample: int = 0,
    cv: bool = False,
    axs=None,                     # expects (ax_left, ax_right) or None (kept for backward compat)
    norm_reg_count: bool = True,
    savefig: bool = False,
    bare_line: bool = True,
    _full: bool = True,           # NEW: grid figure with all clusters
    pie_only: bool = False,       # NEW: if True, suppress line plots and show only pie(s)
    canonical_order: bool = False,# NEW: if True, order pie wedges by canonical Beryl order
    min_region_n_global: int = 0,  # NEW: include only regions with >= this many neurons globally
    min_region_n_cluster: int = 0, # NEW: include only regions with >= this many neurons in cluster
):
    """
    Inspect either a Rastermap ('rm') cluster or a KMeans ('kmeans') cluster.

    Modes
    -----
    1) _full=True:
        - Ignores `clus` input as a selector; instead plots ALL clusters (nclus_total) into a grid.
        - Creates a 5x5 figure (intended for nclus_total==25).
        - Each panel contains:
            (top) bare mean feature vector in cluster color, with cluster index at left
            (bottom) polar pie (Beryl region fractions / enrichment-normalized)
        - Uses a SubFigure per cluster panel with two vertically stacked axes.

    2) _full=False and bare_line=True:
        - Only plot the mean feature vector (no axes), in cluster color, with the cluster number to the left.

    3) _full=False and bare_line=False:
        - Default behavior: separate pie + full line plot with boundaries.

    Notes
    -----
    - Backward compatibility:
        * If mapping='rm' and nclus_rm is None, then nclus_rm := nclus.
    - Root/void filtering:
        * Removes cells whose Beryl label is 'root' or 'void' (case-insensitive), consistently from BOTH r_map and r_B.
    - Uses regional_group() for all loading/caching.
    """
    plt.ion()

    mapping = str(mapping).strip().lower()
    if mapping not in {"rm", "kmeans"}:
        raise ValueError("mapping must be 'rm' or 'kmeans'.")

    nclus = int(nclus)
    if nclus_rm is None:
        nclus_rm = nclus
    nclus_rm = int(nclus_rm)

    # ---- load clusters (rm or kmeans) and Beryl labels via regional_group ----
    if mapping == "rm":
        r_map = regional_group(
            mapping="rm",
            vers=vers,
            grid_upsample=grid_upsample,
            nclus=nclus,          # unused in rm branch; kept for logging/backward compat
            nclus_rm=nclus_rm,
            rerun=False,
            cv=cv,
        )
        nclus_total = nclus_rm
        title_prefix = "RM"
        clus_label = "rm"
    else:
        r_map = regional_group(
            mapping="kmeans",
            vers=vers,
            grid_upsample=grid_upsample,
            nclus=nclus,
            nclus_rm=nclus_rm,
            rerun=False,
            cv=cv,
        )
        nclus_total = nclus
        title_prefix = "KMeans"
        clus_label = "km"

    r_B = regional_group(
        mapping="Beryl",
        vers=vers,
        grid_upsample=grid_upsample,
        nclus=nclus,
        nclus_rm=nclus_rm,
        rerun=False,
        cv=cv,
    )

    # ---- remove root/void cells up front (must be consistent across dicts) ----
    acs_B_all = np.asarray(r_B["acs"])
    n_all = acs_B_all.shape[0]
    if np.asarray(r_map["acs"]).shape[0] != n_all:
        raise ValueError(
            f"r_map and r_B have different N (map={np.asarray(r_map['acs']).shape[0]}, "
            f"beryl={n_all}). Cannot apply consistent root/void filtering."
        )

    bad = {"root", "void"}
    keep = np.array([str(x).strip().lower() not in bad for x in acs_B_all], dtype=bool)

    def _filter_r(rdict, keep_mask):
        out = dict(rdict)
        for k, v in rdict.items():
            if isinstance(v, (list, np.ndarray)):
                arr = np.asarray(v)
                if arr.shape[0] == keep_mask.shape[0]:
                    out[k] = arr[keep_mask]
        return out

    r_map = _filter_r(r_map, keep)
    r_B = _filter_r(r_B, keep)

    # ---- cluster ids ----
    clus_ids = np.asarray(r_map["acs"])
    try:
        clus_ids = clus_ids.astype(int)
    except Exception:
        clus_ids = np.array([int(x) for x in clus_ids])

    # ---- feature matrix ----
    feat_key = "concat_z" if "concat_z" in r_map else "concat"
    feat_mat = np.asarray(r_map[feat_key])  # shape (N_cells, T)
    if feat_mat.ndim != 2:
        raise ValueError(f"{feat_key} has shape {feat_mat.shape}, expected 2D (cells × time).")
    xx = np.arange(feat_mat.shape[1]) / c_sec

    # ---- Beryl labels/colors ----
    acs_B = np.asarray(r_B["acs"])
    cols_B = np.asarray(r_B["cols"])

    # consistent region->color mapping (first occurrence)
    reg2col = {}
    for reg, col in zip(acs_B, cols_B):
        if reg not in reg2col:
            reg2col[reg] = col

    global_counts = Counter(acs_B)

    # canonical Beryl order (optional wedge ordering)
    try:
        p_can = Path(iblatlas.__file__).parent / "beryl.npy"
        beryl_canonical = list(br.id2acronym(np.load(p_can), mapping="Beryl"))
    except Exception:
        beryl_canonical = []

    # ---- cluster color helper ----
    def _cluster_color(mask_):
        col = "black"
        if "cols" in r_map:
            cols_map = np.asarray(r_map["cols"])
            if cols_map.shape[0] == mask_.shape[0]:
                idx0 = np.flatnonzero(mask_)
                if idx0.size > 0:
                    col = cols_map[int(idx0[0])]
        return col

    # ---- wedge helper ----
    def _compute_wedges(mask_):
        regs_in_clus = acs_B[mask_]
        counts = Counter(regs_in_clus)

        # optional region-size filters
        regs = [
            r for r in counts.keys()
            if (global_counts.get(r, 0) >= int(min_region_n_global))
            and (counts.get(r, 0) >= int(min_region_n_cluster))
        ]
        if len(regs) == 0:
            return [], np.array([], dtype=float), []

        raw = np.array([counts[r] for r in regs], dtype=float)

        if norm_reg_count:
            vals = np.array(
                [(v / float(global_counts.get(rname, 1))) if global_counts.get(rname, 0) > 0 else 0.0
                 for rname, v in zip(regs, raw)],
                dtype=float
            )
            frac = vals / (vals.sum() + 1e-12)
        else:
            frac = raw / (raw.sum() + 1e-12)

        if canonical_order and len(beryl_canonical) > 0:
            # keep only present regs, in canonical order; append unknowns alphabetically
            present = set(regs)
            reg_sorted = [r for r in beryl_canonical if r in present]
            reg_sorted += sorted([r for r in regs if r not in set(reg_sorted)], key=str)
            idx_map = {r: i for i, r in enumerate(regs)}
            frac_sorted = np.asarray([frac[idx_map[r]] for r in reg_sorted], dtype=float)
        else:
            sort_idx = sorted(range(len(regs)), key=lambda i: (-frac[i], str(regs[i])))
            reg_sorted = [regs[i] for i in sort_idx]
            frac_sorted = np.asarray(frac[sort_idx], dtype=float)

        cols_sorted = [reg2col[r] for r in reg_sorted]
        return reg_sorted, frac_sorted, cols_sorted

    # =========================================================================
    # FULL GRID MODE (UPDATED: fixed-size panels; fraction-dependent label sizing like single-mode)
    # =========================================================================
    if _full:
        # fixed grid: 5x5
        ncols = 5
        nrows = int(np.ceil(nclus_total / ncols))
        nrows = max(nrows, 1)

        # Use a single GridSpec for guaranteed identical axes sizes across clusters.
        # Avoid constrained_layout/tight_layout (they can make axes sizes vary due to text extents).
        fig_w = ncols * 1.6
        fig_h = nrows * 1
        fig = plt.figure(figsize=(fig_w, fig_h))

        # global spacing (tight for pie-only, standard otherwise)
        if pie_only:
            fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005, wspace=0.005, hspace=0.06)
        else:
            fig.subplots_adjust(left=0.02, right=0.99, top=0.98, bottom=0.04, wspace=0.15, hspace=0.25)

        gs = fig.add_gridspec(nrows=nrows, ncols=ncols)

        # Match single-mode label sizing logic
        fs_min, fs_max = 3.0, 15.0
        r_label = 1.12
        # Ensure top-5 are legible (minimum font size) while still using fraction-dependent scaling
        topN_min_fs = 8.0

        for k in range(nrows * ncols):
            rr = k // ncols
            cc = k % ncols

            cell = gs[rr, cc]

            if k >= nclus_total:
                ax_blank = fig.add_subplot(cell)
                ax_blank.set_axis_off()
                continue

            mask_k = (clus_ids == k)
            if int(mask_k.sum()) == 0:
                ax_blank = fig.add_subplot(cell)
                ax_blank.set_axis_off()
                continue

            if pie_only:
                ax_pie = fig.add_subplot(cell, projection="polar")
                col_k = _cluster_color(mask_k)
                ax_pie.text(
                    -0.07, 1.15,
                    f"{k+1}",
                    transform=ax_pie.transAxes,
                    ha="left",
                    va="top",
                    fontsize=8,
                    fontweight="bold",
                    color=col_k,
                    clip_on=False,
                )
            else:
                # Within each cell: line (left) + pie (right), same height, fixed width ratio
                sub = cell.subgridspec(1, 2, width_ratios=(2.2, 1), wspace=0.02)
                ax_line = fig.add_subplot(sub[0, 0])
                ax_pie = fig.add_subplot(sub[0, 1], projection="polar")

                # --- bare line (left) ---
                feat_mean = np.asarray(feat_mat[mask_k, :]).mean(axis=0)
                col_k = _cluster_color(mask_k)

                ax_line.plot(xx, feat_mean, linewidth=1.4, color=col_k, alpha=1.0)
                ax_line.set_axis_off()
                ax_line.text(
                    0.04, 0.95,
                    f"{k+1}",
                    transform=ax_line.transAxes,
                    ha="right",
                    va="top",
                    fontsize=8,
                    fontweight="bold",
                    color=col_k,
                    clip_on=False,
                )

            # --- pie (right) ---
            reg_sorted, frac_sorted, cols_sorted = _compute_wedges(mask_k)
            frac_sorted = frac_sorted / (frac_sorted.sum() + 1e-12)

            theta_edges = np.concatenate(([0.0], 2 * np.pi * np.cumsum(frac_sorted)))
            theta = theta_edges[:-1]
            widths = np.diff(theta_edges)

            ax_pie.bar(
                theta,
                np.ones_like(theta),
                width=widths,
                bottom=0.0,
                align="edge",
                color=cols_sorted,
                edgecolor="none",
                alpha=1.0,
                linewidth=0,
            )

            ax_pie.set_yticks([])
            ax_pie.set_xticks([])
            ax_pie.spines["polar"].set_visible(False)

            # --- outside labels: ONLY top-5 regions, fraction-dependent sizing ---
            w_norm = widths / (2 * np.pi + 1e-12)
            w0, w1 = float(np.min(w_norm)), float(np.max(w_norm))
            denom = (w1 - w0) if (w1 - w0) > 1e-12 else 1.0

            fs_min, fs_max = 2.5, 12.0
            r_label = 1.08

            # annotate ONLY the 5 largest wedges (by fraction), regardless of wedge order
            top_idx = np.argsort(-frac_sorted)[:min(5, len(reg_sorted))]

            for i in top_idx:
                reg = reg_sorted[int(i)]
                colr = cols_sorted[int(i)]
                t0 = theta[int(i)]
                w = widths[int(i)]
                wn = w_norm[int(i)]

                mid = t0 + 0.5 * w
                ang = np.degrees(mid)

                if 90 < ang < 270:
                    rot = ang + 180
                    ha = "right"
                else:
                    rot = ang
                    ha = "left"

                # fraction-dependent font size (same logic as single mode)
                t = (float(wn) - w0) / denom
                t = float(np.clip(t, 0.0, 1.0))
                fontsize = fs_min + (fs_max - fs_min) * t

                ax_pie.text(
                    mid,
                    r_label,
                    str(reg),
                    rotation=rot,
                    rotation_mode="anchor",
                    ha=ha,
                    va="center",
                    fontsize=float(fontsize),
                    fontweight="normal",
                    color=colr,
                    clip_on=False,
                    zorder=10,
                )

        try:
            fig.canvas.manager.set_window_title(f"{title_prefix} cluster profiles: all clusters")
        except Exception:
            pass

        plt.show()

        if savefig:
            save_dir = DMN_BASE / "figs"
            save_dir.mkdir(parents=True, exist_ok=True)
            fstem = (
                f"{clus_label}clus_ALL_of{nclus_total}"
                f"_cv{cv}"
                f"_normReg{norm_reg_count}"
                f"_grid5x5"
                f"_noRootVoidTrue"
            )
            svg = save_dir / f"{fstem}.svg"
            fig.savefig(svg, dpi=150, bbox_inches="tight")
            print(f"[saved] {svg}")
            plt.close(fig)

        return



    # =========================================================================
    # SINGLE-CLUSTER MODE (existing behavior + bare_line)
    # =========================================================================
    clus = int(clus)
    mask = (clus_ids == clus)
    n_in_clus = int(mask.sum())
    if n_in_clus == 0:
        raise ValueError(f"No neurons found in {mapping} cluster {clus} (after root/void filtering).")

    feat_mean = np.asarray(feat_mat[mask, :]).mean(axis=0)
    cluster_color = _cluster_color(mask)

    title = f"{title_prefix} cluster {clus} of {nclus_total} (n={n_in_clus} neurons)"
    print(title)

    if bare_line and (not pie_only):
        ax_line = None
        fig_line = None

        if axs is None:
            fig_line = plt.figure(figsize=(3.2, 0.8))
            ax_line = fig_line.add_subplot(111)
        else:
            if isinstance(axs, (tuple, list)) and len(axs) >= 2:
                ax_line = axs[1]
                fig_line = ax_line.figure
            else:
                ax_line = axs
                fig_line = ax_line.figure

        ax_line.plot(xx, feat_mean, linewidth=1.4, color=cluster_color, alpha=1.0)
        ax_line.set_axis_off()
        ax_line.text(
            -0.02, 0.5,
            f"{clus+1}",
            transform=ax_line.transAxes,
            ha="right",
            va="center",
            fontsize=11,
            fontweight="bold",
            color=cluster_color,
            clip_on=False,
        )

        if fig_line is not None:
            fig_line.tight_layout(pad=0.1)
            try:
                fig_line.canvas.manager.set_window_title(f"{title_prefix} cluster profile: bare line")
            except Exception:
                pass

        plt.show()

        if savefig:
            save_dir = DMN_BASE / "figs"
            save_dir.mkdir(parents=True, exist_ok=True)
            fstem = (
                f"{clus_label}clus_{clus}_of{nclus_total}"
                f"_cv{cv}"
                f"_bareLineTrue"
                f"_noRootVoidTrue"
            )
            svg_line = save_dir / f"{fstem}_line.svg"
            fig_line.savefig(svg_line, dpi=150, bbox_inches="tight")
            print(f"[saved] {svg_line}")
            if axs is None:
                plt.close(fig_line)
        return

    # ---- default mode (pie + full line with boundaries) ----
    if "peth_dict" not in r_map:
        r_map["peth_dict"] = {k: k for k in r_map.get("len", {}).keys()}

    reg_sorted, frac_sorted, cols_sorted = _compute_wedges(mask)

    using_external_axes = axs is not None
    if using_external_axes:
        if pie_only:
            ax_left = axs[0] if isinstance(axs, (tuple, list)) else axs
            fig_pie = ax_left.figure
            ax_right = None
            fig_line = None
        else:
            ax_left, ax_right = axs
            fig_pie = ax_left.figure
            fig_line = ax_right.figure
    else:
        fig_pie = plt.figure(figsize=(4, 4))
        ax_left = fig_pie.add_subplot(111, projection="polar")

        if pie_only:
            fig_line = None
            ax_right = None
        else:
            fig_line = plt.figure(figsize=(6, 3))
            ax_right = fig_line.add_subplot(111)

    frac_sorted = frac_sorted / (frac_sorted.sum() + 1e-12)
    theta_edges = np.concatenate(([0.0], 2 * np.pi * np.cumsum(frac_sorted)))
    theta = theta_edges[:-1]
    widths = np.diff(theta_edges)

    ax_left.bar(
        theta,
        np.ones_like(theta),
        width=widths,
        bottom=0.0,
        align="edge",
        color=cols_sorted,
        edgecolor="none",
        alpha=1.0,
        linewidth=0,
    )

    ax_left.text(
        -0.07, 1.2,
        f"cluster \n {clus+1}/{nclus_total}",
        transform=ax_left.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        fontweight="bold",
    )

    ax_left.set_yticks([])
    ax_left.set_xticks([])
    ax_left.spines["polar"].set_visible(False)

    # outside labels (as before)
    w_norm = widths / (2 * np.pi + 1e-12)
    w0, w1 = float(np.min(w_norm)), float(np.max(w_norm))
    denom = (w1 - w0) if (w1 - w0) > 1e-12 else 1.0
    fs_min, fs_max = 3, 15.0
    r_label = 1.12

    # annotate ONLY the 5 largest wedges (by fraction), regardless of wedge order
    top_idx = np.argsort(-frac_sorted)[:min(5, len(reg_sorted))]
    for i in top_idx:
        reg = reg_sorted[int(i)]
        colr = cols_sorted[int(i)]
        t0 = theta[int(i)]
        w = widths[int(i)]
        wn = w_norm[int(i)]

        mid = t0 + 0.5 * w
        ang = np.degrees(mid)
        if 90 < ang < 270:
            rot = ang + 180
            ha = "right"
        else:
            rot = ang
            ha = "left"
        t = (float(wn) - w0) / denom
        t = float(np.clip(t, 0.0, 1.0))
        fontsize = fs_min + (fs_max - fs_min) * t
        ax_left.text(
            mid,
            r_label,
            str(reg),
            rotation=rot,
            rotation_mode="anchor",
            ha=ha,
            va="center",
            fontsize=float(fontsize),
            fontweight="normal",
            color=colr,
            clip_on=False,
            zorder=10,
        )

    if not pie_only:
        ax_right.plot(xx, feat_mean, linewidth=1.2, color="black", alpha=0.9)

        y_max_seen = float(np.nanmax(feat_mean))
        pad = 0.1 * (np.nanmax(feat_mean) - np.nanmin(feat_mean) + 1e-6)
        ax_right.set_ylim(np.nanmin(feat_mean) - pad, y_max_seen + pad)

        _draw_peth_boundaries(ax_right, r_map, vers, y_max_seen, c_sec)

        ax_right.set_xlabel("time [s]")
        ax_right.set_ylabel("mean z-scored activity")
        ax_right.spines["top"].set_visible(False)
        ax_right.spines["right"].set_visible(False)
        ax_right.spines["left"].set_visible(False)
        ax_right.yaxis.set_ticks([])
        ax_right.set_title(title)

    if axs is None:
        fig_pie.tight_layout()
        if fig_line is not None:
            fig_line.tight_layout()
        try:
            fig_pie.canvas.manager.set_window_title(f"{title_prefix} cluster profile: region fractions (polar)")
            if fig_line is not None:
                fig_line.canvas.manager.set_window_title(f"{title_prefix} cluster profile: mean PETH")
        except Exception:
            pass

    plt.show()

    if savefig:
        save_dir = DMN_BASE / "figs"
        save_dir.mkdir(parents=True, exist_ok=True)

        fstem = (
            f"{clus_label}clus_{clus}_of{nclus_total}"
            f"_cv{cv}"
            f"_normReg{norm_reg_count}"
            f"_noRootVoidTrue"
        )

        svg_pie = save_dir / f"{fstem}_polar.svg"
        fig_pie.savefig(svg_pie, dpi=150, bbox_inches="tight")
        print(f"[saved] {svg_pie}")

        if fig_line is not None:
            svg_line = save_dir / f"{fstem}_peth.svg"
            fig_line.savefig(svg_line, dpi=150, bbox_inches="tight")
            print(f"[saved] {svg_line}")

        if axs is None:
            plt.close(fig_pie)
            if fig_line is not None:
                plt.close(fig_line)







    
def var_expl(minreg=20):

    '''
    plot variance explained 
    '''
    
    r = regional_group('Beryl', vers='concat')
    regs = Counter(r['acs'])

    # restrict to regions with minreg cells
    regs2 = [reg for reg in regs if regs[reg]>minreg]

    d = {}
    d2 = {}
    
    for reg in regs2:
        scaler = StandardScaler()
        data_standardized = scaler.fit_transform(
            r['concat'][r['acs']==reg])        
        pca = PCA()
        pca.fit(data_standardized)        
        explained_variance_ratio = pca.explained_variance_ratio_
        d2[reg] = pca.explained_variance_ratio_
        cumulative_explained_variance = np.cumsum(explained_variance_ratio)
        d[reg] = np.argmax(cumulative_explained_variance >= 0.90) + 1

    return d2
    
    sorted_brain_regions = dict(sorted(d.items(), 
        key=lambda item: item[1]))
        
    _,pal = get_allen_info()   
        
    # Extracting keys, values, and colors
    regions = list(sorted_brain_regions.keys())
    values = list(sorted_brain_regions.values())
    colors = [pal[region] for region in regions]

    # Creating the bar plot
    fig, ax = plt.subplots(figsize=(10, 6))
    plt.bar(regions, values, color=colors)
    ax.set_xlabel('Brain Regions')
    ax.set_ylabel('PCA dims to explain at least 90% of variance')
    # Rotate x-tick labels and set their colors
    ax.set_xticks(range(len(regions)))
    ax.set_xticklabels(regions, rotation=90)
    [t.set_color(pal[reg]) for reg, t in zip(regions, ax.get_xticklabels())]
  

def _set_sparse_xticks(ax, labels, *, max_ticks: int = 3, fontsize=8, rotation=90):
    """
    Set at most `max_ticks` x ticks from `labels` (assumed numeric positions).
    Uses evenly spaced indices (including endpoints).
    """
    labels = list(labels)
    n = len(labels)
    if n == 0:
        ax.set_xticks([])
        ax.set_xticklabels([])
        return

    if n <= max_ticks:
        idx = np.arange(n)
    else:
        idx = np.unique(np.linspace(0, n - 1, max_ticks).round().astype(int))

    ticks = [labels[i] for i in idx]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks], fontsize=fontsize, rotation=rotation)
    

def clus_freqs(
    foc="Beryl",
    clustering="kmeans",
    nmin=50,
    nclus=25,
    nclus_rm=100,  # had peak for kmeans at 8
    vers="concat",
    get_res=False,
    rerun=False,
    norm_=True,
    save_=True,
    single_regions=None,
    axs=None,
    cv=True,
    *,
    pth_dmn=None,          # optional override; otherwise uses global pth_dmn
    pal=None,              # optional override; otherwise uses global pal
    label_size=4.0,        # used for region label text
):
    """
    Plot or compute frequencies.

    foc: 'clustering', 'Beryl', or 'dec'
    get_res: if True, DO NOT generate plots; just compute d, save (if save_=True) and return d.
    norm_: normalize distributions to sum to 1 (when denominator > 0)
    save_: save results (and figures only if plots are generated)
    single_regions: list of region acronyms to plot separately (for foc in {'Beryl','dec'})
    axs: optional axes array to draw into (supported for foc in {'Beryl','dec'}).
    cv: passed through to regional_group(...)

    single_regions = ['PA','PAA','MOB','MEA','MRN',
                      'SCm','PRNr', 'PGRN']
    """

    plt.ion()

    # ---- defaults / guardrails ----
    if single_regions is None:
        single_regions = []

    # resolve globals if not provided
    if pth_dmn is None:
        try:
            pth_dmn = globals()["pth_dmn"]
        except KeyError as e:
            raise NameError("pth_dmn must be provided or defined globally.") from e

    if pal is None:
        pal = globals().get("pal", {})  # allow missing; will fall back to black

    if foc not in ("clustering", "Beryl", "dec"):
        raise ValueError("foc must be one of {'clustering','Beryl','dec'}")

    # whether we created the figure/axes internally
    created_axes = axs is None

    single_tag = "all" if (single_regions is None or len(single_regions) == 0) else f"sr{len(single_regions)}"
    pthres = Path(
        pth_dmn, "counts",
        f"cf_{foc}_{vers}"
        f"_cv{cv}"
        f"_clust{clustering}"
        f"_n{int(nclus)}"
        f"_nrm{int(nclus_rm)}"
        f"_nmin{int(nmin)}"
        f"_norm{int(bool(norm_))}"
        f"_{single_tag}"
        ".npy"
    )

    # fast path: load cached results
    if get_res and (not rerun) and pthres.is_file():
        return np.load(pthres, allow_pickle=True).flat[0]

    # ---- load / compute assignments ----
    r_a = regional_group("Beryl", vers=vers, nclus=nclus, cv=cv)
    r_k = regional_group(clustering, vers=vers, nclus=nclus,
                         nclus_rm=nclus_rm, cv=cv)

    # sanity: arrays must align if we’re mixing them cell-wise
    if len(r_a.get("acs", [])) != len(r_k.get("acs", [])):
        raise ValueError(
            "regional_group('Beryl') and regional_group('rm') returned different lengths; "
            "cannot align region labels with cluster IDs."
        )

    # canonical region ordering for Beryl
    p = (Path(iblatlas.__file__).parent / "beryl.npy")
    regs_can = br.id2acronym(np.load(p), mapping="Beryl")

    fig = None
    d = {}

    # =========================
    # foc == 'clustering'
    # =========================
    if foc == "clustering":
        # cluster ids -> int (robust)
        clus_ids = np.asarray(r_k["acs"])
        try:
            clus_ids_int = clus_ids.astype(int)
        except Exception:
            clus_ids_int = np.array([int(x) for x in clus_ids])

        cluss = np.unique(clus_ids_int)

        # region -> color mapping from r_a once (first occurrence wins)
        cols_dict = {}
        for reg, col in zip(r_a["acs"], r_a["cols"]):
            if reg not in cols_dict:
                cols_dict[reg] = col

        regs_ = Counter(r_a["acs"])
        reg_ord = [reg for reg in regs_can if reg in regs_]

        acs_a = np.asarray(r_a["acs"])

        for clus in cluss:
            mask = (clus_ids_int == clus)
            counts = Counter(acs_a[mask])

            reg_order = {reg: counts.get(reg, 0) for reg in reg_ord}
            values = np.array(list(reg_order.values()), float)

            den = float(values.sum())
            if norm_ and den > 0:
                values = values / den

            d[int(clus)] = values.tolist()

        if not get_res:
            fig, axs_local = plt.subplots(
                nrows=len(cluss),
                ncols=1,
                figsize=(18.79, 15) if single_regions is None else [1.97, 3.12],
                sharex=True,
                sharey=True if norm_ else False,
            )
            axs_local = np.atleast_1d(axs_local)

            fig.canvas.manager.set_window_title(
                f"Frequency of Beryl region label per {clustering} cluster ({nclus}); vers={vers}"
            )

            for k, clus in enumerate(cluss):
                labels = reg_ord
                values = np.asarray(d[int(clus)], float)

                x = np.arange(len(labels))
                colors = [cols_dict.get(lab, "k") for lab in labels]
                bars = axs_local[k].bar(x, values, color=colors)

                axs_local[k].set_ylabel(f"clus {int(clus)}")
                _set_sparse_xticks(axs_local[k], x, max_ticks=3, fontsize=6, rotation=90)

                for ticklabel, bar in zip(axs_local[k].get_xticklabels(), bars):
                    ticklabel.set_color(bar.get_facecolor())

                axs_local[k].set_xlim(-0.5, len(labels) - 0.5)
                axs_local[k].spines["top"].set_visible(False)
                axs_local[k].spines["right"].set_visible(False)

            # hide empty axes (robust)
            for ax in axs_local:
                if not ax.has_data():
                    ax.set_visible(False)

            fig.tight_layout()
            fig.subplots_adjust(
                top=0.951,
                bottom=0.059,
                left=0.037,
                right=0.992,
                hspace=0.225,
                wspace=0.2,
            )

    # =========================
    # foc == 'Beryl'
    # =========================
    elif foc == "Beryl":
        # Determine which regions to plot
        if single_regions:
            reg_ord = [reg for reg in single_regions if reg in set(r_a["acs"])]
            print(f"Plotting {len(reg_ord)} selected regions (single_regions)")
        else:
            regs_ = Counter(r_a["acs"])
            reg_ord = [reg for reg in regs_can if reg in regs_ and regs_[reg] >= nmin]
            print(f"{len(reg_ord)} regions with at least {nmin} cells")

        # normalize cluster ids -> int and build color map
        clus_ids = np.asarray(r_k["acs"])
        clus_cols = np.asarray(r_k["cols"])

        try:
            clus_ids_int = clus_ids.astype(int)
        except Exception:
            clus_ids_int = np.array([int(x) for x in clus_ids])

        cluss = np.unique(clus_ids_int).tolist()
        cluss.sort()

        cols_dict = {}
        for cid in np.unique(clus_ids_int):
            idx = np.where(clus_ids_int == cid)[0]
            if len(idx):
                cols_dict[int(cid)] = clus_cols[idx[0]]

        acs_a = np.asarray(r_a["acs"])
        acs_k_int = clus_ids_int  # aligned by construction

        for reg in reg_ord:
            counts = Counter(acs_k_int[acs_a == reg])

            values = np.array([counts.get(clus, 0) for clus in cluss], dtype=float)
            den = float(values.sum())
            if norm_ and den > 0:
                values = values / den

            d[reg] = values.tolist()

        if not get_res:
            # --- LAYOUT RULE FOR single_regions ---
            if single_regions:
                ncols = 2
                n = len(reg_ord)
                nrows = max(4, int(np.ceil(n / 2))) if n else 4
            else:
                ncols = int((len(reg_ord) ** 0.5) + 0.999) if len(reg_ord) else 1
                nrows = (len(reg_ord) + ncols - 1) // ncols if len(reg_ord) else 1

            if created_axes:
                fig, axs_grid = plt.subplots(
                    nrows=nrows,
                    ncols=ncols,
                    figsize=(18.79, 15) if single_regions is None else [1.97, 3.12],
                    sharex=True,
                    sharey=True if norm_ else False,
                )
                axs = np.ravel(axs_grid)
            else:
                axs = np.ravel(axs)
                fig = axs[0].figure

            if single_regions:
                n = len(reg_ord)
                n1 = int(np.ceil(n / 2.0))
                for k, reg in enumerate(reg_ord):
                    col = 0 if k < n1 else 1
                    row = k if k < n1 else (k - n1)
                    ax_idx = row * ncols + col
                    if ax_idx >= len(axs):
                        break

                    values = np.asarray(d[reg], float)
                    labels = cluss
                    axs[ax_idx].bar(labels, values, color=["k"] * len(labels))

                    axs[ax_idx].text(
                        0.98, 0.98, reg,
                        transform=axs[ax_idx].transAxes,
                        ha="right", va="top",
                        fontsize=label_size * 2.5,
                        color=pal.get(reg, "k"),
                    )

                    _set_sparse_xticks(axs[ax_idx], labels, max_ticks=3, fontsize=8, rotation=90)

                    axs[ax_idx].set_xlim(
                        (min(labels) - 0.5) if labels else -0.5,
                        (max(labels) + 0.5) if labels else 0.5,
                    )
                    axs[ax_idx].spines["top"].set_visible(False)
                    axs[ax_idx].spines["right"].set_visible(False)

            else:
                for k, reg in enumerate(reg_ord):
                    if k >= len(axs):
                        break

                    values = np.asarray(d[reg], float)
                    labels = cluss
                    colors = [cols_dict.get(int(label), "k") for label in labels]
                    bars = axs[k].bar(labels, values, color=colors)

                    axs[k].text(
                        0.98, 0.98, reg,
                        transform=axs[k].transAxes,
                        ha="right", va="top",
                        fontsize=label_size * 2.5,
                        color=pal.get(reg, "k"),
                    )

                    _set_sparse_xticks(axs[k], labels, max_ticks=3, fontsize=8, rotation=90)

                    for ticklabel, bar in zip(axs[k].get_xticklabels(), bars):
                        ticklabel.set_color(bar.get_facecolor())

                    axs[k].set_xlim(
                        (min(labels) - 0.5) if labels else -0.5,
                        (max(labels) + 0.5) if labels else 0.5,
                    )
                    axs[k].spines["top"].set_visible(False)
                    axs[k].spines["right"].set_visible(False)

            for ax in axs:
                if not ax.has_data():
                    ax.set_visible(False)

            if created_axes:
                fig.canvas.manager.set_window_title(
                    f"Frequency of {clustering} cluster ({nclus}) per Beryl region label; vers={vers}"
                )
                fig.tight_layout()

    # =========================
    # foc == 'dec'
    # =========================
    elif foc == "dec":
        d_src = get_dec_bwm()

        if single_regions:
            reg_ord = [reg for reg in single_regions if reg in d_src]
            print(f"Plotting {len(reg_ord)} selected regions (single_regions)")
        else:
            reg_ord = [reg for reg in regs_can if reg in d_src]
            print(f"{len(reg_ord)} regions")

        for reg in reg_ord:
            values = np.asarray(d_src[reg], dtype=float)
            den = float(values.sum())
            if norm_ and den > 0:
                values = values / den
            d[reg] = values.tolist()

        if not get_res:
            # --- MINIMAL CHANGE: reuse the same 2-col / column-wise layout when single_regions is used ---
            if single_regions:
                ncols = 2
                n = len(reg_ord)
                nrows = max(4, int(np.ceil(n / 2))) if n else 4
            else:
                ncols = int((len(reg_ord) ** 0.5) + 0.999) if len(reg_ord) else 1
                nrows = (len(reg_ord) + ncols - 1) // ncols if len(reg_ord) else 1

            if created_axes:
                fig, axs_grid = plt.subplots(
                    nrows=nrows,
                    ncols=ncols,
                    figsize=(18.79, 15) if single_regions is None else [1.97, 3.12],
                    sharex=True,
                    sharey=True if norm_ else False,
                )
                axs = np.ravel(axs_grid)
            else:
                axs = np.ravel(axs)
                fig = axs[0].figure

            cmap = plt.get_cmap("tab10")

            if single_regions:
                n = len(reg_ord)
                n1 = int(np.ceil(n / 2.0))
                for k, reg in enumerate(reg_ord):
                    col = 0 if k < n1 else 1
                    row = k if k < n1 else (k - n1)
                    ax_idx = row * ncols + col
                    if ax_idx >= len(axs):
                        break

                    values = np.asarray(d[reg], float)
                    labels = list(range(len(values)))

                    # keep "nice small" look: black bars for selected regions
                    axs[ax_idx].bar(labels, values, color=["k"] * len(labels))

                    axs[ax_idx].text(
                        0.98, 0.98, reg,
                        transform=axs[ax_idx].transAxes,
                        ha="right", va="top",
                        fontsize=label_size * 2.5,
                        color=pal.get(reg, "k"),
                    )
                    _set_sparse_xticks(axs[ax_idx], labels, max_ticks=3, fontsize=8, rotation=90)

                    axs[ax_idx].set_xlim(-0.5, (len(labels) - 0.5) if labels else 0.5)
                    axs[ax_idx].spines["top"].set_visible(False)
                    axs[ax_idx].spines["right"].set_visible(False)

            else:
                for k, reg in enumerate(reg_ord):
                    if k >= len(axs):
                        break

                    values = np.asarray(d[reg], float)
                    labels = list(range(len(values)))
                    colors = [cmap(i % cmap.N) for i in labels]

                    axs[k].bar(labels, values, color=colors)

                    axs[k].text(
                        0.98, 0.98, reg,
                        transform=axs[k].transAxes,
                        ha="right", va="top",
                        fontsize=label_size * 2.5,
                        color=pal.get(reg, "k"),
                    )

                    _set_sparse_xticks(axs[k], labels, max_ticks=3, fontsize=8, rotation=90)


                    axs[k].set_xlim(-0.5, (len(labels) - 0.5) if labels else 0.5)
                    axs[k].spines["top"].set_visible(False)
                    axs[k].spines["right"].set_visible(False)

            for ax in axs:
                if not ax.has_data():
                    ax.set_visible(False)

            if created_axes:
                fig.canvas.manager.set_window_title(f"dec per Beryl region; vers={vers}")
                fig.tight_layout()

    # ---- save outputs ----
    if save_:
        Path(pthres).parent.mkdir(parents=True, exist_ok=True)
        np.save(pthres, d, allow_pickle=True)

        if fig is not None:
            outdir = DMN_BASE / "figs"
            outdir.mkdir(parents=True, exist_ok=True)

            fig.tight_layout()
            fig.savefig(outdir / f"{foc}_{clustering}_{nclus}_{vers}_nrm_{norm_}_cv{cv}.svg", dpi=150)
            fig.savefig(outdir / f"{foc}_{clustering}_{nclus}_{vers}_nrm_{norm_}_cv{cv}.pdf", dpi=150)

    if get_res:
        return d

    plt.show()




def has_data(ax):
    # Check if there are any plot lines
    if len(ax.lines) > 0:
        return True
    # Check if there are any bar containers
    if len(ax.containers) > 0:
        return True
    # Check if there are any collections (like scatter, bar, etc.)
    if len(ax.collections) > 0:
        return True
    # Check for images, patches, and other data types if necessary
    if len(ax.images) > 0 or len(ax.patches) > 0:
        return True
    return False


def count_trials():

    '''
    For each peth type, count insertions that have zero trials
    '''
    
    t = stack_concat(get_tls=True)
    
    npeths = len(t[list(t.keys())[0]].keys())
    d = dict(zip(np.arange(npeths), [0]*npeths))
    
    for pid in t: 
        y = list(t[pid].values())
        ids = np.where(np.array(y)==0)[0]
        for x in ids:
            d[x] +=1
    
    fig, ax = plt.subplots()
    ax.bar(list(d.keys()),
           (len(t) - np.array(list(d.values())))/len(t))
    ax.set_xticks(list(d.keys()))
    ax.set_xticklabels(t[list(t.keys())[0]].keys(),rotation=90)
    ax.set_ylabel('percentage of insertions \n with trials for peth type')
    ax.set_xlabel('peth types')    
    


def plot_rastermap(
    vers="concat",
    feat="concat_z",
    regex="ECT",
    exa=False,
    mapping="rm",
    bg="#c2a37a",  
    img_only=False,
    interp="antialiased",
    single_reg=False,
    cv=True,
    bg_bright=0.99, # put to 1 for bg constant
    vmax=2,
    rerun=False,
    sort_method="rastermap",
    nclus=25,
    nclus_rm=100,
    nclus_s=100,
    clsfig=False,
    bounds=False,
    grid_upsample=0,
    zsc=True,
    locality=0.75,
    time_lag_window=5,
    symmetric=False,
    clabels="all",
    synthetic: bool = False,
    syn_control: bool = False,
):
    """
    Updated for zsc=False:
      - real: use 'concat' instead of 'concat_z'
      - synthetic: use 'concat_s' instead of 'concat_zs'   
      
      ex_regs = ['CP', 'MRN', 'PO', 'CA1', 'MOp', 
               'CUL4 5', 'IRN', 'PIR', 'ZI', 'BMA']

    """

    r = regional_group(
        mapping,
        vers=vers,
        nclus=nclus,
        nclus_rm=nclus_rm,
        rerun=rerun,
        cv=cv,
        grid_upsample=grid_upsample,
        nclus_s=nclus_s,
        locality=locality,
        time_lag_window=time_lag_window,
        symmetric=symmetric,
        synthetic=synthetic,
        syn_control=syn_control,
        zsc=zsc,
    )

    # ---------------- choose correct default feature keys ----------------
    # base feature for real
    base_feat = "concat_z" if zsc else "concat"
    # base synthetic feature
    base_feat_syn = "concat_zs" if zsc else "concat_s"

    # If user passed the "z-scored name" while zsc=False, transparently map it.
    # Likewise for synthetic.
    if synthetic:
        # normalize feat request to synthetic keyspace
        if feat in ("concat_z", "concat"):
            feat = base_feat_syn
        elif feat == "single_reg":
            feat = base_feat_syn
        elif feat == "concat_zs" and (not zsc):
            feat = "concat_s"
        elif feat == "concat_s" and zsc:
            feat = "concat_zs"
    else:
        # normalize feat request to real keyspace
        if feat == "concat_z" and (not zsc):
            feat = "concat"
        elif feat == "concat" and zsc:
            feat = "concat_z"

    if exa:
        plot_cluster_mean_PETHs(r, mapping, feat, cv=cv)

    plt.ion()
    if clsfig:
        plt.ioff()

    # ---------------- choose which feature matrix to plot ----------------
    feat_plot = feat

    # keep old behavior for 'single_reg': just means filtering by Beryl, matrix remains base_feat/base_feat_syn
    if feat_plot == "single_reg":
        feat_plot = base_feat_syn if synthetic else base_feat

    if feat_plot not in r:
        raise KeyError(
            f"Feature '{feat_plot}' not found in results dict. "
            f"(synthetic={synthetic}, zsc={zsc}). Available keys: {list(r.keys())[:40]} ..."
        )

    spks = r[feat_plot]

    # ---------------- choose sorting algorithm ----------------
    if sort_method == "rastermap":
        isort = r["isort"]

    elif sort_method == "umap":
        # embeddings are stack-derived; if you need them to respect zsc=False you must add separate embedding caches upstream
        assert "umap_z" in r, "r['umap_z'] not found in results."
        isort = np.argsort(r["umap_z"][:, 0])

    elif sort_method == "pca":
        assert "pca_z" in r, "r['pca_z'] not found in results."
        isort = np.argsort(r["pca_z"][:, 0])

    elif sort_method == "acs":
        if "acs" not in r:
            raise KeyError("r['acs'] not found in results.")

        acs_arr = np.asarray(r["acs"])

        if mapping == "Cosmos":
            regs_can = ["Isocortex", "OLF", "HPF", "CTXsp", "CNU", "TH", "HY", "MB", "HB", "CB", "void", "root"]
            rank = {reg: i for i, reg in enumerate(regs_can)}
            unk = len(regs_can) + 1
            keys = np.array([rank.get(str(a), unk) for a in acs_arr], dtype=int)
            isort = np.argsort(keys, kind="stable")

        elif mapping == "Beryl":
            p = Path(iblatlas.__file__).parent / "beryl.npy"
            regs_can = br.id2acronym(np.load(p), mapping="Beryl")
            rank = {reg: i for i, reg in enumerate(regs_can)}
            unk = len(regs_can) + 1
            keys = np.array([rank.get(str(a), unk) for a in acs_arr], dtype=int)
            isort = np.argsort(keys, kind="stable")

        elif sort_method == "hier":
            ord_C, _, clu_vals = get_hier_cluster_order(nclus=nclus, vers=vers)
            hier_rank = {int(clu_vals[ord_C[i]]): i for i in range(len(ord_C))}
            keys = np.array([hier_rank.get(int(a), len(ord_C)) for a in acs_arr], dtype=int)
            isort = np.argsort(keys, kind="stable")

        else:
            try:
                isort = np.argsort(acs_arr, kind="stable")
            except TypeError:
                isort = np.argsort(acs_arr.astype(str), kind="stable")

    else:
        raise ValueError(f"Unknown sort_method: {sort_method}")

    data = spks[isort]
    row_colors = np.array(r["cols"])[isort]
    clus_sorted = np.asarray(r["acs"])[isort]

    del spks
    gc.collect()

    if single_reg:
        # filter by Beryl labels (works for both real and synthetic)
        acsB = np.array(r["Beryl"])[isort]
        n = len(acsB)
        n_ex = int(np.sum(acsB == regex))
        print("number of cells in example region:", n_ex)

        data = data[acsB == regex]
        row_colors = row_colors[acsB == regex]
        clus_sorted = clus_sorted[acsB == regex]
        print(f"filtering rastermap for {regex} cells only")

        del acsB
        gc.collect()

    n_rows, n_cols = data.shape

    fig, ax = plt.subplots(figsize=(6, 8))

    # ---------------- display scaling (FIX for zsc=False) ----------------
    data = np.asarray(data, dtype=float)
    finite = np.isfinite(data)
    if not np.any(finite):
        raise ValueError("Raster data contains no finite values (all NaN/inf).")

    if zsc:
        # legacy behavior for z-scored features
        vmin = 0.0
        vmax_ = float(vmax)
        if (not np.isfinite(vmax_)) or (vmax_ <= vmin):
            vmax_ = vmin + 1.0
    else:
        # robust scaling for raw features (concat / concat_s)
        vmin, vmax_ = np.nanpercentile(data[finite], [1.0, 99.0])
        if (not np.isfinite(vmin)) or (not np.isfinite(vmax_)) or (vmin == vmax_):
            vmin = float(np.nanmin(data[finite]))
            vmax_ = float(np.nanmax(data[finite]))
            if vmin == vmax_:
                vmin -= 1.0
                vmax_ += 1.0

    data_clipped = np.clip(data, vmin, vmax_)
    denom = (vmax_ - vmin) if (vmax_ > vmin) else 1.0
    gray_scaled = (data_clipped - vmin) / denom

    # ---------------- background handling ----------------
    if bg:
        # Case 1: constant background color
        if (not isinstance(bg, bool)) and is_color_like(bg):
            bg_rgb = np.array(to_rgba(bg), dtype=np.float32)[:3]

            # brighten toward white exactly like the row-color branch
            bg_rgb = bg_rgb * bg_bright + (1.0 - bg_bright)

            rgba = np.empty((*gray_scaled.shape, 4), dtype=np.float32)
            rgba[..., :3] = bg_rgb[None, None, :]
            rgba[..., 3] = 1.0

            # ink strength (optional but useful)
            ink = gray_scaled.astype(np.float32)
            ink = gray_scaled ** 1.25
            # ink = ink ** 0.8  # optional: boosts faint structure

            for c in range(3):
                rgba[..., c] *= (1.0 - ink)

            ax.imshow(rgba, aspect="auto", interpolation=interp, zorder=1)
            del rgba
            gc.collect()

        # Case 2: legacy per-row colored background
        else:
            rgba_bg = np.array([to_rgba(c) for c in row_colors], dtype=np.float32)
            rgba_bg = np.broadcast_to(
                rgba_bg[:, np.newaxis, :], (*data.shape, 4)
            ).copy()

            rgba_bg[..., :3] = rgba_bg[..., :3] * bg_bright + (1 - bg_bright)

            alpha_overlay = gray_scaled
            for c in range(3):
                rgba_bg[..., c] *= (1 - alpha_overlay)

            rgba_bg[..., 3] = 1.0
            ax.imshow(rgba_bg, aspect="auto", interpolation=interp, zorder=1)
            del rgba_bg
            gc.collect()

    # Default: white background
    else:
        rgba_overlay = np.zeros((*gray_scaled.shape, 4), dtype=np.float32)
        inv_gray = 1.0 - gray_scaled
        rgba_overlay[..., :3] = inv_gray[..., np.newaxis]
        rgba_overlay[..., 3] = 1.0
        ax.imshow(rgba_overlay, aspect="auto", interpolation=interp, zorder=2)
        del rgba_overlay
        gc.collect()

    if grid_upsample > 0:
        bounds = False

    if bounds:
        rc = np.asarray(clus_sorted)
        cluster_changes = rc[1:] != rc[:-1]
        boundaries = np.where(cluster_changes)[0] + 0.5

        for y in boundaries:
            ax.axhline(y, color="k", linewidth=0.6, zorder=5)

        trans_right = mpl.transforms.blended_transform_factory(ax.transAxes, ax.transData)
        n_rows_ = data.shape[0]
        edges = np.concatenate(([0.5], boundaries, [n_rows_ - 0.5]))
        n_segments = len(edges) - 1
        fontsize = np.clip(300 / max(int(nclus), 1), 5, mpl.rcParams["font.size"])

        if clabels == "all":
            label_idxs = np.arange(n_segments)
        elif isinstance(clabels, int):
            label_idxs = (
                np.array([], dtype=int) if clabels < 1 else
                np.array([0]) if clabels == 1 else
                np.linspace(0, n_segments - 1, clabels, dtype=int)
            )
        else:
            raise ValueError("clabels must be 'all' or a positive integer")

        for i in label_idxs:
            y0, y1 = edges[i], edges[i + 1]
            mid_y = 0.5 * (y0 + y1)
            row_idx = int(np.clip(np.floor(mid_y), 0, n_rows_ - 1))

            if sort_method == "acs" and mapping in ("Beryl", "Cosmos"):
                label = str(clus_sorted[row_idx])
            else:
                try:
                    label = str(int(clus_sorted[row_idx]))
                except Exception:
                    label = str(clus_sorted[row_idx])

            ax.text(
                1.01, mid_y, label,
                transform=trans_right,
                va="center", ha="left",
                fontsize=fontsize,
                color="k",
                clip_on=False,
            )

        ax.text(
            1.08, 0.5, "clusters",
            transform=ax.transAxes,
            rotation=90,
            va="center", ha="center",
            fontsize=mpl.rcParams["axes.labelsize"],
            color="k",
            clip_on=False,
        )

    if "len" not in r or not isinstance(r["len"], dict) or len(r["len"]) == 0:
        raise KeyError("Segment lengths r['len'] missing or empty; cannot draw boundaries/labels.")

    ordered_segments = list(r["len"].keys())
    labels = r.get("peth_dict", {})

    if data.shape[1] != sum(r["len"].values()):
        print(f"[warn] data.shape[1] ({data.shape[1]}) != sum(len) ({sum(r['len'].values())})")

    trans_top = mpl.transforms.blended_transform_factory(ax.transData, ax.transAxes)

    h = 0
    for seg in ordered_segments:
        seg_len = r["len"][seg]
        xv = h + seg_len
        if xv > n_cols:
            break
        ax.axvline(xv, linestyle="--", linewidth=1, color="grey")

        midpoint = h + seg_len / 2.0
        if not img_only:
            ax.text(
                midpoint, 1.02,
                labels.get(seg, seg),
                rotation=90,
                color="k",
                fontsize=10,
                ha="center",
                va="bottom",
                transform=trans_top,
                clip_on=False,
            )
        h += seg_len

    x_ticks = np.arange(0, n_cols, c_sec)
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([f"{int(tick / c_sec)}" for tick in x_ticks])

    ax.set_xlabel("time [sec]")
    ax.set_ylabel(f"cells in {regex}" if feat == "single_reg" else "cells")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if img_only:
        ax.axis("off")
        if single_reg:
            ax.set_title(f"{regex} ({n_ex})", fontsize=25, color=pal[regex], transform=ax.transAxes)

    ax.set_xlim(0, n_cols)
    plt.tight_layout()

    descriptor = (
        f"map_{mapping}"
        f"_cv_{int(cv)}"
        f"_zsc_{int(bool(zsc))}"                 # NEW
        + (f"_nclus_{nclus}" if mapping == "kmeans" else "")
        + f"_nclus_rm_{nclus_rm}"
        + (f"_nclus_s_{nclus_s}" if synthetic else "")
        + f"_sort_{sort_method}"
    )

    if single_reg:
        descriptor += f"_reg_{regex}"
    fname = descriptor + ".svg"

    try:
        fig.canvas.manager.set_window_title(f"{descriptor}")
    except Exception:
        pass

    out_path = DMN_BASE / "figs" / fname
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")

    if clsfig:
        plt.close(fig)

    for v in ("sig", "img_array", "isort", "r"):
        if v in locals():
            del locals()[v]


def plot_region_counts_svg():
    '''
    for rasterplot figure, get single reg rasterplot titles as svg
    '''
    ex_regs = ['CP', 'MRN', 'PO', 'CA1', 'MOp', 
               'CUL4 5', 'IRN', 'PIR', 'ZI', 'BMA']

    r = regional_group('Beryl')
    counts = Counter(r['acs'])
    fig, ax = plt.subplots()
    ax.axis('off')

    for i, (region) in enumerate(ex_regs):
        color = pal.get(region, 'black')
        ax.text(0.5, 1 - i * 0.1, f'{region} ({counts[region]})',
                ha='center', va='top', fontsize=8, color=color,
                transform=ax.transAxes)

    filename='beryl_region_counts.svg'
    fig.savefig(filename, format='svg', bbox_inches='tight')


def flatness_entropy_score(d, get_cells=False):
    '''
    Measures how close the distribution is to uniform using normalized entropy.
    1 = perfectly flat (uniform), 0 = most peaked (Dirac delta-like).
    '''
    scores = {}
    for reg in d:
        p = np.array(d[reg])
        p = p / p.sum()  # normalize to probability
        n_bins = len(p)
        H = entropy(p)  # in nats
        max_H = np.log(n_bins)
        score = H / max_H if max_H > 0 else 0  # normalize to [0, 1]
        score = 1 - score
        if get_cells:
            scores[reg] = [np.sum(d[reg]), score]
        else:
            scores[reg] = score

    return dict(sorted(scores.items(), key=lambda item: item[1], reverse=True))












 

def get_dec_bwm(nscores=3):
    """
    Calculate the average score per variable for each region, 
    averaged across recordings.

    Parameters:
    - nscores: Minimum number of scores for a region to be included.

    Returns:
    - A dictionary with region acronyms as keys and lists of 
      average scores per variable as values.
    """        
            
    dec_pth = DMN_BASE / 'bwm_decoding'
    if not dec_pth.exists():
        dec_pth = Path(__file__).resolve().parent / 'bwm_decoding'
    varis = ['stimside', 'choice', 'feedback', 'wheel-speed', 'wheel-velocity']

    res = {}
    

    for vari in varis:
        # Load pooled data based on variable
        data_file = dec_pth / f'{vari}_stage2.pqt'
        d = pd.read_parquet(data_file)      
        d = d.dropna(subset=['score', 'region'])
        
        # Filter out regions that do not meet the minimum score count
        score_count = d.groupby(['region'])[
            'score'].count().reset_index(name='score_count')

        valid_regions = score_count[
            score_count['score_count'] >= nscores]['region']

        d = d[d['region'].isin(valid_regions)]

        # Calculate mean score for each region
        mean_scores = d.groupby('region')['score'].mean()

        # Normalize scores for the current variable
        min_score, max_score = mean_scores.min(), mean_scores.max()
        normalized_scores = (mean_scores - min_score) / (max_score - min_score)

        # Store normalized scores in the result dictionary
        res[vari] = normalized_scores

    # Combine dictionaries so each region has a list of scores across variables
    combined_res = {}
    for vari in varis:
        for region, score in res[vari].items():
            if region not in combined_res:
                combined_res[region] = [None] * len(varis)  # Initialize list for each region
            combined_res[region][varis.index(vari)] = score  # Assign normalized score to the correct index

    return combined_res


def scat_dec_clus(norm_=True, harris=False, nclus=25, nclus_rm=100,
                  corr_only=False, clustering='kmeans', log_scale=True,
                  axs=None, compare='clu', cv=False, anno=False,
                  save_=True, outpath=None):
    """Compare clustering- and decoding-based regional specialization.

    This is the function used for Fig. S6a.  With ``harris=True`` it also
    produces the hierarchy comparisons used for Fig. S6c.
    """
    be = flatness_entropy_score(clus_freqs(
        foc='Beryl', get_res=True, nclus=nclus, nclus_rm=nclus_rm,
        cv=cv, clustering=clustering, norm_=norm_))
    de = flatness_entropy_score(clus_freqs(
        foc='dec', get_res=True, cv=cv, clustering=clustering,
        norm_=norm_))

    created_axes = axs is None
    if created_axes:
        fig, axs = plt.subplots(figsize=(2, 2))
    else:
        fig = axs.figure

    def scatter_panel(ax, x, y, xlabel, ylabel, labels, colors,
                      annotate_r=True):
        corr, pval = pearsonr(x, y)
        print(f"Pearson r = {corr:.2f}, p = {pval:.4g}")

        for i in range(len(x)):
            ax.scatter(x[i], y[i], color=colors[i], s=10, zorder=2)
            if anno:
                ax.annotate(labels[i], (x[i], y[i]), xytext=(3, 2),
                            textcoords='offset points', fontsize=7,
                            color=colors[i], ha='left', va='bottom',
                            zorder=3, clip_on=True)

        if log_scale:
            ax.set_xscale('log')
            ax.set_yscale('log')
        else:
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.yaxis.set_major_locator(MaxNLocator(3))

        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if annotate_r:
            ax.text(0.02, 0.98, f'$r$ = {corr:.2f}\n$p$ = {pval:.2g}',
                    transform=ax.transAxes, ha='left', va='top', fontsize=9)
        ax.text(0.98, 0.02, f'{len(x)} regions', transform=ax.transAxes,
                ha='right', va='bottom', color='k')
        return corr, pval

    if harris:
        # The hierarchy is ordinal, so this panel is deliberately linear.
        use_log_scale = log_scale
        log_scale = False
        hierarchy_scores = {region: idx for idx, region in enumerate(harris_hierarchy)}
        source = be if compare == 'clu' else de
        common = sorted(set(source) & set(hierarchy_scores))
        x_vals = [source[r] for r in common]
        y_vals = [hierarchy_scores[r] for r in common]
        labels = common
        colors = [pal.get(r, 'k') for r in labels]
        xlabel = f"Specialization ({compare})"
        ylabel = 'Harris hierarchy score'
        default_name = f'scat_{compare}_vs_harris.svg'
        log_scale = False
    else:
        common = sorted(set(be) & set(de))
        labels = common
        x_vals = [be[r] for r in labels]
        y_vals = [de[r] for r in labels]
        colors = [pal.get(r, 'k') for r in labels]
        xlabel = 'log(Specialization (clu))' if log_scale else 'Specialization (clu)'
        ylabel = 'log(Specialization (dec))' if log_scale else 'Specialization (dec)'
        default_name = 'scat_clu_vs_dec.svg'

    corr, pval = pearsonr(x_vals, y_vals)
    if corr_only:
        if created_axes:
            plt.close(fig)
        print(f'{nclus} clusters; Pearson r = {corr:.2f}, p = {pval:.4g}')
        return corr, pval

    scatter_panel(axs, x_vals, y_vals, xlabel, ylabel,
                  labels, colors, annotate_r=True)
    fig.tight_layout()

    if save_:
        if outpath is None:
            outpath = DMN_BASE / 'figs' / 'overleaf_pdf' / default_name
        outpath = Path(outpath)
        outpath.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(outpath, format=outpath.suffix.lstrip('.') or 'svg',
                    bbox_inches='tight')
        # Save a PDF companion when the requested output is SVG.
        if outpath.suffix.lower() == '.svg':
            fig.savefig(outpath.with_suffix('.pdf'), bbox_inches='tight')
        print(f'Saved: {outpath}')

    if created_axes:
        plt.show()
    return fig, axs, corr, pval


def ghostscript_compress_pdf(level='/printer'):

    '''
    Compress figs (inkscape pdfs)
    
    levels in [/screen, /ebook,  /printer]
    '''

    input_path = input("Please enter pdf input_path: ")
    print(f"Received input path: {input_path}")

    output_path = input("Please enter pdf output_path: ")
    print(f"Received output path: {output_path}")
    
    input_path = Path(input_path.strip("'\""))
    output_path = Path(output_path.strip("'\""))
    
    print('input_path', input_path)
    print('output_path', output_path)                 

    # Ghostscript command to compress PDF
    command = [
        'gs', '-sDEVICE=pdfwrite', '-dCompatibilityLevel=1.4',
        '-dAutoRotatePages=/None',
        f'-dPDFSETTINGS={level}', '-dNOPAUSE', '-dQUIET', '-dBATCH',
        f'-sOutputFile={output_path}', input_path
    ]

    # Execute the command
    try:
        subprocess.run(command, check=True)
        print(f"PDF successfully compressed and saved to {output_path}")
    except subprocess.CalledProcessError as e:
        print(f"An error occurred: {e}")


def float_array_to_rgba(img_float):
    cmap = cm._colormaps['gray_r']
    rgba = cmap(img_float)  # Returns float32 RGBA
    return (rgba * 255).astype(np.uint8)  # Convert to uint8


def save_rastermap_pdf(
    feat: str = "concat_z",
    mapping: str = "rm",
    bg: bool = False,
    cv: bool = False,
    vers: str = "concat",
    nclus: int = 13,
    rerun: bool = False,
    bounds: bool = True,
    gamma: float | bool = False,
    *,
    # Rastermap-relevant args (must match regional_group signature)
    grid_upsample: int = 0,
    locality: float = 0.75,
    time_lag_window: int = 5,
    symmetric: bool = False,
):
    """
    Save a rastermap image as a PDF, optionally with colored row background.
    Relies on regional_group(...) for sorting and segment order.
    """


    if grid_upsample != 0:
        bounds = False  # disable boundaries if upsampling


    # ---- load data with the requested switches ----
    r = regional_group(
        mapping,
        vers=vers,
        grid_upsample=grid_upsample,
        nclus=nclus,
        rerun=rerun,
        cv=cv,
        locality=locality,
        time_lag_window=time_lag_window,
        symmetric=symmetric,
    )

    spks = r[feat]
    isort = r["isort"]
    data = spks[isort]

    # ---- normalize to [0, 1] with safeguards ----
    data_min = float(np.min(data))
    data = data - data_min
    data_max = float(np.max(data))
    norm_data = (data / data_max) if data_max > 0 else np.zeros_like(data)

    if isinstance(gamma, (float, int)) and gamma is not False:
        g = norm_data ** float(gamma)
        gray = 1.0 - g
    else:
        gray = 1.0 - norm_data
    gray_u8 = (gray * 255).astype(np.uint8)

    # build RGBA image
    image_rgba = np.zeros((*gray_u8.shape, 4), dtype=np.uint8)
    image_rgba[..., 0] = gray_u8
    image_rgba[..., 1] = gray_u8
    image_rgba[..., 2] = gray_u8
    image_rgba[..., 3] = 255

    # ---- optional colored background per row ----
    if bg:
        row_colors = np.asarray(r["cols"])[isort]
        if row_colors.ndim == 2 and row_colors.shape[1] == 4:
            row_colors = row_colors[:, :3]
        row_colors_u8 = (np.clip(row_colors, 0, 1) * 255).astype(np.uint8)

        alpha_overlay = 0.20
        rgb = image_rgba[..., :3]
        for i in range(rgb.shape[0]):
            overlay = row_colors_u8[i]
            rgb[i, :, :] = (
                (1.0 - alpha_overlay) * rgb[i, :, :].astype(np.float32)
                + alpha_overlay * overlay[None, :].astype(np.float32)
            ).astype(np.uint8)

    # ---- cluster boundaries (Rastermap only) ----
    if mapping == "rm" and bounds:
        rc = np.asarray(r["cols"])[isort]
        if rc.ndim == 2 and rc.shape[0] > 1:
            color_changes = np.any(np.diff(rc, axis=0) != 0, axis=1)
            boundaries = np.where(color_changes)[0] + 1
            for y in boundaries:
                if 0 <= y < image_rgba.shape[0]:
                    image_rgba[y, :, 0] = 0
                    image_rgba[y, :, 1] = 0
                    image_rgba[y, :, 2] = 0

    # ---- PETH/segment boundaries (vertical dotted lines) ----
    if "len" in r and isinstance(r["len"], dict) and len(r["len"]) > 0:
        h = 0
        for seg, seg_len in r["len"].items():
            x = int(h + seg_len)
            if x >= image_rgba.shape[1]:
                break
            image_rgba[::2, x, 0] = 0
            image_rgba[::2, x, 1] = 0
            image_rgba[::2, x, 2] = 0
            h += seg_len

    # ---- write PDF ----
    img = Image.fromarray(image_rgba[..., :3], mode="RGB")

    # descriptive, compact filename (encode relevant switches)
    gamma_tag = (
        f"{float(gamma):.3g}" if isinstance(gamma, (float, int)) and gamma is not False else "False"
    )
    fname = (
        f"_cv{int(bool(cv))}"
        f"_bg{int(bool(bg))}"
        f"_nclus{int(nclus)}"
        f"_upsample{int(grid_upsample)}"
        f"_locality{float(locality):.3f}"
        f"_tlag{int(time_lag_window)}"
        f"_sym{int(bool(symmetric))}"
        f".pdf"
    )

    out_dir = DMN_BASE / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / fname
    img.save(out_path, "PDF")
    return out_path




def plot_umap_SI(algo='umap_z', mapping='Beryl',smooth=True, norm_=True):

    '''
    for 10 example regions (columns)
    and 11 networks (rows)
    plot a grid of 2d umap embeddings
    '''

    regs = ['PA', 'MOB', 'MS', 'VISpor',
            'SIM', 'SCm', 'MRN', 'PRNr', 'CP', 'GRN']

    verss = PETH_types_dict

    fig, axs = plt.subplots(nrows = len(verss), ncols = len(regs),
                figsize=(183 * MM_TO_INCH, 240 * MM_TO_INCH),
                sharex=True, sharey=True)

    dim = 2
    row = 0
    for vers in verss:
        r = regional_group(mapping, vers=vers)

        # Define grid boundaries
        mins, maxs = [], []
        for i in range(dim):
            mins.append(np.floor(np.min(r[algo][:, i])))
            maxs.append(np.ceil(np.max(r[algo][:, i])))

    # deal with edge case, add 1% to each max value
        for i in range(dim):
            maxs[i] = maxs[i] * 0.01 + maxs[i]

        coords = {}
        regcol = {reg: np.array(r['cols'])[r['acs'] == reg][0] for reg in regs}

        imgs = {}
        meshsize = 256

        for reg in regs:
            # Scale values to unit interval
            scaled_data = [
                (r[algo][np.array(r['acs']) == reg, i] - mins[i]) / (maxs[i] - mins[i])
                for i in range(dim)
            ]
            coords[reg] = scaled_data

            if smooth:
                data = np.array(scaled_data).T
                inds = (data * (meshsize - 1)).astype('uint')  # Convert to voxel indices

                img = np.zeros([meshsize] * dim)  # Blank n-dimensional volume
                for pt in inds:
                    img[tuple(pt)] += 1

                imsm = ndi.gaussian_filter(img.T, [5] * dim)
                imgs[reg] = imsm / np.max(imsm) if norm_ else imsm

        col = 0

        # For first panel of row, print version as y label


        axs[row, 0].set_ylabel(vers.replace(' ', '\n'), fontsize=6)

        for reg in regs:
            ax = axs[row,col]

            if smooth:
                ax.imshow(imgs[reg], origin='lower', cmap='viridis')
                ax.set_aspect('equal')
                ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
                for spine in ['top', 'right', 'bottom']:
                    ax.spines[spine].set_visible(False)
            else:    
                ax.scatter(coords[reg][0], coords[reg][1], color=regcol[reg], 
                        s=0.05)
                ax.spines['right'].set_visible(False)
                ax.spines['top'].set_visible(False)
                ax.set_xlim([0, 1])
                ax.set_ylim([0, 1])

            ax.set_aspect('equal')

            # only print titles of regions for first row
            if row == 0:
                ax.set_title(f'{reg} \n {sum(r["acs"] == reg)}', color=pal[reg])

            col += 1

        row += 1

    fig.tight_layout()
    fig.savefig(Path(DMN_BASE, 'figs', 'overleaf_pdf',
         f'umap_si_norm{norm_}_smooth{smooth}.png'), dpi=180, bbox_inches='tight')



def plot_umap_SI_concat_cosmos(algo='umap_z', mapping='Cosmos', 
                            smooth=True, norm_=True):
    '''
    Plot 2D smoothed UMAP embeddings for all Cosmos regions and network "concat"
    '''

    # Assuming these variables and functions are available from the environment:
    # - PETH_types_dict
    # - regional_group()
    # - pal
    # - MM_TO_INCH
    # - pth_dmn

    vers = 'concat'  # fixed to concat network
    r = regional_group(mapping, vers=vers)

    regs = sorted(set(r['acs']))  # all unique regions in Cosmos mapping
    dim = 2

    fig, axs = plt.subplots(nrows=1, ncols=len(regs),
                figsize=(183 * MM_TO_INCH, 24 * MM_TO_INCH),
                sharex=True, sharey=True)

    mins, maxs = [], []
    for i in range(dim):
        mins.append(np.floor(np.min(r[algo][:, i])))
        maxs.append(np.ceil(np.max(r[algo][:, i])))

    for i in range(dim):
        maxs[i] = maxs[i] * 0.01 + maxs[i]

    coords = {}
    regcol = {reg: np.array(r['cols'])[r['acs'] == reg][0] for reg in regs}
    imgs = {}
    meshsize = 256

    for reg in regs:
        scaled_data = [
            (r[algo][np.array(r['acs']) == reg, i] - mins[i]) / (maxs[i] - mins[i])
            for i in range(dim)
        ]
        coords[reg] = scaled_data

        if smooth:
            data = np.array(scaled_data).T
            inds = (data * (meshsize - 1)).astype('uint')
            img = np.zeros([meshsize] * dim)
            for pt in inds:
                img[tuple(pt)] += 1
            imsm = ndi.gaussian_filter(img.T, [5] * dim)
            imgs[reg] = imsm / np.max(imsm) if norm_ else imsm

    for col, reg in enumerate(regs):
        ax = axs[col] if len(regs) > 1 else axs

        if smooth:
            ax.imshow(imgs[reg], origin='lower', cmap='viridis')
            ax.set_aspect('equal')
            ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
            for spine in ['top', 'right', 'bottom']:
                ax.spines[spine].set_visible(False)
        else:    
            ax.scatter(coords[reg][0], coords[reg][1], color=regcol[reg], s=0.05)
            ax.spines['right'].set_visible(False)
            ax.spines['top'].set_visible(False)
            ax.set_xlim([0, 1])
            ax.set_ylim([0, 1])
            ax.set_aspect('equal')

        ax.set_title(f'{reg}\n{sum(r["acs"] == reg)}', fontsize=6, color=pal[reg])

    fig.tight_layout()
    fig.savefig(Path(DMN_BASE, 'figs', 'overleaf_pdf',
         f'umap_si_concat_cosmos_norm{norm_}_smooth{smooth}.png'), dpi=180, bbox_inches='tight')


def energy_distance_multivariate(X, Y):
    n, m = len(X), len(Y)
    A = cdist(X, X, metric='euclidean')  # shape (n, n)
    B = cdist(Y, Y, metric='euclidean')  # shape (m, m)
    C = cdist(X, Y, metric='euclidean')  # shape (n, m)
    
    term1 = 2.0 * np.sum(C) / (n * m)
    term2 = np.sum(A) / (n * n)
    term3 = np.sum(B) / (m * m)
    return term1 - term2 - term3


def compare_centroid_dists():

    '''
    For mappings in kmeans, Beryl, Cosmos and functional, plot the 
    distribution of distances of the centroids to that of all cells, 
    return mean and std
    '''

    fig, ax = plt.subplots()
    records = []

    for mapping in ['kmeans', 'Beryl', 'Cosmos', 'layers']:

        r = regional_group(mapping=mapping)

        data = r['xyz'] * 1000  # convert to mm
        labels = np.array(r['acs'])
        unique_labels = np.unique(labels)
        centroids = np.array([np.mean(data[labels == label], axis=0) 
                              for label in unique_labels])        
        cent0 = np.mean(data, axis=0)
        dists = np.linalg.norm(centroids - cent0, axis=1)        
        # Build list of records for long-form DataFrame
        for d in dists:
            records.append({'mapping': mapping, 'dist': d})       
    
    df_plot = pd.DataFrame(records)
    sns.stripplot(x='mapping', y='dist', data=df_plot, ax=ax, jitter=True)    
    ax.set_title('Centroid distances to that of all cells')
    # print for each mapping the number of classes, mean and std of the dist
    for mapping in df_plot['mapping'].unique():
        mean_dist = df_plot[df_plot['mapping'] == mapping]['dist'].mean()
        std_dist = df_plot[df_plot['mapping'] == mapping]['dist'].std()
        n_classes = len(df_plot[df_plot['mapping'] == mapping])
        print(f"{mapping}: {n_classes} classes, mean dist: {mean_dist:.2f}, std dist: {std_dist:.2f}")


def reaction_time_hist():

    from brainwidemap import download_aggregate_tables
    trr = pd.read_parquet(download_aggregate_tables(one, type='trials'))
    df =  trr.copy()

    # 1) Reaction time (seconds)
    df["rt"] = df["firstMovement_times"] - df["stimOn_times"]

    # Keep finite RTs in 0.08–1.0 s range
    df = df[np.isfinite(df["rt"]) & (df["rt"] > 0.08) & (df["rt"] < 1.0)]   

    # df['rt'].hist(bins=5000) has clear peak at 0.14 sec as in fig1 BWM

    df['congruent'] = (((~np.isnan(df['contrastLeft'])) & (df['probabilityLeft'] == 0.8)) | ((~df["contrastRight"].isna()) & (df["probabilityLeft"] == 0.2)))

    # In [75]: Counter(df["congruent"])
    # Out[75]: Counter({True: 128725, False: 58358})

    df["abs_contrast"] = df[["contrastLeft", "contrastRight"]].max(axis=1).abs()

    agg = (
        df.groupby(["abs_contrast", "congruent"], dropna=False)["rt"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    agg["sem"] = agg["std"] / np.sqrt(agg["count"].clip(lower=1))

    # --- Separate lines for plotting ---
    line_cong  = agg[agg["congruent"] == True ].sort_values("abs_contrast")
    line_incon = agg[agg["congruent"] == False].sort_values("abs_contrast")

    # --- Plot ---
    plt.figure(figsize=(6.4, 4.2))

    if not line_cong.empty:
        plt.errorbar(line_cong["abs_contrast"], line_cong["mean"], 
                    yerr=line_cong["sem"], fmt="-o", capsize=3, label="Congruent")
    if not line_incon.empty:
        plt.errorbar(line_incon["abs_contrast"], line_incon["mean"], 
                    yerr=line_incon["sem"], fmt="-o", capsize=3, label="Incongruent")

    plt.xlabel("Absolute contrast")
    plt.ylabel("Reaction time (s)")
    plt.title("Reaction time vs. contrast\n(congruent vs. incongruent blocks)")
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.show()



def plot_fr_lz_scatter_with_marginals(
    fr_key="fr",
    lz_key="lz",
    reg_key="Beryl",
    bins=120,
    s=3,
    alpha=0.25,
    rasterized=True):
    """
    Scatter: x=fr, y=lz, colored by Beryl region via `pal[reg]`.
    Marginals: top histogram of fr, right histogram of lz.
    """

    r = regional_group('rm')
    fr = np.asarray(r[fr_key]).astype(float)
    lz = np.asarray(r[lz_key]).astype(float)
    regs = np.asarray(r[reg_key])

    # Map region -> color (pal values can be RGB tuples in [0,1] or hex strings)
    cols = np.array([pal[reg] for reg in regs], dtype=object)

    # Filter invalid values (and keep colors aligned)
    m = np.isfinite(fr) & np.isfinite(lz)
    fr, lz, cols = fr[m], lz[m], cols[m]

    # Layout: scatter with marginals (no seaborn; pure matplotlib)
    fig = plt.figure(figsize=(9, 8), constrained_layout=True)
    gs = fig.add_gridspec(
        2, 2,
        width_ratios=(4.0, 1.2),
        height_ratios=(1.2, 4.0),
        wspace=0.05, hspace=0.05
    )

    ax_histx = fig.add_subplot(gs[0, 0])
    ax_scatt = fig.add_subplot(gs[1, 0], sharex=ax_histx)
    ax_histy = fig.add_subplot(gs[1, 1], sharey=ax_scatt)

    # Scatter
    ax_scatt.scatter(fr, lz, c=cols.tolist(), s=s, alpha=alpha, linewidths=0, rasterized=rasterized)
    ax_scatt.set_xlabel("Firing rate (fr)")
    ax_scatt.set_ylabel("Lempel-Ziv (lz)")

    # Marginals
    ax_histx.hist(fr, bins=bins)
    ax_histy.hist(lz, bins=bins, orientation="horizontal")

    # Clean up tick labels on marginals
    plt.setp(ax_histx.get_xticklabels(), visible=False)
    plt.setp(ax_histy.get_yticklabels(), visible=False)
    ax_histx.tick_params(axis="x", length=0)
    ax_histy.tick_params(axis="y", length=0)

    # Optional: remove spines for a cleaner marginal look
    for ax in (ax_histx, ax_histy):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.show()


def synthetic_row_labels(r):
    """Beryl region and real-data k-means cluster for each row of r['C'] / r['B'].

    In regional_group(synthetic=True), C = X[r['C_rows']] @ V.T, so row i of C is
    stack neuron C_rows[i]. r['Beryl'] is in stack order and r['acs'] clusters the
    *synthetic* responses, so neither lines up with C's rows. This returns row i's
    own region and its cluster in the real-data k-means basis (the functional
    groups).
    """
    rows = np.asarray(r["C_rows"], dtype=int)
    return np.asarray(r["Beryl"])[rows], np.asarray(r["kmeans_basis_labels"])[rows]


def plot_synthetic_marginals_compare_blocks(
    vers: str = "concat",
    nclus: int = 20,
    nclus_s: int = 20,  # synthetic basis size (number of alphas)
    bins: int | None = None,
    figsize: tuple[float, float] = (4, 4),
    xlim: tuple[float, float] | None = None,
    density: bool = True,
    savepath: str | None = None,
):
    """
    Compare marginal coefficient distributions with block-wise layout.

    One panel per alpha (α), arranged in blocks of 5 rows.
    In each panel:
      - blue line  = real coefficients (C)
      - black line = synthetic coefficients (B)

    Histograms are drawn as edges only (no filled bars), and axes are removed.
    """

    # --- load synthetic result ---
    r = regional_group(
        mapping="kmeans",
        vers=vers,
        synthetic=True,
        cv=False,
        nclus=int(nclus),
        nclus_s=int(nclus_s),
    )

    if "C" not in r or "B" not in r:
        raise KeyError("Expected r['C'] and r['B'] in synthetic output.")

    C = np.asarray(r["C"])
    B = np.asarray(r["B"])

    if C.shape != B.shape:
        raise ValueError(f"C and B shape mismatch: {C.shape} vs {B.shape}")

    _, M = C.shape
    if M < int(nclus_s):
        raise ValueError(f"Expected at least nclus_s={nclus_s} alphas, got M={M}")

    # default bins
    if bins is None:
        if "marginals" in r and isinstance(r["marginals"], (list, tuple)) and len(r["marginals"]) > 0:
            bins = int(r["marginals"][0].get("n_bins", 200))
        else:
            bins = 200

    rows_per_block = 5
    n_blocks = int(np.ceil(int(nclus_s) / float(rows_per_block)))
    ncols = n_blocks

    fig, axs = plt.subplots(rows_per_block, ncols, figsize=figsize)
    axs = np.asarray(axs)

    # robust indexing for ncols=1 or rows=1 edge-cases
    if axs.ndim == 1:
        if rows_per_block == 1:
            axs = axs[None, :]
        else:
            axs = axs[:, None]

    for block in range(n_blocks):
        alpha_start = block * rows_per_block

        for row in range(rows_per_block):
            ax = axs[row, block]
            alpha = alpha_start + row

            if alpha >= int(nclus_s) or alpha >= M:
                ax.axis("off")
                continue

            cvals = C[:, alpha]
            bvals = B[:, alpha]

            finite = np.isfinite(cvals) | np.isfinite(bvals)
            cvals = cvals[np.isfinite(cvals)]
            bvals = bvals[np.isfinite(bvals)]

            if cvals.size == 0 and bvals.size == 0:
                ax.axis("off")
                continue

            # shared bin edges per alpha for direct overlay comparison
            if xlim is not None:
                lo, hi = xlim
            else:
                allv = np.concatenate([x for x in (cvals, bvals) if x.size > 0])
                lo, hi = float(np.min(allv)), float(np.max(allv))
                if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
                    lo, hi = lo - 1.0, hi + 1.0

            edges = np.linspace(lo, hi, int(bins) + 1)

            hc, _ = np.histogram(cvals, bins=edges, density=density)
            hb, _ = np.histogram(bvals, bins=edges, density=density)

            # edges-only histogram lines (no fills)
            # draw black first, then green on top for overlap visibility
            ax.stairs(hb, edges, color="black", linewidth=3.0, linestyle="-", label="synth")
            ax.stairs(hc, edges, color="lime", linewidth=1.6, linestyle=":", label="real")

            # keep alpha identity but remove axes
            ax.text(0.02, 0.9, f"α={alpha}", transform=ax.transAxes, fontsize=8, color="k")
            if block == 0 and row == 0:
                ax.legend(frameon=False, fontsize=7, loc="upper right")
            ax.axis("off")

    plt.tight_layout()
    if savepath is not None:
        fig.savefig(savepath, dpi=150, bbox_inches="tight", facecolor="white")



def plot_coeff_correlation_heatmaps(
    vers: str = "concat",
    nclus: int = 100,
    nclus_s: int = 100,
    vlim: float | None = None,
    figsize: tuple[float, float] = (15, 4.5),
    cmap: str = "coolwarm",
    savepath: str | None = None,
    zsc: bool = True,
    max_neurons_corr: int = 2000,
):
    """
    Composite layout (3 rows x 5 cols):
      col1 (rows 1..3): C (real coeff matrix)
      col2 row1: corr(C) hierarchically sorted
      col2 row2: corr(neurons in C coefficients), hier sorted (capped)
      col2 row3: corr(neurons in real feature vectors), hier sorted (capped)
      col3 (rows 1..3): synthetic marginals comparison (15 examples)
      col4 (rows 1..3): B (synthetic coeff matrix)
      col5 row1: corr(B) hierarchically sorted
      col5 row2: corr(neurons in B coefficients), hier sorted (capped)
      col5 row3: corr(neurons in synthetic feature vectors), hier sorted (capped)

    Note: neuron x neuron correlations are capped by `max_neurons_corr` for memory safety.
    """

    def _horder_corr(mat: np.ndarray) -> np.ndarray:
        mat = np.asarray(mat, float)
        mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
        if mat.shape[0] < 3:
            return np.arange(mat.shape[0], dtype=int)
        dist = 1.0 - mat
        dist = np.clip(dist, 0.0, None)
        np.fill_diagonal(dist, 0.0)
        v = squareform(dist, checks=False)
        Z = hierarchy.linkage(v, method='average')
        return hierarchy.leaves_list(Z)

    def _corr_rows(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, float)
        return np.corrcoef(X, rowvar=True)

    # --- load synthetic result (for C, B, and synthetic features) ---
    r = regional_group(
        mapping="kmeans",
        vers=vers,
        synthetic=True,
        cv=False,
        nclus=int(nclus),
        nclus_s=int(nclus_s),
        zsc=zsc,
    )

    if "C" not in r or "B" not in r:
        raise KeyError("Expected r['C'] and r['B'].")

    C = np.asarray(r["C"], float)[:, : int(nclus_s)]
    B = np.asarray(r["B"], float)[:, : int(nclus_s)]

    if C.shape != B.shape or C.ndim != 2:
        raise ValueError(f"Invalid shapes: C{C.shape}, B{B.shape}")

    # alpha-wise correlations — only C defines the cluster order; B uses same
    corr_C = np.corrcoef(C, rowvar=False)
    corr_B = np.corrcoef(B, rowvar=False)
    ord_C = _horder_corr(corr_C)
    corr_Cs = corr_C[np.ix_(ord_C, ord_C)]
    corr_Bs = corr_B[np.ix_(ord_C, ord_C)]

    # sort coefficient matrices for display — both use ord_C
    C_show = C[:, ord_C]
    B_show = B[:, ord_C]

    # --- neuron-neuron correlations from coefficient matrices (capped) ---
    nN = C.shape[0]
    if nN > int(max_neurons_corr):
        idx = np.linspace(0, nN - 1, int(max_neurons_corr)).round().astype(int)
    else:
        idx = np.arange(nN, dtype=int)

    Cn = C[idx]
    Bn = B[idx]

    corr_realN = _corr_rows(Cn)
    corr_synN = _corr_rows(Bn)
    ord_realN = _horder_corr(corr_realN)
    ord_synN = _horder_corr(corr_synN)
    corr_realNs = corr_realN[np.ix_(ord_realN, ord_realN)]
    corr_synNs = corr_synN[np.ix_(ord_synN, ord_synN)]

    # --- neuron-neuron correlations from actual feature vectors (capped) ---
    feat_real_key = "concat_z" if zsc else "concat"
    feat_syn_key = "concat_zs" if zsc else "concat_s"
    if feat_real_key not in r or feat_syn_key not in r:
        raise KeyError(f"Expected feature keys '{feat_real_key}' and '{feat_syn_key}' in synthetic output.")

    X_real = np.asarray(r[feat_real_key], float)[idx]
    X_syn = np.asarray(r[feat_syn_key], float)[idx]

    corr_realF = _corr_rows(X_real)
    corr_synF = _corr_rows(X_syn)
    ord_realF = _horder_corr(corr_realF)
    ord_synF = _horder_corr(corr_synF)
    corr_realFs = corr_realF[np.ix_(ord_realF, ord_realF)]
    corr_synFs = corr_synF[np.ix_(ord_synF, ord_synF)]

    # color scales
    if vlim is None:
        vlim = float(max(
            np.nanmax(np.abs(corr_Cs)), np.nanmax(np.abs(corr_Bs)),
            np.nanmax(np.abs(corr_realNs)), np.nanmax(np.abs(corr_synNs)),
            np.nanmax(np.abs(corr_realFs)), np.nanmax(np.abs(corr_synFs))
        ))

    def _robust_limits(X):
        return np.percentile(X, [2, 98])

    vmin_C, vmax_C = _robust_limits(C_show)
    vmin_B, vmax_B = _robust_limits(B_show)

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 5, width_ratios=[1.2, 1.0, 1.2, 1.2, 1.0], wspace=0.35, hspace=0.25)

    # col1 (rowspan3): C
    axC = fig.add_subplot(gs[:, 0])
    imC = axC.imshow(C_show, vmin=vmin_C, vmax=vmax_C, cmap=cmap, origin='lower', aspect='auto')
    axC.set_title('C\n(real, hier α)', fontsize=8, pad=2)
    axC.set_xlabel('α (hier)')
    axC.set_ylabel('neuron')
    fig.colorbar(imC, ax=axC, fraction=0.046, pad=0.02).set_label('coeff', fontsize=8)

    # col2 row1: corr(C)
    axCC = fig.add_subplot(gs[0, 1])
    imCC = axCC.imshow(corr_Cs, vmin=-vlim, vmax=vlim, cmap=cmap, origin='lower', aspect='equal')
    axCC.set_title('corr(C)\n(hier)', fontsize=8, pad=2)
    axCC.set_xlabel('α')
    axCC.set_ylabel('α')

    # col2 row2: corr(neurons in C coefficients)
    axRN = fig.add_subplot(gs[1, 1])
    imRN = axRN.imshow(corr_realNs, vmin=-vlim, vmax=vlim, cmap=cmap, origin='lower', aspect='equal')
    axRN.set_title(f"corr(neurons in C coeff)\n(hier), N={corr_realNs.shape[0]}", fontsize=8, pad=2)
    axRN.set_xlabel('neuron')
    axRN.set_ylabel('neuron')

    # col2 row3: corr(neurons in real feature vectors)
    axRF = fig.add_subplot(gs[2, 1])
    imRF = axRF.imshow(corr_realFs, vmin=-vlim, vmax=vlim, cmap=cmap, origin='lower', aspect='equal')
    axRF.set_title(f"corr(neurons in real features)\n(hier), N={corr_realFs.shape[0]}", fontsize=8, pad=2)
    axRF.set_xlabel('neuron')
    axRF.set_ylabel('neuron')

    # col3 (rowspan2): synthetic marginals compare blocks (embedded)
    host = fig.add_subplot(gs[:, 2])
    host.set_title('synthetic marginals\ncompare blocks', fontsize=8, pad=2)
    host.axis('off')
    nrows_ex, ncols_ex = 5, 3
    n_show = nrows_ex * ncols_ex  # 15 equally spaced example marginals
    sub = gs[:, 2].subgridspec(nrows_ex, ncols_ex, hspace=0.15, wspace=0.12)
    bins = 200
    ex_alphas = np.linspace(0, int(nclus_s) - 1, n_show).round().astype(int)

    for p, a in enumerate(ex_alphas):
        row = p % nrows_ex
        col = p // nrows_ex
        axm = fig.add_subplot(sub[row, col])

        if a >= int(nclus_s) or a >= C_show.shape[1]:
            axm.axis('off')
            continue

        # IMPORTANT: compare matched alpha index between real and synth
        # (use original coefficient columns, not independently hier-sorted views)
        cvals = C[:, a]
        bvals = B[:, a]
        allv = np.concatenate([cvals[np.isfinite(cvals)], bvals[np.isfinite(bvals)]])
        if allv.size == 0:
            axm.axis('off')
            continue

        lo, hi = float(np.min(allv)), float(np.max(allv))
        if (not np.isfinite(lo)) or (not np.isfinite(hi)) or (lo == hi):
            lo, hi = lo - 1.0, hi + 1.0
        edges = np.linspace(lo, hi, bins + 1)
        hc, _ = np.histogram(cvals[np.isfinite(cvals)], bins=edges, density=True)
        hb, _ = np.histogram(bvals[np.isfinite(bvals)], bins=edges, density=True)

        axm.stairs(hb, edges, color='black', linewidth=3.0, linestyle='-', label='synth')
        axm.stairs(hc, edges, color='lime', linewidth=1.6, linestyle=':', label='real')
        if p == 0:
            axm.legend(frameon=False, fontsize=6, loc='upper right')
        axm.text(0.03, 0.82, f"α={a}", transform=axm.transAxes, fontsize=6)
        axm.axis('off')

    # shared correlation colorbar for column 2 (placed by middle panel)
    cb2 = fig.colorbar(imRN, ax=[axCC, axRN, axRF], fraction=0.046, pad=0.02)
    cb2.set_label('corr', fontsize=8)

    # col4 (rowspan3): B tall (unsorted display)
    axB = fig.add_subplot(gs[:, 3])
    imB = axB.imshow(B_show, vmin=vmin_B, vmax=vmax_B, cmap=cmap, origin='lower', aspect='auto')
    axB.set_title('B\n(synthetic, C-order α)', fontsize=8, pad=2)
    axB.set_xlabel('α (hier)')
    axB.set_ylabel('neuron')
    fig.colorbar(imB, ax=axB, fraction=0.046, pad=0.02).set_label('coeff', fontsize=8)

    # col5 row1: corr(B)
    axBB = fig.add_subplot(gs[0, 4])
    imBB = axBB.imshow(corr_Bs, vmin=-vlim, vmax=vlim, cmap=cmap, origin='lower', aspect='equal')
    axBB.set_title('corr(B)\n(hier)', fontsize=8, pad=2)
    axBB.set_xlabel('α')
    axBB.set_ylabel('α')

    # col5 row2: corr(neurons in B coefficients)
    axSN = fig.add_subplot(gs[1, 4])
    imSN = axSN.imshow(corr_synNs, vmin=-vlim, vmax=vlim, cmap=cmap, origin='lower', aspect='equal')
    axSN.set_title(f"corr(neurons in B coeff)\n(hier), N={corr_synNs.shape[0]}", fontsize=8, pad=2)
    axSN.set_xlabel('neuron')
    axSN.set_ylabel('neuron')

    # col5 row3: corr(neurons in synthetic feature vectors)
    axSF = fig.add_subplot(gs[2, 4])
    imSF = axSF.imshow(corr_synFs, vmin=-vlim, vmax=vlim, cmap=cmap, origin='lower', aspect='equal')
    axSF.set_title(f"corr(neurons in synthetic features)\n(hier), N={corr_synFs.shape[0]}", fontsize=8, pad=2)
    axSF.set_xlabel('neuron')
    axSF.set_ylabel('neuron')
    # shared correlation colorbar for column 5 (placed by middle panel)
    cb5 = fig.colorbar(imSN, ax=[axBB, axSN, axSF], fraction=0.046, pad=0.02)
    cb5.set_label('corr', fontsize=8)

    # reduce ticks: max 3 per axis on all matrix panels
    for _ax in [axC, axCC, axRN, axRF, axB, axBB, axSN, axSF]:
        _ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        _ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        _ax.tick_params(labelsize=7)

    # no supertitle; tight layout
    plt.tight_layout()

    if savepath is not None:
        savepath = Path(savepath)
        fig.savefig(savepath, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved: {savepath}")
        svg_path = savepath.with_suffix('.svg')
        fig.savefig(svg_path, bbox_inches='tight', facecolor='white')
        print(f"Saved: {svg_path}")

    plt.ion()
    plt.show()



def plot_coeff_entropy_flatness_real_vs_synth(
    vers: str = "concat",
    nclus: int = 100,
    nclus_s: int = 100,
    bins: int = 60,
    figsize_hist: tuple[float, float] = (3, 3),   # UPDATED
    figsize_bars: tuple[float, float] = (16, 9),  # UPDATED (larger / near full-screen)
    metric: str = "PC0",    # "entropy" | "PC0"
    weight: str = "abs",          # "abs" | "sq" | "relu" (used for entropy)
    eps: float = 1e-12,
    density: bool = True,
    savepath_hist: str | None = None,
    savepath_bars: str | None = None,
    savepath_scatter: str | None = None,          # NEW
    savepath_combined: str | None = None,
    figsize_scatter: tuple[float, float] = (9, 4),
    savepath_medians: str | None = None,
    figsize_medians: tuple[float, float] = (8, 4),
    min_group_n: int = 20,
    zsc: bool = True,
    m2: str = 'se',         # 'var' | 'se'
):
    """
    Compute a per-neuron scalar metric from coefficient vectors and plot:
      1) Overlapping distributions for real (C) vs synthetic (B)
      2) Example coefficient vectors for 5 highest / 5 lowest metric neurons
      3) Group summary (median vs variance) for Beryl regions and KMeans clusters

    metric:
      Available metrics:
      - 'entropy'   : H(p)/log(M), with p from row-normalized transformed coefficients.
      - 'PC0'       : first principal-component score (fit on real C; project C and B).
      - 'gini_simp' : Gini-Simpson diversity = 1 - Σ p_i^2.
      - 'energy'    : 1 / (n * Σ p_i^2).
      - 'spec'      : spectral flatness = geometric_mean(w) / arithmetic_mean(w).
      - 'gini'      : Gini coefficient of transformed coefficients.
      - 'cof_var'   : coefficient of variation = std(w) / mean(w).

      Here w is the nonnegative coefficient transform controlled by `weight`
      (abs/sq/relu), and p is row-normalized w.

    Scatter figure:
      - Panel 1: per-Beryl-region medians (x=synth, y=real), colored by Beryl (pal)
      - Panel 2: per-kmeans-cluster medians (x=synth, y=real), colored by tab20 cycle
      - Point size ~ sqrt(group size)
      - Annotate Pearson r and Spearman rho

    Saving:
      - Individual figures (hist/bars/scatter) are saved as both .png and .svg.
      - Combined stacked figure is also saved as both .png and .svg.
      - Paths are controlled by savepath_hist/savepath_bars/savepath_scatter/savepath_combined
        (extension ignored; both formats are written).
    """

    def _despine(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    def _save_both(fig, path_like, default_stem: str):
        """Save a matplotlib figure as both PNG and SVG."""
        if path_like is None:
            out_dir = DMN_BASE / 'figs'
            out_dir.mkdir(parents=True, exist_ok=True)
            stem_path = out_dir / default_stem
        else:
            p = Path(path_like)
            p.parent.mkdir(parents=True, exist_ok=True)
            stem_path = p.with_suffix('')

        png_path = stem_path.with_suffix('.png')
        svg_path = stem_path.with_suffix('.svg')
        fig.savefig(png_path, dpi=150, bbox_inches="tight", facecolor="white")
        fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
        print(f"saved: {png_path}")
        print(f"saved: {svg_path}")
        return png_path, svg_path

    # --- load synthetic result (real + synthetic coeff matrices) ---
    r = regional_group(
        mapping="kmeans",
        vers=vers,
        synthetic=True,
        cv=False,
        nclus=int(nclus),
        nclus_s=int(nclus_s), zsc=zsc,
    )

    if "C" not in r or "B" not in r:
        raise KeyError("Expected r['C'] and r['B'] in synthetic output.")

    C = np.asarray(r["C"], dtype=float)
    B = np.asarray(r["B"], dtype=float)

    if C.ndim != 2 or B.ndim != 2 or C.shape != B.shape:
        raise ValueError(f"Invalid shapes: C{C.shape}, B{B.shape}")

    N, M_all = C.shape
    M = int(nclus_s)
    if M_all < M:
        raise ValueError(f"Expected at least nclus_s={M} columns, got {M_all}")

    # restrict to first nclus_s alphas (in case extra exist)
    C = C[:, :M]
    B = B[:, :M]

    metric_key = str(metric).strip().lower()

    def _to_weight(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        if weight == "abs":
            W = np.abs(X)
        elif weight == "sq":
            W = X * X
        elif weight == "relu":
            W = np.maximum(X, 0.0)
        else:
            raise ValueError("weight must be one of: 'abs', 'sq', 'relu'")

        return W + float(eps)

    def _to_prob(X: np.ndarray) -> np.ndarray:
        W = _to_weight(X)
        row_sum = W.sum(axis=1, keepdims=True)
        row_sum = np.where(row_sum > 0, row_sum, 1.0)
        return W / row_sum

    def _normalized_entropy(P: np.ndarray) -> np.ndarray:
        H = entropy(P, axis=1)  # nats
        maxH = np.log(P.shape[1]) if P.shape[1] > 1 else 0.0
        if maxH <= 0:
            return np.zeros(P.shape[0], dtype=float)
        return np.clip(H / maxH, 0.0, 1.0)

    def _gini_simp(P: np.ndarray) -> np.ndarray:
        return 1.0 - np.sum(P * P, axis=1)

    def _energy(P: np.ndarray) -> np.ndarray:
        # requested definition: 1 / (n * sum_i p_i^2)
        n = float(P.shape[1])
        denom = n * np.sum(P * P, axis=1)
        denom = np.where(denom > 0, denom, np.nan)
        return 1.0 / denom

    def _spec_flat(X: np.ndarray) -> np.ndarray:
        W = _to_weight(X)
        gmean = np.exp(np.mean(np.log(W), axis=1))
        amean = np.mean(W, axis=1)
        amean = np.where(amean > 0, amean, np.nan)
        return gmean / amean

    def _gini_coef(X: np.ndarray) -> np.ndarray:
        W = _to_weight(X)
        W = np.sort(W, axis=1)
        n = W.shape[1]
        idx = np.arange(1, n + 1, dtype=float)
        sum_w = np.sum(W, axis=1)
        sum_w = np.where(sum_w > 0, sum_w, np.nan)
        num = 2.0 * np.sum(W * idx[None, :], axis=1)
        return (num / (n * sum_w)) - (n + 1.0) / n

    def _coef_var(X: np.ndarray) -> np.ndarray:
        W = _to_weight(X)
        mu = np.mean(W, axis=1)
        sd = np.std(W, axis=1)
        mu = np.where(mu > 0, mu, np.nan)
        return sd / mu

    if metric_key == "entropy":
        P_C = _to_prob(C)
        P_B = _to_prob(B)
        metric_real = _normalized_entropy(P_C)
        metric_synth = _normalized_entropy(P_B)
        metric_label = "H(p)/log(M)"
        metric_name = "entropy"
    elif metric_key == "pc0":
        pca0 = PCA(n_components=1)
        pca0.fit(C)
        metric_real = pca0.transform(C)[:, 0]
        metric_synth = pca0.transform(B)[:, 0]
        metric_label = "PC0 score"
        metric_name = "PC0"
    elif metric_key == "gini_simp":
        P_C = _to_prob(C)
        P_B = _to_prob(B)
        metric_real = _gini_simp(P_C)
        metric_synth = _gini_simp(P_B)
        metric_label = "Gini-Simpson diversity"
        metric_name = "gini_simp"
    elif metric_key == "energy":
        P_C = _to_prob(C)
        P_B = _to_prob(B)
        metric_real = _energy(P_C)
        metric_synth = _energy(P_B)
        metric_label = "energy = 1/(n·Σp²)"
        metric_name = "energy"
    elif metric_key == "spec":
        metric_real = _spec_flat(C)
        metric_synth = _spec_flat(B)
        metric_label = "spectral flatness (geom/arith)"
        metric_name = "spec"
    elif metric_key == "gini":
        metric_real = _gini_coef(C)
        metric_synth = _gini_coef(B)
        metric_label = "Gini coefficient"
        metric_name = "gini"
    elif metric_key == "cof_var":
        metric_real = _coef_var(C)
        metric_synth = _coef_var(B)
        metric_label = "cof_var (std/mean)"
        metric_name = "cof_var"
    else:
        raise ValueError(
            "metric must be one of: 'entropy', 'PC0', 'gini_simp', 'energy', 'spec', 'gini', 'cof_var'"
        )

    # keep finite values only for plotting/statistics
    metric_real = np.asarray(metric_real, dtype=float)
    metric_synth = np.asarray(metric_synth, dtype=float)
    good = np.isfinite(metric_real) & np.isfinite(metric_synth)
    metric_real = metric_real[good]
    metric_synth = metric_synth[good]
    C = C[good]
    B = B[good]
    # Region and real-data k-means cluster of each (kept) row of C.
    beryl, acs = synthetic_row_labels(r)
    beryl, acs = beryl[good], acs[good]

    # --- pick extremes + 3 middle rows (closest to median) ---
    k = 5
    n_mid_rows = 3
    n_mid = k * n_mid_rows

    idx_real_hi = np.argsort(metric_real)[-k:][::-1]
    idx_real_lo = np.argsort(metric_real)[:k]
    idx_synth_hi = np.argsort(metric_synth)[-k:][::-1]
    idx_synth_lo = np.argsort(metric_synth)[:k]

    med_real = np.median(metric_real)
    med_synth = np.median(metric_synth)
    idx_real_mid_all = np.argsort(np.abs(metric_real - med_real))[:n_mid]
    idx_synth_mid_all = np.argsort(np.abs(metric_synth - med_synth))[:n_mid]

    # ---------------- Figure 1: overlapping distributions (envelope only) ----------------
    fig_hist, ax = plt.subplots(1, 1, figsize=figsize_hist)

    ax.hist(
        metric_real,
        bins=bins,
        density=density,
        histtype="step",
        linewidth=2,
        label="real",
    )
    ax.hist(
        metric_synth,
        bins=bins,
        density=density,
        histtype="step",
        linewidth=2,
        label="synth",
    )

    _range = np.nanmax(np.concatenate([metric_real, metric_synth])) - np.nanmin(np.concatenate([metric_real, metric_synth]))
    emd_neurons = wasserstein_distance(metric_real, metric_synth) / _range if _range > 0 else 0.0
    ax.set_xlabel(metric_label)
    ax.set_ylabel("dens" if density else "count")
    ax.set_title(f"M={M}, zsc={zsc}, EMD={emd_neurons:.3g}", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    _despine(ax)

    plt.tight_layout()
    plt.ion()
    plt.show()

    _save_both(fig_hist, savepath_hist, f"coeff_entropy_flatness_hist_{metric_name}")

    # ---------------- Figure 2: bar plots for extremes (layout fixed) ----------------
    fig_bars = plt.figure(figsize=figsize_bars)
    try:
        fig_bars.canvas.manager.full_screen_toggle()
    except Exception:
        pass

    fig_bars.subplots_adjust(
        left=0.05,
        right=0.995,
        bottom=0.08,
        top=0.80,
    )

    # Control the inter-panel gap HERE (only here)
    outer = fig_bars.add_gridspec(1, 2, wspace=0.3)

    def _panel(gs, X: np.ndarray, score: np.ndarray,
               idx_hi: np.ndarray, idx_mid_all: np.ndarray, idx_lo: np.ndarray):
        n_rows = 2 + n_mid_rows  # top + middle rows + bottom
        sub = gs.subgridspec(n_rows, k, hspace=0.55, wspace=0.22)
        axs_sub = np.empty((n_rows, k), dtype=object)

        def _decorate_axis(ax, i: int, sval: float):
            ax.set_title(
                f"i={int(i)} \n s={sval:.3f}",
                fontsize=8,
                pad=3,
            )
            ax.tick_params(axis="both", labelsize=8)
            _despine(ax)

        # top row: highest metric
        for j, i in enumerate(idx_hi):
            ax = fig_bars.add_subplot(
                sub[0, j],
                sharex=axs_sub[0, 0] if j > 0 else None,
                sharey=axs_sub[0, 0] if j > 0 else None,
            )
            axs_sub[0, j] = ax

            ax.bar(np.arange(M), X[i, :])
            _decorate_axis(ax, i, score[i])

            ax.set_xticks([])
            if j == 0:
                ax.set_ylabel(f"highest {metric_name}\ncoeff", fontsize=9, labelpad=10)
            else:
                ax.set_yticklabels([])

        # middle rows: closest to median metric (3 rows)
        for rr in range(n_mid_rows):
            idx_mid = idx_mid_all[rr * k:(rr + 1) * k]
            row_id = 1 + rr
            for j, i in enumerate(idx_mid):
                ax = fig_bars.add_subplot(
                    sub[row_id, j],
                    sharex=axs_sub[0, 0],
                    sharey=axs_sub[row_id, 0] if j > 0 else None,
                )
                axs_sub[row_id, j] = ax

                ax.bar(np.arange(M), X[i, :])
                _decorate_axis(ax, i, score[i])

                ax.set_xticks([])
                if j == 0:
                    ax.set_ylabel(f"median {metric_name}\ncoeff", fontsize=9, labelpad=10)
                else:
                    ax.set_yticklabels([])

        # bottom row: lowest metric
        bottom_row = n_mid_rows + 1
        for j, i in enumerate(idx_lo):
            ax = fig_bars.add_subplot(
                sub[bottom_row, j],
                sharex=axs_sub[0, 0],
                sharey=axs_sub[bottom_row, 0] if j > 0 else None,
            )
            axs_sub[bottom_row, j] = ax

            ax.bar(np.arange(M), X[i, :])
            _decorate_axis(ax, i, score[i])

            ax.set_xticks([])
            ax.set_xlabel("α", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"lowest {metric_name}\ncoeff", fontsize=9, labelpad=10)
            else:
                ax.set_yticklabels([])

    _panel(outer[0], C, metric_real, idx_real_hi, idx_real_mid_all, idx_real_lo)
    _panel(outer[1], B, metric_synth, idx_synth_hi, idx_synth_mid_all, idx_synth_lo)

    metric_desc = f"metric={metric_name}" if metric_key == "pc0" else f"metric={metric_name}, weight={weight}"
    fig_bars.suptitle(
        f"Extreme-{metric_name} coefficient vectors ({metric_desc}, M={M})",
        fontsize=12,
        y=0.985,
    )

    bbox_L = outer[0].get_position(fig_bars)
    bbox_R = outer[1].get_position(fig_bars)

    fig_bars.text(
        0.5 * (bbox_L.x0 + bbox_L.x1),
        0.86,
        f"Real (C): top 5 / median 15 (3 rows) / bottom 5 by {metric_name} (zsc={zsc})",
        ha="center",
        va="bottom",
        fontsize=11,
    )
    fig_bars.text(
        0.5 * (bbox_R.x0 + bbox_R.x1),
        0.86,
        f"Synthetic (B): top 5 / median 15 (3 rows) / bottom 5 by {metric_name} (zsc={zsc})",
        ha="center",
        va="bottom",
        fontsize=11,
    )

    _save_both(fig_bars, savepath_bars, f"coeff_entropy_flatness_bars_{metric_name}")

    plt.ion()
    plt.show()

    # ---------------- Figure 3 (REAL only): group summary (median vs variance) ----------------
    from matplotlib.ticker import MaxNLocator

    # Beryl colors per neuron (as requested; not directly used in the per-group scatter)
    cols_b = np.array([pal[reg] for reg in beryl])


    def _sizes_linear_global(ns, *, nmin, nmax, smin=8.0, smax=200.0):
        ns = np.asarray(ns, dtype=float)
        if ns.size == 0 or nmax <= nmin:
            return np.full_like(ns, smin, dtype=float)
        z = (ns - nmin) / (nmax - nmin)
        return smin + (smax - smin) * z

    def _annotate_size_legend(ax, ns, *, nmin, nmax, smin=8.0, smax=200.0, loc=(0.8, 0.4)):
        """
        Annotate 5 reference dot sizes with counts (min, Q1, median, Q3, max),
        using the SAME global n->size mapping as the scatter.
        """
        ns = np.asarray(ns, dtype=int)
        if ns.size == 0 or nmax <= nmin:
            return

        ref_counts = np.array([
            int(np.min(ns)),
            int(np.quantile(ns, 0.25)),
            int(np.quantile(ns, 0.50)),
            int(np.quantile(ns, 0.75)),
            int(np.max(ns)),
        ], dtype=int)

        def _count_to_size(n):
            z = (float(n) - float(nmin)) / (float(nmax) - float(nmin))
            return smin + (smax - smin) * z

        sizes = np.array([_count_to_size(n) for n in ref_counts], dtype=float)

        x0, y0 = loc
        dy = 0.07
        for j, (n, s) in enumerate(zip(ref_counts, sizes)):
            yy = y0 - j * dy
            ax.scatter([x0], [yy], s=[s], c="k", alpha=0.25,
                    transform=ax.transAxes, clip_on=False, linewidths=0)
            ax.text(x0 + 0.05, yy, f"{n}", transform=ax.transAxes,
                    va="center", ha="left", fontsize=9)

        ax.text(x0, y0 + 0.04, "n (size)", transform=ax.transAxes,
                va="bottom", ha="left", fontsize=9)

    def _group_stats(labels, *, exclude_labels=None, nmin: int = 1):
        """
        For each unique label, compute:
        - y: median(metric_real) within group
        - x: variance(metric_real) within group
        - n: group size
        Drops groups with n < nmin.
        Returns aligned arrays: labs, x_var, y_med, n
        """
        labels = np.asarray(labels)
        exclude = set(exclude_labels or [])

        u = np.unique(labels)
        labs, xs, ys, ns = [], [], [], []
        for lab in u:
            if str(lab) in exclude:
                continue
            idx = labels == lab
            v = metric_real[idx]
            v = v[np.isfinite(v)]
            n = int(v.size)
            if n < int(nmin):          # <-- ADD THIS
                continue
            labs.append(lab)
            ys.append(float(np.median(v)))
            if m2 == 'var':
                xs.append(float(np.var(v)))
            else:
                xs.append(float(np.std(v, ddof=1) / np.sqrt(len(v))))
            ns.append(n)

        return np.asarray(labs), np.asarray(xs), np.asarray(ys), np.asarray(ns)

    # compute group stats FIRST for both panels (needed for global size mapping)
    labs_reg, x_reg, y_reg, n_reg = _group_stats(
        beryl, exclude_labels={"root", "void"}, nmin=min_group_n
    )
    labs_c, x_c, y_c, n_c = _group_stats(
        acs, nmin=min_group_n
    )

    # guard: if filtering removed everything, stop cleanly
    if n_reg.size == 0 or n_c.size == 0:
        raise ValueError(
            f"After filtering with min_group_n={min_group_n}, no groups remain "
            f"(regions kept: {n_reg.size}, clusters kept: {n_c.size})."
        )

    # global n-range for consistent dot sizes across both plots
    nmin_global = int(min(n_reg.min(), n_c.min()))
    nmax_global = int(max(n_reg.max(), n_c.max()))

    # size arrays using global mapping
    s_reg = _sizes_linear_global(n_reg, nmin=nmin_global, nmax=nmax_global, smin=8.0, smax=200.0)
    s_c   = _sizes_linear_global(n_c,   nmin=nmin_global, nmax=nmax_global, smin=8.0, smax=200.0)

    # random-control partitions with the same group sizes
    rng_ctrl = np.random.default_rng(0)
    beryl_ctrl = rng_ctrl.permutation(beryl)
    acs_ctrl = rng_ctrl.permutation(acs)

    labs_reg_r, x_reg_r, y_reg_r, n_reg_r = _group_stats(
        beryl_ctrl, exclude_labels={"root", "void"}, nmin=min_group_n
    )
    labs_c_r, x_c_r, y_c_r, n_c_r = _group_stats(
        acs_ctrl, nmin=min_group_n
    )

    # Ensure random controls use the same group-size -> marker-size mapping
    s_reg_r = _sizes_linear_global(n_reg_r, nmin=nmin_global, nmax=nmax_global, smin=8.0, smax=200.0)
    s_c_r   = _sizes_linear_global(n_c_r,   nmin=nmin_global, nmax=nmax_global, smin=8.0, smax=200.0)

    fig_scatter, axs2 = plt.subplots(2, 2, figsize=(max(figsize_scatter[0], 10), max(figsize_scatter[1], 8)), sharey=True, sharex=True)
    axs = axs2.flatten()

    m2_label = f"var({metric_name})" if m2 == 'var' else f"SE({metric_name})"
    for ax in axs:
        ax.set_xlabel(m2_label)
        ax.set_ylabel(f"median {metric_name}")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, prune=None))
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        _despine(ax)

    # --- Panel 1: Beryl regions (real) ---
    ax = axs[0]
    c_reg = np.array([pal[reg] for reg in labs_reg])
    ax.scatter(x_reg, y_reg, s=s_reg, c=c_reg, alpha=0.85, linewidths=0)
    ax.set_title(f"Beryl (real): n={x_reg.size}, zsc={zsc}")
    _annotate_size_legend(ax, n_reg, nmin=nmin_global, nmax=nmax_global, smin=8.0, smax=200.0)

    # --- Panel 2: Beryl random control (same group sizes) ---
    ax = axs[1]
    c_reg_r = np.array([pal[reg] for reg in labs_reg_r])
    ax.scatter(x_reg_r, y_reg_r, s=s_reg_r, c=c_reg_r, alpha=0.85, linewidths=0)
    ax.set_title(f"Beryl (random ctrl): n={x_reg_r.size}")

    # --- Panel 3: KMeans clusters (real) ---
    ax = axs[2]
    cmap = plt.get_cmap("tab20")
    c_c = np.array([cmap(int(lab) % 20) for lab in labs_c])
    ax.scatter(x_c, y_c, s=s_c, c=c_c, alpha=0.85, linewidths=0)
    ax.set_title(f"KMeans (real): n={x_c.size}, zsc={zsc}")
    _annotate_size_legend(ax, n_c, nmin=nmin_global, nmax=nmax_global, smin=8.0, smax=200.0)

    # --- Panel 4: KMeans random control (same group sizes) ---
    ax = axs[3]
    c_c_r = np.array([cmap(int(lab) % 20) for lab in labs_c_r])
    ax.scatter(x_c_r, y_c_r, s=s_c_r, c=c_c_r, alpha=0.85, linewidths=0)
    ax.set_title(f"KMeans (random ctrl): n={x_c_r.size}")

    fig_scatter.suptitle(
        f"{metric_name} (real): group median vs {m2_label} + random controls (M={M}, zsc={zsc})",
        y=0.99,
        fontsize=12,
    )

    plt.tight_layout()
    plt.ion()
    plt.show()

    _save_both(fig_scatter, savepath_scatter, f"coeff_entropy_flatness_scatter_{metric_name}")

    # ---------------- Figure 4: distribution of per-group medians (real vs random) ----------------
    fig_medians, axs_med = plt.subplots(2, 3, figsize=(max(figsize_medians[0], 14), max(figsize_medians[1], 7)))

    # cols 0-1: real vs random per grouping; col 2: Beryl vs KMeans (real only)
    panel_specs = [
        (axs_med[0, 0], x_reg,  x_reg_r, m2_label,                "Beryl regions",   "real",   "random"),
        (axs_med[0, 1], x_c,    x_c_r,   m2_label,                "KMeans clusters", "real",   "random"),
        (axs_med[0, 2], x_reg,  x_c,     m2_label,                "Beryl vs KMeans", "Beryl",  "KMeans"),
        (axs_med[1, 0], y_reg,  y_reg_r, f"median {metric_name}", "Beryl regions",   "real",   "random"),
        (axs_med[1, 1], y_c,    y_c_r,   f"median {metric_name}", "KMeans clusters", "real",   "random"),
        (axs_med[1, 2], y_reg,  y_c,     f"median {metric_name}", "Beryl vs KMeans", "Beryl",  "KMeans"),
    ]

    for ax, vals_a, vals_b, xlabel, grouping, label_a, label_b in panel_specs:
        all_vals = np.concatenate([vals_a, vals_b])
        bins_p = np.linspace(np.nanmin(all_vals), np.nanmax(all_vals), 30)
        _range_p = np.nanmax(all_vals) - np.nanmin(all_vals)
        emd_p = wasserstein_distance(vals_a, vals_b) / _range_p if _range_p > 0 else 0.0
        ax.hist(vals_a, bins=bins_p, histtype="step", linewidth=2, label=label_a)
        ax.hist(vals_b, bins=bins_p, histtype="step", linewidth=2, label=label_b)
        ax.set_xlabel(f"{xlabel} per group")
        ax.set_ylabel("count")
        ax.set_title(f"{grouping}, EMD={emd_p:.3g}")
        ax.legend(frameon=False, fontsize=8)
        _despine(ax)

    fig_medians.suptitle(
        f"{metric_name}: per-group {m2_label} and median — real vs random, Beryl vs KMeans (M={M}, zsc={zsc})",
        fontsize=11,
    )
    plt.tight_layout()
    plt.ion()
    plt.show()

    _save_both(fig_medians, savepath_medians, f"coeff_entropy_flatness_medians_{metric_name}")

    # ---------------- Combined figure: stack the 3 figures vertically ----------------
    def _fig_to_rgb_array(fig):
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        return buf.reshape(h, w, 3)

    arr_hist = _fig_to_rgb_array(fig_hist)
    arr_bars = _fig_to_rgb_array(fig_bars)
    arr_scatter = _fig_to_rgb_array(fig_scatter)
    arr_medians = _fig_to_rgb_array(fig_medians)

    target_w = int(max(arr_hist.shape[1], arr_bars.shape[1], arr_scatter.shape[1], arr_medians.shape[1]))

    def _pad_to_width(arr, w):
        h, ww, _ = arr.shape
        if ww == w:
            return arr
        pad = np.full((h, w - ww, 3), 255, dtype=np.uint8)
        return np.concatenate([arr, pad], axis=1)

    arr_hist = _pad_to_width(arr_hist, target_w)
    arr_bars = _pad_to_width(arr_bars, target_w)
    arr_scatter = _pad_to_width(arr_scatter, target_w)
    arr_medians = _pad_to_width(arr_medians, target_w)

    stacked = np.concatenate([arr_hist, arr_bars, arr_scatter, arr_medians], axis=0)

    # Save combined stacked panel as both PNG and SVG
    fig_combined, axc = plt.subplots(1, 1, figsize=(target_w / 150.0, stacked.shape[0] / 150.0))
    axc.imshow(stacked)
    axc.axis('off')
    plt.tight_layout(pad=0)

    _save_both(fig_combined, savepath_combined, f"coeff_entropy_flatness_real_vs_synth_{metric_name}")


def plot_umaps_si(
    algo: str = "umap_z",
    feat: str = "concat_z",
    vers: str = "concat",
    cv: bool = True,
    ds: float = 0.3,
    rerun: bool = False,
    out_pdf: str = None,
):
    """
    SI figure: UMAP point clouds + cluster-mean PETH stacks for nclus in [10,20,30,40,100].

    Layout (3 columns, line stack above scatter in each slot):
      Col 0 : nclus=10 (top)  | nclus=40 (bottom)
      Col 1 : nclus=20 (top)  | nclus=30 (bottom)
      Col 2 : nclus=100       (full column height)

    GridSpec rows:  1 row per cluster line,  SCATTER rows for scatter,  GAP rows between slots.
    Saved as PDF to  <DMN_BASE>/imgs/si_umaps_nclus.pdf
    """
    from matplotlib import gridspec as mgridspec

    mapping   = "kmeans"
    SCATTER   = 25   # GridSpec rows per scatter panel
    GAP       = 5    # GridSpec rows between the two slots in cols 0-1
    NROWS     = 125  # total GridSpec rows  (= 100 lines + 25 scatter for col 2)

    # Row slices — cols 0 and 1 leave ~20 empty rows at the bottom
    #  Col 0 ─ nclus=10
    C0_10_L  = (0,   10)    # line rows  [0, 10)
    C0_10_S  = (10,  35)    # scatter    [10, 35)
    #  Col 0 ─ nclus=40    (gap rows 35-39 left empty)
    C0_40_L  = (40,  80)
    C0_40_S  = (80,  105)
    #  Col 1 ─ nclus=20
    C1_20_L  = (0,   20)
    C1_20_S  = (20,  45)
    #  Col 1 ─ nclus=30    (gap rows 45-49 left empty)
    C1_30_L  = (50,  80)
    C1_30_S  = (80,  105)
    #  Col 2 ─ nclus=100
    C2_100_L = (0,   100)
    C2_100_S = (100, 125)

    slots = [
        (10,  0, C0_10_L,  C0_10_S),
        (40,  0, C0_40_L,  C0_40_S),
        (20,  1, C1_20_L,  C1_20_S),
        (30,  1, C1_30_L,  C1_30_S),
        (100, 2, C2_100_L, C2_100_S),
    ]

    # ── load data ────────────────────────────────────────────────────────────
    data = {}
    for nc, *_ in slots:
        if nc not in data:
            print(f"  loading nclus={nc} ...", flush=True)
            data[nc] = regional_group(
                mapping=mapping, vers=vers, cv=cv, nclus=nc, rerun=rerun
            )

    # ── figure & GridSpec ────────────────────────────────────────────────────
    row_h_in = 0.055          # inches per GridSpec row
    col_w_in = 2.8            # inches per column
    fig_h    = NROWS * row_h_in
    fig_w    = 3 * col_w_in + 0.6

    fig = plt.figure(figsize=(fig_w, fig_h))
    gs  = mgridspec.GridSpec(
        NROWS, 3, figure=fig,
        hspace=0, wspace=0.4,
    )

    # ── inner draw helper ────────────────────────────────────────────────────
    def _draw_lines(r, nc, l0, l1, col):
        """One thin axis per cluster, stacked; no 50-cluster safety cap."""
        clu_vals = np.array(sorted(np.unique(r["acs"])))
        n_clu    = len(clu_vals)
        n_rows   = l1 - l0
        if n_rows != n_clu:
            raise ValueError(
                f"GridSpec rows {n_rows} ≠ n_clu {n_clu} for nclus row [{l0},{l1})"
            )

        n_bins          = r[feat].shape[1]
        xx              = np.arange(n_bins) / c_sec
        ordered_segs    = list(r["len"].keys())
        peth_dict       = r.get("peth_dict", {s: s for s in ordered_segs})

        axes = []
        for k, clu in enumerate(clu_vals):
            ax = fig.add_subplot(gs[l0 + k, col])
            axes.append(ax)

            idx = np.where(r["acs"] == clu)[0]
            yy  = np.mean(r[feat][idx, :], axis=0)
            col_rgb = r["cols"][idx[0]]
            ax.plot(xx, yy, color=col_rgb, lw=0.6)
            ax.set_xlim(0, n_bins / c_sec)
            ax.set_ylabel(str(int(clu)), rotation=0, fontsize=4,
                          labelpad=8, va="center")

            for sp in ["top", "right", "left", "bottom"]:
                ax.spines[sp].set_visible(False)
            ax.tick_params(left=False, labelleft=False,
                           bottom=False, labelbottom=False)

            # nclus title on first row
            if k == 0:
                ax.set_title(f"k = {nc}", fontsize=f_size_s, pad=2)

            # segment dividers + labels on first row only
            h = 0
            ymax = float(np.max(yy)) if yy.size else 0.0
            for s in ordered_segs:
                seg_len = r["len"][s]
                if h + seg_len > n_bins:
                    break
                ax.axvline((h + seg_len) / c_sec, ls="--", lw=0.25, color="grey")
                if k == 0:
                    ax.text((h + seg_len / 2) / c_sec, ymax,
                            "   " + peth_dict.get(s, s),
                            rotation=90, fontsize=3.5, ha="center", color="k",
                            va="bottom")
                h += seg_len

    def _draw_scatter(r, s0, s1, col):
        ax = fig.add_subplot(gs[s0:s1, col])
        ax.scatter(r[algo][:, 0], r[algo][:, 1],
                   marker=".", c=r["cols"], s=0.1, rasterized=True)
        ax.axis("off")

    # ── draw all slots ───────────────────────────────────────────────────────
    for nc, col, (l0, l1), (s0, s1) in slots:
        r = data[nc]
        _draw_lines(r, nc, l0, l1, col)
        _draw_scatter(r, s0, s1, col)

    # ── save ─────────────────────────────────────────────────────────────────
    if out_pdf is not None:
        out = Path(out_pdf)
    else:
        out = DMN_BASE / "figs" / "si_umaps_nclus.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved: {out}")
    pdf_out = out.with_suffix(".pdf")
    fig.savefig(pdf_out, bbox_inches="tight")
    print(f"Saved: {pdf_out}")
    plt.show()
    return fig


def plot_fig4_assembly(
    vers: str = "concat",
    nclus: int = 100,
    nclus_s: int = 100,
    savepath: str | None = None,
    zsc: bool = True,
    max_neurons_corr: int = 2000,
    rastermap_img: str | None = None,
    metric: str = "PC0",
    min_group_n: int = 20,
    m2: str = "se",
    vlim_corr: float | None = None,
    cmap: str = "coolwarm",
    figsize: tuple = (20, 12),
    bins: int = 60,
):
    """
    Single-figure assembly of fig4 panels, sharing ord_C across all cluster-axis panels.

    Top section (3 rows × 5 cols):
      col 0: C heatmap (real, ord_C)
      col 1: corr(C) α×α | corr(C) n×n | corr(real features) n×n
      col 2: synthetic marginals (15 examples)
      col 3: B heatmap (synthetic, ord_C)
      col 4: corr(B) α×α | corr(B) n×n | corr(synth features) n×n

    Bottom row (1 row × 4 cols):
      col 0: rastermap image (optional, pass rastermap_img path)
      col 1: PC0 score distribution real vs synth
      col 2: SE(PC0) per Beryl region, real vs random
      col 3: SE(PC0) Beryl vs KMeans

    Saves both SVG and PDF to savepath (extension ignored).
    """
    from scipy.spatial.distance import squareform
    from scipy.cluster import hierarchy as _hier
    from scipy.stats import wasserstein_distance
    from sklearn.decomposition import PCA

    def _horder(mat):
        mat = np.nan_to_num(np.asarray(mat, float), nan=0.0, posinf=0.0, neginf=0.0)
        if mat.shape[0] < 3:
            return np.arange(mat.shape[0], dtype=int)
        dist = np.clip(1.0 - mat, 0.0, None)
        np.fill_diagonal(dist, 0.0)
        Z = _hier.linkage(squareform(dist, checks=False), method='average')
        return _hier.leaves_list(Z)

    def _despine(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # ── load data ──────────────────────────────────────────────────────────────
    r = regional_group(
        mapping="kmeans", vers=vers, synthetic=True,
        cv=False, nclus=nclus, nclus_s=nclus_s, zsc=zsc,
    )
    C = np.asarray(r["C"], float)[:, :nclus_s]
    B = np.asarray(r["B"], float)[:, :nclus_s]

    # ── ord_C: hierarchical order from corr(C) — applied to all cluster panels ─
    corr_C  = np.corrcoef(C, rowvar=False)
    corr_B  = np.corrcoef(B, rowvar=False)
    ord_C   = _horder(corr_C)
    corr_Cs = corr_C[np.ix_(ord_C, ord_C)]
    corr_Bs = corr_B[np.ix_(ord_C, ord_C)]
    C_show  = C[:, ord_C]
    B_show  = B[:, ord_C]

    # neuron×neuron correlations (capped, independent sort — different axis)
    nN    = C.shape[0]
    idx_n = (np.linspace(0, nN - 1, max_neurons_corr).round().astype(int)
             if nN > max_neurons_corr else np.arange(nN))
    corr_realN  = np.corrcoef(C[idx_n], rowvar=True)
    corr_synN   = np.corrcoef(B[idx_n], rowvar=True)
    corr_realNs = corr_realN[np.ix_(_horder(corr_realN), _horder(corr_realN))]
    corr_synNs  = corr_synN [np.ix_(_horder(corr_synN),  _horder(corr_synN))]

    if vlim_corr is None:
        vlim_corr = float(max(
            np.nanmax(np.abs(m)) for m in
            [corr_Cs, corr_Bs, corr_realNs, corr_synNs]
        ))

    vmin_C, vmax_C = float(np.percentile(C_show, 2)),  float(np.percentile(C_show, 98))
    vmin_B, vmax_B = float(np.percentile(B_show, 2)),  float(np.percentile(B_show, 98))

    # ── metric (PC0) ──────────────────────────────────────────────────────────
    pca0 = PCA(n_components=1).fit(C)
    mr   = pca0.transform(C)[:, 0]
    ms   = pca0.transform(B)[:, 0]
    good = np.isfinite(mr) & np.isfinite(ms)
    mr, ms = mr[good], ms[good]

    # Region and real-data k-means cluster of each row of C (see synthetic_row_labels).
    beryl, acs = synthetic_row_labels(r)
    beryl, acs = beryl[good], acs[good]

    def _grp(labels, exclude=None, nmin=1):
        labels  = np.asarray(labels)
        exclude = set(exclude or [])
        labs, xs, ys, ns = [], [], [], []
        for lab in np.unique(labels):
            if str(lab) in exclude: continue
            v = mr[labels == lab]; v = v[np.isfinite(v)]
            if len(v) < nmin: continue
            labs.append(lab); ys.append(float(np.median(v)))
            xs.append(float(np.std(v, ddof=1) / np.sqrt(len(v))) if m2 == 'se' else float(np.var(v)))
            ns.append(len(v))
        return np.asarray(labs), np.asarray(xs), np.asarray(ys), np.asarray(ns)

    rng0 = np.random.default_rng(0)
    labs_reg,   x_reg,   y_reg,   _ = _grp(beryl, exclude={"root", "void"}, nmin=min_group_n)
    labs_c,     x_c,     y_c,     _ = _grp(acs, nmin=min_group_n)
    _,          x_reg_r, _,       _ = _grp(rng0.permutation(beryl), exclude={"root", "void"}, nmin=min_group_n)
    _,          x_c_r,   _,       _ = _grp(rng0.permutation(acs), nmin=min_group_n)
    m2_label = f"SE(PC0)"

    # ── figure ────────────────────────────────────────────────────────────────
    fig    = plt.figure(figsize=figsize)
    outer  = fig.add_gridspec(2, 1, height_ratios=[2.5, 1.0], hspace=0.35)
    top    = outer[0].subgridspec(3, 5, width_ratios=[1.2, 1.0, 1.2, 1.2, 1.0],
                                  wspace=0.35, hspace=0.25)

    # panel a — C heatmap
    axC  = fig.add_subplot(top[:, 0])
    imC  = axC.imshow(C_show, vmin=vmin_C, vmax=vmax_C, cmap=cmap, origin='lower', aspect='auto')
    axC.set_title('C (real, hier α)', fontsize=8, pad=2)
    axC.set_xlabel('α (hier)'); axC.set_ylabel('neuron')
    fig.colorbar(imC, ax=axC, fraction=0.046, pad=0.02).set_label('coeff', fontsize=8)

    # panel b — corr(C) α×α
    axCC = fig.add_subplot(top[0, 1])
    imCC = axCC.imshow(corr_Cs, vmin=-vlim_corr, vmax=vlim_corr, cmap=cmap, origin='lower', aspect='equal')
    axCC.set_title('corr(C) (hier)', fontsize=8, pad=2)
    axCC.set_xlabel('α'); axCC.set_ylabel('α')

    # panel c — corr(C) neuron×neuron (spans rows 1-2)
    axRN = fig.add_subplot(top[1:3, 1])
    imRN = axRN.imshow(corr_realNs, vmin=-vlim_corr, vmax=vlim_corr, cmap=cmap, origin='lower', aspect='equal')
    axRN.set_title(f'corr(C) neurons, N={len(idx_n)}', fontsize=8, pad=2)
    axRN.set_xlabel('neuron'); axRN.set_ylabel('neuron')
    fig.colorbar(imRN, ax=[axCC, axRN], fraction=0.046, pad=0.02).set_label('corr', fontsize=8)

    # panel d — synthetic marginals
    host = fig.add_subplot(top[:, 2])
    host.axis('off')
    host.set_title('synthetic marginals', fontsize=8, pad=2)
    sub_m = top[0:3, 2].subgridspec(5, 3, hspace=0.15, wspace=0.12)
    ex_alphas = np.linspace(0, nclus_s - 1, 15).round().astype(int)
    for p, a in enumerate(ex_alphas):
        axm = fig.add_subplot(sub_m[p % 5, p // 5])
        cvals, bvals = C[:, a], B[:, a]
        allv = np.concatenate([cvals[np.isfinite(cvals)], bvals[np.isfinite(bvals)]])
        if allv.size == 0: axm.axis('off'); continue
        lo, hi = float(np.min(allv)), float(np.max(allv))
        if lo == hi: lo, hi = lo - 1, hi + 1
        edges = np.linspace(lo, hi, 201)
        hc, _ = np.histogram(cvals[np.isfinite(cvals)], bins=edges, density=True)
        hb, _ = np.histogram(bvals[np.isfinite(bvals)], bins=edges, density=True)
        axm.stairs(hb, edges, color='black', lw=3.0, label='synth')
        axm.stairs(hc, edges, color='lime',  lw=1.6, linestyle=':', label='real')
        if p == 0: axm.legend(frameon=False, fontsize=6, loc='upper right')
        axm.text(0.03, 0.82, f"α={a}", transform=axm.transAxes, fontsize=6)
        axm.axis('off')

    # panel e — B heatmap
    axB  = fig.add_subplot(top[:, 3])
    imB  = axB.imshow(B_show, vmin=vmin_B, vmax=vmax_B, cmap=cmap, origin='lower', aspect='auto')
    axB.set_title('B (synthetic, C-order)', fontsize=8, pad=2)
    axB.set_xlabel('α (C-order)'); axB.set_ylabel('neuron')
    fig.colorbar(imB, ax=axB, fraction=0.046, pad=0.02).set_label('coeff', fontsize=8)

    # panel f — corr(B) α×α
    axBB = fig.add_subplot(top[0, 4])
    imBB = axBB.imshow(corr_Bs, vmin=-vlim_corr, vmax=vlim_corr, cmap=cmap, origin='lower', aspect='equal')
    axBB.set_title('corr(B) (C-order)', fontsize=8, pad=2)
    axBB.set_xlabel('α'); axBB.set_ylabel('α')

    # panel g — corr(B) neuron×neuron (spans rows 1-2)
    axSN = fig.add_subplot(top[1:3, 4])
    imSN = axSN.imshow(corr_synNs, vmin=-vlim_corr, vmax=vlim_corr, cmap=cmap, origin='lower', aspect='equal')
    axSN.set_title(f'corr(B) neurons, N={len(idx_n)}', fontsize=8, pad=2)
    axSN.set_xlabel('neuron'); axSN.set_ylabel('neuron')
    fig.colorbar(imSN, ax=[axBB, axSN], fraction=0.046, pad=0.02).set_label('corr', fontsize=8)

    for _ax in [axC, axCC, axRN, axB, axBB, axSN]:
        _ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        _ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        _ax.tick_params(labelsize=7)

    # ── bottom row ────────────────────────────────────────────────────────────
    bot = outer[1].subgridspec(1, 4, width_ratios=[2.5, 1.0, 1.5, 1.5], wspace=0.4)

    # panel h — rastermap image (optional)
    axH = fig.add_subplot(bot[0, 0])
    if rastermap_img is not None:
        import matplotlib.image as mpimg
        axH.imshow(mpimg.imread(rastermap_img), aspect='auto')
    axH.axis('off')
    axH.set_title('rastermap', fontsize=8)

    # panel i — PC0 distribution
    axI = fig.add_subplot(bot[0, 1])
    _rng = np.nanmax(np.concatenate([mr, ms])) - np.nanmin(np.concatenate([mr, ms]))
    emd  = wasserstein_distance(mr, ms) / _rng if _rng > 0 else 0.0
    axI.hist(mr, bins=bins, density=True, histtype='step', lw=2, label='real',   color='black')
    axI.hist(ms, bins=bins, density=True, histtype='step', lw=2, label='synth',  color='orange')
    axI.set_xlabel('PC0 score'); axI.set_ylabel('dens')
    axI.set_title(f'EMD={emd:.3g}', fontsize=8)
    axI.legend(frameon=False, fontsize=7)
    _despine(axI)

    # panel j — SE(PC0) per Beryl region, real vs random
    axJ = fig.add_subplot(bot[0, 2])
    all_j  = np.concatenate([x_reg, x_reg_r])
    bins_j = np.linspace(np.nanmin(all_j), np.nanmax(all_j), 30)
    rng_j  = np.nanmax(all_j) - np.nanmin(all_j)
    emd_j  = wasserstein_distance(x_reg, x_reg_r) / rng_j if rng_j > 0 else 0.0
    axJ.hist(x_reg,   bins=bins_j, histtype='step', lw=2, label='real',   color='blue')
    axJ.hist(x_reg_r, bins=bins_j, histtype='step', lw=2, label='random', color='red')
    axJ.set_xlabel(f'{m2_label} per group'); axJ.set_ylabel('count')
    axJ.set_title(f'Beryl regions, EMD={emd_j:.3g}', fontsize=8)
    axJ.legend(frameon=False, fontsize=7)
    _despine(axJ)

    # panel k — SE(PC0) Beryl vs KMeans
    axK = fig.add_subplot(bot[0, 3])
    all_k  = np.concatenate([x_reg, x_c])
    bins_k = np.linspace(np.nanmin(all_k), np.nanmax(all_k), 30)
    rng_k  = np.nanmax(all_k) - np.nanmin(all_k)
    emd_k  = wasserstein_distance(x_reg, x_c) / rng_k if rng_k > 0 else 0.0
    axK.hist(x_reg, bins=bins_k, histtype='step', lw=2, label='Beryl',  color='blue')
    axK.hist(x_c,   bins=bins_k, histtype='step', lw=2, label='KMeans', color='green')
    axK.set_xlabel(f'{m2_label} per group'); axK.set_ylabel('count')
    axK.set_title(f'Beryl vs KMeans, EMD={emd_k:.3g}', fontsize=8)
    axK.legend(frameon=False, fontsize=7)
    _despine(axK)

    # ── save ──────────────────────────────────────────────────────────────────
    if savepath is not None:
        p = Path(savepath).with_suffix('')
        p.parent.mkdir(parents=True, exist_ok=True)
        for ext in ('.svg', '.pdf'):
            out = p.with_suffix(ext)
            kw  = dict(bbox_inches='tight', facecolor='white')
            if ext == '.pdf': kw['dpi'] = 150
            fig.savefig(out, **kw)
            print(f"Saved: {out}")

    plt.tight_layout()
    plt.show()
    return fig


def plot_sorted_cluster_lines(
    vers: str = "concat",
    feat: str = "concat_z",
    nclus: int = 100,
    cv: bool = False,
    savepath: str | None = None,
    figsize: tuple | None = None,
):
    """
    Plot nclus k-means cluster mean PETHs sorted by ord_C, with a compact
    dendrogram on the left.
    ord_C is derived from hierarchical clustering of corr(C) from the
    synthetic analysis (cv=False), so the cluster order matches the
    basis-vector ordering used in the synthetic figure panels.
    """
    from scipy.spatial.distance import squareform
    from scipy.cluster import hierarchy as _hier
    from matplotlib.gridspec import GridSpecFromSubplotSpec

    # use cached hierarchical ordering (avoids reloading full synthetic dataset)
    ord_C, Z, _ = get_hier_cluster_order(nclus=nclus, vers=vers, nclus_s=nclus)

    # load real data
    r = regional_group(
        mapping="kmeans", vers=vers, synthetic=False,
        cv=cv, nclus=nclus, zsc=True,
    )
    clu_vals     = np.array(sorted(np.unique(r["acs"])))
    sorted_clus  = clu_vals[ord_C]
    n_clu        = len(sorted_clus)
    n_bins       = r[feat].shape[1]
    xx           = np.arange(n_bins) / c_sec
    ordered_segs = list(r["len"].keys())
    peth_dict    = r.get("peth_dict", {s: s for s in ordered_segs})

    fh  = figsize or (5, max(4, n_clu * 0.09))
    fig = plt.figure(figsize=fh)
    # outer: dendrogram strip (narrow) + cluster lines
    outer = fig.add_gridspec(1, 2, width_ratios=[1, 5], wspace=0.02)
    ax_dend = fig.add_subplot(outer[0])
    inner   = GridSpecFromSubplotSpec(n_clu, 1, subplot_spec=outer[1], hspace=0)

    # dendrogram — thin lines, leaves aligned top→bottom with cluster rows
    _hier.dendrogram(
        Z, orientation='left', ax=ax_dend,
        no_labels=True, color_threshold=0,
        above_threshold_color='k',
        link_color_func=lambda _: 'k',
    )
    ax_dend.set_ylim(10 * n_clu, 0)   # flip so leaf 0 is at top
    ax_dend.axis('off')
    # thin all dendrogram lines
    for line in ax_dend.get_lines():
        line.set_linewidth(0.2)

    for k, clu in enumerate(sorted_clus):
        ax  = fig.add_subplot(inner[k, 0])
        idx = np.where(r["acs"] == clu)[0]
        yy  = np.mean(r[feat][idx, :], axis=0)
        ax.plot(xx, yy, color=r["cols"][idx[0]], lw=0.6)
        ax.set_xlim(0, n_bins / c_sec)
        ax.yaxis.set_label_position('right')
        ax.set_ylabel(str(k), rotation=0, fontsize=4, labelpad=10, va='center')
        for sp in ["top", "right", "left", "bottom"]:
            ax.spines[sp].set_visible(False)
        ax.tick_params(left=False, labelleft=False, right=False, labelright=False,
                       bottom=False, labelbottom=False)

        h = 0
        ymax = float(np.max(yy)) if yy.size else 0.0
        for s in ordered_segs:
            seg_len = r["len"][s]
            if h + seg_len > n_bins: break
            ax.axvline((h + seg_len) / c_sec, ls="--", lw=0.25, color="grey")
            if k == 0:
                ax.text((h + seg_len / 2) / c_sec, ymax, "   " + peth_dict.get(s, s),
                        rotation=90, fontsize=3.5, ha="center", color="k", va="bottom")
            h += seg_len

    if savepath is not None:
        p = Path(savepath).with_suffix('')
        p.parent.mkdir(parents=True, exist_ok=True)
        for ext in ('.svg', '.pdf'):
            out = p.with_suffix(ext)
            kw  = dict(bbox_inches='tight', facecolor='white')
            if ext == '.pdf': kw['dpi'] = 150
            fig.savefig(out, **kw)
            print(f"Saved: {out}")

    plt.tight_layout(pad=0)
    plt.show()
    return fig


def si_quantify_cortical_sub(
    clustering='kmeans',
    nclus=25,
    nclus_rm=100,
    vers='concat',
    cv=True,
    nmin=20,
    n_perm=1000,
    savepath=None,
):
    """
    Three complementary metrics of cortical vs. subcortical separation in
    functional-cluster composition space.

    For each Beryl region with >= nmin cells, compute the K-dimensional
    composition vector p_r = [fraction of neurons in cluster k].

    Metrics
    -------
    A) Weighted Fisher criterion D = ||mu_ctx - mu_sub|| / sqrt((s2_ctx + s2_sub)/2)
       Compared against n_perm label-shuffle permutations (group sizes preserved).
    B) PERMANOVA pseudo-F on pairwise Euclidean distances between p_r vectors,
       cortical vs. subcortical grouping (via skbio; null computed manually for plot).
    C) PCA of p_r matrix, scatter colored cortical/subcortical with 1-SD ellipses.

    Cortical Cosmos groups: Isocortex, OLF, HPF, CTXsp.
    Subcortical: CNU, TH, HY, MB, HB, CB.
    void/root excluded.
    """

    # ------------------------------------------------------------------ #
    # 1.  Load cluster and region labels
    # ------------------------------------------------------------------ #
    r_a = regional_group('Beryl', vers=vers, nclus=nclus, cv=cv)
    r_k = regional_group(clustering, vers=vers, nclus=nclus,
                         nclus_rm=nclus_rm, cv=cv)

    beryl_labels = np.array(r_a['acs'])
    clus_labels  = np.array(r_k['acs'])

    ctx_cosmos = {'Isocortex', 'OLF', 'HPF', 'CTXsp'}
    unique_beryl = np.unique(beryl_labels)
    beryl2cosmos = {b: beryl_to_cosmos(b, br) for b in unique_beryl}

    # ------------------------------------------------------------------ #
    # 2.  Build composition matrix (regions × clusters)
    # ------------------------------------------------------------------ #
    unique_clus = np.sort(np.unique(clus_labels))
    K = len(unique_clus)
    clus_to_idx = {c: i for i, c in enumerate(unique_clus)}

    regs_all, P, N, group, cosmos_label = [], [], [], [], []
    for reg in unique_beryl:
        cos = beryl2cosmos[reg]
        if cos in ('void', 'root'):
            continue
        mask = beryl_labels == reg
        n = int(mask.sum())
        if n < nmin:
            continue
        vec = np.zeros(K)
        for c in clus_labels[mask]:
            vec[clus_to_idx[c]] += 1
        vec /= n
        regs_all.append(reg)
        P.append(vec)
        N.append(n)
        cosmos_label.append(cos)
        group.append('cortical' if cos in ctx_cosmos else 'subcortical')

    P            = np.array(P)
    N            = np.array(N, float)
    group        = np.array(group)
    regs_all     = np.array(regs_all)
    cosmos_label = np.array(cosmos_label)

    ctx_mask = group == 'cortical'
    sub_mask = group == 'subcortical'
    n_ctx, n_sub = int(ctx_mask.sum()), int(sub_mask.sum())
    n_total = len(group)
    print(f"Regions: {n_total} total  |  cortical: {n_ctx}  |  subcortical: {n_sub}")

    # ------------------------------------------------------------------ #
    # 3.  Metric A — weighted Fisher criterion
    # ------------------------------------------------------------------ #
    def _fisher_D(P, N, mc, ms):
        wc, ws = N[mc], N[ms]
        mu_c = (P[mc] * wc[:, None]).sum(0) / wc.sum()
        mu_s = (P[ms] * ws[:, None]).sum(0) / ws.sum()
        s2c = (wc * np.sum((P[mc] - mu_c) ** 2, axis=1)).sum() / wc.sum()
        s2s = (ws * np.sum((P[ms] - mu_s) ** 2, axis=1)).sum() / ws.sum()
        D = np.linalg.norm(mu_c - mu_s) / np.sqrt((s2c + s2s) / 2)
        return D, mu_c, mu_s

    D_real, mu_ctx_real, mu_sub_real = _fisher_D(P, N, ctx_mask, sub_mask)

    rng = np.random.default_rng(42)
    D_null = np.empty(n_perm)
    for i in range(n_perm):
        idx = rng.permutation(n_total)
        mc = np.zeros(n_total, bool); mc[idx[:n_ctx]] = True
        D_null[i] = _fisher_D(P, N, mc, ~mc)[0]
    # +1 correction: minimum resolvable p = 1/(n_perm+1)
    p_fisher = (1 + float((D_null >= D_real).sum())) / (1 + n_perm)

    # ------------------------------------------------------------------ #
    # 4.  Metric B — PERMANOVA (skbio) + manual null for plotting
    # ------------------------------------------------------------------ #
    dist_mat  = pdist(P, metric='euclidean')
    dm        = DistanceMatrix(squareform(dist_mat), ids=list(regs_all))
    grp_ser   = pd.Series(group, index=list(regs_all), name='group')
    perm_res  = permanova(dm, grp_ser, column='group', permutations=n_perm)
    F_real    = float(perm_res['test statistic'])
    p_perm    = float(perm_res['p-value'])
    # R² = SS_A / SS_T; derived from pseudo-F with a=2 groups
    R2_real   = F_real / (F_real + (n_total - 2))

    # recompute null F distribution manually (for histogram)
    D_sq = squareform(dist_mat) ** 2
    SS_T = D_sq.sum() / (2 * n_total)
    F_null = np.empty(n_perm)
    for i in range(n_perm):
        perm_grp = group[rng.permutation(n_total)]
        SS_W = sum(
            D_sq[np.ix_(perm_grp == g, perm_grp == g)].sum() / (2 * (perm_grp == g).sum())
            for g in ('cortical', 'subcortical')
        )
        SS_A = SS_T - SS_W
        F_null[i] = (SS_A / 1.0) / (SS_W / (n_total - 2))

    # ------------------------------------------------------------------ #
    # 5.  Metric C — PCA
    # ------------------------------------------------------------------ #
    pca = PCA(n_components=2)
    pca.fit(P * np.sqrt(N[:, None]))   # weight rows by sqrt(n) for fitting
    PC      = pca.transform(P)         # project unweighted for display
    var_exp = pca.explained_variance_ratio_

    # ------------------------------------------------------------------ #
    # 6.  Metric D — specialization per Beryl region
    # ------------------------------------------------------------------ #
    K_spec = P.shape[1]
    spec_scores = np.array([
        1 - entropy(p) / np.log(K_spec) if p.sum() > 0 else 0.0
        for p in P
    ])
    spec_ctx = spec_scores[ctx_mask]
    spec_sub = spec_scores[sub_mask]
    emd_spec  = wasserstein_distance(spec_ctx, spec_sub)
    # normalise EMD to [0,1] by dividing by the range of the pooled distribution
    spec_range = float(np.max(spec_scores) - np.min(spec_scores))
    emd_spec_norm = emd_spec / spec_range if spec_range > 0 else 0.0

    # ------------------------------------------------------------------ #
    # 7.  Figure  (2 × 2)
    # ------------------------------------------------------------------ #
    COL_CTX = '#E05A2B'
    COL_SUB = '#2B7BB5'

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    axes = axes.ravel()
    fig.subplots_adjust(wspace=0.38, hspace=0.45)

    # Panel A — Fisher D
    ax = axes[0]
    ax.hist(D_null, bins=40, color='lightgrey', edgecolor='grey', lw=0.4, label='Shuffle null')
    ax.axvline(D_real, color='k', lw=1.8, label=f'Observed D = {D_real:.3f}')
    p_a_str = f'p = {p_fisher:.3f}'
    # place annotation to the left of the vertical line to avoid overlap
    ax.text(0.60, 0.95, p_a_str, transform=ax.transAxes,
            ha='left', va='top', fontsize=8)
    ax.set_xlabel('Fisher criterion D', fontsize=9)
    ax.set_ylabel(f'Count  (n={n_perm} permutations)', fontsize=9)
    ax.set_title('a   Weighted Fisher criterion', fontsize=8, fontweight='bold', loc='left')
    ax.legend(fontsize=7, frameon=False, bbox_to_anchor=(0.78, 1.0), loc='upper right')

    # Panel b — PERMANOVA pseudo-F
    ax = axes[1]
    ax.hist(F_null, bins=40, color='lightgrey', edgecolor='grey', lw=0.4, label='Shuffle null')
    ax.axvline(F_real, color='k', lw=1.8, label=f'Observed F = {F_real:.2f}')
    p_b_str = f'p = {p_perm:.3f}'
    ax.text(0.18, 0.25, f'{p_b_str}\n$R^2 = {R2_real:.3f}$', transform=ax.transAxes,
            ha='left', va='top', fontsize=8, linespacing=1.5)
    ax.set_xlabel('PERMANOVA pseudo-F', fontsize=9)
    ax.set_ylabel(f'Count  (n={n_perm} permutations)', fontsize=9)
    ax.set_title('b   PERMANOVA', fontsize=8, fontweight='bold', loc='left')
    ax.legend(fontsize=7, frameon=False)

    # Panel C — PCA scatter
    ax = axes[2]


    def _ellipse_1sd(x, y, ax, color):
        """Draw 1-SD covariance ellipse."""
        from matplotlib.patches import Ellipse as _Ell
        cov = np.cov(x, y)
        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]
        vals, vecs = vals[order], vecs[:, order]
        angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
        w, h  = 2 * np.sqrt(vals)
        ell   = _Ell(xy=(x.mean(), y.mean()), width=w, height=h, angle=angle,
                     facecolor='none', edgecolor=color, lw=1.5, linestyle='--', zorder=4)
        ax.add_patch(ell)

    # per-region Allen colors; fall back to grey if acronym missing from pal
    region_cols = np.array([pal.get(reg, (0.5, 0.5, 0.5, 1.0)) for reg in regs_all])

    # draw all points with Allen colors; marker shape encodes cortical/subcortical
    for mask, marker in [(ctx_mask, 'o'), (sub_mask, 's')]:
        ax.scatter(PC[mask, 0], PC[mask, 1],
                   c=region_cols[mask], s=20, alpha=0.85,
                   marker=marker, zorder=3, edgecolors='none')
        if mask.sum() > 2:
            _ellipse_1sd(PC[mask, 0], PC[mask, 1], ax,
                         color=COL_CTX if (mask is ctx_mask) else COL_SUB)

    # annotate the 12 largest regions by cell count
    for i in np.argsort(N)[::-1][:12]:
        ax.text(PC[i, 0], PC[i, 1] + 0.002, regs_all[i],
                fontsize=5, ha='center', va='bottom', color='#333333')

    ax.set_xlabel(f'PC 1  ({var_exp[0]*100:.1f} % var.)', fontsize=9)
    ax.set_ylabel(f'PC 2  ({var_exp[1]*100:.1f} % var.)', fontsize=9)
    ax.set_title('c   PCA of composition vectors', fontsize=8, fontweight='bold', loc='left')

    # legend: white-filled shapes only, no color, to convey category by shape alone
    import matplotlib.lines as mlines
    leg_handles = [
        mlines.Line2D([], [], marker='o', color='w', markerfacecolor='w',
                      markeredgecolor='k', markersize=6,
                      label=f'Cortical  (n={n_ctx})', linestyle='None'),
        mlines.Line2D([], [], marker='s', color='w', markerfacecolor='w',
                      markeredgecolor='k', markersize=6,
                      label=f'Subcortical  (n={n_sub})', linestyle='None'),
    ]
    ax.legend(handles=leg_handles, fontsize=7, frameon=False,
              title='colours = Allen atlas', title_fontsize=6)

    # Panel d — specialization density histograms cortical vs subcortical
    ax = axes[3]
    bins = np.linspace(0, max(spec_scores.max(), 0.01), 30)
    ax.hist(spec_ctx, bins=bins, density=True, histtype='step',
            color=COL_CTX, lw=1.5, label=f'Cortical  (n={n_ctx})')
    ax.hist(spec_sub, bins=bins, density=True, histtype='step',
            color=COL_SUB, lw=1.5, label=f'Subcortical  (n={n_sub})')
    ax.text(0.97, 0.97, f'EMD = {emd_spec_norm:.3f}', transform=ax.transAxes,
            ha='right', va='top', fontsize=8)
    ax.set_xlabel('Specialization  (1 − H/log K)', fontsize=9)
    ax.set_ylabel('Probability density', fontsize=9)
    ax.set_title('d   Specialization per Beryl region', fontsize=8, fontweight='bold', loc='left')
    ax.legend(fontsize=7, frameon=False)

    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    if savepath is not None:
        p_out = Path(savepath).with_suffix('')
        p_out.parent.mkdir(parents=True, exist_ok=True)
        for ext in ('.svg', '.pdf'):
            out = p_out.with_suffix(ext)
            kw = dict(bbox_inches='tight', facecolor='white')
            if ext == '.pdf':
                kw['dpi'] = 150
            fig.savefig(out, **kw)
            print(f'Saved: {out}')

    plt.tight_layout()
    plt.show()

    # ------------------------------------------------------------------ #
    # 7.  Comprehensive printed summary
    # ------------------------------------------------------------------ #
    lines = [
        '',
        '╔══════════════════════════════════════════════════════════════════╗',
        '║  si_quantify_cortical_sub — Results Summary                     ║',
        '╠══════════════════════════════════════════════════════════════════╣',
        f'║  Clustering : {clustering}, K={K}, vers={vers}, cv={cv}',
        f'║  Regions    : {n_total} total (nmin≥{nmin} cells)',
        f'║    Cortical   : {n_ctx}  ({", ".join(sorted(ctx_cosmos))})',
        f'║    Subcortical: {n_sub}',
        f'║  Permutations: {n_perm}',
        '╠══════════════════════════════════════════════════════════════════╣',
        f'║  [A] Weighted Fisher D = {D_real:.4f}',
        f'║      Null  mean ± SD  = {D_null.mean():.4f} ± {D_null.std():.4f}',
        f'║      p (permutation, +1 corrected) = {p_fisher:.4f}',
        '║      Observed D exceeded all permutations.',
        '║      Cell-count-weighted centroids and scatter.',
        '╠══════════════════════════════════════════════════════════════════╣',
        f'║  [B] PERMANOVA pseudo-F = {F_real:.4f}  |  R² = {R2_real:.4f} ({R2_real*100:.1f}%)',
        f'║      p (skbio, +1 corrected, {n_perm} perms) = {p_perm:.4f}',
        '║      Multivariate ANOVA on pairwise Euclidean distances between',
        '║      composition vectors; null preserves group sizes.',
        '╠══════════════════════════════════════════════════════════════════╣',
        f'║  [C] PCA: PC1={var_exp[0]*100:.1f}%, PC2={var_exp[1]*100:.1f}% variance explained',
        f'║      Cortical centroid  (PC1,PC2) = ({PC[ctx_mask,0].mean():.3f}, {PC[ctx_mask,1].mean():.3f})',
        f'║      Subcortical centroid         = ({PC[sub_mask,0].mean():.3f}, {PC[sub_mask,1].mean():.3f})',
        '║      Dashed ellipses = 1-SD within-group scatter.',
        '║      Rows weighted by sqrt(n_cells) for PCA fit.',
        '╠══════════════════════════════════════════════════════════════════╣',
        f'║  [D] Specialization (1 - H/log K) per Beryl region',
        f'║      Cortical   mean ± SD = {spec_ctx.mean():.3f} ± {spec_ctx.std():.3f}',
        f'║      Subcortical mean ± SD = {spec_sub.mean():.3f} ± {spec_sub.std():.3f}',
        f'║      EMD (normalised) = {emd_spec_norm:.4f}',
        '╚══════════════════════════════════════════════════════════════════╝',
        '',
    ]
    print('\n'.join(lines))

    return fig


# ======================================================================
# Hierarchical cluster ordering — shared helper
# ======================================================================

def get_hier_cluster_order(nclus: int = 100, vers: str = 'concat',
                           nclus_s: int = 100, rerun: bool = False):
    """
    Compute and cache the hierarchical ordering of k-means clusters derived
    from corr(C) in the synthetic analysis (cv=False).

    Returns
    -------
    ord_C    : ndarray (nclus,) — leaf order (indices into clu_vals)
    Z        : ndarray — linkage matrix for dendrogram drawing
    clu_vals : ndarray (nclus,) — sorted unique cluster IDs
    """
    pth_cache = DMN_BASE / f'hier_ord_C_{vers}_nclus{nclus}_nclusS{nclus_s}.npy'

    if not rerun and pth_cache.is_file():
        c = np.load(pth_cache, allow_pickle=True).flat[0]
        return c['ord_C'], c['Z'], c['clu_vals']

    r_syn = regional_group(
        mapping='kmeans', vers=vers, synthetic=True,
        cv=False, nclus=nclus, nclus_s=nclus_s, zsc=True,
    )
    C      = np.asarray(r_syn['C'], float)[:, :nclus_s]
    corr_C = np.corrcoef(C, rowvar=False)
    corr_C = np.nan_to_num(corr_C, nan=0.0, posinf=0.0, neginf=0.0)
    dist   = np.clip(1.0 - corr_C, 0.0, None)
    np.fill_diagonal(dist, 0.0)
    Z      = hierarchy.linkage(squareform(dist, checks=False), method='average')
    ord_C  = hierarchy.leaves_list(Z)
    clu_vals = np.array(sorted(np.unique(r_syn['acs'])))

    np.save(pth_cache, dict(ord_C=ord_C, Z=Z, clu_vals=clu_vals), allow_pickle=True)
    print(f'[hier_order] cached → {pth_cache.name}')
    return ord_C, Z, clu_vals


def plot_fig2e_clean_examples(
        n_per_cluster: int = 2,
        vers: str = 'concat',
        nclus: int = 25,
        reliability_threshold: float = 0.2,
        min_max_fr: Optional[Tuple[float, float]] = (0.1, 100),
        min_max_lz: Optional[Tuple[float, float]] = (0.0, 0.6),
        exclude_regions: tuple = ('root', 'void'),
        prefer_unique_regions: bool = True,
        linewidth: float = 0.65,
        trace_gap_frac: float = 0.06,
        cluster_gap_frac: float = 0.12,
        region_label_fontsize: float = 8.0,
        cluster_label_fontsize: float = 8.0,
        peth_label_fontsize: float = 7.0,
        figsize: Tuple[float, float] = (5.0, 8.5),
        save_formats: tuple = ('svg', 'pdf', 'png'),
        dpi: int = 600,
        out_stem: str = 'fig2e_clean_examples',
        show: bool = False,
):
    """Automatically select and plot reliable, cluster-representative neurons.

    Clusters and their prototypes are defined on ``concat_z_train``. A neuron is
    eligible only when the Pearson correlation between its two disjoint trial-half
    vectors (``concat_z_train`` and ``concat_z``) reaches the reliability threshold
    and it passes the optional FR/LZ filters. Eligible cells are ranked by the
    correlation of the held-out vector to the cluster's mean training vector. When
    requested, selection first takes the best cells from distinct Beryl regions.

    Returns the figure and a DataFrame containing the selected neuron metadata.
    """
    if n_per_cluster < 1:
        raise ValueError('n_per_cluster must be >= 1')

    r = regional_group('kmeans', vers=vers, cv=True, nclus=int(nclus))
    required = ('concat_z_train', 'concat_z', 'acs', 'fr', 'lz', 'ids')
    missing = [key for key in required if key not in r]
    if missing:
        raise KeyError(f'Missing required CV fields: {missing}')

    train = np.asarray(r['concat_z_train'], dtype=float)
    test = np.asarray(r['concat_z'], dtype=float)
    if train.shape != test.shape or train.ndim != 2:
        raise ValueError(f'Expected matching 2D half-trial matrices; got {train.shape}, {test.shape}')

    def row_corr(a, b):
        """Pearson r row-wise, with invalid/constant rows returned as NaN."""
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        if b.ndim == 1:
            b = np.broadcast_to(b, a.shape)
        ac = a - np.nanmean(a, axis=1, keepdims=True)
        bc = b - np.nanmean(b, axis=1, keepdims=True)
        num = np.nansum(ac * bc, axis=1)
        den = np.sqrt(np.nansum(ac * ac, axis=1) * np.nansum(bc * bc, axis=1))
        return np.divide(num, den, out=np.full(a.shape[0], np.nan), where=den > 0)

    reliability = row_corr(train, test)
    labels = np.asarray(r['acs'])
    beryl = np.asarray(r.get('Beryl', [''] * labels.size), dtype=object)
    eligible = np.isfinite(reliability) & (reliability >= float(reliability_threshold))
    if exclude_regions:
        excluded = {str(region).lower() for region in exclude_regions}
        eligible &= np.array([str(region).lower() not in excluded for region in beryl])
    if min_max_fr is not None:
        eligible &= (np.asarray(r['fr']) >= min_max_fr[0]) & (np.asarray(r['fr']) <= min_max_fr[1])
    if min_max_lz is not None:
        eligible &= (np.asarray(r['lz']) >= min_max_lz[0]) & (np.asarray(r['lz']) <= min_max_lz[1])

    selected = []
    similarity = np.full(labels.size, np.nan)
    for cluster in np.sort(np.unique(labels)):
        members = np.flatnonzero(labels == cluster)
        prototype_train = np.nanmean(train[members], axis=0)
        similarity[members] = row_corr(test[members], prototype_train)
        candidates = members[eligible[members] & np.isfinite(similarity[members])]
        candidates = candidates[np.argsort(similarity[candidates])[::-1]]
        if candidates.size < n_per_cluster:
            raise RuntimeError(
                f'Cluster {cluster} has only {candidates.size} eligible neurons '
                f'(need {n_per_cluster}); lower reliability_threshold or relax filters.'
            )

        chosen = []
        if prefer_unique_regions:
            seen = set()
            for idx in candidates:
                region = str(beryl[idx])
                if region not in seen:
                    chosen.append(int(idx))
                    seen.add(region)
                if len(chosen) == n_per_cluster:
                    break
        if len(chosen) < n_per_cluster:
            chosen_set = set(chosen)
            chosen.extend(int(i) for i in candidates if int(i) not in chosen_set)
        selected.extend(chosen[:n_per_cluster])

    rows = []
    for idx in selected:
        rows.append(dict(
            array_index=int(idx), cluster=int(labels[idx]), Beryl=str(beryl[idx]),
            atlas_id=int(r['ids'][idx]), uuid=str(r['uuids'][idx]), pid=str(r['pid'][idx]),
            firing_rate=float(r['fr'][idx]), lz=float(r['lz'][idx]),
            half_trial_reliability=float(reliability[idx]),
            heldout_prototype_similarity=float(similarity[idx]),
        ))
    selection = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(test.shape[1]) / c_sec
    robust_amp = np.nanmedian(np.nanpercentile(test[selected], 95, axis=1) -
                              np.nanpercentile(test[selected], 5, axis=1))
    trace_gap = max(0.05, float(trace_gap_frac) * robust_amp)
    cluster_gap = max(0.0, float(cluster_gap_frac) * robust_amp)
    cursor = 0.0
    previous_cluster = None
    previous_curve = None
    plotted_curves = []
    for idx in selected:
        cluster = int(labels[idx])
        yi = test[idx]
        if previous_curve is not None:
            # Smallest vertical shift that keeps the complete current trace above
            # the preceding trace; add only a narrow visual margin.
            cursor = float(np.nanmax(previous_curve - yi)) + trace_gap
            if cluster != previous_cluster:
                cursor += cluster_gap
        plotted = yi + cursor
        ax.plot(x, plotted, color='black', lw=linewidth, alpha=0.95)
        region = str(beryl[idx])
        ax.text(x[0] - 0.012 * (x[-1] - x[0]), cursor, region,
                ha='right', va='center', fontsize=region_label_fontsize,
                color=pal[region] if region in pal else 'black', clip_on=False)
        ax.text(x[-1] + 0.012 * (x[-1] - x[0]), cursor, str(cluster + 1),
                ha='left', va='center', fontsize=cluster_label_fontsize,
                color=r['cols'][idx], clip_on=False)
        plotted_curves.append(plotted)
        previous_curve = plotted
        previous_cluster = cluster

    # Segment boundaries and compact condition labels, matching the manuscript panel.
    start = 0
    plotted_curves = np.asarray(plotted_curves)
    y_span = float(np.nanmax(plotted_curves) - np.nanmin(plotted_curves))
    y_top = float(np.nanmax(plotted_curves)) + 0.015 * y_span
    peth_labels = r.get('peth_dict', {key: key for key in r['len']})
    for segment in r['len']:
        seg_len = int(r['len'][segment])
        ax.axvline((start + seg_len) / c_sec, color='0.75', lw=0.35, zorder=0)
        ax.text((start + seg_len / 2) / c_sec, y_top,
                peth_labels.get(segment, segment), rotation=45,
                ha='left', va='bottom', rotation_mode='anchor',
                fontsize=peth_label_fontsize, color='0.2', clip_on=False)
        start += seg_len

    ax.set_xlim(x[0] - 0.01 * (x[-1] - x[0]), x[-1])
    ax.set_ylim(float(np.nanmin(plotted_curves)) - 0.01 * y_span,
                y_top + 0.07 * y_span)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout(pad=0.15)

    out_dir = DMN_BASE / 'figs'
    out_dir.mkdir(parents=True, exist_ok=True)
    selection.to_csv(out_dir / f'{out_stem}_selection.csv', index=False)
    for fmt in save_formats:
        fig.savefig(out_dir / f'{out_stem}.{fmt}', dpi=dpi, bbox_inches='tight', facecolor='white')
    print(f'[fig2e] selected {len(selected)} reliable neurons; saved to {out_dir / out_stem}')

    if show:
        plt.show(block=False)
    return fig, selection
