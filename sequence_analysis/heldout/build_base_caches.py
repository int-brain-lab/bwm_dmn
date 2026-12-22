#!/usr/bin/env python3
"""Build seq_trial_spikes.npz and all four seq_detect.npz caches from local
ONE passingSpikes.table.pqt, trials.pqt, and clusters.pqt files using the
exact functions and seeds from bwm_dmn/seq_detect/."""

import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

REPO = Path('/home/mic/dmn/ari_update/bwm_dmn')
sys.path.insert(0, str(REPO / 'seq_detect'))
sys.path.insert(0, str(REPO / 'stint_thin'))

import seq_detect as SD
import seq_trial_spikes as TS

RUN_DIR = Path('/home/mic/dmn/ari_update/local_run')
RES_DIR = RUN_DIR / 'res'
PID_MAP_PATH = RUN_DIR / 'pid_to_passing_spikes.json'
CLUSTERS_PQT = Path('/home/mic/Downloads/ONE/alyx.internationalbrainlab.org/bwm_tables/clusters.pqt')
TRIALS_PQT = Path('/home/mic/Downloads/ONE/bwm_tables/trials.pqt')

# Globals initialized once per worker process
_TRIALS_BY_EID = None
_UNITS_BY_PID = None
_PID_TO_PS = None
_INS = None


def _init_worker(trials_by_eid, units_by_pid, pid_to_ps, ins_dict):
    global _TRIALS_BY_EID, _UNITS_BY_PID, _PID_TO_PS, _INS
    _TRIALS_BY_EID = trials_by_eid
    _UNITS_BY_PID = units_by_pid
    _PID_TO_PS = pid_to_ps
    _INS = ins_dict


def _run_seq_detect_mode(pid, eid, times, cidx, ids, units_uuids, trials_sub, pooled, align, out_dir):
    f = out_dir / 'shards' / f'{pid}.npz'
    if f.exists():
        return
    n_c = len(ids)
    events = SD.session_events(trials_sub, eid, pooled=pooled, contrast=None, align=align)
    types = list(events)
    seed = zlib.crc32(pid.encode())
    R = {}
    for k in types:
        ti = (SD.TYPES + ['pooled']).index(k)
        key = [seed, ti]
        if align == 'move':
            key = key + [101]
        R[k] = SD.per_type(times, cidx, n_c, events[k], np.random.default_rng(key))

    PN = np.stack([R[k]['p_null'] for k in types], -1)
    PO = np.stack([R[k]['p'] for k in types], -1)
    ntr = np.stack([R[k]['ntr'] for k in types], -1)
    PN = np.where(ntr[None, None] > 0, PN, 1.0)
    mn_null, mn_obs = PN.min(-1), PO.min(-1)
    p_corr = (1 + (mn_null <= mn_obs[None]).sum(0)) / (SD.N_DRAWS + 1)
    p0_corr = (1 + (mn_null[1:] <= mn_null[:1]).sum(0)) / SD.N_DRAWS

    def st(key, axis=1):
        return np.stack([R[k][key] for k in types], axis)

    res = {
        'uuid': units_uuids,
        'cluster_id': ids,
        'types': np.array(types),
        'contrast': np.array('all'),
        'align': np.array(align),
        'ntr': ntr.T,
        'n_active': st('n_active').astype(np.int32),
        'obs': st('obs').astype(np.int32),
        'peak': st('peak').astype(np.int16),
        'p': st('p').astype(np.float32),
        'p0': st('p0').astype(np.float32),
        'p_corr': p_corr.astype(np.float32),
        'p0_corr': p0_corr.astype(np.float32),
        'rel': st('rel'),
        'P_circ': st('P_circ', 2),
        'P_exact': st('P_exact', 2),
    }
    tmp = f.with_name(f'{f.stem}.tmp{os.getpid()}.npz')
    np.savez_compressed(tmp, **res)
    os.replace(tmp, f)


def _run_trial_spikes(pid, eid, times, cidx, ids, units_uuids, trials_sub, out_dir):
    f = out_dir / 'shards' / f'{pid}.npz'
    if f.exists():
        return
    res = {
        'uuid': units_uuids,
        'cluster_id': ids,
        'types': np.array(list(TS.KEEP)),
    }
    for A, al in TS.ALIGN.items():
        idx, ev_all = TS.type_trials(trials_sub, eid, al)
        ntr = []
        for short, k in TS.KEEP.items():
            n, c, t, b = TS.per_type(times, cidx, ev_all[idx[k]])
            ntr.append(n)
            res[f'{A}{short}_cell'] = c
            res[f'{A}{short}_trial'] = t
            res[f'{A}{short}_fb'] = b
            res[f'{A}{short}_tsess'] = idx[k].astype(np.int32)
        res[f'{A}ntr'] = np.array(ntr)
    tmp = f.with_name(f'{f.stem}.tmp{os.getpid()}.npz')
    np.savez_compressed(tmp, **res)
    os.replace(tmp, f)


def process_pid(pid):
    t0 = time.time()
    eid = _INS[pid]
    dirs = {
        'ts': RES_DIR / 'seq_trial_spikes_all',
        'stim': RES_DIR / 'seq_detect',
        'move': RES_DIR / 'seq_detect_move',
    }
    if all((d / 'shards' / f'{pid}.npz').exists() for d in dirs.values()):
        return pid, 0.0, 'cached'

    units_uuids, ids = _UNITS_BY_PID[pid]
    trials_sub = _TRIALS_BY_EID[eid]
    df = pd.read_parquet(_PID_TO_PS[pid], columns=['times', 'clusters'])
    times = df['times'].to_numpy()
    clus = df['clusters'].to_numpy()
    keep = np.isin(clus, ids)
    times, clus = times[keep], clus[keep]
    if np.any(np.diff(times) < 0):
        order = np.argsort(times, kind='mergesort')
        times, clus = times[order], clus[order]
    cidx = np.searchsorted(ids, clus)

    _run_trial_spikes(pid, eid, times, cidx, ids, units_uuids, trials_sub, dirs['ts'])
    _run_seq_detect_mode(pid, eid, times, cidx, ids, units_uuids, trials_sub, False, 'stim', dirs['stim'])
    _run_seq_detect_mode(pid, eid, times, cidx, ids, units_uuids, trials_sub, False, 'move', dirs['move'])
    return pid, time.time() - t0, f'{len(ids)} cells'


def main():
    t_start = time.time()
    for sub in ('seq_trial_spikes_all', 'seq_detect', 'seq_detect_move'):
        (RES_DIR / sub / 'shards').mkdir(parents=True, exist_ok=True)

    ins = pd.read_csv(SD.INSERTIONS).set_index('pid')
    pids = sorted(ins.index)
    ins_dict = {p: str(ins.loc[p, 'eid']) for p in pids}
    pid_to_ps = json.load(open(PID_MAP_PATH))

    print('Loading clusters.pqt and trials.pqt...', flush=True)
    cl = pd.read_parquet(CLUSTERS_PQT, columns=['uuids', 'cluster_id', 'pid', 'label'])
    cl = cl[(cl['label'] == 1) & cl['pid'].isin(pids)]
    units_by_pid = {}
    for pid, grp in cl.groupby('pid'):
        g = grp.sort_values('cluster_id')
        units_by_pid[pid] = (g['uuids'].to_numpy().astype(str), g['cluster_id'].to_numpy().astype(np.int64))

    trials_all = pd.read_parquet(TRIALS_PQT)
    trials_all['eid'] = trials_all['eid'].astype(str)
    needed_eids = set(ins_dict.values())
    trials_all = trials_all[trials_all['eid'].isin(needed_eids)]
    trials_by_eid = {eid: df.reset_index(drop=True) for eid, df in trials_all.groupby('eid')}
    del cl, trials_all

    n_workers = 24
    print(f'Processing {len(pids)} insertions with {n_workers} workers...', flush=True)
    done = 0
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(trials_by_eid, units_by_pid, pid_to_ps, ins_dict),
    ) as ex:
        for pid, dt, info in ex.map(process_pid, pids, chunksize=1):
            done += 1
            if done % 25 == 0 or done == len(pids):
                print(f'[{done}/{len(pids)}] elapsed {time.time() - t_start:.1f}s (last {pid[:8]} {info} {dt:.1f}s)',
                      flush=True)

    print('Stacking seq_detect outputs...', flush=True)
    for sub in ('seq_detect', 'seq_detect_move'):
        out_p = RES_DIR / sub
        if not (out_p / 'seq_detect.npz').exists():
            SD.stack(SimpleNamespace(out=out_p, pids=None))

    print('Stacking and verifying seq_trial_spikes.npz...', flush=True)
    ts_dir = RES_DIR / 'seq_trial_spikes_all'
    if not (ts_dir / 'seq_trial_spikes.npz').exists():
        TS.stack(SimpleNamespace(
            out=ts_dir,
            pids=None,
            verify=RES_DIR / 'seq_detect' / 'seq_detect.npz',
            verify_move=RES_DIR / 'seq_detect_move' / 'seq_detect.npz',
        ))

    print(f'ALL BASE CACHES BUILT AND VERIFIED in {time.time() - t_start:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
