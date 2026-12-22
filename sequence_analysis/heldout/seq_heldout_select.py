"""Quarter-split selection for the held-out summary figure, all six trial
types, stimulus-aligned ([0, 150) ms).

Quarter = trial position % 4 in the type's own (stimulus) list; odd half =
Q0 + Q2 (selection), even half = Q1 + Q3 (measurement, not used here).

Selection, per type, odd half only (as seq_heldout_width.select):
  pre-filter  odd trials with >= 1 spike >= max(10% of odd trials, 3)
  shuffle     seq_detect circular-shift test on the odd trials, p < .05
              (seq_detect.npz p, set 'odd')
  agreement   Q0 and Q2 peaks (argmax over the 67 non-wrapped columns)
              within 6.25 ms; both quarters need >= 1 active trial

Chance: the same three steps on seq_detect's shuffle draw 0 as data. Draw 0
shifts are regenerated with seq_detect's seeds (default_rng([crc32(pid),
type index]), odd shifts first); the shuffle step uses seq_detect's p0
(draw 0 against draws 1..1999), the agreement step the Q0 / Q2 peaks of the
draw-0-shifted spikes. Pre-filter does not change under shifts.

Checks: (1) the odd and the Q0 + Q2 column sums equal seq_detect's P_circ;
(2) odd-trial n_active equals seq_detect's; (3) p recomputed from the
regenerated shifts equals seq_detect's p for a sample of units (so the
draw-0 shifts are seq_detect's); (4) LLL and RRR passes equal
seq_heldout_width.select on a sample of units.

Output: journals/figs/seq_detect/heldout_select/heldout_select.npz, .json, .png

    python seq_heldout_select.py SPIKES SEQ_DETECT_NPZ
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / 'seq_detect'))
from seq_detect import N_DRAWS, NF, STARTS, FINE, TYPES, colsum  # noqa: E402

import seq_heldout_data as H  # noqa: E402

NW = np.flatnonzero(STARTS * FINE * 1e3 + 12.5 <= 150 + 1e-9)
T = STARTS[NW] * FINE * 1e3 + 6.25
TOL = 6.25
SHORT = ['chg', 'LLL', 'LRL', 'RRR', 'RLR', 'mis']
OUT = Path('journals/figs/seq_detect/heldout_select')


def col_counts(cell, fb, n_c):
    """(cells, 72) circular column sums of spike counts."""
    out = np.zeros((n_c, 72), np.int64)
    for a in range(0, n_c, 10000):                          # blocks (memory)
        b = min(n_c, a + 10000)
        m = (cell >= a) & (cell < b)
        S = np.bincount((cell[m] - a) * NF + fb[m], minlength=(b - a) * NF).reshape(b - a, NF)
        out[a:b] = colsum(S)
    return out


def n_act(cell, trial, n_c):
    """Trials with >= 1 spike, per cell."""
    key = np.unique(cell.astype(np.int64) * 100000 + trial)
    return np.bincount(key // 100000, minlength=n_c)


def agree(C0, C2, a0, a2):
    return (a0 > 0) & (a2 > 0) & (np.abs(T[C0[:, NW].argmax(1)] - T[C2[:, NW].argmax(1)]) <= TOL)


def draw0_shifts(pid, ti, n):
    rng = np.random.default_rng([zlib.crc32(pid.encode()), ti])
    return rng.integers(0, NF, size=(N_DRAWS, n))           # odd shifts (first draw in seq_detect)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('spikes', type=Path)
    ap.add_argument('seq', type=Path)
    ap.add_argument('--n-check', type=int, default=40)
    a = ap.parse_args()
    z = np.load(a.spikes)
    sd = np.load(a.seq)
    uuid = z['uuid'].astype(str)
    if not np.array_equal(sd['uuid'].astype(str), uuid):
        raise SystemExit('uuid order differs between seq_detect.npz and the spike file')
    assert list(z['types']) == SHORT and list(sd['types']) == TYPES
    n_c = len(uuid)
    pid = z['cell_pid'].astype(str)
    pids = list(z['pids'].astype(str))
    cell_ins = np.searchsorted(np.array(pids), pid)
    assert (np.array(pids)[cell_ins] == pid).all()
    rng = np.random.default_rng(0)

    import seq_detect_stages as ST
    raw = np.load(ST.STACK, allow_pickle=True).flat[0]
    lab = dict(zip(np.asarray(raw['uuids']).astype(str), raw['rm_labels']))
    grp = np.array(['sparse' if lab.get(u, -1) in ST.SPARSE else 'dense' if lab.get(u, -1) in ST.DENSE
                    else 'other' for u in uuid])

    PASS = np.zeros((n_c, 6), bool)
    CH = np.zeros((n_c, 6), bool)
    PK = np.full((n_c, 6), np.nan)                          # odd-half (Q0 + Q2) peak, ms
    steps = {}
    checks = {}
    for ti, s in enumerate(SHORT):
        cell, trial, fb = z[f'{s}_cell'], z[f'{s}_trial'].astype(np.int64), z[f'{s}_fb'].astype(np.int64)
        ntr = z['ntr'][:, ti].astype(int)
        q = trial % 4
        odd = q % 2 == 0
        Codd = col_counts(cell[odd], fb[odd], n_c)
        C0 = col_counts(cell[q == 0], fb[q == 0], n_c)
        C2 = col_counts(cell[q == 2], fb[q == 2], n_c)
        # check 1: odd column means = P_circ odd; Q0 + Q2 = odd
        n_odd = (ntr + 1) // 2
        with np.errstate(invalid='ignore', divide='ignore'):
            d = np.nanmax(np.abs(Codd / n_odd[:, None] - sd['P_circ'][0, :, ti].astype(float)))
        assert np.array_equal(C0 + C2, Codd)
        a_odd = n_act(cell[odd], trial[odd], n_c)
        a0, a2 = n_act(cell[q == 0], trial[q == 0], n_c), n_act(cell[q == 2], trial[q == 2], n_c)
        same_act = bool(np.array_equal(a_odd, sd['n_active'][:, ti, 1]))
        pre = (a_odd >= np.maximum(0.1 * n_odd, 3)) & (n_odd > 0)
        shuf = sd['p'][:, ti, 1] < .05
        agr = agree(C0, C2, a0, a2)
        PASS[:, ti] = pre & shuf & agr
        PK[:, ti] = T[Codd[:, NW].argmax(1)]

        # chance: draw 0 shifts per insertion
        sh_fb = np.empty_like(fb)
        ins_of_spike = cell_ins[cell]
        for k, p_ in enumerate(pids):
            m = ins_of_spike == k
            if not m.any():
                continue
            n = int(ntr[pid == p_][0])
            sh0 = draw0_shifts(p_, ti, n)[0]
            sh_fb[m] = (fb[m] + sh0[trial[m]]) % NF
        C0s = col_counts(cell[q == 0], sh_fb[q == 0], n_c)
        C2s = col_counts(cell[q == 2], sh_fb[q == 2], n_c)
        CH[:, ti] = pre & (sd['p0'][:, ti, 1] < .05) & agree(C0s, C2s, a0, a2)

        # check 3: p from regenerated shifts = seq_detect p (sample of units with spikes)
        cand = np.flatnonzero(pre)
        samp = rng.choice(cand, min(a.n_check, len(cand)), replace=False)
        o = np.argsort(cell, kind='stable')
        off = np.searchsorted(cell[o], np.arange(n_c + 1))
        dp = 0.0
        for u in samp:
            sl = o[off[u]:off[u + 1]]
            n = int(ntr[u])
            sh = draw0_shifts(pid[u], ti, n)
            oddt = np.arange(0, n, 2)
            pp = H.shuffle_p(trial[sl], fb[sl], oddt, n, shifts=sh)
            dp = max(dp, abs(pp - float(sd['p'][u, ti, 1])))
        checks[s] = dict(max_diff_odd_pcirc=float(d), n_active_equal=same_act, max_diff_p_sample=dp,
                         n_sample=int(len(samp)))
        steps[s] = {g: dict(n=int((grp == g).sum()), pre=int((pre & (grp == g)).sum()),
                            shuffle=int((pre & shuf & (grp == g)).sum()),
                            agree=int((PASS[:, ti] & (grp == g)).sum()),
                            chance=int((CH[:, ti] & (grp == g)).sum())) for g in ('sparse', 'dense', 'other')}
        print(s, checks[s], {g: steps[s][g] for g in ('sparse', 'dense')}, flush=True)

    # check 4: LLL / RRR against seq_heldout_width.select (with seq_detect's odd p)
    import seq_heldout_width as W
    D = H.load(a.spikes)
    for s in ('LLL', 'RRR'):
        ti = SHORT.index(s)
        samp = np.concatenate([rng.choice(np.flatnonzero(PASS[:, ti]), 100, replace=False),
                               rng.choice(np.flatnonzero(~PASS[:, ti] & (sd['p'][:, ti, 1] < .05)), 100, replace=False)])
        ok = W.select(D, s, samp, sd['p'][:, ti, 1])
        checks[f'{s}_vs_width_select'] = int((ok != PASS[samp, ti]).sum())
        print(s, 'disagreements with seq_heldout_width.select on 200 units:', checks[f'{s}_vs_width_select'])

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / 'heldout_select.npz', uuid=uuid, group=grp, types=np.array(SHORT),
                        passed=PASS, chance=CH, odd_peak_ms=PK)
    uni = {g: dict(n=int((grp == g).sum()), passed=int((PASS.any(1) & (grp == g)).sum()),
                   chance=int((CH.any(1) & (grp == g)).sum())) for g in ('sparse', 'dense')}
    json.dump(dict(steps=steps, union=uni, checks=checks), open(OUT / 'heldout_select.json', 'w'), indent=1)
    print('union', uni)

    # figure: % of group passing per type and in >= 1 type, real vs chance
    col = {'sparse': ST.COL['sparse'], 'dense': ST.COL['dense']}
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw=dict(width_ratios=[6, 1.3]))
    x = np.arange(6)
    for j, g in enumerate(('sparse', 'dense')):
        m = grp == g
        r = 100 * PASS[m].mean(0)
        c = 100 * CH[m].mean(0)
        ax[0].bar(x + (j - 0.5) * 0.38, r, 0.36, color=col[g], label=f'{g} (n = {m.sum():,})')
        ax[0].hlines(c, x + (j - 0.5) * 0.38 - 0.18, x + (j - 0.5) * 0.38 + 0.18, color='k', lw=1.2)
        for xi, v in zip(x, r):
            ax[0].text(xi + (j - 0.5) * 0.38, v + 0.4, f'{v:.1f}', ha='center', fontsize=6.5)
        ax[1].bar(j, 100 * uni[g]['passed'] / uni[g]['n'], 0.7, color=col[g])
        ax[1].hlines(100 * uni[g]['chance'] / uni[g]['n'], j - 0.35, j + 0.35, color='k', lw=1.2)
        ax[1].text(j, 100 * uni[g]['passed'] / uni[g]['n'] + 0.6, f'{100 * uni[g]["passed"] / uni[g]["n"]:.1f}',
                   ha='center', fontsize=7)
    ax[0].plot([], [], 'k', lw=1.2, label='chance (shuffle draw 0 as data)')
    ax[0].set_xticks(x, SHORT)
    ax[0].set_ylabel('% of group passing')
    ax[0].set_title('selected on Q0 + Q2: pre-filter, shuffle p < .05, Q0 / Q2 peaks within 6.25 ms', fontsize=9)
    ax[0].legend(frameon=False, fontsize=7)
    ax[1].set_xticks([0, 1], ['sparse', 'dense'])
    ax[1].set_title('in ≥ 1 type', fontsize=9)
    for a_ in ax:
        a_.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / 'heldout_select.png', dpi=150)


if __name__ == '__main__':
    main()
