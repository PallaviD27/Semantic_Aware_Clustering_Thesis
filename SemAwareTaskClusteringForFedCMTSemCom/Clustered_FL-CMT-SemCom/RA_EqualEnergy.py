"""Equal-energy baseline for the existing EuroSAT RA experiment.

Each client gets exactly E_total/K. For each SNR, choose integer bitwidths
(maximizing total payload, NOT DG) and feasible variable transmission times
under the unchanged total time and Shannon constraints. Exhaustive enumeration
is inexpensive for three clients and bits 3..16.

The DG values are used for reporting only, never for choosing an allocation.
Any unused time is distributed proportionally to the minimum feasible times.
Power is E_k/T_k. No existing RA outputs are overwritten.
"""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import brentq

from RA_Common import (
    BITS_PER_FEATURE_VECTOR, MIN_BITS, MAX_BITS, Channel,
    load_gain_table, bits_at, assert_solution_valid, append_solution_rows,
)

SCHEME = 'Equal_energy_variable_time'


def minimum_required_time(bits: int, energy: float, gamma: float,
                          bandwidth: float, max_time: float) -> float:
    """Smallest positive T satisfying D*b <= W*T*log2(1+gamma*E/T).

    Fixed-energy capacity is increasing in T. Return inf when even T=max_time
    cannot support the requested bitwidth. No artificial bit clipping.
    """
    payload = BITS_PER_FEATURE_VECTOR * bits
    def delivered(t):
        if t <= 0:
            return -float(payload)
        return float(bandwidth*t*np.log1p(gamma*energy/t)/np.log(2)-payload)
    if delivered(max_time) < -1e-8:
        return float('inf')
    if abs(delivered(max_time)) <= 1e-8:
        return float(max_time)
    return float(brentq(delivered, 1e-16*max_time, max_time,
                        xtol=1e-14*max_time, rtol=1e-12))


def equal_energy_baseline(gains: np.ndarray, ch: Channel):
    """Maximize aggregate payload bits given E_k=E_total/K and sum T_k<=Tmax.

    Equal energy is imposed exactly. DG is never consulted during selection.
    Ties in aggregate bits are broken by lowest required total time, then
    lexicographically for deterministic reproducibility. This is a baseline,
    NOT a global DG optimum under equal-energy constraints.
    """
    kcount = gains.shape[0]
    energies = np.full(kcount, ch.total_energy_j / kcount)
    grid = list(range(MIN_BITS, MAX_BITS+1))
    times_by_client = np.array([
        [minimum_required_time(b, energies[k], float(ch.gamma[k]),
                               float(ch.bandwidth_hz[k]), ch.total_time_s)
         for b in grid]
        for k in range(kcount)
    ])
    best = None
    for indices in product(range(len(grid)), repeat=kcount):
        tmin = times_by_client[np.arange(kcount), indices]
        if not np.isfinite(tmin).all():
            continue
        tsum = float(tmin.sum())
        if tsum > ch.total_time_s * (1 + 1e-10):
            continue
        b = np.array([grid[i] for i in indices], dtype=int)
        score = int(b.sum())
        # A resource-neutral tie breaker: least *required* airtime.
        candidate = (score, -tsum, tuple(b.tolist()))
        if best is None or candidate > best[0]:
            best = (candidate, b, tmin)
    if best is None:
        return None
    _, bits, tmin = best
    # Distribute all time proportionally to each client's minimum requirement;
    # this preserves capacity feasibility with equal energy and gives a
    # reproducible communication-time convention (not BER-optimal).
    times = tmin * (ch.total_time_s / float(tmin.sum()))
    sol = {'bits': bits, 'times': times, 'energies': energies,
           'dg': bits_at(gains, bits)}
    assert_solution_valid(sol, ch)
    return sol


def plots(df, out_dir):
    for col, label in [('bits','Bits per feature coordinate'),
                       ('power_w','Transmit power (W)'),
                       ('time_s','Communication time (s)'),
                       ('energy_j','Energy (J)'),
                       ('actual_snr_db','Received SNR (dB)')]:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for cid, group in df.groupby('client_id'):
            group = group.sort_values('reference_snr_db')
            ax.plot(group.reference_snr_db, group[col], 'o-', label=f'Client {cid}')
        ax.set(xlabel='Reference SNR (dB)', ylabel=label,
               title=f'Equal-energy baseline: {label}')
        ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
        fig.savefig(out_dir / f'equal_energy_{col}_vs_snr.png', dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--reference-snrs-db', nargs='+', type=float,
                        default=[-5, 0, 5, 10, 15])
    parser.add_argument('--snr-offsets-db', nargs='+', type=float,
                        default=[-5, 0, 5])
    parser.add_argument('--energy-budget-j', type=float, default=0.005503187468)
    parser.add_argument('--time-budget-s', type=float, default=0.003072)
    parser.add_argument('--bandwidth-hz', type=float, default=1e6)
    parser.add_argument('--reference-power-w', type=float, default=1.0)
    parser.add_argument('--tag', default=None,
                        help='Output subfolder name; default is based on offsets.')
    parser.add_argument('--accuracy-mode', choices=['none','ideal','bpsk','both'],
                        default='none')
    parser.add_argument('--accuracy-repeats', type=int, default=5)
    parser.add_argument('--accuracy-seed', type=int, default=42)
    args = parser.parse_args()
    if args.energy_budget_j <= 0 or args.time_budget_s <= 0 or args.bandwidth_hz <= 0 or args.reference_power_w <= 0:
        parser.error('Budgets, bandwidth and reference power must be positive')
    if args.accuracy_repeats < 1:
        parser.error('Accuracy repeats must be >=1')

    gains = load_gain_table(args.run_dir / 'RA_WaterFilling' / 'discriminant_gain_wa_table.csv')
    n = len(gains)
    offsets = np.array(args.snr_offsets_db, dtype=float)
    if len(offsets) != n or not np.isfinite(offsets).all():
        parser.error(f'Expected {n} finite SNR offsets')
    if not all(np.isfinite(args.reference_snrs_db)):
        parser.error('SNR points must be finite')
    def slug(v):
        return ('p' if v >= 0 else 'm') + str(abs(v)).replace('.','p')
    tag = args.tag or 'offsets_' + '_'.join(slug(v) for v in offsets)
    out_dir = args.run_dir / 'RA_EqualEnergy' / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    status = []
    for snr in args.reference_snrs_db:
        gamma = np.power(10.0, (snr+offsets)/10.0) / args.reference_power_w
        ch = Channel(np.full(n, args.bandwidth_hz), gamma,
                     args.time_budget_s, args.energy_budget_j)
        sol = equal_energy_baseline(gains, ch)
        if sol is None:
            print(f'SNR {snr:+g} dB: INFEASIBLE with equal energy, even at {MIN_BITS} bits for every client')
            status.append({'reference_snr_db':snr, 'status':'infeasible_equal_energy'})
            continue
        append_solution_rows(rows, SCHEME, sol, gains, ch, snr, offsets, args.reference_power_w)
        verification = assert_solution_valid(sol,ch)
        print(f'SNR {snr:+g} dB: bits={sol["bits"].tolist()}, sumDG={sol["dg"]:.3f}; '
              f'energy={verification["energy_utilization"]:.1%}, time={verification["time_utilization"]:.1%}')
        status.append({'reference_snr_db':snr, 'status':'ok',
                       'bits':str(sol['bits'].tolist()),'system_sum_dg':sol['dg'],
                       **verification})
    pd.DataFrame(status).to_csv(out_dir/'status.csv', index=False)
    with (out_dir/'experiment_config.json').open('w',encoding='utf-8') as f:
        json.dump({**vars(args), 'run_dir':str(args.run_dir),
                   'method':'Equal fixed energy per client; maximize total integer payload bits; variable feasible times; unused time distributed proportionally to minimum times'}, f, indent=2)
    if not rows:
        print('No feasible cases. Status saved to',out_dir)
        return
    df = pd.DataFrame(rows).sort_values(['reference_snr_db','client_id'])
    df.to_csv(out_dir/'allocation_snr_sweep.csv',index=False)
    plots(df,out_dir)
    if args.accuracy_mode != 'none':
        from Acc_TOWaterFilling import accuracy_evaluation, accuracy_plots
        adf = accuracy_evaluation(df, args.run_dir, args.accuracy_mode,
                                  args.accuracy_repeats, args.accuracy_seed)
        adf.to_csv(out_dir/'client_accuracy_snr_sweep.csv', index=False)
        accuracy_plots(adf, out_dir)
    print('Saved to',out_dir)
    print('Note: Equal energy is infeasible at some SNRs; do not interpolate missing results.')

if __name__ == '__main__':
    main()
