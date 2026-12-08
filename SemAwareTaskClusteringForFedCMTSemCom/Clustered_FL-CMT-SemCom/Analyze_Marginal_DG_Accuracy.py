"""Compare marginal discriminant gain and marginal ideal classification accuracy.

No training, model inference, RA, or existing result modifications.
Run: python Analyze_Marginal_DG_Accuracy.py "Results\\run_20261108_214919"
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main(run_dir: Path):
    dg_path = run_dir / 'RA_WaterFilling' / 'discriminant_gain_wa_table.csv'
    accuracy_path = (run_dir / 'Stochastic_Encoder_Diagnostics' /
                     'Mean_vs_Sampled' / 'stochastic_vs_mean_accuracy.csv')
    out = run_dir / 'Stochastic_Encoder_Diagnostics' / 'Marginal_DG_vs_Accuracy'
    out.mkdir(parents=True, exist_ok=True)
    if not dg_path.exists():
        raise FileNotFoundError(f'Missing original DG table: {dg_path}')
    if not accuracy_path.exists():
        raise FileNotFoundError(f'Missing full bitwidth accuracy table: {accuracy_path}. '
                                'Run Acc_CompareSampledVsMean.py first.')
    dg = pd.read_csv(dg_path)[['client_id', 'bits', 'gain']]
    acc = pd.read_csv(accuracy_path)
    acc = acc[(acc['representation'] == 'sampled') & (acc['mode'] == 'ideal')]
    acc = acc[['client_id', 'bits', 'accuracy_pct']]
    dg['client_id'] = dg.client_id.astype(int)
    acc['client_id'] = acc.client_id.astype(int)
    dg['bits'] = dg.bits.astype(int)
    acc['bits'] = acc.bits.astype(int)
    if dg.duplicated(['client_id','bits']).any() or acc.duplicated(['client_id','bits']).any():
        raise ValueError('Duplicate client/bitwidth rows in DG or accuracy table')
    df = dg.merge(acc, on=['client_id','bits'], how='outer', validate='one_to_one', indicator=True)
    if not df['_merge'].eq('both').all():
        raise ValueError('DG and ideal accuracy bitwidth grids do not match')
    df = df.drop(columns=['_merge']).sort_values(['client_id','bits']).reset_index(drop=True)
    expected = list(range(3,17))
    for cid, g in df.groupby('client_id'):
        if g.bits.tolist() != expected:
            raise ValueError(f'Client {cid}: expected 3--16 bits, got {g.bits.tolist()}')
        if not np.isfinite(g[['gain','accuracy_pct']].values).all():
            raise ValueError(f'Client {cid}: nonfinite DG or accuracy')

    # Δ quantities indexed by the starting bitwidth b: b -> b+1
    df['delta_dg_next_bit'] = df.groupby('client_id').gain.shift(-1) - df.gain
    df['delta_accuracy_pp_next_bit'] = (df.groupby('client_id').accuracy_pct.shift(-1)
                                        - df.accuracy_pct)
    df['abs_delta_accuracy_pp'] = df.delta_accuracy_pp_next_bit.abs()
    df.to_csv(out / 'marginal_dg_vs_accuracy.csv', index=False)

    summaries = []
    for cid, g in df.groupby('client_id'):
        g = g.sort_values('bits')
        marginal = g[g.bits < 16]
        b3 = g.loc[g.bits.eq(3)].iloc[0]
        b8 = g.loc[g.bits.eq(8)].iloc[0]
        b16 = g.loc[g.bits.eq(16)].iloc[0]
        # Number of transitions with substantial DG increase but literally unchanged test accuracy
        positive_dg = marginal.delta_dg_next_bit > 0
        no_acc_change = marginal.abs_delta_accuracy_pp < 1e-9
        # Spearman is not robust to nearly all tied accuracies; show as descriptive only
        rho = (g[['gain','accuracy_pct']].corr(method='spearman').iloc[0,1]
               if g.accuracy_pct.nunique() > 1 else np.nan)
        summaries.append({
            'client_id': int(cid), 'gain_b3': b3.gain, 'gain_b8': b8.gain,
            'gain_b16': b16.gain, 'accuracy_b3_pct': b3.accuracy_pct,
            'accuracy_b8_pct': b8.accuracy_pct, 'accuracy_b16_pct': b16.accuracy_pct,
            'dg_b3_to_b16_increase': b16.gain - b3.gain,
            'accuracy_b3_to_b16_change_pp': b16.accuracy_pct - b3.accuracy_pct,
            'transitions_positive_dg_zero_acc_change': int((positive_dg & no_acc_change).sum()),
            'transitions_total': len(marginal),
            'spearman_dg_accuracy_descriptive': rho,
        })
        fig, ax = plt.subplots(figsize=(8.1,4.6))
        ax.plot(g.bits, g.gain, 'o-', label='DG', color='tab:blue')
        ax.set_xlabel('Quantization bits per feature coordinate')
        ax.set_ylabel('Average pairwise DG', color='tab:blue')
        ax.tick_params(axis='y', labelcolor='tab:blue')
        ax2 = ax.twinx()
        ax2.plot(g.bits, g.accuracy_pct, 's--', label='Ideal test accuracy', color='tab:orange')
        ax2.set_ylabel('Ideal accuracy (%)', color='tab:orange')
        ax2.tick_params(axis='y', labelcolor='tab:orange')
        spread = max(1.0, float(g.accuracy_pct.max() - g.accuracy_pct.min()))
        center = float((g.accuracy_pct.max() + g.accuracy_pct.min()) / 2)
        ax2.set_ylim(center - max(0.75, spread), center + max(0.75, spread))
        ax.set_xticks(expected)
        ax.grid(alpha=.25)
        ax.set_title(f'Client {cid}: DG versus ideal accuracy (sampled features)')
        fig.tight_layout()
        fig.savefig(out / f'client_{cid}_dg_and_ideal_accuracy.png', dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8.1,4.6))
        ax.bar(marginal.bits.to_numpy()-0.15, marginal.delta_dg_next_bit.to_numpy(),
               width=0.3, color='tab:blue', label='Marginal DG')
        ax.set_xlabel('Additional bit: transition b → b+1')
        ax.set_ylabel('Δ DG', color='tab:blue')
        ax.tick_params(axis='y', labelcolor='tab:blue')
        ax2 = ax.twinx()
        ax2.bar(marginal.bits.to_numpy()+0.15,
                marginal.delta_accuracy_pp_next_bit.to_numpy(),
                width=0.3, color='tab:orange', label='Marginal accuracy')
        ax2.set_ylabel('Δ ideal accuracy (percentage points)', color='tab:orange')
        ax2.tick_params(axis='y', labelcolor='tab:orange')
        ax.set_xticks(list(range(3,16)))
        ax.grid(axis='y', alpha=.25)
        ax.set_title(f'Client {cid}: marginal DG versus marginal accuracy')
        fig.tight_layout()
        fig.savefig(out / f'client_{cid}_marginal_dg_vs_accuracy.png', dpi=200)
        plt.close(fig)

    summary = pd.DataFrame(summaries)
    summary.to_csv(out / 'summary.csv', index=False)
    print('Marginal DG versus accuracy analysis (sampled, ideal transmission):')
    print(summary.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print('\nIMPORTANT: Accuracy measured on a finite test set has discrete steps and many ties.')
    print('Correlation and marginal changes are descriptive, not causal evidence.')
    print('Saved results under:', out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run_dir', type=Path)
    args = p.parse_args()
    main(args.run_dir)
