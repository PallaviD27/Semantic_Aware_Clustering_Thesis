"""Sensitivity study of DG to diagonal covariance loading.

Read-only on original FL/RA outputs. Compares stored stochastic features and
RMS-normalized encoder means, using identical quantization and DG equations.

Run:
    python DG_CovarianceRegularization.py "Results\\run_20261108_214919"

Requires the existing project modules: quantization.py and channel.py.
"""
import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from channel import rms_power_normalize_signal
from quantization import quantize_features, dequantize_features

BITS = range(3, 17)
LAMBDAS = (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
OUT_SUBDIR = Path('Stochastic_Encoder_Diagnostics') / 'Covariance_Regularization'


def features_for(saved, representation):
    if saved.get('stage') != 'before_quantization':
        raise ValueError('Expected before_quantization class features')
    if representation == 'sampled':
        x = saved['features'].float()
    elif representation == 'mean':
        x = saved['mu'].float()
        if bool(saved.get('signal_normalize', False)):
            x = rms_power_normalize_signal(x)
    else:
        raise ValueError(representation)
    if not torch.isfinite(x).all():
        raise ValueError(f'Non-finite {representation} features')
    return x


def reconstructed_moments(quantizer_input, bits):
    """Match DiscriminantGainWaterFilling.py decomposition exactly."""
    x = quantizer_input.double()
    indices = quantize_features(quantizer_input, bits=bits,
                                upper_bound=4.0, lower_bound=-4.0)
    reconstructed = dequantize_features(indices, bits=bits,
                upper_bound=4.0, lower_bound=-4.0, dtype=torch.float32).double()
    mean = x.mean(0)
    error = reconstructed - x
    error_mean = error.mean(0)
    centered_x = x - mean
    centered_error = error - error_mean
    covariance = torch.cov(x.T)
    error_covariance = torch.cov(error.T)
    cross_covariance = centered_x.T @ centered_error / (len(x) - 1)
    final_mean = mean + error_mean
    final_covariance = covariance + error_covariance + cross_covariance + cross_covariance.T
    final_covariance = (final_covariance + final_covariance.T) / 2
    torch.testing.assert_close(final_mean, reconstructed.mean(0))
    torch.testing.assert_close(final_covariance, torch.cov(reconstructed.T))
    return final_mean, final_covariance


def pairwise_gain(mean_a, cov_a, mean_b, cov_b):
    """Same symmetric Gaussian DG as the existing baseline."""
    diff = mean_a - mean_b
    d = diff.numel()
    mean_term = 0.5 * (
        diff @ torch.linalg.solve(cov_a, diff)
        + diff @ torch.linalg.solve(cov_b, diff)
    )
    covariance_term = 0.5 * (
        torch.trace(torch.linalg.solve(cov_b, cov_a))
        + torch.trace(torch.linalg.solve(cov_a, cov_b)) - 2 * d
    )
    return (float(mean_term), float(covariance_term), float(mean_term + covariance_term))


def main(run_dir):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    run_dir = Path(run_dir)
    out_dir = run_dir / OUT_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)

    gains, pairs, covariances = [], [], []
    for cid in range(3):
        saved = torch.load(run_dir / f'class_features_client_{cid}.pt',
                           map_location='cpu', weights_only=True)
        labels = saved['labels'].long()
        class_ids = torch.unique(labels).tolist()
        for representation in ('sampled', 'mean'):
            features = features_for(saved, representation)
            if len(labels) != len(features):
                raise ValueError(f'Client {cid}: labels and features differ in length')
            print(f'Client {cid}: {representation}, classes {class_ids}', flush=True)

            for bits in BITS:
                base_stats = {}
                for klass in class_ids:
                    samples = features[labels == klass]
                    if len(samples) <= samples.shape[1]:
                        raise ValueError(f'Client {cid}, class {klass}: not enough samples')
                    base_stats[klass] = reconstructed_moments(samples, bits)

                d = features.shape[1]
                eye = torch.eye(d, dtype=torch.float64)

                for loading in LAMBDAS:
                    reg_stats = {}
                    invalid_covariance = False

                    for klass, (mu, cov) in base_stats.items():
                        cov_reg = cov + loading * eye

                        eig = torch.linalg.eigvalsh(cov_reg)
                        low, high = eig[0].item(), eig[-1].item()

                        covariances.append({
                            "client_id": cid,
                            "representation": representation,
                            "class_id": klass,
                            "bits": bits,
                            "lambda": loading,
                            "min_eigenvalue": low,
                            "max_eigenvalue": high,
                            "condition_number": (
                                high / low if low > 0 else float("inf")
                            ),
                        })

                        if low <= 0:
                            print(
                                f"WARNING: Invalid covariance | "
                                f"Client {cid}, Class {klass}, "
                                f"Bits {bits}, Lambda {loading}, "
                                f"Min eigenvalue {low:.6e}"
                            )
                            invalid_covariance = True
                            continue

                        reg_stats[klass] = (mu, cov_reg)

                    # IMPORTANT: This must be OUTSIDE the class loop,
                    # but INSIDE the lambda loop.
                    if invalid_covariance:
                        print(
                            f"Skipping DG: Client {cid}, "
                            f"Representation {representation}, "
                            f"Bits {bits}, Lambda {loading}"
                        )
                        continue

                    # All covariance matrices are positive definite.
                    these_pairs = []

                    for a, b in combinations(class_ids, 2):
                        mu_a, cov_a = reg_stats[a]
                        mu_b, cov_b = reg_stats[b]

                        mt, ct, gain = pairwise_gain(
                            mu_a, cov_a, mu_b, cov_b
                        )

                        pairs.append({
                            "client_id": cid,
                            "representation": representation,
                            "bits": bits,
                            "lambda": loading,
                            "class_a": a,
                            "class_b": b,
                            "mean_contribution": mt,
                            "covariance_contribution": ct,
                            "pairwise_dg": gain,
                        })

                        these_pairs.append((mt, ct, gain))

                    gains.append({
                        'client_id': cid, 'representation': representation,
                        'bits': bits, 'lambda': loading,
                        'mean_contribution': np.mean([v[0] for v in these_pairs]),
                        'covariance_contribution': np.mean([v[1] for v in these_pairs]),
                        'gain': np.mean([v[2] for v in these_pairs]),
                    })

    dg = pd.DataFrame(gains)
    pair_df = pd.DataFrame(pairs)
    cov_df = pd.DataFrame(covariances)
    dg.to_csv(out_dir / 'dg_regularization_sweep.csv', index=False)
    pair_df.to_csv(out_dir / 'pairwise_dg_regularization.csv', index=False)
    cov_df.to_csv(out_dir / 'covariance_regularization_diagnostics.csv', index=False)

    # Sanity check: lambda=0 should agree with prior computed DG.
    prior = run_dir / 'Stochastic_Encoder_Diagnostics' / 'Mean_vs_Sampled' / 'stochastic_vs_mean_dg.csv'
    if prior.is_file():
        baseline = pd.read_csv(prior)
        check = dg[dg['lambda'] == 0].merge(
            baseline, on=['representation', 'client_id', 'bits'],
            suffixes=('_new', '_prior'), validate='one_to_one')
        check['abs_difference'] = (check['gain_new'] - check['gain_prior']).abs()
        check.to_csv(out_dir / 'baseline_validation.csv', index=False)
        print(f'Maximum DG difference from prior diagnostic: '
              f'{check.abs_difference.max():.5g}', flush=True)

    # Numerical summary: how loading changes DG from unregularized value.
    base = dg[dg['lambda'] == 0][['client_id', 'representation', 'bits', 'gain']].rename(
        columns={'gain': 'unregularized_gain'})
    sensitivity = dg.merge(base, on=['client_id', 'representation', 'bits'], validate='many_to_one')
    sensitivity['dg_retained_pct'] = 100 * sensitivity['gain'] / sensitivity['unregularized_gain']
    sensitivity['dg_change_pct'] = 100 * (sensitivity['gain'] / sensitivity['unregularized_gain'] - 1)
    sensitivity.to_csv(out_dir / 'dg_sensitivity_percent.csv', index=False)

    selected = sensitivity[sensitivity['bits'].isin([8, 12, 16])]
    selected.to_csv(out_dir / 'selected_bits_summary.csv', index=False)
    print('\nDG retained at lambda=1e-4 (percent of lambda=0):')
    print(selected[selected['lambda'] == 1e-4][[
        'client_id', 'representation', 'bits', 'gain', 'dg_retained_pct'
    ]].to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    for cid in range(3):
        # Plot at representative bits. Separate plot for each representation.
        for representation in ('sampled', 'mean'):
            sub = dg[(dg.client_id == cid) & (dg.representation == representation)]
            fig, ax = plt.subplots(figsize=(8, 5))
            for bits in (8, 12, 16):
                selected_bits = sub[sub.bits == bits].sort_values('lambda')
                x = [str(f'{v:g}') for v in selected_bits['lambda']]
                ax.plot(x, selected_bits.gain, marker='o', label=f'{bits} bits')
            ax.set(xlabel='Diagonal loading λ', ylabel='Average pairwise DG',
                   title=f'Client {cid}: {representation} DG versus covariance regularization')
            ax.grid(alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(out_dir / f'client_{cid}_{representation}_dg_vs_lambda.png', dpi=180)
            plt.close(fig)

        # Direct sampled-versus-mean comparison, at 16 bits.
        fig, ax = plt.subplots(figsize=(8, 5))
        for representation in ('sampled', 'mean'):
            sub = dg[(dg.client_id == cid) & (dg.representation == representation) & (dg.bits == 16)].sort_values('lambda')
            ax.plot([f'{v:g}' for v in sub['lambda']], sub.gain, 'o-', label=representation)
        ax.set(xlabel='Diagonal loading λ', ylabel='Average pairwise DG',
               title=f'Client {cid}: 16-bit DG sensitivity')
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f'client_{cid}_sampled_vs_mean_16bits.png', dpi=180)
        plt.close(fig)

    # Compare each client's DG share at 8, 12, 16 bits.
    shares = dg.copy()
    shares['system_dg'] = shares.groupby(['representation', 'bits', 'lambda'])['gain'].transform('sum')
    shares['client_dg_share_pct'] = 100 * shares['gain'] / shares['system_dg']
    shares.to_csv(out_dir / 'client_dg_shares.csv', index=False)

    print('\nSaved outputs to:', out_dir)
    print('Existing DG, RA, and accuracy files were not changed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    main(args.run_dir)
