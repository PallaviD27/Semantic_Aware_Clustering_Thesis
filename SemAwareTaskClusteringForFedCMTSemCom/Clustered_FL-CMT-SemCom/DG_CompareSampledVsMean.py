"""Compare existing stochastic samples with deterministic encoder means.

Read-only on the original run. Uses the original signed quantizer and the
same pairwise DG equation as DiscriminantGainWaterFilling.py.
Run: python DG_CompareSampledVsMean.py "Results\\run_20261108_214919"
"""
import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import torch

from quantization import quantize_features, dequantize_features
from channel import rms_power_normalize_signal

BITS = range(3, 17)
OUT_SUBDIR = Path('Stochastic_Encoder_Diagnostics') / 'Mean_vs_Sampled'


def get_features(saved, representation):
    if saved.get('stage') != 'before_quantization':
        raise ValueError('Expected saved pre-quantization features')
    if representation == 'sampled':
        # Already RMS-normalized during original feature collection.
        result = saved['features'].float()
    else:
        if 'mu' not in saved:
            raise KeyError("Saved class feature file has no 'mu' tensor")
        result = saved['mu'].float()
        if bool(saved.get('signal_normalize', False)):
            result = rms_power_normalize_signal(result)
    if not torch.isfinite(result).all():
        raise ValueError(f'Nonfinite {representation} feature vector')
    return result


def main(run_dir):
    out_dir = run_dir / OUT_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    gain_rows, pair_rows, covariance_rows = [], [], []

    for cid in range(3):
        saved = torch.load(run_dir / f'class_features_client_{cid}.pt',
                           map_location='cpu', weights_only=True)
        labels = saved['labels'].long()
        for representation in ('sampled', 'mean'):
            features = get_features(saved, representation)
            if len(labels) != len(features):
                raise ValueError('Feature and label lengths differ')
            print(f'Client {cid}, {representation}: {len(labels)} samples')
            by_bits = {}
            for bits in BITS:
                stats = {}
                for class_id in torch.unique(labels).tolist():
                    quantizer_input = features[labels == class_id]  # float32, as in original
                    x = quantizer_input.double()
                    if len(x) <= x.shape[1]:
                        raise ValueError('Insufficient class samples for full covariance')
                    # Same signed uniform quantizer as the original DG file.
                    indices = quantize_features(quantizer_input, bits=bits,
                                                upper_bound=4.0, lower_bound=-4.0)
                    x_hat = dequantize_features(indices, bits=bits,
                                                upper_bound=4.0, lower_bound=-4.0,
                                                dtype=torch.float32).double()
                    # Reproduce original DG statistics via covariance of the
                    # features, error, and their cross-covariance.
                    mu = x.mean(dim=0)
                    cov = torch.cov(x.T)
                    err = x_hat - x
                    err_mu = err.mean(dim=0)
                    err_cov = torch.cov(err.T)
                    cross = (x - mu).T @ (err - err_mu) / (len(x) - 1)
                    reconstructed_mu = mu + err_mu
                    reconstructed_cov = cov + err_cov + cross + cross.T
                    reconstructed_cov = (reconstructed_cov + reconstructed_cov.T) / 2
                    torch.testing.assert_close(reconstructed_mu, x_hat.mean(0))
                    torch.testing.assert_close(reconstructed_cov, torch.cov(x_hat.T))
                    eigenvalues = torch.linalg.eigvalsh(reconstructed_cov)
                    minimum, maximum = eigenvalues[0].item(), eigenvalues[-1].item()
                    covariance_rows.append({
                        'representation': representation, 'client_id': cid,
                        'class_id': class_id, 'bits': bits,
                        'min_eigenvalue': minimum, 'max_eigenvalue': maximum,
                        'condition_number': maximum/minimum if minimum > 0 else float('inf')
                    })
                    stats[class_id] = (reconstructed_mu, reconstructed_cov)
                by_bits[bits] = stats

            for bits in BITS:
                pairs = []
                for a, b in combinations(by_bits[bits].keys(), 2):
                    mu_a, cov_a = by_bits[bits][a]
                    mu_b, cov_b = by_bits[bits][b]
                    delta = mu_a - mu_b
                    dim = delta.numel()
                    mean_contribution = 0.5 * (
                        delta @ torch.linalg.solve(cov_a, delta)
                        + delta @ torch.linalg.solve(cov_b, delta))
                    covariance_contribution = 0.5 * (
                        torch.trace(torch.linalg.solve(cov_b, cov_a))
                        + torch.trace(torch.linalg.solve(cov_a, cov_b)) - 2*dim)
                    pair_dg = (mean_contribution + covariance_contribution).item()
                    pairs.append(pair_dg)
                    pair_rows.append({
                        'representation': representation, 'client_id': cid,
                        'bits': bits, 'class_a': a, 'class_b': b,
                        'mean_contribution': mean_contribution.item(),
                        'covariance_contribution': covariance_contribution.item(),
                        'pairwise_dg': pair_dg,
                    })
                gain_rows.append({
                    'representation': representation, 'client_id': cid,
                    'bits': bits, 'gain': sum(pairs)/len(pairs)
                })

    gains = pd.DataFrame(gain_rows)
    gains.to_csv(out_dir / 'stochastic_vs_mean_dg.csv', index=False)
    pd.DataFrame(pair_rows).to_csv(out_dir / 'pairwise_dg.csv', index=False)
    pd.DataFrame(covariance_rows).to_csv(out_dir / 'covariance_diagnostics.csv', index=False)

    # Compare sampled results against the existing baseline without modifying it.
    original = run_dir / 'RA_WaterFilling' / 'discriminant_gain_wa_table.csv'
    if original.exists():
        baseline = pd.read_csv(original)
        joined = gains[gains.representation == 'sampled'].merge(
            baseline, on=['client_id', 'bits'], suffixes=('_new', '_original'),
            validate='one_to_one')
        joined['absolute_difference'] = (joined.gain_new - joined.gain_original).abs()
        joined.to_csv(out_dir / 'baseline_dg_validation.csv', index=False)
        print('Maximum sampled-versus-original DG difference:',
              joined.absolute_difference.max())

    for cid, group in gains.groupby('client_id'):
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for repr_name, series in group.groupby('representation'):
            series = series.sort_values('bits')
            ax.plot(series.bits, series.gain, 'o-', label=repr_name)
        ax.set(xlabel='Quantization bits', ylabel='Average pairwise DG',
               title=f'Client {cid}: sampled vs deterministic mean DG')
        ax.set_xticks(list(BITS))
        ax.grid(alpha=.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f'client_{cid}_dg_vs_bits.png', dpi=180)
        plt.close(fig)

    print('Saved DG comparisons to:', out_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    main(args.run_dir)
