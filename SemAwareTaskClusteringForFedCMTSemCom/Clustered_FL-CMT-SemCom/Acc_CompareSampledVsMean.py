"""Evaluate ideal-channel accuracy for sampled vs deterministic mean features.

Uses the same saved test features, private heads, and signed quantizer as
Acc_TOWaterFilling.py. No BPSK, RA, or retraining occurs.
Run: python Acc_CompareSampledVsMean.py "Results\\run_20261108_214919"
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import torch

from model import TaskHead
from quantization import quantize_features, dequantize_features
from channel import rms_power_normalize_signal

BITS = range(3, 17)
OUT_SUBDIR = Path('Stochastic_Encoder_Diagnostics') / 'Mean_vs_Sampled'


@torch.inference_mode()
def main(run_dir):
    out_dir = run_dir / OUT_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for cid in range(3):
        saved = torch.load(run_dir / f'test_features_client_{cid}.pt',
                           map_location='cpu', weights_only=True)
        ckpt = torch.load(run_dir / f'client_{cid}_checkpoint.pt',
                          map_location='cpu', weights_only=True)
        if (saved.get('split') != 'test' or
                saved.get('stage') != 'before_quantization' or
                int(saved['client_id']) != cid or
                int(ckpt['client_id']) != cid):
            raise ValueError(f'Unexpected test/checkpoint metadata for client {cid}')
        if 'mu' not in saved:
            raise KeyError(f'Client {cid} test features do not contain mu. '
                           'A checkpoint inference pass would be needed, '
                           'but not retraining.')

        labels = saved['labels'].long()
        sampled = saved['features'].float()  # Already normalized if enabled.
        mean = saved['mu'].float()
        if bool(saved.get('signal_normalize', False)):
            mean = rms_power_normalize_signal(mean)

        if sampled.shape != mean.shape or len(labels) != len(mean):
            raise ValueError(f'Mismatched feature/test shapes for client {cid}')
        if not torch.isfinite(sampled).all() or not torch.isfinite(mean).all():
            raise ValueError(f'Nonfinite features for client {cid}')

        head = TaskHead(input_dim=sampled.shape[1],
                        output_dim=int(ckpt['num_classes']))
        head.load_state_dict(ckpt['head_state_dict'])
        head.eval()
        head.requires_grad_(False)

        for representation, features in [('sampled', sampled), ('mean', mean)]:
            for bits in BITS:
                correct = 0
                for x, target in zip(features.split(128), labels.split(128)):
                    # Match the ideal channel of Acc_TOWaterFilling.py.
                    indices = quantize_features(x, bits=bits,
                                                lower_bound=-4.0, upper_bound=4.0)
                    reconstructed = dequantize_features(
                        indices, bits=bits, lower_bound=-4.0,
                        upper_bound=4.0, dtype=x.dtype)
                    pred = head(reconstructed).argmax(dim=1)
                    correct += int((pred == target).sum())
                accuracy_pct = 100.0 * correct / len(labels)
                results.append({
                    'representation': representation, 'client_id': cid,
                    'bits': bits, 'mode': 'ideal', 'accuracy_pct': accuracy_pct,
                    'test_images': len(labels), 'correct': correct
                })
                print(f'Client {cid}, {representation}, bits {bits}: '
                      f'ideal accuracy {accuracy_pct:.3f}%')

    df = pd.DataFrame(results)
    df.to_csv(out_dir / 'stochastic_vs_mean_accuracy.csv', index=False)
    for cid, group in df.groupby('client_id'):
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for representation, series in group.groupby('representation'):
            series = series.sort_values('bits')
            ax.plot(series.bits, series.accuracy_pct, 'o-', label=representation)
        ax.set(xlabel='Quantization bits', ylabel='Ideal test accuracy (%)',
               title=f'Client {cid}: sampled vs deterministic mean accuracy',
               ylim=(0, 101))
        ax.set_xticks(list(BITS))
        ax.grid(alpha=.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f'client_{cid}_accuracy_vs_bits.png', dpi=180)
        plt.close(fig)

    print('Saved ideal-accuracy comparisons to:', out_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    main(args.run_dir)
