"""Step 3 diagnostic: how much does accuracy depend on bits and on received SNR?

Uses only files already saved by the FL run (no training):
    test_features_client_{k}.pt   pre-quantization test features (+ labels)
    client_{k}_checkpoint.pt      matching frozen task head

Part A (ideal): quantize at b = 1..16, deliver indices without errors, classify.
                This is exactly what the RA capacity constraint promises.
Part B (BPSK):  fixed bitwidth(s), uncoded BPSK at received SNR = gamma * P,
                swept directly in dB. Only the SNR matters, so h = 1, P = 1,
                sigma = 10^(-SNR/20). 0 dB at 4 bits is the FL training/test
                operating point (about 16 % BER).

Outputs in <run_dir>/Diagnostics/:
    accuracy_vs_bits_ideal.csv / .png
    accuracy_vs_snr_bpsk.csv / .png

Usage:
    python accuracy_vs_bits.py <run_dir> [--bpsk-bits 4 8] [--repeats 5] [--seed 42] [--use-mu]

--use-mu replaces the sampled features with the encoder mean mu (same
normalization), written to <run_dir>/Diagnostics_mu/ instead.
"""

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from model import TaskHead
from quantization import (quantize_features, dequantize_features,
                          index_to_bits, bits_to_index)
from modulation import modulation, demodulation
from channel import los_symbol_channel

LOWER, UPPER = -4.0, 4.0
CHUNK = 128


def load_client(run_dir, cid, use_mu=False):
    saved = torch.load(run_dir / f"test_features_client_{cid}.pt",
                       map_location="cpu", weights_only=True)
    ckpt = torch.load(run_dir / f"client_{cid}_checkpoint.pt",
                      map_location="cpu", weights_only=True)
    if (saved.get("split") != "test" or saved["stage"] != "before_quantization"
            or int(saved["client_id"]) != cid or int(ckpt["client_id"]) != cid):
        raise ValueError(f"Unexpected metadata for client {cid}")
    features = saved["features"].float()
    if use_mu:
        # Deterministic features: the encoder mean, without random sampling,
        # normalized exactly as in training when signal normalization was on.
        features = saved["mu"].float()
        if saved["signal_normalize"]:
            features = features / torch.sqrt(features.pow(2).mean(1, keepdim=True) + 1e-8)
    labels = saved["labels"].long()
    head = TaskHead(input_dim=features.shape[1],
                    output_dim=int(ckpt["num_classes"]))
    head.load_state_dict(ckpt["head_state_dict"])
    head.eval().requires_grad_(False)
    return features, labels, head


@torch.inference_mode()
def ideal_correct(head, features, labels, bits):
    correct = 0
    for x, y in zip(features.split(CHUNK), labels.split(CHUNK)):
        idx = quantize_features(x, bits=bits, lower_bound=LOWER, upper_bound=UPPER)
        x_hat = dequantize_features(idx, bits=bits, lower_bound=LOWER,
                                    upper_bound=UPPER, dtype=x.dtype)
        correct += int((head(x_hat).argmax(1) == y).sum())
    return correct


@torch.inference_mode()
def bpsk_correct(head, features, labels, bits, snr_db, repeats, seed):
    torch.manual_seed(seed)                      # same noise stream per condition
    sigma = 10 ** (-snr_db / 20)                 # h = 1, P = 1  ->  SNR = 1/sigma^2
    correct, bit_errors, total_bits = 0, 0, 0
    for x, y in zip(features.split(CHUNK), labels.split(CHUNK)):
        idx = quantize_features(x, bits=bits, lower_bound=LOWER, upper_bound=UPPER)
        tx_bits = index_to_bits(idx, bits=bits)
        symbols = modulation(tx_bits)
        for _ in range(repeats):
            eq, _ = los_symbol_channel(symbols, h=1.0, tx_power=1.0, noise_std_rx=sigma)
            rx_bits = demodulation(eq)
            bit_errors += int((rx_bits != tx_bits).sum())
            total_bits += tx_bits.numel()
            x_hat = dequantize_features(bits_to_index(rx_bits, bits=bits), bits=bits,
                                        lower_bound=LOWER, upper_bound=UPPER, dtype=x.dtype)
            correct += int((head(x_hat).argmax(1) == y).sum())
    return correct, bit_errors / total_bits


def plot(df, x, xlabel, title, path, group_cols):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for key, g in df.groupby(group_cols):
        key = key if isinstance(key, tuple) else (key,)
        label = ", ".join(f"{c}={v}" for c, v in zip(group_cols, key))
        ax.plot(g[x], g["accuracy_pct"], "o-", label=label)
    ax.set(xlabel=xlabel, ylabel="Test accuracy (%)", title=title, ylim=(0, 101))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--clients", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--bpsk-bits", type=int, nargs="+", default=[4])
    p.add_argument("--snrs-db", type=float, nargs="+",
                   default=[-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use-mu", action="store_true",
                   help="Use the encoder mean (no sampling noise) instead of the sampled features")
    args = p.parse_args()

    out = args.run_dir / ("Diagnostics_mu" if args.use_mu else "Diagnostics")
    out.mkdir(parents=True, exist_ok=True)
    ideal_rows, bpsk_rows = [], []

    for cid in args.clients:
        features, labels, head = load_client(args.run_dir, cid, args.use_mu)
        n = len(labels)
        print(f"\nClient {cid}: {n} test images, {features.shape[1]} features")

        for b in range(1, 17):
            c = ideal_correct(head, features, labels, b)
            ideal_rows.append(dict(client_id=cid, bits=b, correct=c, test_images=n,
                                   accuracy_pct=100 * c / n))
            print(f"  ideal  b={b:2d}: {c}/{n} = {100*c/n:6.2f}%")

        for b in args.bpsk_bits:
            for s in args.snrs_db:
                c, ber = bpsk_correct(head, features, labels, b, s,
                                      args.repeats, args.seed + cid)
                denom = n * args.repeats
                bpsk_rows.append(dict(client_id=cid, bits=b, received_snr_db=s,
                                      ber=ber, correct=c, evaluations=denom,
                                      repeats=args.repeats,
                                      accuracy_pct=100 * c / denom))
                print(f"  bpsk   b={b:2d} SNR={s:+5.1f} dB: BER={ber:.4f} "
                      f"acc={100*c/denom:6.2f}%")

    ideal = pd.DataFrame(ideal_rows)
    bpsk = pd.DataFrame(bpsk_rows)
    ideal.to_csv(out / "accuracy_vs_bits_ideal.csv", index=False)
    bpsk.to_csv(out / "accuracy_vs_snr_bpsk.csv", index=False)
    plot(ideal, "bits", "Bits per feature coordinate",
         "Ideal delivery: accuracy vs bits", out / "accuracy_vs_bits_ideal.png",
         ["client_id"])
    plot(bpsk, "received_snr_db", "Received SNR (dB)",
         "Uncoded BPSK: accuracy vs received SNR", out / "accuracy_vs_snr_bpsk.png",
         ["client_id", "bits"])
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()