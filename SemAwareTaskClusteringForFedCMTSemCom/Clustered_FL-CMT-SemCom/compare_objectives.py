"""Compare candidate RA objectives G_k(b) against measured accuracy, b = 1..16.

Uses only saved files of one FL run (no training):
    class_features_client_{k}.pt   training-split features before quantization
    client_{k}_checkpoint.pt       frozen task head
    Diagnostics/accuracy_vs_bits_ideal.csv   (optional) test accuracy, for comparison

Candidates (all computed on TRAINING features, never on the test set):
  (a) dg_noise   DG with the additive quantization-noise model:
                 class mean unchanged, covariance C + (Delta^2/12) I,
                 Delta = (upper - lower) / (2^b - 1). Average pairwise
                 symmetric-KL DG, same formula as DiscriminantGainWaterFilling.py.
  (c) bhatt      Same Gaussian means/covariances as (a), turned into a
                 saturating score: 1 - mean pairwise Bhattacharyya error bound,
                 bound = 0.5 * exp(-D_B). Stays DG-family, but levels off
                 like accuracy does.
  (d) dg_emp / bhatt_emp
                  ORIGINAL method: quantize the features first, then measure
                 class means/covariances, then DG and the Bhattacharyya score.
                 Left as NaN (empty) where a class covariance is singular,
                 i.e. where the formula cannot be computed.
  (e) dg_lw / bhatt_lw
                 Same as (d), but each class covariance is estimated with
                 Ledoit-Wolf shrinkage (a standard, data-driven stabilizer with
                 nothing to tune by hand). Removes the singular gaps.
  (b) task_loss  Mean cross-entropy of the frozen head on quantized training
                 features (ideal delivery). Table stores gain = -loss.
  Also reported: training accuracy of the head on quantized training features.

Outputs in <run_dir>/ObjectiveComparison/:
    objective_comparison.csv            all values, one row per client and bitwidth
    table_dg_noise.csv                  RA-ready tables: client_id,bits,gain
    table_bhatt.csv
    table_task_loss.csv
    table_dg_emp.csv, table_bhatt_emp.csv   (may contain empty values)
    table_dg_lw.csv, table_bhatt_lw.csv
    objective_comparison.png            per client, every curve scaled to 0..1

Usage:
    python compare_objectives.py <run_dir> [--lower -4] [--upper 4]
"""

import argparse
import math
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf

from model import TaskHead
from quantization import quantize_features, dequantize_features

BITS = list(range(1, 17))


def class_moments(features, labels):
    stats = {}
    for c in labels.unique().tolist():
        x = features[labels == c].double()
        stats[c] = (x.mean(0), torch.cov(x.T))
    return stats


def pairwise_scores(stats, noise_var):
    """Average pairwise symmetric-KL DG and Bhattacharyya error bound."""
    dgs, bounds = [], []
    for a, r in combinations(sorted(stats), 2):
        ma, ca = stats[a]
        mr, cr = stats[r]
        eye = torch.eye(ca.shape[0], dtype=ca.dtype)
        ca = ca + noise_var * eye
        cr = cr + noise_var * eye
        d = ma.numel()
        delta = ma - mr

        mean_term = delta @ (torch.linalg.solve(ca, delta) + torch.linalg.solve(cr, delta))
        cov_term = torch.trace(torch.linalg.solve(cr, ca)) + torch.trace(torch.linalg.solve(ca, cr))
        dgs.append(0.5 * (mean_term + cov_term - 2 * d).item())

        cm = 0.5 * (ca + cr)
        _, logdet_m = torch.linalg.slogdet(cm)
        _, logdet_a = torch.linalg.slogdet(ca)
        _, logdet_r = torch.linalg.slogdet(cr)
        d_b = (0.125 * delta @ torch.linalg.solve(cm, delta)
               + 0.5 * (logdet_m - 0.5 * (logdet_a + logdet_r))).item()
        bounds.append(0.5 * math.exp(-d_b))
    return sum(dgs) / len(dgs), 1.0 - sum(bounds) / len(bounds)


def class_moments_lw(features, labels):
    """Class means with Ledoit-Wolf shrinkage covariances."""
    stats = {}
    for c in labels.unique().tolist():
        x = features[labels == c].double()
        lw = LedoitWolf().fit(x.numpy())
        stats[c] = (x.mean(0), torch.from_numpy(lw.covariance_).double())
    return stats


def lw_scores(features, labels, bits, lower, upper):
    """Empirical (quantize, then measure) statistics with shrinkage covariance."""
    idx = quantize_features(features, bits=bits, lower_bound=lower, upper_bound=upper)
    x_hat = dequantize_features(idx, bits=bits, lower_bound=lower,
                                upper_bound=upper, dtype=features.dtype)
    stats = class_moments_lw(x_hat, labels)
    try:
        dg, bhatt = pairwise_scores(stats, 0.0)
    except (RuntimeError, ValueError, OverflowError):
        return float("nan"), float("nan")
    if not (math.isfinite(dg) and math.isfinite(bhatt)):
        return float("nan"), float("nan")
    return dg, bhatt


def is_singular(stats, rel_tol=1e-10):
    """True if any class covariance is (numerically) singular."""
    for _, cov in stats.values():
        eig = torch.linalg.eigvalsh(0.5 * (cov + cov.T))
        if eig.min().item() <= rel_tol * eig.max().item():
            return True
    return False


def empirical_scores(features, labels, bits, lower, upper):
    """Original method: statistics of the actually quantized features."""
    idx = quantize_features(features, bits=bits, lower_bound=lower, upper_bound=upper)
    x_hat = dequantize_features(idx, bits=bits, lower_bound=lower,
                                upper_bound=upper, dtype=features.dtype)
    stats = class_moments(x_hat, labels)
    if is_singular(stats):
        return float("nan"), float("nan"), True
    try:
        dg, bhatt = pairwise_scores(stats, 0.0)
    except (RuntimeError, ValueError, OverflowError):
        return float("nan"), float("nan"), True
    if not (math.isfinite(dg) and math.isfinite(bhatt)):
        return float("nan"), float("nan"), True
    return dg, bhatt, False


@torch.inference_mode()
def task_loss_and_acc(head, features, labels, bits, lower, upper):
    idx = quantize_features(features, bits=bits, lower_bound=lower, upper_bound=upper)
    x_hat = dequantize_features(idx, bits=bits, lower_bound=lower,
                                upper_bound=upper, dtype=features.dtype)
    logits = head(x_hat)
    loss = F.cross_entropy(logits, labels).item()
    acc = 100.0 * (logits.argmax(1) == labels).float().mean().item()
    return loss, acc


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--clients", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--lower", type=float, default=-4.0)
    p.add_argument("--upper", type=float, default=4.0)
    args = p.parse_args()

    out = args.run_dir / "ObjectiveComparison"
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    for cid in args.clients:
        data = torch.load(args.run_dir / f"class_features_client_{cid}.pt",
                          map_location="cpu", weights_only=True)
        ckpt = torch.load(args.run_dir / f"client_{cid}_checkpoint.pt",
                          map_location="cpu", weights_only=True)
        if data["stage"] != "before_quantization":
            raise ValueError(f"Client {cid}: need pre-quantization features")
        features = data["features"].float()
        labels = data["labels"].long()
        head = TaskHead(features.shape[1], int(ckpt["num_classes"]))
        head.load_state_dict(ckpt["head_state_dict"])
        head.eval().requires_grad_(False)

        stats = class_moments(features, labels)
        print(f"\nClient {cid}: {len(labels)} training images, {features.shape[1]} features")
        for b in BITS:
            step = (args.upper - args.lower) / (2 ** b - 1)
            noise_var = step ** 2 / 12.0
            dg, bhatt = pairwise_scores(stats, noise_var)
            dg_e, bhatt_e, singular = empirical_scores(features, labels, b,
                                                        args.lower, args.upper)
            dg_l, bhatt_l = lw_scores(features, labels, b, args.lower, args.upper)
            loss, acc = task_loss_and_acc(head, features, labels, b, args.lower, args.upper)
            rows.append(dict(client_id=cid, bits=b, noise_var=noise_var,
                             dg_noise=dg, bhatt=bhatt,
                             dg_emp=dg_e, bhatt_emp=bhatt_e, emp_singular=singular,
                             dg_lw=dg_l, bhatt_lw=bhatt_l,
                             task_loss=loss, train_acc_pct=acc))
            emp = "singular" if singular else f"DG_emp={dg_e:10.3f} bhatt_emp={bhatt_e:.4f}"
            print(f"  b={b:2d}  DG_noise={dg:10.3f}  bhatt={bhatt:.4f}  {emp}  "
                  f"DG_lw={dg_l:10.3f} bhatt_lw={bhatt_l:.4f}  "
                  f"loss={loss:.4f}  train_acc={acc:6.2f}%")

    df = pd.DataFrame(rows)
    df.to_csv(out / "objective_comparison.csv", index=False)
    for name, col, sign in [("dg_noise", "dg_noise", 1), ("bhatt", "bhatt", 1),
                            ("dg_emp", "dg_emp", 1), ("bhatt_emp", "bhatt_emp", 1),
                            ("dg_lw", "dg_lw", 1), ("bhatt_lw", "bhatt_lw", 1),
                            ("task_loss", "task_loss", -1)]:
        t = df[["client_id", "bits"]].copy()
        t["gain"] = sign * df[col]
        t.to_csv(out / f"table_{name}.csv", index=False)

    test_path = args.run_dir / "Diagnostics" / "accuracy_vs_bits_ideal.csv"
    test = pd.read_csv(test_path) if test_path.exists() else None

    def scaled(s):
        lo, hi = s.min(), s.max()   # NaN (singular) points are skipped
        return (s - lo) / (hi - lo) if hi > lo else s * 0

    fig, axes = plt.subplots(1, len(args.clients), figsize=(6 * len(args.clients), 5),
                             squeeze=False)
    for ax, cid in zip(axes[0], args.clients):
        g = df[df.client_id == cid].sort_values("bits")
        ax.plot(g.bits, scaled(g.dg_noise), "o-", label="(a) DG, noise model")
        ax.plot(g.bits, scaled(g.bhatt), "s-", label="(c) 1 - Bhattacharyya bound")
        ax.plot(g.bits, scaled(g.dg_emp), "d:", label="(d) DG, empirical (original)")
        ax.plot(g.bits, scaled(g.bhatt_emp), "v:", label="(d) Bhattacharyya, empirical")
        ax.plot(g.bits, scaled(g.dg_lw), "P-.", label="(e) DG, empirical + Ledoit-Wolf")
        ax.plot(g.bits, scaled(g.bhatt_lw), "*-.", label="(e) Bhattacharyya, emp. + Ledoit-Wolf")
        ax.plot(g.bits, scaled(-g.task_loss), "^-", label="(b) -task loss (train)")
        ax.plot(g.bits, scaled(g.train_acc_pct), "x--", label="train accuracy")
        if test is not None:
            tg = test[test.client_id == cid].sort_values("bits")
            ax.plot(tg.bits, scaled(tg.accuracy_pct), "k-", lw=2.5, label="test accuracy")
        ax.set(title=f"Client {cid}", xlabel="Bits per value", ylabel="Scaled to 0..1",
               xticks=BITS)
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Shape comparison only: each curve scaled to its own 0..1 range")
    fig.tight_layout()
    fig.savefig(out / "objective_comparison.png", dpi=180)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()