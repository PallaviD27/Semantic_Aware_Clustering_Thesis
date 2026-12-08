"""Independent ideal-channel accuracy vs quantization bits (no resource allocation).

Uses saved TEST latent features (sampled representation) and private TaskHead
checkpoints, exactly as the ideal branch of Acc_TOWaterFilling.py. Loads DG
values from the SAME run's DG gain table (computed from training features).

Run:
    python Acc_IdealBitsSweep.py "Results\\run_20261123_002726"

Writes only under:
    <run_dir>/Accuracy_IdealBitsSweep/

Requires the project's model.py and quantization.py alongside this script.
No BPSK, channel power, energy/time budgets, retraining, or RA files needed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from model import TaskHead
from quantization import quantize_features, dequantize_features

BITS = tuple(range(4, 17))
BATCH_SIZE = 128
OUTPUT_DIR = "Accuracy_IdealBitsSweep"


def _tex_escape(value):
    return str(value).replace("_", r"\_").replace("%", r"\%")


def _save_plot(folder, stem, curves, xlabel, title, x_ticks=None, connect=True):
    """curves: (label, x_array, accuracy_array), saves PNG/PDF/editable PGFPlots."""
    fig, ax = plt.subplots(figsize=(7.5, 4.7))
    tex = [r"\begin{tikzpicture}", r"\begin{axis}[",
           r"width=0.95\linewidth,height=6.5cm,",
           "xlabel={" + _tex_escape(xlabel) + "},",
           r"ylabel={Test accuracy (\%)},",
           "title={" + _tex_escape(title) + "},",
           r"ymin=0,ymax=101,grid=major,",
           r"legend style={font=\scriptsize},legend pos=south east,",
           r"]"]
    for label, xs, ys in curves:
        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)
        if not (np.isfinite(xs).all() and np.isfinite(ys).all()):
            raise ValueError(f"Nonfinite plot data: {label}")
        line = "o-" if connect else "o"
        ax.plot(xs, ys, line, label=label)
        coords = " ".join(f"({x:.12g},{y:.12g})" for x, y in zip(xs, ys))
        tex.append((r"\addplot+[mark=*] coordinates {" if connect
                    else r"\addplot+[only marks,mark=*] coordinates {") + coords + "};")
        tex.append(r"\addlegendentry{" + _tex_escape(label) + "}")
    ax.set(xlabel=xlabel, ylabel="Test accuracy (%)", title=title, ylim=(0, 101))
    if x_ticks is not None:
        ax.set_xticks(x_ticks)
        # Put xticks inside axis options, before the closing bracket.
        tex.insert(8, "xtick={" + ",".join(map(str, x_ticks)) + "},")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / f"{stem}.png", dpi=200)
    fig.savefig(folder / f"{stem}.pdf")
    plt.close(fig)
    tex += [r"\end{axis}", r"\end{tikzpicture}"]
    (folder / f"{stem}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def _load_dg(run_dir: Path):
    path = run_dir / "RA_WaterFilling" / "discriminant_gain_wa_table.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"DG table not found: {path}\nRun DG for this run directory first."
        )
    df = pd.read_csv(path)
    required = {"client_id", "bits", "gain"}
    if not required <= set(df.columns):
        raise ValueError(f"DG table missing columns: {required - set(df.columns)}")
    if df.duplicated(["client_id", "bits"]).any():
        raise ValueError("DG table contains duplicate client/bit combinations")
    expected = {(cid, b) for cid in range(3) for b in BITS}
    actual = set(zip(df.client_id.astype(int), df.bits.astype(int)))
    if actual != expected:
        raise ValueError(f"DG table has wrong coverage: missing={sorted(expected-actual)}, "
                         f"extra={sorted(actual-expected)}")
    if not np.isfinite(df.gain.to_numpy(dtype=float)).all():
        raise ValueError("DG table contains nonfinite values")
    return df[["client_id", "bits", "gain"]].rename(columns={"gain": "dg"})


@torch.inference_mode()
def evaluate(run_dir: Path):
    run_dir = run_dir.resolve()
    dg = _load_dg(run_dir)
    out = run_dir / OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    results = []
    baseline = []

    for cid in range(3):
        test_path = run_dir / f"test_features_client_{cid}.pt"
        ckpt_path = run_dir / f"client_{cid}_checkpoint.pt"
        if not test_path.is_file() or not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing test features or checkpoint for client {cid} "
                                    f"in {run_dir}")
        saved = torch.load(test_path, map_location="cpu", weights_only=True)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if (saved.get("split") != "test"
                or saved.get("stage") != "before_quantization"
                or int(saved["client_id"]) != cid
                or int(ckpt["client_id"]) != cid):
            raise ValueError(f"Unexpected test/checkpoint metadata for client {cid}")

        features = saved["features"].float()  # Already normalized if enabled
        labels = saved["labels"].long()
        if (features.ndim != 2 or len(features) != len(labels) or len(labels) == 0
                or not torch.isfinite(features).all()):
            raise ValueError(f"Invalid test feature/label data for client {cid}")
        head = TaskHead(input_dim=features.shape[1],
                        output_dim=int(ckpt["num_classes"]))
        head.load_state_dict(ckpt["head_state_dict"])
        head.eval()
        head.requires_grad_(False)

        # Unquantized reference helps distinguish quantization from classifier saturation.
        unquant_correct = 0
        for x, y in zip(features.split(BATCH_SIZE), labels.split(BATCH_SIZE)):
            unquant_correct += int((head(x).argmax(dim=1) == y).sum().item())
        ref_acc = 100.0 * unquant_correct / len(labels)
        baseline.append({"client_id": cid, "test_images": len(labels),
                         "unquantized_accuracy_pct": ref_acc})
        print(f"Client {cid}: {len(labels)} test images, unquantized {ref_acc:.3f}%",
              flush=True)

        for bits in BITS:
            correct = 0
            for x, y in zip(features.split(BATCH_SIZE), labels.split(BATCH_SIZE)):
                indices = quantize_features(x, bits=bits,
                                            lower_bound=-4.0, upper_bound=4.0)
                reconstructed = dequantize_features(
                    indices, bits=bits, lower_bound=-4.0,
                    upper_bound=4.0, dtype=x.dtype)
                pred = head(reconstructed).argmax(dim=1)
                correct += int((pred == y).sum().item())
            accuracy = 100.0 * correct / len(labels)
            results.append({"client_id": cid, "bits": bits,
                            "mode": "ideal", "accuracy_pct": accuracy,
                            "correct": correct, "test_images": len(labels),
                            "unquantized_accuracy_pct": ref_acc})
            print(f"  {bits:2d} bits: ideal accuracy {accuracy:.3f}%", flush=True)

    raw = pd.DataFrame(results)
    joined = raw.merge(dg, on=["client_id", "bits"], how="left",
                       validate="one_to_one")
    if joined.dg.isna().any():
        raise ValueError("Some DG values could not be matched to accuracy values")
    joined.to_csv(out / "ideal_accuracy_vs_bits_and_dg.csv", index=False)
    pd.DataFrame(baseline).to_csv(out / "unquantized_accuracy.csv", index=False)

    for cid, sub in joined.groupby("client_id"):
        sub = sub.sort_values("bits")
        _save_plot(out, f"client_{cid}_accuracy_vs_bits",
                   [(f"Client {cid}", sub.bits, sub.accuracy_pct)],
                   "Quantization bits", f"Client {cid}: ideal accuracy vs bits",
                   x_ticks=list(BITS))
        # DG can fluctuate slightly between adjacent bitwidths. Use isolated
        # markers (no misleading connecting trajectory in DG-axis order).
        _save_plot(out, f"client_{cid}_accuracy_vs_dg",
                   [(f"Client {cid}", sub.dg, sub.accuracy_pct)],
                   "Discriminant gain", f"Client {cid}: ideal accuracy vs DG",
                   connect=False)

    curves = [(f"Client {cid}", sub.bits, sub.accuracy_pct)
              for cid, sub in joined.groupby("client_id")]
    _save_plot(out, "all_clients_accuracy_vs_bits", curves,
               "Quantization bits", "Ideal accuracy vs bits (all clients)",
               x_ticks=list(BITS))
    print("\nSaved outputs to:", out, flush=True)
    print("Original DG, training, and RA results were not changed.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    args = p.parse_args()
    evaluate(args.run_dir)
