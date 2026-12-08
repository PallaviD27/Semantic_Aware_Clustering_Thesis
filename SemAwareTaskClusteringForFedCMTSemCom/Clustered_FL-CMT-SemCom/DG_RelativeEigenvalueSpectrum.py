"""Inspect relative covariance eigenvalues for saved encoder features.

Run from the project directory (where quantization.py is importable):
    python DG_RelativeEigenvalueSpectrum.py "Results\\run_20261123_002726"

Read-only on saved features and existing experiment results. Writes new files only to:
    <run_dir>/Stochastic_Encoder_Diagnostics/Relative_Eigenvalue_Spectrum/
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from quantization import quantize_features, dequantize_features

# Include the original 3-bit case for diagnosis, even though main RA will use 4-16.
TARGETS = {1: (3, 4), 2: (8, 12, 16)}
REL_TOLERANCES = (1e-6, 1e-8, 1e-10)


def main(run_dir):
    run_dir = Path(run_dir)
    out_dir = run_dir / "Stochastic_Encoder_Diagnostics" / "Relative_Eigenvalue_Spectrum"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows, spectrum_rows = [], []
    torch.set_num_threads(min(torch.get_num_threads(), 4))

    for cid, bitwidths in TARGETS.items():
        saved = torch.load(run_dir / f"class_features_client_{cid}.pt",
                           map_location="cpu", weights_only=True)
        if saved.get("stage") != "before_quantization":
            raise ValueError(f"Client {cid}: expected pre-quantization features")
        x = saved["features"].float()
        labels = saved["labels"].long()
        if not torch.isfinite(x).all():
            raise ValueError(f"Client {cid}: features contain non-finite values")
        if x.shape[0] != labels.shape[0]:
            raise ValueError(f"Client {cid}: features/labels lengths differ")

        for bits in bitwidths:
            fig, ax = plt.subplots(figsize=(8, 5))
            for klass in torch.unique(labels).tolist():
                class_x = x[labels == klass]
                if len(class_x) < 2:
                    raise ValueError(f"Client {cid}, class {klass}: too few samples")
                idx = quantize_features(class_x, bits=bits,
                                        upper_bound=4.0, lower_bound=-4.0)
                recon = dequantize_features(idx, bits=bits,
                                            upper_bound=4.0, lower_bound=-4.0).double()
                cov = torch.cov(recon.T)
                cov = (cov + cov.T) / 2
                eig = torch.linalg.eigvalsh(cov).cpu().numpy()
                top = float(eig[-1])
                if top <= 0:
                    raise ValueError(f"Client {cid}, class {klass}, bits {bits}: max eigenvalue <= 0")
                relative = eig / top  # signed; negative values reveal rounding/PSD problems
                ranks = np.arange(1, len(eig) + 1)
                # Display only positive ratios on a log axis; nonpositive values
                # remain in the exported CSV and summary.
                positive = np.where(relative > 0, relative, np.nan)
                ax.semilogy(ranks, positive, label=f"Class {klass}")
                for rank, (e, ratio) in enumerate(zip(eig, relative), start=1):
                    spectrum_rows.append({"client_id":cid, "class_id":int(klass),
                                          "bits":bits, "rank_ascending":rank,
                                          "eigenvalue":float(e),
                                          "relative_eigenvalue":float(ratio)})
                row = {"client_id":cid, "class_id":int(klass), "bits":bits,
                       "min_eigenvalue":float(eig[0]),
                       "max_eigenvalue":top,
                       "min_relative_eigenvalue":float(relative[0]),
                       "condition_number":float(top / eig[0]) if eig[0] > 0 else float("inf"),
                       "nonpositive_count":int((eig <= 0).sum())}
                for tol in REL_TOLERANCES:
                    row[f"count_relative_below_{tol:g}"] = int((relative < tol).sum())
                summary_rows.append(row)
            ax.axhline(1e-8, color="gray", linestyle="--", linewidth=1,
                       label="Reference threshold 1e-8")
            ax.set(xlabel="Eigenvalue index (ascending)",
                   ylabel="Eigenvalue / largest eigenvalue (log scale)",
                   title=f"Client {cid}: relative covariance spectrum, {bits} bits")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(out_dir / f"client_{cid}_{bits}bits_relative_spectrum.png", dpi=180)
            plt.close(fig)

    summary = pd.DataFrame(summary_rows)
    spectrum = pd.DataFrame(spectrum_rows)
    summary.to_csv(out_dir / "relative_spectrum_summary.csv", index=False)
    spectrum.to_csv(out_dir / "relative_spectrum_all_eigenvalues.csv", index=False)
    print("\nRelative covariance eigenvalue summary:")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4e}"))
    print("\nSaved plots and CSV files to:", out_dir)
    print("Original features, DG tables, and RA results were not changed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    main(args.run_dir)
