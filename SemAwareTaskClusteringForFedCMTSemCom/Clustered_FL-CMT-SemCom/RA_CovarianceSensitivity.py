"""Isolated RA/accuracy sensitivity study for sampled-feature covariance loading.

Requires existing RA_Main.py and its dependencies in the same directory.
Does not modify any input files in the source run directory.

Example:
 python RA_CovarianceSensitivity.py "Results\\run_20261108_214919"

By default runs two offset scenarios x three lambda values using the SAME
fixed energy and time budgets, SCA/local recovery, classical WF, equal bits;
calculates BPSK and ideal test accuracy. P1 exhaustive benchmark is optional.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LAMBDAS = (0.0, 1e-5, 1e-4)
SCENARIOS = {"A_offsets_m5_0_p5": (-5.0, 0.0, 5.0),
             "B_offsets_p5_0_m5": (5.0, 0.0, -5.0)}


def label_lambda(value):
    return "lambda_0" if value == 0 else "lambda_" + f"{value:.0e}".replace("-", "m").replace("+", "p")


def locate_base(run_dir, explicit=None):
    if explicit is not None:
        return Path(explicit).resolve()
    return run_dir / "Stochastic_Encoder_Diagnostics" / "Covariance_Regularization"


def load_gain_sweep(csv_path, original_table):
    reg = pd.read_csv(csv_path)
    expected = {"client_id", "representation", "bits", "lambda", "gain"}
    if not expected.issubset(reg.columns):
        raise ValueError(f"Regularization CSV is missing {sorted(expected - set(reg.columns))}")
    reg = reg.loc[reg["representation"].eq("sampled")].copy()
    if reg.empty:
        raise ValueError("No sampled representation found. This diagnostic uses the trained stochastic baseline.")
    reg["client_id"] = reg["client_id"].astype(int)
    reg["bits"] = reg["bits"].astype(int)
    if reg.duplicated(["client_id", "bits", "lambda"]).any():
        raise ValueError("Duplicate (client, bits, lambda) entries")
    orig = pd.read_csv(original_table)
    orig = orig.sort_values(["client_id", "bits"]).reset_index(drop=True)
    zero = reg.loc[np.isclose(reg["lambda"], 0, rtol=0, atol=1e-15)]
    zero = zero[["client_id", "bits", "gain"]].sort_values(["client_id", "bits"]).reset_index(drop=True)
    if len(zero) != len(orig) or not np.array_equal(zero[["client_id", "bits"]], orig[["client_id", "bits"]]):
        raise ValueError("Regularized lambda=0 DG grid does not match original DG grid")
    diff = float(np.max(np.abs(zero.gain.to_numpy() - orig.gain.to_numpy())))
    if diff > 1e-3:
        raise ValueError(f"Sampled lambda=0 validation difference {diff:g} exceeds 1e-3")
    print(f"Sampled DG validation at lambda=0: maximum difference = {diff:.6g}", flush=True)
    return reg, orig, diff


def copy_inputs(run_dir, isolated, n_clients):
    isolated.mkdir(parents=True, exist_ok=False)
    for cid in range(n_clients):
        for filename in (f"test_features_client_{cid}.pt", f"client_{cid}_checkpoint.pt"):
            src = run_dir / filename
            if not src.is_file():
                raise FileNotFoundError(f"Required accuracy input is missing: {src}")
            shutil.copy2(src, isolated / filename)
    cfg = run_dir / "run_config.json"
    if not cfg.is_file():
        raise FileNotFoundError(f"Required BPSK configuration is missing: {cfg}")
    shutil.copy2(cfg, isolated / cfg.name)
    (isolated / "RA_WaterFilling").mkdir()


def run_stage(project, isolated, stage, args, log_path):
    cmd = [sys.executable, str(project / "RA_Main.py"), str(isolated), "--stage", stage, *args]
    print("RUN:", " ".join(cmd), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND: " + " ".join(cmd) + "\n\n")
        log.flush()
        process = subprocess.run(cmd, cwd=project, stdout=log, stderr=subprocess.STDOUT, text=True, check=False)
    if process.returncode:
        raise RuntimeError(f"Stage '{stage}' failed with exit code {process.returncode}; inspect {log_path}")


def combine_outputs(rows, accuracy_rows, original, output_dir):
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(output_dir / "all_allocations.csv", index=False)
    baseline_map = original.set_index(["client_id", "bits"])["gain"]
    df["baseline_client_dg"] = [float(baseline_map.loc[int(c), int(b)]) for c,b in zip(df.client_id, df.bits)]
    keys = ["scenario", "lambda", "reference_snr_db", "scheme"]
    grouped = df.groupby(keys, as_index=False).agg(
        regularized_sum_dg=("system_sum_dg", "first"),
        original_sum_dg=("baseline_client_dg", "sum"),
        total_energy_j=("energy_j", "sum"),
        total_time_s=("time_s", "sum"),
        total_bits_per_coordinate=("bits", "sum"),
    )
    grouped.to_csv(output_dir / "allocation_summary.csv", index=False)
    baseline = df[np.isclose(df["lambda"], 0, rtol=0, atol=1e-15)]
    b = baseline[["scenario", "scheme", "reference_snr_db", "client_id", "bits", "energy_j", "power_w", "time_s", "actual_snr_db"]].copy()
    comparison = df.merge(b, on=["scenario", "scheme", "reference_snr_db", "client_id"], suffixes=("", "_baseline"), how="left", validate="many_to_one")
    comparison["delta_bits"] = comparison.bits - comparison.bits_baseline
    comparison["delta_energy_j"] = comparison.energy_j - comparison.energy_j_baseline
    comparison["delta_actual_snr_db"] = comparison.actual_snr_db - comparison.actual_snr_db_baseline
    comparison.to_csv(output_dir / "client_allocation_changes.csv", index=False)
    if accuracy_rows:
        adf = pd.concat(accuracy_rows, ignore_index=True)
        adf.to_csv(output_dir / "all_accuracy.csv", index=False)
        mean = adf.groupby(["scenario", "lambda", "scheme", "reference_snr_db", "mode"], as_index=False).accuracy_pct.mean()
        mean.rename(columns={"accuracy_pct": "mean_accuracy_pct"}, inplace=True)
        base = mean[np.isclose(mean["lambda"], 0, atol=1e-15, rtol=0)][["scenario", "scheme", "reference_snr_db", "mode", "mean_accuracy_pct"]].rename(columns={"mean_accuracy_pct": "baseline_accuracy_pct"})
        mean = mean.merge(base, on=["scenario", "scheme", "reference_snr_db", "mode"], validate="many_to_one")
        mean["delta_accuracy_pp"] = mean.mean_accuracy_pct - mean.baseline_accuracy_pct
        mean.to_csv(output_dir / "mean_accuracy_changes.csv", index=False)
        for scenario, sub in mean[mean["mode"].eq("bpsk") & mean["scheme"].eq("DG_SCA")].groupby("scenario"):
            fig, ax = plt.subplots(figsize=(7.5, 4.5))
            for lam, curve in sub.groupby("lambda"):
                curve = curve.sort_values("reference_snr_db")
                ax.plot(curve.reference_snr_db, curve.mean_accuracy_pct, marker="o", label=f"lambda={lam:g}")
            ax.set(title=f"{scenario}: DG-SCA mean BPSK accuracy", xlabel="Reference SNR (dB)", ylabel="Mean client accuracy (%)")
            ax.legend(); ax.grid(alpha=.3); fig.tight_layout()
            fig.savefig(output_dir / f"{scenario}_sca_bpsk_accuracy.png", dpi=180)
            plt.close(fig)
    for scenario, sub in df[df["scheme"].eq("DG_SCA")].groupby("scenario"):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharex=True)
        for cid, cli in sub.groupby("client_id"):
            for lam, curve in cli.groupby("lambda"):
                curve = curve.sort_values("reference_snr_db")
                axes[int(cid)].plot(curve.reference_snr_db, curve.bits, marker="o", label=f"lambda={lam:g}")
            axes[int(cid)].set(title=f"Client {cid}", xlabel="Reference SNR (dB)", ylabel="Bits per feature")
            axes[int(cid)].grid(alpha=.3)
        axes[0].legend(fontsize=8)
        fig.suptitle(f"{scenario}: DG-SCA bit allocation")
        fig.tight_layout()
        fig.savefig(output_dir / f"{scenario}_sca_bits.png", dpi=180)
        plt.close(fig)
    print("\nSaved comparison CSVs and plots to", output_dir, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Existing source training run (read-only)")
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent,
                        help="Folder containing YOUR current RA_Main.py and all RA modules")
    parser.add_argument("--regularization-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--energy-budget-j", type=float, default=0.005503187468)
    parser.add_argument("--time-budget-s", type=float, default=0.003072)
    parser.add_argument("--reference-snrs-db", type=float, nargs="+", default=[-5, 0, 5, 10, 15])
    parser.add_argument("--local-jumps", type=int, default=8)
    parser.add_argument("--lambdas", type=float, nargs="+", default=list(LAMBDAS))
    parser.add_argument("--scenario", choices=["A", "B", "both"], default="both")
    parser.add_argument("--accuracy-mode", choices=["none", "ideal", "bpsk", "both"], default="both")
    parser.add_argument("--accuracy-repeats", type=int, default=5)
    parser.add_argument("--benchmark", action="store_true", help="Slow exhaustive P1 benchmark for every case")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    project = args.project_dir.resolve()
    if not (project / "RA_Main.py").is_file():
        raise FileNotFoundError(f"Could not find RA_Main.py in {project}. Put this script in your project root.")
    reg_dir = locate_base(run_dir, args.regularization_dir)
    reg_file = reg_dir / "dg_regularization_sweep.csv"
    orig_path = run_dir / "RA_WaterFilling" / "discriminant_gain_wa_table.csv"
    if not reg_file.is_file() or not orig_path.is_file():
        raise FileNotFoundError(f"Need both {reg_file} and {orig_path}")
    reg, original, diff = load_gain_sweep(reg_file, orig_path)
    clients = sorted(int(c) for c in original.client_id.unique())
    if clients != list(range(len(clients))):
        raise ValueError("Client ids must start at 0 and be contiguous")
    allowed_lambdas = sorted(float(x) for x in reg["lambda"].unique())
    for v in args.lambdas:
        if not any(np.isclose(v, x, atol=1e-15, rtol=0) for x in allowed_lambdas):
            raise ValueError(f"lambda={v:g} is absent from source sweep")
    if not any(v == 0 for v in args.lambdas):
        raise ValueError("Include lambda=0 to measure changes against original objective")
    if len(set(args.lambdas)) != len(args.lambdas):
        raise ValueError("Do not repeat lambda values")
    if args.energy_budget_j <= 0 or args.time_budget_s <= 0 or args.accuracy_repeats < 1:
        raise ValueError("Energy/time budgets and repeats must be positive")
    output_dir = ((run_dir / "Stochastic_Encoder_Diagnostics" / "RA_Regularization_Sensitivity")
                  if args.output_dir is None else args.output_dir.resolve())
    if output_dir.exists():
        raise FileExistsError(f"To prevent overwriting results, output folder must not exist: {output_dir}")
    output_dir.mkdir(parents=True)
    metadata = {"source_run_dir": str(run_dir), "regularization_file": str(reg_file),
                "project_dir": str(project), "reference_snrs_db": args.reference_snrs_db,
                "energy_budget_j": args.energy_budget_j, "time_budget_s": args.time_budget_s,
                "lambdas": args.lambdas, "scenario": args.scenario, "accuracy_mode": args.accuracy_mode,
                "accuracy_repeats": args.accuracy_repeats, "local_jumps": args.local_jumps,
                "benchmark": args.benchmark, "lambda0_validation_max_abs_diff": diff,
                "description": "Only sampled-feature DG changed via covariance loading; trained features/heads unchanged."}
    (output_dir / "experiment_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    scenarios = {k: v for k, v in SCENARIOS.items() if args.scenario == "both" or (args.scenario == "A" and k.startswith("A")) or (args.scenario == "B" and k.startswith("B"))}
    all_rows, all_acc = [], []
    for scenario, offsets in scenarios.items():
        if len(offsets) != len(clients):
            raise ValueError("Scenario offsets and client count don't match")
        for lam in args.lambdas:
            tagged = label_lambda(lam)
            isolated = output_dir / scenario / tagged
            print(f"\n=== {scenario} | lambda={lam:g} ===", flush=True)
            copy_inputs(run_dir, isolated, len(clients))
            subset = reg[np.isclose(reg["lambda"], lam, rtol=0, atol=1e-15)][["client_id", "bits", "gain"]].copy()
            if len(subset) != len(original) or not set(zip(subset.client_id, subset.bits)) == set(zip(original.client_id, original.bits)):
                raise ValueError(f"Incomplete DG grid for lambda={lam:g}")
            subset.sort_values(["client_id", "bits"]).to_csv(isolated / "RA_WaterFilling" / "discriminant_gain_wa_table.csv", index=False)
            ra_args = ["--reference-snrs-db", *[str(v) for v in args.reference_snrs_db],
                       "--snr-offsets-db", *[str(v) for v in offsets],
                       "--energy-budget-j", str(args.energy_budget_j),
                       "--time-budget-s", str(args.time_budget_s),
                       "--local-jumps", str(args.local_jumps)]
            if args.benchmark:
                ra_args.append("--benchmark")
            run_stage(project, isolated, "ra", ra_args, isolated / "ra_run.log")
            alloc = pd.read_csv(isolated / "RA_Comparisons" / "combined_allocations.csv")
            alloc.insert(0, "scenario", scenario)
            alloc.insert(1, "lambda", lam)
            all_rows.append(alloc)
            if args.accuracy_mode != "none":
                run_stage(project, isolated, "accuracy", ["--accuracy-mode", args.accuracy_mode,
                          "--accuracy-repeats", str(args.accuracy_repeats)], isolated / "accuracy_run.log")
                acc = pd.read_csv(isolated / "RA_Comparisons" / "combined_accuracy.csv")
                acc.insert(0, "scenario", scenario)
                acc.insert(1, "lambda", lam)
                all_acc.append(acc)
    combine_outputs(all_rows, all_acc, original, output_dir)


if __name__ == "__main__":
    main()
