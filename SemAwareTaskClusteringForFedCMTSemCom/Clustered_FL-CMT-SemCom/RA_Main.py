from __future__ import annotations
from RA_options import args_parser

import argparse
import csv
import json
import math
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.special import lambertw
from RA_TOWaterFilling import (
                               propose_allocation,
                               continuous_kkt_diagnostic,
                               )
from RA_Common import (MAX_BITS,
                       MIN_BITS,
                       BITS_PER_FEATURE_VECTOR,
                       Channel,
                       load_gain_table,
                       min_energy_time_allocation,
                       bits_at,
                       assert_solution_valid,
                       append_solution_rows)

from Acc_TOWaterFilling import (accuracy_plots,
                                accuracy_evaluation,
                                )
from Acc_TOWaterFilling import SCHEME_LABELS, SCHEME_STYLES, scheme_label
from RA_Classical import classical_fixed_time_waterfill
from RA_GlobalBenchmark import exact_benchmark
from RA_EqualBits import equal_bits_baseline
from DiscriminantGainWaterFilling import calculate_discriminant_gain

# ============================================================================
# SWEEP DRIVER: each reference SNR is a NEW P1/P2/P3/P4 problem with new gamma.
# Energy and time budgets remain FIXED over the entire sweep.
# ============================================================================


def baseline_energy_for_eight_bits(gamma, bandwidth_hz, per_client_time_s):
    """Reference 8-bit total energy used ONLY to set a fixed budget once."""
    exponent = (BITS_PER_FEATURE_VECTOR * 8 * math.log(2)
                / (per_client_time_s * bandwidth_hz))
    return float(np.sum(per_client_time_s / gamma * np.expm1(exponent)))


def make_plots(df, out_dir):
    """Each plot has three client curves per allocation scheme, for each metric."""
    if df.empty:
        return
    plots = [("bits", "Bits per feature"), ("power_w", "Transmit power (W)"),
             ("time_s", "Communication time (s)"), ("energy_j", "Energy (J)"),
             ("actual_snr_db", "Achieved received SNR (dB)")]
    for scheme, group in df.groupby("scheme"):
        safe = scheme.replace("-", "_")
        for field, ylabel in plots:
            fig, ax = plt.subplots(figsize=(7, 4.6))
            for cid, client in group.groupby("client_id"):
                client = client.sort_values("reference_snr_db")
                ax.plot(client.reference_snr_db, client[field], "o-", label=f"Client {cid}")
            ax.set(xlabel="Reference SNR (dB)", ylabel=ylabel,
                   title=f"{scheme_label(scheme)}: {ylabel} versus reference SNR")
            ax.grid(alpha=0.3); ax.legend(); fig.tight_layout()
            fig.savefig(out_dir / f"{safe}_{field}_vs_snr.png", dpi=180)
            plt.close(fig)

def make_dg_comparison_plot(df, out_dir):

    fig, ax = plt.subplots(figsize=(7, 4.6))

    for scheme, group in df.groupby("scheme"):
        curve = (
            group.groupby("reference_snr_db")["system_avg_dg"]
            .first()
            .sort_index()
        )

        style = dict(marker="o")
        style.update(SCHEME_STYLES.get(scheme, {}))
        ax.plot(
            curve.index,
            curve.values,
            label=scheme_label(scheme),
            **style,
        )

    ax.set(
        xlabel="Reference SNR (dB)",
        ylabel="Mean RA objective over clients",
        title="RA objective across allocation schemes",
    )

    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    fig.savefig(
        out_dir / "comparison_system_dg_vs_snr.png",
        dpi=180,
    )

    plt.close(fig)


# ============================================================================
# OPTIONAL ACCURACY EVALUATION (not part of P1-P4 optimization).
# Reads saved held-out features and frozen private heads. Never uses test
# accuracy to SELECT allocations; it evaluates schemes AFTER optimization.
# ============================================================================

# ============================================================
# STAGE 2: RESOURCE ALLOCATION
# ============================================================


def gain_table_path(args):
    """Objective table read by the RA (default: the original DG table)."""
    if args.gain_table is None:
        return args.run_dir / "RA_WaterFilling" / "discriminant_gain_wa_table.csv"
    path = Path(args.gain_table)
    return path if path.is_absolute() else args.run_dir / path


def output_root(args):
    """Folder that holds all RA and accuracy outputs of this sweep."""
    return args.run_dir / args.out_subdir if args.out_subdir else args.run_dir


def check_feature_dimension(args):
    """Stop early if BITS_PER_FEATURE_VECTOR does not match the saved features."""
    path = args.run_dir / "test_features_client_0.pt"
    if path.exists():
        d = int(torch.load(path, map_location="cpu", weights_only=True)["features"].shape[1])
        if d != BITS_PER_FEATURE_VECTOR:
            raise ValueError(f"Saved features have {d} values per image, but "
                             f"BITS_PER_FEATURE_VECTOR = {BITS_PER_FEATURE_VECTOR} in RA_Common.py")


def make_client_comparison_plots(df, comparison_dir):
    """
    Create separate resource-allocation plots for each client.

    X-axis:
        Reference SNR + client SNR offset.

    Curves:
        DG-SCA and classical fixed-time water-filling.

    Outputs:
        One PNG and one editable PGFPlots .tex per client/metric.
        Existing plots are not modified.
    """
    comparison_dir = Path(comparison_dir)
    output_dir = comparison_dir / "Client_Plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    schemes = {
        "DG_SCA": SCHEME_LABELS["DG_SCA"],
        "Classical_fixed_time_WF": SCHEME_LABELS["Classical_fixed_time_WF"],
    }

    metrics = {
        "bits": ("Bits per feature", "bits", 1.0),
        "power_w": ("Transmit power (W)", "power", 1.0),
        "time_s": ("Communication time (ms)", "time", 1000.0),
        "energy_j": ("Transmission energy (mJ)", "energy", 1000.0),
        "actual_snr_db": ("Achieved SNR (dB)", "achieved_snr", 1.0),
        "dg": ("RA objective G_k(b_k)", "dg", 1.0),
    }

    if "client_reference_snr_db" not in df.columns:
        raise ValueError(
            "Missing client_reference_snr_db. "
            "Check append_solution_rows() in RA_Common.py."
        )

    for cid in sorted(df["client_id"].unique()):
        client_df = df[df["client_id"] == cid]
        client_dir = output_dir / f"Client_{cid}"
        client_dir.mkdir(parents=True, exist_ok=True)

        # Save the source data for later editing.
        client_df.to_csv(
            client_dir / "allocation_comparison.csv",
            index=False,
        )

        for field, (ylabel, filename, multiplier) in metrics.items():
            fig, ax = plt.subplots(figsize=(7, 4.6))

            tex_lines = [
                r"\begin{tikzpicture}",
                r"\begin{axis}[",
                r"    width=12cm,",
                r"    height=8cm,",
                r"    xlabel={Client reference SNR (dB)},",
                f"    ylabel={{{ylabel}}},",
                r"    grid=major,",
                r"    legend pos=north west,",
                r"    mark size=1.5pt,",
                r"]",
            ]

            plotted = False

            for scheme, label in schemes.items():
                sub = client_df[
                    client_df["scheme"] == scheme
                ].sort_values("client_reference_snr_db")

                sub = sub.dropna(
                    subset=["client_reference_snr_db", field]
                )

                if sub.empty:
                    continue

                x = sub["client_reference_snr_db"].to_numpy(
                    dtype=float
                )
                y = sub[field].to_numpy(dtype=float) * multiplier

                ax.plot(x, y, "o-", label=label)
                plotted = True

                coordinates = " ".join(
                    f"({xi:.12g},{yi:.12g})"
                    for xi, yi in zip(x, y)
                )

                tex_lines.append(
                    r"\addplot+[mark=*, thick] coordinates {"
                    + coordinates + "};"
                )
                tex_lines.append(
                    rf"\addlegendentry{{{label}}}"
                )

            if not plotted:
                plt.close(fig)
                continue

            ax.set(
                xlabel="Client reference SNR (dB)",
                ylabel=ylabel,
                title=f"Client {cid}: {ylabel}",
            )
            ax.grid(alpha=0.3)
            ax.legend()
            fig.tight_layout()

            base_name = f"client_{cid}_{filename}_vs_client_snr"

            fig.savefig(
                client_dir / f"{base_name}.png",
                dpi=300,
            )
            plt.close(fig)

            tex_lines.extend([
                r"\end{axis}",
                r"\end{tikzpicture}",
            ])

            (client_dir / f"{base_name}.tex").write_text(
                "\n".join(tex_lines) + "\n",
                encoding="utf-8",
            )

    print(f"Saved client comparison plots to {output_dir}")


def run_resource_allocation(args):
    if not args.skip_sca:
        try:
            import cvxpy  # noqa: F401 - preflight check for proposed P3 optimizer
        except ImportError as ex:
            # parser.error("SCA requires CVXPY. Install: pip install cvxpy clarabel; "
            #              "or use --skip-sca for baseline/benchmark tests only")
            raise SystemExit(
                "SCA requires CVXPY. Install using: "
                "pip install cvxpy clarabel"
            )

    if not args.reference_snrs_db or not all(np.isfinite(args.reference_snrs_db)):
        raise ValueError("Specify finite reference SNR points")
    check_feature_dimension(args)
    table_path = gain_table_path(args)
    print(f"Objective table: {table_path}")
    gains = load_gain_table(table_path)
    n = gains.shape[0]
    offsets = (np.zeros(n) if args.snr_offsets_db is None
               else np.array(args.snr_offsets_db, dtype=float))
    if offsets.shape != (n,) or not np.isfinite(offsets).all():
        raise ValueError(f"Expected exactly {n} finite SNR offsets")
    if (args.reference_power_w <= 0 or args.bandwidth_hz <= 0 or
        args.baseline_client_time_s <= 0 or args.budget_factor <= 0 or
        args.local_jumps < 1 or args.max_iterations < 1 or args.accuracy_repeats < 1 or
        args.initial_bits not in range(MIN_BITS,MAX_BITS+1)):
        raise ValueError("Invalid positive scalar parameter, local jumps, iterations, or initial bits")
    bandwidth = np.full(n, args.bandwidth_hz)
    total_time = (args.time_budget_s if args.time_budget_s is not None
                  else n * args.baseline_client_time_s)
    if total_time <= 0:
        raise ValueError("Time budget must be positive")
    gamma_anchor = np.power(10.0, (args.budget_anchor_snr_db + offsets) / 10) / args.reference_power_w
    reference_energy = baseline_energy_for_eight_bits(gamma_anchor, bandwidth, args.baseline_client_time_s)
    budget = (args.energy_budget_j if args.energy_budget_j is not None
              else args.budget_factor * reference_energy)
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError("Total energy budget must be finite and positive")

    root = output_root(args)
    out_dir = root / "RA_WaterFilling"
    comparison_dir = root / "RA_Comparisons"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Invalidate the previous manifest before starting a new RA sweep.
    manifest_path = comparison_dir / "allocation_manifest.json"

    if manifest_path.exists():
        manifest_path.unlink()
    print(f"FIXED sweep budgets: energy={budget:.10g} J, time={total_time:.10g} s")
    print(f"Offsets: {offsets.tolist()} dB | Reference SNR sweep: {args.reference_snrs_db}")
    rows = []; reports = []; summary = []; diagnostics = []
    for snr in args.reference_snrs_db:
        gamma = np.power(10.0, (snr + offsets) / 10) / args.reference_power_w
        ch = Channel(bandwidth, gamma, total_time, budget)
        case = {"reference_snr_db": float(snr), "client_gamma": gamma.tolist(),
                "energy_budget_j": budget, "time_budget_s": total_time}
        minimum3 = min_energy_time_allocation(np.full(n, MIN_BITS), ch)[0]
        if minimum3 > budget * (1 + 1e-9):
            case["status"] = "infeasible_at_min_bits"
            case["minimum_required_energy_j"] = minimum3
            print(f"SNR {snr:+g} dB: INFEASIBLE even at {MIN_BITS} bits/client; required {minimum3:.6g} J")
            reports.append(case)
            summary.append({"reference_snr_db":snr,"scheme":"all","status":case["status"]})
            continue
        print(f"\nSNR {snr:+g} dB | gamma={np.round(gamma,5).tolist()}")
        solutions = {}
        if args.skip_sca:
            proposed, seeds = None, []
        else:
            proposed, seeds = propose_allocation(gains, ch, args.initial_bits,
                                                 args.local_jumps, args.max_iterations, args.solver)
        case["SCA_seeds"] = seeds
        if proposed is not None:
            solutions["DG_SCA"] = proposed
            diag = continuous_kkt_diagnostic(proposed,gains,ch)
            case["SCA_kkt_diagnostic"] = diag
            case["SCA_converged"] = bool(proposed["converged"])
            for k in range(n):
                diagnostics.append({"reference_snr_db":float(snr), "client_id":k,
                    "beta":float(proposed["beta"][k]),
                    "interior_active":int(k in diag["interior_clients"]),
                    "marginal_energy":diag["marginal_energy"][k],
                    "marginal_time":diag["marginal_time"][k],
                    "energy_relative_spread":diag["relative_energy_spread"],
                    "time_relative_spread":diag["relative_time_spread"],
                    "last_bit_change":diag["converged_bit_change"]})
        elif not args.skip_sca:
            print("  WARNING: all SCA seeds failed; see sweep_report.json")
        rate_wf = classical_fixed_time_waterfill(gains,ch)
        if rate_wf is not None:
            solutions["Classical_fixed_time_WF"] = rate_wf
        equal = equal_bits_baseline(gains,ch)
        if equal is not None:
            solutions["Equal_bits_P4"] = equal
        if args.benchmark:
            benchmark, feasible_count = exact_benchmark(gains,ch)
            case["benchmark_feasible_count"] = feasible_count
            if benchmark is not None:
                solutions["P1_global_benchmark"] = {
                    "bits": np.array(benchmark["bits"],dtype=int),
                    "energies": np.array(benchmark["energies_j"]),
                    "times": np.array(benchmark["times_s"]),
                    "dg": benchmark["dg"]}
        for name, sol in solutions.items():
            verification = assert_solution_valid(sol,ch)
            append_solution_rows(rows,name,sol,gains,ch,snr,offsets,args.reference_power_w)
            summary.append({"reference_snr_db":float(snr),"scheme":name,"status":"ok",
                            "bits":str(sol["bits"].tolist()),"system_sum_dg":sol["dg"],
                            **verification})
            print(f"  {name}: bits={sol['bits'].tolist()} sumDG={sol['dg']:.3f}, "
                  f"energy={verification['energy_utilization']:.2%}")
        if "DG_SCA" in solutions and "P1_global_benchmark" in solutions:
            case["SCA_optimality_gap_pct"] = (100 * (solutions["P1_global_benchmark"]["dg"]
                - solutions["DG_SCA"]["dg"]) / abs(solutions["P1_global_benchmark"]["dg"]))
        if args.skip_sca:
            case["status"] = "SCA_skipped"
        elif proposed is None:
            case["status"] = "SCA_failed"
        elif proposed["converged"]:
            case["status"] = "SCA_converged"
        else:
            case["status"] = "SCA_max_iterations"
        reports.append(case)

    if rows:
        df = pd.DataFrame(rows)
        df = df.sort_values(
            ["reference_snr_db", "scheme", "client_id"]
        )

        scheme_folders = {
            "DG_SCA": "RA_WaterFilling",
            "Classical_fixed_time_WF": "RA_ClassicalWaterFilling",
            "Equal_bits_P4": "RA_EqualBits",
            "P1_global_benchmark": "RA_GlobalBenchmark",
        }

        # Evaluate accuracy once using the shared evaluator.


        for scheme, folder_name in scheme_folders.items():
            scheme_df = df[df["scheme"] == scheme]

            if scheme_df.empty:
                continue

            scheme_dir = root / folder_name
            scheme_dir.mkdir(parents=True, exist_ok=True)

            # Save only this scheme's allocations.
            scheme_df.to_csv(
                scheme_dir / "allocation_snr_sweep.csv",
                index=False,
            )

            if not args.no_plots:
                make_plots(scheme_df, scheme_dir)

        df.to_csv(
            comparison_dir / "combined_allocations.csv",
            index=False,
        )

        if not args.no_plots:
            # Existing comparison plot — keep unchanged.
            make_dg_comparison_plot(df, comparison_dir)

            # New client-specific plots and editable TikZ files.
            make_client_comparison_plots(df, comparison_dir)

        # Record which allocation schemes belong to this run.
        # This prevents accuracy evaluation from loading old results.

        manifest = {
            "schemes": [
                name
                for name in scheme_folders
                if not df[df["scheme"] == name].empty
            ],
            "reference_snrs_db": [
                float(value)
                for value in args.reference_snrs_db
            ],
        }

        with (comparison_dir / "allocation_manifest.json").open(
                "w", encoding="utf-8"
        ) as file:
            json.dump(manifest, file, indent=2)

    else:
        raise RuntimeError(
            "No feasible allocations were found for the requested "
            "SNR sweep. No new allocation manifest was created."
        )

    if diagnostics:
        ddf = pd.DataFrame(diagnostics)
        ddf.to_csv(out_dir / "sca_kkt_diagnostics.csv",index=False)
        if not args.no_plots:
            fig, axes = plt.subplots(2, 1, figsize=(7,7), sharex=True)
            for metric,ax in [("energy_relative_spread",axes[0]),("time_relative_spread",axes[1])]:
                one = ddf.groupby("reference_snr_db")[metric].first().sort_index()
                ax.plot(one.index,one.values,"o-")
                ax.set(ylabel=metric.replace("_"," "),title="Interior-client marginal equalization")
                ax.grid(alpha=0.3)
            axes[1].set_xlabel("Reference SNR (dB)")
            fig.tight_layout(); fig.savefig(out_dir / "sca_kkt_marginal_spread.png",dpi=180)
            plt.close(fig)
    pd.DataFrame(summary).to_csv(
        comparison_dir / "summary_snr_sweep.csv",
        index=False
    )
    with (
            comparison_dir / "sweep_report.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            {
                "configuration": vars(args) | {
                    "run_dir": str(args.run_dir),
                    "gain_table": str(table_path),
                },
                "fixed_energy_budget_j": budget,
                "fixed_time_budget_s": total_time,
                "cases": reports,
            },
            file,
            indent=2,
        )
    print(f"\nSaved results to {root.resolve()}")
    print("Accuracy experiments are separate: ideal Shannon capacity is NOT a BER model.")

# ============================================================
# STAGE 3: ACCURACY EVALUATION
# Uses saved allocations; does NOT repeat resource allocation.
# ============================================================

def run_accuracy_evaluation(args):

    if args.accuracy_mode == "none":
        raise ValueError(
            "Select --accuracy-mode ideal, bpsk, or both."
        )

    root = output_root(args)
    comparison_dir = root / "RA_Comparisons"

    manifest_path = (
        comparison_dir / "allocation_manifest.json"
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            "Allocation manifest not found. "
            "Run --stage ra first."
        )

    with manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    scheme_folders = {
        "DG_SCA": "RA_WaterFilling",
        "Classical_fixed_time_WF": "RA_ClassicalWaterFilling",
        "Equal_bits_P4": "RA_EqualBits",
        "P1_global_benchmark": "RA_GlobalBenchmark",
    }

    # --------------------------------------------------------
    # 3.1 Load saved resource allocations
    # --------------------------------------------------------

    allocations = []

    for scheme in manifest["schemes"]:

        scheme_dir = (
            root / scheme_folders[scheme]
        )

        allocation_path = (
            scheme_dir / "allocation_snr_sweep.csv"
        )

        if not allocation_path.exists():
            raise FileNotFoundError(allocation_path)

        scheme_df = pd.read_csv(allocation_path)

        if (
            scheme_df.empty
            or not scheme_df["scheme"].eq(scheme).all()
        ):
            raise ValueError(
                f"Invalid allocation data for {scheme}"
            )

        allocations.append(scheme_df)

    if not allocations:
        raise ValueError("No saved allocations to evaluate.")

    allocation_df = pd.concat(
        allocations,
        ignore_index=True
    )

    # --------------------------------------------------------
    # 3.2 Evaluate classification accuracy
    # --------------------------------------------------------

    accuracy_df = accuracy_evaluation(
        allocation_df,
        args.run_dir,
        args.accuracy_mode,
        args.accuracy_repeats,
        args.accuracy_seed,
    )

    # --------------------------------------------------------
    # 3.3 Save each scheme's accuracy separately
    # --------------------------------------------------------

    for scheme in manifest["schemes"]:

        scheme_dir = (
            root / scheme_folders[scheme]
        )

        scheme_accuracy = accuracy_df[
            accuracy_df["scheme"] == scheme
        ].copy()

        scheme_accuracy.to_csv(
            scheme_dir / "client_accuracy_snr_sweep.csv",
            index=False,
        )

        if not args.no_plots:
            accuracy_plots(
                scheme_accuracy,
                scheme_dir
            )

    # --------------------------------------------------------
    # 3.4 Save combined accuracy comparison
    # --------------------------------------------------------

    accuracy_df.to_csv(
        comparison_dir / "combined_accuracy.csv",
        index=False,
    )

    if not args.no_plots:
        accuracy_plots(
            accuracy_df,
            comparison_dir
        )

    print(
        "Accuracy evaluation completed. "
        f"Results saved under {root}"
    )

# ============================================================
# MAIN CONTROLLER
# Selects which of the three independent stages to run.
# ============================================================

def main():

    args = args_parser()

    dg_path = gain_table_path(args)

    # --------------------------------------------------------
    # STAGE 1: DISCRIMINANT GAIN
    # --------------------------------------------------------

    if args.stage in ("dg", "all"):

        if args.gain_table is not None and args.stage == "all":
            print("\nUsing --gain-table; skipping the original DG stage.")
        elif (
            args.stage == "dg"
            or args.recompute_dg
            or not dg_path.exists()
        ):
            print("\nCalculating discriminant gain...")
            calculate_discriminant_gain(args.run_dir)

        else:
            print("\nReusing existing DG table.")

    # --------------------------------------------------------
    # STAGE 2: RESOURCE ALLOCATION
    # --------------------------------------------------------

    if args.stage in ("ra", "all"):

        if not dg_path.exists():
            raise FileNotFoundError(
                f"Objective table not found: {dg_path}. "
                "Run --stage dg first, or check --gain-table."
            )

        print("\nRunning resource allocation...")
        run_resource_allocation(args)

    # --------------------------------------------------------
    # STAGE 3: ACCURACY EVALUATION
    # --------------------------------------------------------

    if args.stage in ("accuracy", "all"):

        if args.accuracy_mode != "none":

            print("\nEvaluating classification accuracy...")
            run_accuracy_evaluation(args)

        elif args.stage == "accuracy":
            raise ValueError(
                "Specify --accuracy-mode ideal, bpsk, or both."
            )

    print("\nRequested stages completed.")

if __name__ == "__main__":
    main()