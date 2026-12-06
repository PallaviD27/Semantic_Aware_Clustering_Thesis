import argparse
from pathlib import Path

def args_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--reference-snrs-db", nargs="+", type=float, default=[-6, -3, 0, 3, 6, 9],
                        help="Reference SNR sweep points")
    parser.add_argument("--snr-offsets-db", nargs="+", type=float, default=None,
                        help="One fixed offset per client, e.g. -5 0 5")
    parser.add_argument("--reference-power-w", type=float, default=1,
                        help="Reference power for gamma = 10^((SNR+offset)/10)/Pref")
    parser.add_argument("--bandwidth-hz", type=float, default=1e6)
    parser.add_argument("--baseline-client-time-s", type=float, default=0.000128)
    parser.add_argument("--time-budget-s", type=float, default=None)
    parser.add_argument("--energy-budget-j", type=float, default=None,
                        help="Fixed for ALL SNR points; overrides budget-factor")
    parser.add_argument("--budget-factor", type=float, default=1.2,
                        help="If no explicit budget, scale 8-bit reference ENERGY ONCE at anchor SNR")
    parser.add_argument("--budget-anchor-snr-db", type=float, default=0.0,
                        help="SNR used ONLY to calculate the fixed energy budget")
    parser.add_argument("--initial-bits", type=int, default=1)
    parser.add_argument("--local-jumps", type=int, default=2)
    parser.add_argument("--max-iterations", type=int, default=100)
    parser.add_argument("--solver", default="CLARABEL")
    parser.add_argument("--benchmark", action="store_true", help="P1 exhaustive global optimum, benchmark ONLY")
    parser.add_argument("--skip-sca", action="store_true",
                        help="Diagnostic only: run baselines/benchmark without CVXPY")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--accuracy-mode", choices=["none", "ideal", "bpsk", "both"], default="none",
                        help="Optional held-out accuracy evaluation AFTER allocations")
    parser.add_argument("--accuracy-repeats", type=int, default=5)
    parser.add_argument("--accuracy-seed", type=int, default=42)
    parser.add_argument(
        "--stage",
        choices=["dg", "ra", "accuracy", "all"],
        default="all",
        help="Choose which stage to execute."
    )

    parser.add_argument(
        "--recompute-dg",
        action="store_true",
        help="Recalculate DG even if the saved table exists."
    )
    parser.add_argument("--gain-table", type=Path, default=None,
                        help="CSV with client_id,bits,gain used as the RA objective, e.g. "
                             "ObjectiveComparison/table_bhatt.csv. Relative paths are inside run_dir. "
                             "Default: RA_WaterFilling/discriminant_gain_wa_table.csv"
                        )
    parser.add_argument("--out-subdir", type=str, default=None, help="Write all RA/accuracy outputs under run_dir/<out-subdir>, "
                             "so runs with different gain tables do not overwrite each other")
    return parser.parse_args()
