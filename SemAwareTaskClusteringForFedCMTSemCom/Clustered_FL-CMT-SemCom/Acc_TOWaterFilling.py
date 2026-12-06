import json
import math
from pathlib import Path

import torch
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Display names and line styles used in every plot (CSV columns keep the raw names).
SCHEME_LABELS = {
    "DG_SCA": "Proposed (task-oriented WF)",
    "Classical_fixed_time_WF": "Classical WF (fixed time)",
    "Equal_bits_P4": "Equal bits",
    "P1_global_benchmark": "Exhaustive benchmark",
    "Equal_energy_variable_time": "Equal energy",
}
SCHEME_STYLES = {
    # The benchmark is dashed with hollow markers so the proposed curve stays visible under it.
    "P1_global_benchmark": dict(linestyle="--", marker="s", markerfacecolor="none", markersize=8),
}


def scheme_label(name):
    return SCHEME_LABELS.get(name, name)

@torch.inference_mode()
def accuracy_evaluation(allocation_df, run_dir, mode, repeats, seed):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from model import TaskHead
    from quantization import quantize_features, dequantize_features
    if mode in ("bpsk", "both"):
        from channel import los_channel_model, los_symbol_channel
        from modulation import modulation, demodulation
        from quantization import index_to_bits, bits_to_index
        config_file = run_dir / "run_config.json"
        with config_file.open(encoding="utf8") as f:
            cfg = json.load(f)
        h = float(los_channel_model(Gt=cfg["Gt"], Gr=cfg["Gr"],
                  wavelength_m=cfg["wavelength_m"], d_m=cfg["d_m"], L=1.0))
    else:
        h = None
    cache = {}
    results = []
    for cid, client_rows in allocation_df.groupby("client_id"):
        saved = torch.load(run_dir / f"test_features_client_{cid}.pt",
                           map_location="cpu", weights_only=True)
        ckpt = torch.load(run_dir / f"client_{cid}_checkpoint.pt",
                          map_location="cpu", weights_only=True)
        if (saved["split"] != "test" or saved["stage"] != "before_quantization"
                or int(saved["client_id"]) != cid or int(ckpt["client_id"]) != cid):
            raise ValueError(f"Unexpected test metadata for client {cid}")
        features, labels = saved["features"].float(), saved["labels"].long()
        head = TaskHead(input_dim=features.shape[1], output_dim=int(ckpt["num_classes"]))
        head.load_state_dict(ckpt["head_state_dict"]); head.eval()
        head.requires_grad_(False)
        for _, row in client_rows.iterrows():
            bits = int(row["bits"])
            method = "ideal" if mode == "ideal" else "bpsk"
            selected_modes = ["ideal", "bpsk"] if mode == "both" else [method]
            for selection in selected_modes:
                key = (cid, bits, selection, float(row["power_w"]) if selection == "bpsk" else None,
                       float(row["gamma_per_w"]) if selection == "bpsk" else None)
                if key not in cache:
                    torch.manual_seed(seed + cid)  # Common random numbers across conditions
                    correct = 0
                    for x, target in zip(features.split(128), labels.split(128)):
                        indices = quantize_features(x,bits=bits,lower_bound=-4.0,upper_bound=4.0)
                        if selection == "ideal":
                            reconstructed = dequantize_features(indices,bits=bits,lower_bound=-4.0,
                                                                 upper_bound=4.0,dtype=x.dtype)
                            pred = head(reconstructed).argmax(dim=1)
                            correct += int((pred==target).sum())
                        else:
                            symbols = modulation(index_to_bits(indices,bits=bits))
                            # gamma=h^2/sigma_rx^2, so physical sigma=h/sqrt(gamma).
                            sigma = h / math.sqrt(float(row["gamma_per_w"]))
                            # Match user's existing test-accuracy channel model.
                            for _ in range(repeats):
                                equalized, _ = los_symbol_channel(symbols, h=h,
                                    tx_power=float(row["power_w"]),noise_std_rx=sigma)
                                decoded = bits_to_index(demodulation(equalized),bits=bits)
                                reconstructed = dequantize_features(decoded,bits=bits,
                                     lower_bound=-4.0,upper_bound=4.0,dtype=x.dtype)
                                pred = head(reconstructed).argmax(dim=1)
                                correct += int((pred==target).sum())
                    denom = len(labels) * (1 if selection == "ideal" else repeats)
                    cache[key] = 100.0 * correct / denom
                results.append({**row.to_dict(), "scheme":row["scheme"], "reference_snr_db":float(row["reference_snr_db"]),
                    "client_id":int(cid),"mode":selection,"bits":bits,
                    "accuracy_pct":cache[key],"test_images":len(labels),
                    "noise_repeats":repeats if selection=="bpsk" else 1,
                    "actual_snr_db":float(row["actual_snr_db"])})
    return pd.DataFrame(results)


def accuracy_plots(adf, out_dir):
    """Plot supplied evaluations, not new resource-budget experiments.

    Resource plots use allocated energy/power/time. Points follow reference-SNR
    order; resources need not increase along the curve. System accuracy is an
    unweighted client mean; system resources are sums of client allocations.
    For sequential transmissions, summed power is NOT average system power.
    Optional budget/sweep columns keep distinct experiments on separate curves.
    """
    import warnings
    import numpy as np

    if adf.empty:
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = adf.copy()
    if "client_reference_snr_db" not in data.columns:
        raise ValueError(
            "Client reference SNR is missing from allocation data."
        )
    aliases = {
        "energy_j": ("energy_j", "allocated_energy_j", "E_j"),
        "time_s": ("time_s", "communication_time_s", "allocated_time_s", "T_c_s", "tc_s"),
        "power_w": ("power_w", "allocated_power_w"),
    }
    for target, choices in aliases.items():
        if target not in data:
            source = next((c for c in choices if c in data), None)
            if source:
                data[target] = data[source]
    if "energy_j" not in data and {"power_w", "time_s"} <= set(data):
        data["energy_j"] = data.power_w * data.time_s
    if "time_s" not in data and {"energy_j", "power_w"} <= set(data):
        data["time_s"] = data.energy_j / data.power_w.replace(0, np.nan)
    if "power_w" not in data and {"energy_j", "time_s"} <= set(data):
        data["power_w"] = data.energy_j / data.time_s.replace(0, np.nan)
    specs = [
        ("reference_snr_db", "snr", "Reference SNR (dB)"),
        ("energy_j", "energy", "Allocated energy (J)"),
        ("power_w", "power", "Allocated transmit power (W)"),
        ("time_s", "time", "Allocated communication time (s)"),
        ("dg", "dg", "RA objective G_k(b_k)")
    ]
    for column, _, _ in specs:
        if column not in data:
            warnings.warn(f"Cannot plot {column}: missing from accuracy results. "
                          "Supply allocation columns energy_j, power_w and time_s.")
    # Retain any explicitly identified sweep/budget dimensions during averaging.
    context = [c for c in ("sweep_id", "energy_budget_j", "total_energy_j",
               "time_budget_s", "total_time_s", "power_budget_w") if c in data]
    curve_keys = ["scheme"] + context
    point_keys = curve_keys + ["reference_snr_db"]
    duplicate_keys = ["mode", "client_id"] + point_keys
    if data.duplicated(duplicate_keys).any():
        raise ValueError("Ambiguous repeated evaluation points. Add a unique sweep_id "
                         "or aggregate repeated evaluations before plotting.")

    def tex_escape(value):
        replacements = {"\\": r"\textbackslash{}", "_": r"\_", "%": r"\%",
                        "&": r"\&", "#": r"\#", "$": r"\$", "{": r"\{",
                        "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
        return "".join(replacements.get(c, c) for c in str(value))

    # Put a budget/sweep value in the legend only if it differs between curves.
    varying = [c for c in context if data[c].nunique(dropna=False) > 1]

    def draw(frame, folder, prefix, title, ylabel, system=False):
        folder.mkdir(parents=True, exist_ok=True)
        for original_column, suffix, xlabel in specs:
            column = original_column

            if suffix == "snr" and not system:
                column = "client_reference_snr_db"
                xlabel = "Client reference SNR (dB)"
            if column not in frame:
                continue
            if system and suffix != "snr":
                xlabel = {
                    "energy": "Total allocated energy (J)",
                    "time": "Sum of allocated communication times (s)",
                    "power": "Sum of allocated client powers (W)",
                    "dg": "Mean RA objective over clients"
                }[suffix]
            fig, ax = plt.subplots(figsize=(7, 4.6))
            # Zoom the y-axis to the data (rounded to 5%), instead of a fixed 0-101%.
            acc = frame["accuracy_pct"].dropna()
            y_lo = max(0.0, 5 * math.floor((acc.min() - 2) / 5))
            y_hi = min(101.0, 5 * math.ceil((acc.max() + 2) / 5))
            lines = [r"\begin{tikzpicture}", r"\begin{axis}[",
                     r"width=0.95\linewidth,height=6.5cm,",
                     "xlabel={" + tex_escape(xlabel) + "},",
                     "ylabel={" + tex_escape(ylabel) + "},",
                     "title={" + tex_escape(title) + "},",
                     "ymin=%g,ymax=%g," % (y_lo, y_hi) + r"grid=major,legend style={font=\scriptsize},",
                     r"legend pos=outer north east]"]
            count = 0
            for keys, sub in frame.groupby(curve_keys, dropna=False, sort=True):
                if not isinstance(keys, tuple):
                    keys = (keys,)
                label = scheme_label(keys[0]) + "".join(
                    f", {k}={v}" for k, v in zip(context, keys[1:]) if k in varying)
                # Only the SNR axis is ordered along the sweep, so only it gets lines.
                # Energy/power/time/objective are not monotone in SNR: markers only.
                connect = suffix == "snr"
                sub = sub.sort_values("reference_snr_db" if connect else column)
                valid = np.isfinite(sub[column]) & np.isfinite(sub.accuracy_pct)
                sub = sub.loc[valid]
                if sub.empty:
                    continue
                style = dict(marker="o")
                style.update(SCHEME_STYLES.get(keys[0], {}))
                if not connect:
                    style["linestyle"] = "none"
                ax.plot(sub[column], sub.accuracy_pct, label=label, **style)
                coords = " ".join(f"({x:.12g},{y:.12g})" for x, y in
                                  zip(sub[column], sub.accuracy_pct))
                opts = "mark=*" if connect else "only marks, mark=*"
                lines += [r"\addplot+[" + opts + "] coordinates {" + coords + "};",
                          r"\addlegendentry{" + tex_escape(label) + "}"]
                count += 1
            if count:
                ax.set(xlabel=xlabel, ylabel=ylabel, ylim=(y_lo, y_hi), title=title)
                ax.grid(alpha=0.3)
                ax.legend(fontsize=8)
                fig.tight_layout()
                stem = folder / f"{prefix}_vs_{suffix}"
                fig.savefig(stem.with_suffix(".png"), dpi=180)
                fig.savefig(stem.with_suffix(".pdf"))
                lines += [r"\end{axis}", r"\end{tikzpicture}"]
                stem.with_suffix(".tex").write_text("\n".join(lines) + "\n", encoding="utf8")
            plt.close(fig)

    data.to_csv(out_dir / "accuracy_plot_data.csv", index=False)
    for mode, group in data.groupby("mode"):
        for cid, client in group.groupby("client_id"):
            draw(client, out_dir / f"Client{cid}", f"client_{cid}_accuracy_{mode}",
                 f"Client {cid} accuracy ({mode})", "Test accuracy (%)")
        expected_clients = set(group.client_id.unique())
        for _, point in group.groupby(point_keys, dropna=False):
            if set(point.client_id) != expected_clients:
                raise ValueError("Cannot average an incomplete client set at a sweep point.")
        aggregations = {
            "accuracy_pct": "mean",
        }

        if "dg" in group.columns:
            aggregations["dg"] = "mean"

        aggregations.update({
            c: "sum"
            for c in ("energy_j", "power_w", "time_s")
            if c in group.columns
        })
        mean = group.groupby(point_keys, as_index=False, dropna=False).agg(aggregations)
        mean.to_csv(out_dir / f"mean_accuracy_{mode}_plot_data.csv", index=False)
        prefix = "comparison_mean_accuracy" if data.scheme.nunique() > 1 else "mean_accuracy"
        draw(mean, out_dir, f"{prefix}_{mode}", f"Mean client accuracy ({mode})",
             "Mean client accuracy (%)", system=True)
