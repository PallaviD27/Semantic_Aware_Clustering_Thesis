
# Creates the two optimized files from your original files.
# Run: python make_optimized.py
# Does not overwrite the original source files.

from pathlib import Path
import hashlib

# Each modification is (start_line_index, end_line_index, replacement).
# Indices refer to the original uploaded file, starting from zero.

CONFIG = {
    "Federated_main": (
        "62d786e880a6dce8949cd64ba6b38be674d59bbbd9332328c39ce33b7c89c76c",
        [
            (16, 17, '''from update_optimized import LocalUpdate
'''),
            (27, 28, '''from update_optimized import test_inference_multitask
'''),
            (32, 33, '''from update_optimized import collect_class_features, plot_class_gaussianity
'''),
            (53, 53, '''    # Optional evaluation frequency, default every round.
    train_eval_every = int(os.environ.get("FL_TRAIN_EVAL_EVERY", "1"))
    test_eval_every = int(os.environ.get("FL_TEST_EVAL_EVERY", "1"))
    if train_eval_every < 1 or test_eval_every < 1:
        raise ValueError("Evaluation intervals must be positive integers")
    print(f"[Monitoring] train every {train_eval_every} rounds; "
          f"test every {test_eval_every} rounds")
'''),
            (337, 339, '''                # Reference only needed for automatic clustering warm-up.
                reference_weights = (
                    copy.deepcopy(source_encoder.state_dict())
                    if automatic_clustering and epoch < args.cluster_warmup_rounds
                    else None
'''),
            (364, 371, '''                # Avoid making two deep copies of the same weights.
                aggregation_weights = copy.deepcopy(w)
'''),
            (399, 401, '''                if ((epoch + 1) % train_eval_every == 0
                        or epoch == args.epochs - 1):
                    acc_train_frac, _ = local_model.inference()
                    client_train_acc[idx][-1] = float(acc_train_frac) * 100.0
                # Otherwise retain NaN for an unevaluated round.
'''),
            (530, 530, '''            if epoch == args.epochs - 1:
                # Save clean trained encoders before test-time downlink noise.
                trained_checkpoint = {
                    "round": epoch + 1,
                    "clusters": clusters,
                    "client_to_cluster": client_to_cluster,
                    "cluster_encoder_state_dicts": {
                        int(k): {n: v.detach().cpu().clone()
                                 for n, v in enc.state_dict().items()}
                        for k, enc in cluster_encoders.items()
                    },
                    "client_head_state_dicts": {
                        int(k): {n: v.detach().cpu().clone()
                                 for n, v in head.state_dict().items()}
                        for k, head in client_heads.items()
                    },
                }
                torch.save(
                    trained_checkpoint,
                    os.path.join(save_dir, "trained_global_checkpoint.pt")
                )

'''),
            (532, 533, '''            current_train_accs = [
                client_train_acc[c][-1] for c in client_train_acc
            ]
            server_avg_train_acc.append(
                float(np.nanmean(current_train_accs))
                if np.isfinite(current_train_accs).any()
                else float("nan")
            )
'''),
            (539, 540, '''            if args.model == 'MLP' and (
                (epoch + 1) % test_eval_every == 0
                or epoch == args.epochs - 1
            ):
'''),
            (665, 665, '''            elif args.model == 'MLP':
                # Maintain round alignment in histories and plots.
                for cid in range(args.num_users):
                    client_test_accuracies[cid].append(float('nan'))
                    client_test_losses[cid].append(float('nan'))
                overall_test_acc_macro_history.append(float('nan'))
                overall_test_loss_macro_history.append(float('nan'))
'''),
        ],
    ),

    "update": (
        "f5c92d01a2d91d260e46d5b59e0367c95649716f29ae899ba2eaf407eab508d6",
        [
            (24, 24, '''    buffer=None,
'''),
            (25, 26, '''    """x is the feature tensor immediately before quantization.

    With buffer, retain per-batch CSV records, but defer GPU-to-CPU
    synchronization and file I/O until the end of each local epoch.
    """
'''),
            (32, 32, '''
    if buffer is not None:
        metrics = torch.stack((
            x.min(),
            x.max(),
            clipped.sum().to(dtype=x.dtype),
            error.square().sum(),
            x.square().sum(),
            x_quantized.square().sum(),
        ))
        buffer.append((
            global_round, client_id, epoch + 1,
            batch_idx + 1, bits, upper_bound, x.numel(), metrics
        ))
        return
'''),
            (57, 57, '''

def flush_quantization_stats(path, buffer):
    """Write buffered statistics using the original CSV schema."""
    if not buffer:
        return

    all_metrics = torch.stack([
        entry[-1] for entry in buffer
    ]).cpu().tolist()

    columns = (
        "round", "client", "epoch", "batch", "bits", "upper_bound",
        "elements", "minimum", "maximum", "clipped_elements",
        "squared_error_sum", "power_before_sum", "power_after_sum",
    )

    rows = []
    for entry, m in zip(buffer, all_metrics):
        rows.append(dict(zip(columns, [
            *entry[:-1], m[0], m[1], int(m[2]), m[3], m[4], m[5]
        ])))

    path = Path(path)
    write_header = not path.exists() or path.stat().st_size == 0

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
'''),
            (255, 256, '''        # Accumulate detached losses on GPU, transfer once at the end.
        loss_sum = torch.zeros(
            (), dtype=torch.float64, device=self.device
        )
        count = 0
'''),
            (262, 262, '''            quant_stats_buffer = []
'''),
            (274, 276, '''                images = images.to(self.device)
                # Keep EuroSAT labels on CPU until mapping is complete.
                if self.args.dataset != "EuroSAT":
                    labels = labels.to(self.device)
'''),
            (284, 292, '''                    mapped_values = [
                        mapping[int(label)] for label in labels.tolist()
                    ]
                    max_class = self.head.fc[-1].out_features
                    if min(mapped_values) < 0 or max(mapped_values) >= max_class:
                        raise ValueError("Training mapped labels out of task-head range")
                    labels = torch.tensor(
                        mapped_values, dtype=torch.long, device=self.device
                    )
'''),
            (323, 324, '''                    if self.args.dataset != "EuroSAT" and (labels.min() < 0 or labels.max() >= out_dim):
'''),
            (342, 343, '''                if global_round == 1 and epoch == 0 and batch_idx == 0:
'''),
            (354, 356, '''                if global_round == 1 and epoch == 0 and batch_idx == 0:
                    power_before = x.pow(2).mean(dim=1).mean().item()
'''),
            (376, 376, '''                    buffer=quant_stats_buffer,
'''),
            (407, 414, '''                if global_round == 1 and epoch == 0 and batch_idx == 0:
                    with torch.no_grad():
                        clipped_fraction = (
                            (x < -4.0) | (x > 4.0)
                        ).float().mean().item()
'''),
            (415, 418, '''                        quantization_mse = (
                            x_quantized - x
                        ).square().mean().item()
'''),
            (419, 429, '''                        print(
                            f"[Client {self.client_id}] "
                            f"Before quantization: min={x.min().item():.4f}, "
                            f"max={x.max().item():.4f}, "
                            f"power={x.square().mean().item():.6f} | "
                            f"After quantization: "
                            f"power={x_quantized.square().mean().item():.6f} | "
                            f"clipped={100 * clipped_fraction:.3f}% | "
                            f"quantization MSE={quantization_mse:.8f}"
                        )
'''),
            (456, 457, '''                if global_round == 1 and batch_idx == 0 and epoch == 0:
'''),
            (505, 506, '''                loss_sum += loss.detach().double() * bs
'''),
            (511, 511, '''            # Flush once per local epoch, preserving every batch row.
            flush_quantization_stats(
                self.args.quant_stats_path, quant_stats_buffer
            )
'''),
            (520, 521, '''        avg_loss = loss_sum.item() / count if count > 0 else 0.0
'''),
            (533, 535, '''        loss_sum = torch.zeros(
            (), dtype=torch.float64, device=self.device
        )
        correct = torch.zeros(
            (), dtype=torch.long, device=self.device
        )
        count, total = 0, 0
'''),
            (541, 542, '''                if self.args.dataset != "EuroSAT":
                    labels = labels.to(self.device)
'''),
            (550, 558, '''                    mapped_values = [
                        mapping[int(label)] for label in labels.tolist()
                    ]
                    max_class = self.head.fc[-1].out_features
                    if min(mapped_values) < 0 or max(mapped_values) >= max_class:
                        raise ValueError("Inference mapped labels out of task-head range")
                    labels = torch.tensor(
                        mapped_values, dtype=torch.long, device=self.device
                    )
'''),
            (594, 595, '''                    if self.args.dataset != "EuroSAT" and (labels.min() < 0 or labels.max() >= out_dim):
'''),
            (606, 607, ''),
            (608, 608, '''                    power_before = x.pow(2).mean(dim=1).mean().item()
'''),
            (661, 662, '''                loss_sum += batch_loss.detach().double() * labels.size(0)
'''),
            (671, 672, '''                    correct += (predicted==labels).sum()
'''),
            (676, 677, '''                    correct += (predicted == labels).sum()
'''),
            (680, 682, '''        accuracy = correct.item() / total if total > 0 else 0.0
        avg_loss = loss_sum.item() / count if count > 0 else 0.0
'''),
            (747, 749, '''        correct = torch.zeros(
            (), dtype=torch.long, device=device
        )
        loss_sum = torch.zeros(
            (), dtype=torch.float64, device=device
        )
        acc_count, loss_count = 0, 0
'''),
            (755, 756, '''                if args.dataset != "EuroSAT":
                    labels = labels.to(device)
'''),
            (768, 776, '''                    mapped_values = [
                        mapping[int(label)] for label in labels.tolist()
                    ]
                    if min(mapped_values) < 0 or max(mapped_values) >= out_dim:
                        raise ValueError(
                            f"[Client {client_id}] Mapped labels out of range"
                        )
                    labels = torch.tensor(
                        mapped_values, dtype=torch.long, device=device
                    )
'''),
            (787, 788, '''                    if args.dataset != "EuroSAT" and labels.numel() > 0 and (labels.min() < 0 or labels.max() >= out_dim):
'''),
            (807, 809, '''                # Avoid per-test-batch CPU synchronization and printing.
'''),
            (868, 869, '''                loss_sum += batch_loss.detach().double() * bs
'''),
            (874, 875, '''                    correct += (predicted == labels).sum()
'''),
            (878, 879, '''                    correct += (predicted == labels).sum()
'''),
            (881, 881, '''        correct_value = int(correct.item())
        loss_sum_value = float(loss_sum.item())
'''),
            (882, 884, '''        acc_client = (
            100.0 * correct_value / acc_count
            if acc_count > 0 else 0.0
        )
        loss_client = (
            loss_sum_value / loss_count
            if loss_count > 0 else 0.0
        )
'''),
            (893, 894, '''        total_correct += correct_value
'''),
            (895, 896, '''        total_loss_sum += loss_sum_value
'''),
        ],
    ),
}

# Apply modifications in reverse order, ensuring line offsets remain valid.
for stem, (expected_sha, edits) in CONFIG.items():
    candidates = [
        Path(stem + ".py"),
        Path(stem + "(1).py"),
    ]

    source = next((p for p in candidates if p.is_file()), None)

    if source is None:
        raise FileNotFoundError(
            f"Place the original {stem}.py in this directory"
        )

    original = source.read_text(encoding="utf-8")

    actual_sha = hashlib.sha256(
        original.encode("utf-8")
    ).hexdigest()

    if actual_sha != expected_sha:
        raise RuntimeError(
            f"{source.name} differs from the uploaded version. "
            "No changes were made to that file. "
            "Use the exact original version shared in this chat."
        )

    lines = original.splitlines(keepends=True)

    for start, end, replacement in reversed(edits):
        lines[start:end] = replacement.splitlines(keepends=True)

    target = Path(stem + "_optimized.py")

    if target.exists():
        raise FileExistsError(
            f"{target} already exists. It will not be overwritten."
        )

    target.write_text(
        "".join(lines),
        encoding="utf-8",
        newline="\n",
    )

    print(f"Created {target}")

print("Both optimized files have been generated.")
