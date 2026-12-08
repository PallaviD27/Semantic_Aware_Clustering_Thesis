
from pathlib import Path

import pandas as pd
import torch


run_dir = Path(r"Results\run_20261108_214919")
results = []

for client_id in range(3):

    data = torch.load(
        run_dir / f"class_features_client_{client_id}.pt",
        map_location="cpu",
        weights_only=True,
    )

    mu = data["mu"].double()
    ln_var = data["ln_var"].double()
    labels = data["labels"].long()

    assert mu.shape == ln_var.shape
    assert mu.shape[0] == labels.shape[0]

    print(f"\nCLIENT {client_id}")
    print(f"Feature shape: {mu.shape}")
    print(f"Normalization enabled: {data['signal_normalize']}")

    for class_id in torch.unique(labels).tolist():

        mask = labels == class_id

        class_mu = mu[mask]
        class_ln_var = ln_var[mask]

        # Learned variance and standard deviation
        class_var = torch.exp(class_ln_var)
        class_std = torch.exp(0.5 * class_ln_var)

        if not torch.isfinite(class_var).all():
            raise ValueError(
                f"Nonfinite variance: client {client_id}, "
                f"class {class_id}"
            )

        # Variation of encoder means between images
        variance_of_means = (
            class_mu.var(dim=0, unbiased=False)
            .sum()
            .item()
        )

        # Expected stochastic sampling variance
        sampling_variance = (
            class_var.mean(dim=0)
            .sum()
            .item()
        )

        total_variance = (
            variance_of_means + sampling_variance
        )

        R = (
            sampling_variance / total_variance
            if total_variance > 0
            else float("nan")
        )

        mean_std = class_std.mean().item()

        results.append({
            "client_id": client_id,
            "class_id": class_id,
            "num_images": int(mask.sum().item()),
            "variance_of_means": variance_of_means,
            "sampling_variance": sampling_variance,
            "R": R,
            "R_percent": 100 * R,
            "mean_learned_std": mean_std,
        })

        print(
            f"Class {class_id} | "
            f"R={R:.4f} ({100 * R:.2f}%) | "
            f"Var(means)={variance_of_means:.4f} | "
            f"Sampling var={sampling_variance:.4f} | "
            f"Mean std={mean_std:.4f}"
        )


df = pd.DataFrame(results)

output = run_dir / "stochastic_encoder_diagnostics.csv"
df.to_csv(output, index=False)

print(f"\nSaved diagnostics to: {output}")
