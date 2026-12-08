
from pathlib import Path
import math

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt


RUN_DIR = Path(r"Results\run_20261108_214919")
OUTPUT_DIR = RUN_DIR / "Stochastic_Encoder_Diagnostics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

records = []
feature_records = []


def percentile(values, q):
    return float(np.percentile(values, q))


for client_id in range(3):

    data = torch.load(
        RUN_DIR / f"class_features_client_{client_id}.pt",
        map_location="cpu",
        weights_only=True,
    )

    mu = data["mu"].double()
    ln_var = data["ln_var"].double()
    labels = data["labels"].long()

    assert mu.shape == ln_var.shape
    assert len(labels) == len(mu)

    for class_id in torch.unique(labels).tolist():

        mask = labels == class_id
        lv = ln_var[mask]

        if not torch.isfinite(lv).all():
            raise ValueError(
                f"Nonfinite ln_var for client {client_id}, "
                f"class {class_id}"
            )

        # Convert log variance to variance and std.
        variance = torch.exp(lv).numpy()
        std = torch.exp(0.5 * lv).numpy()

        if not np.isfinite(variance).all():
            raise ValueError(
                f"Variance overflow for client {client_id}, "
                f"class {class_id}"
            )

        # Total predicted variance per image:
        # sum over 128 latent dimensions.
        image_variance = variance.sum(axis=1)

        # Mean predicted variance for each dimension:
        # average over images of this class.
        feature_variance = variance.mean(axis=0)

        total = image_variance.sum()

        # Contribution of the highest-variance images.
        num_top = max(
            1, math.ceil(0.01 * len(image_variance))
        )

        sorted_image_var = np.sort(image_variance)

        top_1pct_share = (
            sorted_image_var[-num_top:].sum() / total
            if total > 0 else np.nan
        )

        # Contribution of 5 most variable dimensions.
        sorted_feature_var = np.sort(feature_variance)

        top_5_features_share = (
            sorted_feature_var[-5:].sum()
            / feature_variance.sum()
            if feature_variance.sum() > 0
            else np.nan
        )

        record = {
            "client_id": client_id,
            "class_id": class_id,
            "num_images": len(lv),

            "std_median": np.median(std),
            "std_p95": percentile(std, 95),
            "std_p99": percentile(std, 99),
            "std_max": np.max(std),

            "ln_var_median": np.median(lv.numpy()),
            "ln_var_max": np.max(lv.numpy()),

            "image_variance_median":
                np.median(image_variance),
            "image_variance_p99":
                percentile(image_variance, 99),
            "image_variance_max":
                np.max(image_variance),

            "top_1pct_images_variance_share":
                top_1pct_share,

            "top_5_features_variance_share":
                top_5_features_share,
        }

        records.append(record)

        for n, value in enumerate(feature_variance):
            feature_records.append({
                "client_id": client_id,
                "class_id": class_id,
                "feature_index": n,
                "mean_predicted_variance": value,
            })

        print(
            f"Client {client_id}, Class {class_id}: "
            f"median std={record['std_median']:.4f}, "
            f"p99 std={record['std_p99']:.4f}, "
            f"max std={record['std_max']:.4f}"
        )

        print(
            f"   Top 1% images explain "
            f"{100 * top_1pct_share:.2f}% "
            f"of sampling variance"
        )

        print(
            f"   Top 5 dimensions explain "
            f"{100 * top_5_features_share:.2f}% "
            f"of sampling variance"
        )

        # Plot distribution of total predicted
        # variance per image. log1p makes
        # extreme outliers visible.
        plt.figure(figsize=(7, 4))
        plt.hist(
            np.log10(1.0 + image_variance),
            bins=40
        )
        plt.xlabel(
            "log10(1 + total predicted variance per image)"
        )
        plt.ylabel("Number of images")
        plt.title(
            f"Client {client_id} - Class {class_id}"
        )
        plt.tight_layout()
        plt.savefig(
            OUTPUT_DIR /
            f"variance_client_{client_id}_class_{class_id}.png",
            dpi=150
        )
        plt.close()


summary_df = pd.DataFrame(records)
features_df = pd.DataFrame(feature_records)

summary_df.to_csv(
    OUTPUT_DIR / "variance_summary.csv",
    index=False
)

features_df.to_csv(
    OUTPUT_DIR / "feature_variance.csv",
    index=False
)

print("\nSaved all diagnostics to:", OUTPUT_DIR)
