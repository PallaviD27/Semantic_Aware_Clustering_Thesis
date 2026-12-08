
from pathlib import Path
from itertools import combinations

import torch

from quantization import quantize_features, dequantize_features


run_dir = Path(r"Results\run_20261108_214919")
client_id = 2

bitwidths = [3, 4, 5]
regularization_values = [0.0, 1e-5, 1e-4, 1e-3, 1e-2]


# --------------------------------------------------
# 1. Load the saved post-FL calibration features
# --------------------------------------------------

data = torch.load(
    run_dir / f"class_features_client_{client_id}.pt",
    map_location="cpu",
    weights_only=True,
)

features = data["features"]
labels = data["labels"]

print("Feature shape:", features.shape)


# --------------------------------------------------
# 2. Compute reconstructed class statistics
# --------------------------------------------------

def get_class_statistics(bits):

    statistics = {}

    for class_id in torch.unique(labels).tolist():

        x = features[labels == class_id]

        indices = quantize_features(
            x,
            bits=bits,
            lower_bound=-4.0,
            upper_bound=4.0,
        )

        x_hat = dequantize_features(
            indices,
            bits=bits,
            lower_bound=-4.0,
            upper_bound=4.0,
        ).double()

        statistics[class_id] = {
            "mean": x_hat.mean(dim=0),
            "covariance": torch.cov(x_hat.T),
        }

    return statistics


# --------------------------------------------------
# 3. Calculate DG with regularized covariances
# --------------------------------------------------

def calculate_dg(statistics, lam):

    pairwise_gains = []

    for class_1, class_2 in combinations(statistics, 2):

        stats_1 = statistics[class_1]
        stats_2 = statistics[class_2]

        mean_diff = stats_1["mean"] - stats_2["mean"]

        dimension = mean_diff.numel()
        identity = torch.eye(dimension, dtype=torch.float64)

        cov_1 = stats_1["covariance"] + lam * identity
        cov_2 = stats_2["covariance"] + lam * identity

        mean_term = mean_diff @ (
            torch.linalg.solve(cov_1, mean_diff)
            + torch.linalg.solve(cov_2, mean_diff)
        )

        covariance_term = (
            torch.trace(torch.linalg.solve(cov_2, cov_1))
            + torch.trace(torch.linalg.solve(cov_1, cov_2))
        )

        dg = 0.5 * (
            mean_term + covariance_term - 2 * dimension
        )

        pairwise_gains.append(dg.item())

    return sum(pairwise_gains) / len(pairwise_gains)


# --------------------------------------------------
# 4. Compare DG at different regularization levels
# --------------------------------------------------

statistics_by_bits = {
    bits: get_class_statistics(bits)
    for bits in bitwidths
}

print("\nCovariance sensitivity results\n")

for lam in regularization_values:

    gains = {
        bits: calculate_dg(statistics_by_bits[bits], lam)
        for bits in bitwidths
    }

    difference = gains[4] - gains[3]

    print(
        f"lambda={lam:.0e} | "
        f"DG(3)={gains[3]:.3f} | "
        f"DG(4)={gains[4]:.3f} | "
        f"DG(5)={gains[5]:.3f} | "
        f"DG(4)-DG(3)={difference:.3f}"
    )
