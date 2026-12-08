
from pathlib import Path
import torch

from quantization import quantize_features, dequantize_features

run_dir = Path(r"Results\run_20261108_214919")

data = torch.load(
    run_dir / "class_features_client_2.pt",
    map_location="cpu",
    weights_only=True,
)

features = data["features"].float()
labels = data["labels"]

for bits in [3, 4, 5, 8, 12, 16]:
    indices = quantize_features(
        features,
        bits=bits,
        lower_bound=-4.0,
        upper_bound=4.0,
    )

    reconstructed = dequantize_features(
        indices,
        bits=bits,
        lower_bound=-4.0,
        upper_bound=4.0,
    )

    error = reconstructed - features

    mse = error.square().mean().item()

    clipped = (
        ((features < -4.0) | (features > 4.0))
        .float()
        .mean()
        .item()
    )

    print(
        f"Bits={bits:2d} | "
        f"MSE={mse:.8f} | "
        f"Clipped={100 * clipped:.3f}%"
    )

    for class_id in torch.unique(labels):
        mask = labels == class_id
        class_mse = error[mask].square().mean().item()

        print(
            f"    Class {class_id.item()}: "
            f"MSE={class_mse:.8f}"
        )
