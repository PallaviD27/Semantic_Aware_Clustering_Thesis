
from pathlib import Path

import torch

from model import TaskHead
from quantization import quantize_features, dequantize_features


run_dir = Path(r"Results\run_20261108_214919")
client_id = 1

# Same saved test features for all bitwidths.
data = torch.load(
    run_dir / f"test_features_client_{client_id}.pt",
    map_location="cpu",
    weights_only=True,
)

checkpoint = torch.load(
    run_dir / f"client_{client_id}_checkpoint.pt",
    map_location="cpu",
    weights_only=True,
)

features = data["features"].float()
labels = data["labels"].long()

head = TaskHead(
    input_dim=features.shape[1],
    output_dim=int(checkpoint["num_classes"]),
)

head.load_state_dict(checkpoint["head_state_dict"])
head.eval()


@torch.inference_mode()
def evaluate(bits):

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
        dtype=features.dtype,
    )

    correct = 0

    for x, target in zip(
        reconstructed.split(128),
        labels.split(128),
    ):
        predictions = head(x).argmax(dim=1)
        correct += (predictions == target).sum().item()

    return 100.0 * correct / len(labels)


for bits in range (3,17):
    accuracy = evaluate(bits)

    print(
        f"Client {client_id} | "
        f"Bits={bits:2d} | "
        f"Ideal accuracy={accuracy:.2f}%"
    )
