
from pathlib import Path
import torch

from model import TaskHead
from quantization import quantize_features, dequantize_features

run_dir = Path(r".\Results\run_20261108_214919")
client_id = 2

# Load saved held-out test features.
saved = torch.load(
    run_dir / f"test_features_client_{client_id}.pt",
    map_location="cpu",
    weights_only=True,
)

# Load the trained client's classification head.
ckpt = torch.load(
    run_dir / f"client_{client_id}_checkpoint.pt",
    map_location="cpu",
    weights_only=True,
)

assert saved["split"] == "test"
assert saved["stage"] == "before_quantization"
assert int(saved["client_id"]) == client_id
assert int(ckpt["client_id"]) == client_id

features = saved["features"].float()
labels = saved["labels"].long()

head = TaskHead(
    input_dim=features.shape[1],
    output_dim=int(ckpt["num_classes"]),
)

head.load_state_dict(ckpt["head_state_dict"])
head.eval()

@torch.inference_mode()
def evaluate(bits):
    correct = 0

    for x, target in zip(
        features.split(128),
        labels.split(128),
    ):
        indices = quantize_features(
            x,
            bits=bits,
            lower_bound=-4.0,
            upper_bound=4.0,
        )

        reconstructed = dequantize_features(
            indices,
            bits=bits,
            lower_bound=-4.0,
            upper_bound=4.0,
            dtype=x.dtype,
        )

        predictions = head(reconstructed).argmax(dim=1)
        correct += (predictions == target).sum().item()

    return 100.0 * correct / len(labels)


# Evaluate without quantization as a reference.
with torch.inference_mode():
    unquantized_predictions = head(features).argmax(dim=1)
    unquantized_accuracy = (
        100.0 * (unquantized_predictions == labels).float().mean().item()
    )

print(f"Unquantized accuracy: {unquantized_accuracy:.4f}%")

for bits in [3, 4]:
    acc = evaluate(bits)
    print(f"Client {client_id} | {bits} bits | Accuracy: {acc:.4f}%")
