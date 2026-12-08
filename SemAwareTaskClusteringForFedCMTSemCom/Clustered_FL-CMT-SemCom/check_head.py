"""Is the frozen task head the bottleneck, or are the features themselves the limit?

For each client, compares the SAVED (frozen) head with classifiers trained fresh
on the SAME saved features:
  frozen_head   the head in client_<k>_checkpoint.pt (what all RA results use)
  fresh_head    a new head with the SAME architecture (TaskHead: 16 -> 64 -> classes),
                trained here on the saved training features, encoder untouched
  logreg        multinomial logistic regression (linear classifier)
  lda           Gaussian classifier with one shared covariance (the "Gaussian
                classes" assumption behind DG / Bhattacharyya)

How to read it:
  fresh_head (or logreg) MUCH higher than frozen_head  -> the frozen head does not
      match the encoder snapshot (head/encoder mismatch). The features are fine.
  all of them about equal and low                     -> the features themselves are
      the limit (task difficulty or negative transfer), not the head.

Second part: accuracy vs bits (1..16, ideal delivery, test images) for the frozen
head and for the fresh head. If the fresh head is monotone in bits while the frozen
one is not, the "worse with more bits" pattern comes from the mismatch.

Reads only (from <run_dir>): class_features_client_k.pt, test_features_client_k.pt,
client_k_checkpoint.pt. Writes only into <run_dir>/Diagnostics/:
  head_check.csv, head_check_bits.csv, head_check_bits.png

Usage:  python check_head.py <run_dir> [--epochs 200] [--seed 0]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model import TaskHead
from quantization import quantize_features,dequantize_features

BITS = list(range(1,17))
LO, HI = -4.0, 4.0

def load(run_dir, cid):
    tr = torch.load(run_dir / f"class_features_client_{cid}.pt", map_location="cpu", weights_only=True)
    te = torch.load(run_dir / f"test_features_client_{cid}.pt", map_location="cpu", weights_only=True)
    ck = torch.load(run_dir / f"client_{cid}_checkpoint.pt",map_location="cpu",weights_only=True)
    for d, name in ((tr, "training"), (te, "test")):
        if d.get("stage") != "before_quantization":
            raise ValueError(f"Client {cid}: {name} features are not pre-quantization features")
    return (tr["features"].float(), tr["labels"].long(),
            te["features"].float(), te["labels"].long(), ck)

def quantized(x,b):
    idx = quantize_features(x, bits=b, lower_bound=LO, upper_bound=HI)
    return dequantize_features(idx, bits=b, lower_bound=LO, upper_bound=HI,
                               dtype = x.dtype)

@torch.inference_mode()

def acc(head, x, y):
    return 100.0 * (head(x).argmax(1) ==y).float().mean().item()

def train_fresh_head(x,y,n_classes, epochs, seed):
    torch.manual_seed(seed)
    head = TaskHead(x.shape[1], n_classes)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    n = len(y)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0,n,128):
            j = perm[i:i+128]
            loss = F.cross_entropy(head(x[j]),y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return head.eval()



def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--clients", type=int, nargs="+", default=[0,1,2])
    p.add_argument("--epochs", type=int, default=200, help="Training epochs for the fresh head")
    p.add_argument("--seed", type = int, default = 0)
    args = p.parse_args()

    out = args.run_dir / "Head_Diagnostics"
    out.mkdir(parents=True, exist_ok=True)

    rows, bit_rows = [],[]

    for cid in args.clients:
        xtr, ytr, xte, yte, ck = load(args.run_dir, cid)
        k = int(ck["num_classes"])
        frozen = TaskHead(xtr.shape[1],k)
        frozen.load_state_dict(ck["head_state_dict"])
        frozen.eval()
        fresh = train_fresh_head(xtr,ytr,k,args.epochs,args.seed)

        sk = {"logreg": make_pipeline(StandardScaler(),
                                      LogisticRegression(max_iter=5000)),
              "lda": LinearDiscriminantAnalysis()}

        for m in sk.values():
            m.fit(xtr.numpy(),ytr.numpy())

        row = dict(client_id=cid, classes = k, train_images=len(ytr),
                   test_images=len(yte),
                   chance_pct = 100.0 /k,
                   majority_class_pct = 100.0 * np.bincount(yte.numpy()).max()/ len(yte),
                   frozen_head_train=acc(frozen, xtr, ytr),
                   frozen_head_test=acc(frozen, xte, yte),
                   fresh_head_train=acc(fresh, xtr, ytr),
                   fresh_head_test=acc(fresh,xte,yte))

        for name, m in sk.items():
            row[f"{name}_train"] = 100.0 * m.score(xtr.numpy(),ytr.numpy())
            row[f"{name}_test"] = 100.0 * m.score(xte.numpy(),yte.numpy())

        rows.append(row)

        for b in BITS:
            q = quantized(xte,b)
            bit_rows.append(dict(client_id=cid, bits=b,
                                 frozen_head_test=acc(frozen, q, yte),
                                 fresh_head_test=acc(fresh, q, yte)))

        print(f"\nClient {cid} ({k} classes; chance {100/k: .1f}%), unquantized features, accuracy %:")

        print(f"  frozen head : train {row['frozen_head_train']:6.2f}   test {row['frozen_head_test']:6.2f}")
        print(f"  fresh head  : train {row['fresh_head_train']:6.2f}   test {row['fresh_head_test']:6.2f}")
        print(f"  logistic    : train {row['logreg_train']:6.2f}   test {row['logreg_test']:6.2f}")
        print(f"  LDA         : train {row['lda_train']:6.2f}   test {row['lda_test']:6.2f}")

    df = pd.DataFrame(rows)
    bdf = pd.DataFrame(bit_rows)
    df.round(2).to_csv(out / "head_check.csv", index=False)
    bdf.round(2).to_csv(out / "head_check_bits.csv", index=False)

    print("\nTest accuracy vs bits (ideal delivery): frozen head / fresh head")
    print(bdf.pivot_table(index="bits", columns="client_id",
                          values=["frozen_head_test", "fresh_head_test"]).round(1).to_string())

    fig, axes = plt.subplots(1, len(args.clients), figsize=(5 * len(args.clients), 4), squeeze=False)
    for ax, cid in zip(axes[0], args.clients):
        g = bdf[bdf.client_id == cid]
        ax.plot(g.bits, g.frozen_head_test, "o-", color="#555555", label="Frozen head (used by RA)")
        ax.plot(g.bits, g.fresh_head_test, "s-", color="#D55E00", label="Fresh head, same features")
        ax.set(title=f"Client {cid}", xlabel="Bits per feature value", xticks=[1, 4, 8, 12, 16])
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("Test accuracy (%), ideal delivery")
    axes[0][0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "head_check_bits.png", dpi=180)
    plt.close(fig)
    print(f"\nSaved head_check.csv, head_check_bits.csv and head_check_bits.png in {out}")

if __name__ == "__main__":
    main()