import torch

run = r".\Results\run_20261123_002726"

for cid in range(3):
    d = torch.load(rf"{run}\class_features_client_{cid}.pt", weights_only=True)
    mu, lv, y = d["mu"], d["ln_var"], d["labels"]
    print(f"\nClient {cid}")
    for c in y.unique():
        m = y == c
        samp = lv[m].exp().mean().item()          # how much random noise the sampling adds
        spread = mu[m].var(dim=0).mean().item()   # how much images of this class differ
        print(f"  class {int(c)}: sampling var {samp:.4g} | mu spread {spread:.4g} | ratio {samp/spread:.3g}")