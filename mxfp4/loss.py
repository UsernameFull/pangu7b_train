"""Causal language-model loss over all 153376 classes and all shifted labels."""
from torch.nn import functional as F
from precision import linear

def language_loss(features, weight, targets, cfg):
    y = targets.flatten()
    scores = linear(features.flatten(0,1),weight,None,"head",cfg,target_rows=y)
    kind = cfg.get("ce","fp32")
    if kind == "fp32":
        return F.cross_entropy(scores.float(),y)
    if kind in ("npu","npu32"):
        import torch_npu
        scores = scores.float() if kind=="npu32" else scores
        values = torch_npu.npu_cross_entropy_loss(scores,y,reduction="none")[0]
        return values.float().mean()
    if kind=="bf16":
        return F.cross_entropy(scores,y,reduction="none").float().mean()
    raise ValueError(f"unknown CE {kind}")
