"""A stronger rival to the quality check: how close an input is to familiar training examples, measured
on the AI's own inner features (deep nearest neighbours, Sun et al. 2022)."""
import numpy as np
import torch

from .models import to_input


@torch.no_grad()
def predict_with_features(net, x, device="cuda", batch=256):
    """Logits as a numpy array, and the features entering the last layer, scaled to length 1."""
    head = net.head if hasattr(net, "head") else net.fc
    caught = []
    hook = head.register_forward_pre_hook(lambda _, inputs: caught.append(inputs[0]))
    net.eval()
    logits, features = [], []
    try:
        for i in range(0, len(x), batch):
            with torch.autocast(device, enabled=device == "cuda"):
                logits.append(net(to_input(torch.as_tensor(x[i : i + batch]).to(device))).float().cpu())
            features.append(torch.nn.functional.normalize(caught.pop().float(), dim=1))
    finally:
        hook.remove()
    return torch.cat(logits).numpy(), torch.cat(features)


@torch.no_grad()
def familiarity(features, bank, k, batch=4096):
    """Minus the distance to the k-th nearest training example. Higher means more familiar."""
    out = []
    for i in range(0, len(features), batch):
        nearest = (features[i : i + batch] @ bank.T).topk(k, dim=1).values[:, -1]
        out.append(-(2 - 2 * nearest).clamp(min=0).sqrt().cpu())
    return torch.cat(out).numpy().astype(np.float32)
