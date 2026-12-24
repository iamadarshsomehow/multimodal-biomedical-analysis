"""Outlining the lungs on a chest X-ray: a small U-Net and a simple brightness method to compare with."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .models import move


def dice(a, b):
    """Overlap of two outlines: 2 x shared area / total area. 1 is perfect, 0 is no overlap."""
    a, b = np.asarray(a) > 0, np.asarray(b) > 0
    total = a.sum() + b.sum()
    return float(2 * (a & b).sum() / total) if total else 1.0


def expected_dice(p):
    """The overlap the network itself expects from its pixel probabilities. Serves as its confidence."""
    m = p > 0.5
    return float(2 * p[m].sum() / (p.sum() + m.sum())) if m.any() else 0.0


def _disk(share, size):
    k = int(share * size) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _touching_edge(parts):
    return np.setdiff1d(np.r_[parts[0], parts[-1], parts[:, 0], parts[:, -1]], [0])


def threshold_lungs(img):
    """Lungs are dark areas inside the bright body. Split by brightness (Otsu), cut away the black air
    around the body, keep the two largest dark areas that are left, then smooth and fill them.

    The three sizes were chosen on training images only.
    """
    size = img.shape[0]
    smooth = cv2.GaussianBlur(img, (0, 0), size / 128)
    inside = smooth[smooth > 10]  # ignore the black padding when choosing the limit
    if inside.size == 0 or inside.min() == inside.max():
        return np.zeros(img.shape, np.uint8)
    limit, _ = cv2.threshold(inside.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, parts = cv2.connectedComponents((smooth <= 0.35 * limit).astype(np.uint8), connectivity=4)
    air = cv2.dilate(np.isin(parts, _touching_edge(parts)).astype(np.uint8), _disk(0.06, size))
    dark = ((smooth <= limit) & (air == 0)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, _disk(0.08, size))
    count, parts, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=4)
    inner = np.setdiff1d(np.arange(1, count), _touching_edge(parts))
    largest = inner[np.argsort(-stats[inner, cv2.CC_STAT_AREA], kind="stable")][:2]
    out = cv2.morphologyEx(np.isin(parts, largest).astype(np.uint8), cv2.MORPH_CLOSE, _disk(0.06, size))
    shapes, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(np.zeros_like(out), shapes, -1, 1, thickness=cv2.FILLED)


def _double(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
        nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
    )


class UNet(nn.Module):
    """U-Net after Ronneberger et al. (2015), with a quarter of the original width and batch norm."""

    def __init__(self, width=16, depth=4):
        super().__init__()
        sizes = [width * 2**i for i in range(depth + 1)]
        self.down = nn.ModuleList([_double(a, b) for a, b in zip([1] + sizes[:-1], sizes)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(b, a, 2, stride=2) for a, b in zip(sizes[:-1], sizes[1:])])
        self.join = nn.ModuleList([_double(2 * a, a) for a in sizes[:-1]])
        self.last = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        kept = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else F.max_pool2d(x, 2))
            kept.append(x)
        for up, join, side in zip(reversed(self.up), reversed(self.join), reversed(kept[:-1])):
            x = join(torch.cat([up(x), side], 1))
        return self.last(x)


def _input(x):
    return (x[:, None].float() / 255 - 0.5) / 0.25


def fit(x, m, epochs, seed, lr=2e-3, batch=8, width=16, device="cuda", after_epoch=None):
    """Train on images x and masks m for a fixed number of passes and return the final network."""
    torch.manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    net = UNet(width).to(device)
    x, m = torch.as_tensor(x).to(device), torch.as_tensor(m).to(device)
    optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    steps = len(x) // batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=lr, total_steps=epochs * steps, pct_start=0.2)
    for epoch in range(epochs):
        net.train()
        order = torch.randperm(len(x), generator=generator, device=device)
        for i in range(steps):
            pick = order[i * batch : (i + 1) * batch]
            both = move(torch.cat([_input(x[pick]), m[pick][:, None].float()], 1), generator, flip=False)
            image, target = both[:, :1], (both[:, 1:] > 0.5).float()
            logit = net(image)
            p = torch.sigmoid(logit)
            overlap = (2 * (p * target).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
            loss = F.binary_cross_entropy_with_logits(logit, target) + (1 - overlap).mean()
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
        if after_epoch:
            after_epoch(epoch, net)
    return net.eval()


@torch.no_grad()
def predict(net, x, device="cuda", batch=32):
    """Probability of "lung" for every pixel."""
    was_training = net.training
    net.eval()
    out = [torch.sigmoid(net(_input(torch.as_tensor(x[i : i + batch]).to(device))))[:, 0].cpu() for i in range(0, len(x), batch)]
    net.train(was_training)
    return torch.cat(out).numpy()


def average_shape(masks):
    """One fixed outline that ignores the picture: the average training mask, cut where it fits training best."""
    mean = masks.mean(0)
    cuts = np.arange(0.2, 0.81, 0.05)
    best = max(cuts, key=lambda c: np.mean([dice(mean > c, m) for m in masks]))
    return (mean > best).astype(np.uint8)


METHODS = ("unet", "threshold", "template")


def evaluate(d, draws=2000, seed=0):
    """Mean Dice with 95 % bootstrap intervals by patient. The five U-Nets are averaged first."""
    conditions = [str(c) for c in d["conditions"]]
    split = [c.split(":") for c in conditions]
    scores = {"unet": d["unet"].mean(1), "threshold": d["threshold"], "template": d["template"]}
    n = scores["unet"].shape[1]
    pick = np.random.default_rng(seed).integers(0, n, (draws, n))

    def row(which):
        v = {k: s[which].mean(0) for k, s in scores.items()}
        v |= {f"unet - {k}": v["unet"] - v[k] for k in METHODS[1:]}
        return {k: {"mean": float(x.mean()), "low": float(np.quantile(x[pick].mean(1), 0.025)), "high": float(np.quantile(x[pick].mean(1), 0.975))} for k, x in v.items()}

    clean = conditions.index("clean")
    e, u = d["expected"][:, :, :].ravel(), d["unet"].ravel()
    return {
        "n_test": n, "clean": row([clean]), "worst_clean_unet": float(scores["unet"][clean].min()),
        "levels": {lv: row([i for i, s in enumerate(split) if s[-1] == lv and len(s) == 2]) for lv in sorted({s[1] for s in split if len(s) == 2})},
        "kinds": {k: {s[1]: row([i]) for i, s in enumerate(split) if s[0] == k} for k in dict.fromkeys(s[0] for s in split if len(s) == 2)},
        "expected_dice_correlation": float(np.corrcoef(e, u)[0, 1]),
        "share_below_0.9": float((u < 0.9).mean()),
    }
