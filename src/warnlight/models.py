"""The two kinds of AI used here, and one training loop for both."""
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_MEAN, _STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # what the ImageNet weights expect


class _Block(nn.Module):
    """Two convolutions with a shortcut; halves the length."""

    def __init__(self, a, b):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv1d(a, b, 7, stride=2, padding=3, bias=False), nn.BatchNorm1d(b), nn.ReLU(),
            nn.Conv1d(b, b, 7, padding=3, bias=False), nn.BatchNorm1d(b),
        )
        self.short = nn.Sequential(nn.Conv1d(a, b, 1, stride=2, bias=False), nn.BatchNorm1d(b))

    def forward(self, x):
        return F.relu(self.main(x) + self.short(x))


class ECGNet(nn.Module):
    """Small 1-D CNN. The last layer keeps coarse timing, so early beats can be recognised."""

    def __init__(self, classes, leads=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(leads, 32, 15, padding=7, bias=False), nn.BatchNorm1d(32), nn.ReLU(),
            _Block(32, 32), _Block(32, 64), _Block(64, 64), _Block(64, 96),
            nn.AdaptiveAvgPool1d(12), nn.Flatten(), nn.Dropout(0.3),
        )
        self.head = nn.Linear(96 * 12, classes)

    def forward(self, x):
        return self.head(self.body(x))


def build(kind, classes, pretrained=True, leads=1):
    if kind == "ecg":
        return ECGNet(classes, leads)
    from torchvision.models import ResNet18_Weights, resnet18

    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    net.fc = nn.Linear(net.fc.in_features, classes)
    return net


def to_input(x):
    """Grey 8-bit images (N,H,W) become normalised 3-channel input. ECG windows are (N,L), which gain a
    channel, or (N,leads,L)."""
    if x.is_floating_point():
        return (x[:, None] if x.ndim == 2 else x).float()
    x = x[:, None].float() / 255
    mean, std = (torch.tensor(v, device=x.device).view(1, 3, 1, 1) for v in (_MEAN, _STD))
    return (x - mean) / std


def move(x, generator, flip, strength=1.0):
    """Random small rotation (10 degrees), zoom (10 %) and shift (5 %). No brightness, blur or noise,
    so the models never see any of the damage used later in the test."""
    n = len(x)
    u = lambda: (torch.rand(n, generator=generator, device=x.device) * 2 - 1) * strength
    angle, zoom = u() * np.pi / 18, 1 + 0.1 * u()
    mirror = torch.ones(n, device=x.device)
    if flip:
        mirror = torch.where(torch.rand(n, generator=generator, device=x.device) < 0.5, -1.0, 1.0)
    c, s = torch.cos(angle) * zoom, torch.sin(angle) * zoom
    theta = torch.stack([torch.stack([c * mirror, -s, 0.1 * u()], 1), torch.stack([s * mirror, c, 0.1 * u()], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


@lru_cache
def _ecg_band(length, rate=180):
    """Strength of the 0.5-40 Hz filter of ecg.py, applied forwards and backwards, at each frequency."""
    from scipy.signal import butter, sosfreqz

    f = np.fft.rfftfreq(length, 1 / rate)
    return np.abs(sosfreqz(butter(2, (0.5, 40), "bandpass", fs=rate, output="sos"), f, fs=rate)[1]) ** 2


def add_noise(x, strongest, generator):
    """Gaussian noise for a random half of the inputs, each with its own strength between 0 and strongest.

    Pictures (normalised, 3 equal channels): strength on the grey scale from 0 to 1, clipped to that range.
    ECG: noise inside the filter band, in units of each lead's spread; each lead is then scaled again."""
    draw = lambda f, *shape: f(*shape, generator=generator, device=x.device)
    size = strongest * draw(torch.rand, len(x)) * (draw(torch.rand, len(x)) < 0.5)
    size = size.view(-1, *[1] * (x.ndim - 1))
    if x.ndim == 4:
        mean, std = (torch.tensor(v, device=x.device).view(1, 3, 1, 1) for v in (_MEAN, _STD))
        grey = x[:, :1] * std[:, :1] + mean[:, :1]
        noisy = ((grey + size * draw(torch.randn, *grey.shape)).clamp(0, 1) - mean) / std
    else:
        band = torch.tensor(_ecg_band(x.shape[-1]), dtype=torch.float32, device=x.device)
        noise = torch.fft.irfft(torch.fft.rfft(draw(torch.randn, *x.shape)) * band, n=x.shape[-1])
        noisy = x + size * noise / noise.std(-1, keepdim=True) * x.std(-1, keepdim=True)
        noisy = (noisy - noisy.mean(-1, keepdim=True)) / (noisy.std(-1, keepdim=True) + 1e-3)
    return torch.where(size > 0, noisy, x)


def class_weights(y, classes):
    """Rarer classes count more, by the square root of how rare they are; average weight is 1."""
    n = np.bincount(y, minlength=classes).astype(float)
    w = 1 / np.sqrt(n)
    return w / (w[y].mean())


def fit(kind, x, y, classes, epochs, seed, lr, batch, flip=False, weighted=False, pretrained=True, noise=0.0, device="cuda", after_epoch=None):
    """Train for a fixed number of epochs and return the final model (no picking of a best epoch).
    noise is the strongest noise added in training (see add_noise)."""
    torch.manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    net = build(kind, classes, pretrained, leads=x.shape[1] if kind == "ecg" and x.ndim == 3 else 1).to(device)
    x, y_all = torch.as_tensor(x).to(device), torch.as_tensor(y, dtype=torch.long).to(device)
    weight = torch.tensor(class_weights(y, classes), dtype=torch.float32, device=device) if weighted else None
    optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    steps = epochs * (len(x) // batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=lr, total_steps=steps, pct_start=0.2)
    fast = device == "cuda"
    scaler = torch.amp.GradScaler(device, enabled=fast)
    for epoch in range(epochs):
        net.train()
        order = torch.randperm(len(x), generator=generator, device=device)
        for i in range(len(x) // batch):
            pick = order[i * batch : (i + 1) * batch]
            inputs = to_input(x[pick])
            if kind == "image":
                inputs = move(inputs, generator, flip)
            if noise:
                inputs = add_noise(inputs, noise, generator)
            with torch.autocast(device, enabled=fast):
                loss = F.cross_entropy(net(inputs), y_all[pick], weight=weight)
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
        if after_epoch:
            after_epoch(epoch, net)
    return net.eval()


@torch.no_grad()
def predict(net, x, device="cuda", batch=256):
    """Raw scores (logits), one row per input."""
    was_training = net.training
    net.eval()
    out = []
    for i in range(0, len(x), batch):
        with torch.autocast(device, enabled=device == "cuda"):
            out.append(net(to_input(torch.as_tensor(x[i : i + batch]).to(device))).float().cpu())
    net.train(was_training)
    return torch.cat(out).numpy()
