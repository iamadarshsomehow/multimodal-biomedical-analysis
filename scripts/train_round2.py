"""Round two: train both versions of one AI (runs on Colab). Rules: docs/protocol_2.md.

Usage: python scripts/train_round2.py NAME [FIRST LAST]     NAME is ecg, ultrasound, xray or ct
Trains the clean and the noise version with seeds FIRST to LAST (default: all) and skips finished networks.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from warnlight import models  # noqa: E402

OUT = Path("/content/work/round2")
SETTINGS = {
    "xray": dict(kind="image", classes=2, epochs=8, lr=2e-4, batch=64),
    "ct": dict(kind="image", classes=11, epochs=4, lr=3e-4, batch=128),
    "ultrasound": dict(kind="image", classes=6, epochs=8, lr=2e-4, batch=32, flip=True),
    "ecg": dict(kind="ecg", classes=2, epochs=20, lr=2e-3, batch=256, weighted=True),
}
RUNS = {"xray": 15, "ct": 15, "ultrasound": 10, "ecg": 10}
VERSIONS = ("clean", "noise")
STRONGEST = {"image": 0.20, "ecg": 0.5}  # share of the grey range, or of each lead's spread


def main(name, first=0, last=None):
    s = SETTINGS[name]
    z = np.load(OUT / f"{name}.npz")
    x, y = torch.as_tensor(z["x"]).cuda(), z["y"]
    (OUT / "models").mkdir(exist_ok=True)
    for seed in range(int(first), int(last) + 1 if last else RUNS[name]):
        for version in VERSIONS:
            path = OUT / f"models/{name}_{version}_{seed}.pt"
            if path.exists():
                continue
            start = time.time()
            net = models.fit(x=x, y=y, seed=seed, noise=STRONGEST[s["kind"]] * (version == "noise"), **s)
            state = {k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}  # half the size; the saved file is the network that is tested
            torch.save(state, path.with_suffix(".part"))
            path.with_suffix(".part").rename(path)
            path.with_suffix(".json").write_text(json.dumps({"settings": s, "seed": seed, "version": version, "inputs": len(x), "seconds": round(time.time() - start, 1), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}))
            print(path.stem, round(time.time() - start, 1), "s", flush=True)
    print(name, "TRAINED", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
