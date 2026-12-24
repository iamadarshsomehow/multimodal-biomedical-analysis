"""Lung outlining (runs on Colab).

Usage: python scripts/outline.py train    five U-Nets on clean training images, plus the simple method's
                                          score on training and validation images
       python scripts/outline.py test     U-Net, simple method and average lung shape on clean and damaged test images; refuses to run
                                          until docs/protocol.md is approved
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warnlight import damage, outline  # noqa: E402
from warnlight.quality import IMAGE_MEASURES, image_quality  # noqa: E402

WORK, SEEDS, EPOCHS = Path("/content/work"), range(5), 80


def load(part):
    z = np.load(WORK / "lungs.npz")
    use = z["part"] == part
    return z["images"][use], z["masks"][use], np.nonzero(use)[0]


def mean_dice(outlines, masks):
    return float(np.mean([outline.dice(a, b) for a, b in zip(outlines, masks)]))


def train():
    x, m, _ = load("train")
    xv, mv, _ = load("valid")
    report = {"train_size": len(x), "valid_size": len(xv), "epochs": EPOCHS, "unet_valid": []}
    for name, a, b in (("train", x, m), ("valid", xv, mv)):
        report[f"threshold_{name}"] = mean_dice([outline.threshold_lungs(i) for i in a], b)
    print(report, flush=True)
    for s in SEEDS:
        start = time.time()

        def check(epoch, net):
            if epoch % 20 == 19:
                print(s, epoch + 1, "train", round(mean_dice(outline.predict(net, x) > 0.5, m), 4), "valid", round(mean_dice(outline.predict(net, xv) > 0.5, mv), 4), flush=True)

        net = outline.fit(x, m, epochs=EPOCHS, seed=s, after_epoch=check)
        torch.save(net.state_dict(), WORK / f"models/lungs_{s}.pt")
        report["unet_valid"].append(mean_dice(outline.predict(net, xv) > 0.5, mv))
        print("seed", s, round(time.time() - start), "s", flush=True)
    (WORK / "models/lungs.json").write_text(json.dumps(report, indent=1))


def test():
    assert "Status: approved" in (ROOT / "docs/protocol.md").read_text(encoding="utf-8"), "rules not approved"
    shape = outline.average_shape(load("train")[1])
    frozen = json.loads((ROOT / "docs/frozen.json").read_text())["models"]
    nets = []
    for s in SEEDS:
        assert hashlib.sha256((WORK / f"models/lungs_{s}.pt").read_bytes()).hexdigest() == frozen[f"lungs_{s}.pt"]
        net = outline.UNet()
        net.load_state_dict(torch.load(WORK / f"models/lungs_{s}.pt"))
        nets.append(net.cuda().eval())

    def measure(x, m):
        maps = [outline.predict(n, x) for n in nets]
        return {
            "unet": np.array([[outline.dice(a > 0.5, b) for a, b in zip(p, m)] for p in maps]),
            "expected": np.array([[outline.expected_dice(a) for a in p] for p in maps]),
            "threshold": np.array([outline.dice(outline.threshold_lungs(a), b) for a, b in zip(x, m)]),
            "template": np.array([outline.dice(shape, b) for b in m]),
            "quality": np.array([[image_quality(a)[k] for k in IMAGE_MEASURES] for a in x]),
        }

    xv, mv, _ = load("valid")
    x, m, index = load("test")
    out = {f"valid_{k}": v for k, v in measure(xv, mv).items()}
    names = ["clean"] + [f"{k}:{level}" for k in damage.IMAGE_SETTINGS["xray"] for level in range(1, 6)]
    rows = []
    for name in names:
        hurt = x
        if name != "clean":
            kind, level = name.split(":")
            hurt = np.stack([damage.damage_image(a, "xray", kind, int(level), seed=int(i)) for a, i in zip(x, index)])
        rows.append(measure(hurt, m))
        print("lungs", name, flush=True)  # no scores are printed here
    out |= {k: np.stack([r[k] for r in rows]).astype(np.float32) for k in rows[0]}
    (WORK / "predictions").mkdir(exist_ok=True)
    np.savez_compressed(WORK / "predictions/lungs.npz", conditions=np.array(names), group=index, **out)
    print("lungs saved")


if __name__ == "__main__":
    {"train": train, "test": test}[sys.argv[1]]()
