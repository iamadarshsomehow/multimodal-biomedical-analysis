"""Train one AI on clean training data and save it with its validation scores (runs on Colab).

Usage: python scripts/train.py NAME SEED [--pilot]     NAME is xray, ct, ultrasound or ecg
The test set is never opened here. Seeds 0-4 are the final models; the pilot uses seed 99.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from warnlight import models  # noqa: E402
from warnlight.data import load_part  # noqa: E402

WORK = Path("/content/work")
SETTINGS = {
    "xray": dict(kind="image", classes=2, epochs=6, lr=2e-4, batch=64),
    "ct": dict(kind="image", classes=11, epochs=4, lr=3e-4, batch=128),
    "ultrasound": dict(kind="image", classes=2, epochs=7, lr=2e-4, batch=32, flip=True),  # the pilot overfitted after pass 7
    "ecg": dict(kind="ecg", classes=3, epochs=12, lr=2e-3, batch=256, weighted=True),
}


def main(name, seed, pilot):
    s = SETTINGS[name]
    x, y, _ = load_part(WORK, name, "train")
    xv, yv, _ = load_part(WORK, name, "valid")
    curve, start = [], time.time()

    def check(epoch, net):
        row = {"epoch": epoch + 1, "seconds": round(time.time() - start, 1)}
        for part, a, b in (("train", x[:: max(1, len(x) // 2000)], y[:: max(1, len(x) // 2000)]), ("valid", xv, yv)):
            p = models.predict(net, a)
            row[f"{part}_loss"] = round(torch.nn.functional.cross_entropy(torch.tensor(p), torch.tensor(b)).item(), 4)
            row[f"{part}_acc"] = round(float((p.argmax(1) == b).mean()), 4)
            row[f"{part}_balanced"] = round(float(balanced_accuracy_score(b, p.argmax(1))), 4)
        curve.append(row)
        print(name, seed, row, flush=True)

    net = models.fit(x=x, y=y, seed=seed, after_epoch=check, **s)
    tag = f"{name}_pilot" if pilot else f"{name}_{seed}"
    out = WORK / "models"
    out.mkdir(exist_ok=True)
    torch.save(net.state_dict(), out / f"{tag}.pt")
    np.savez(out / f"{tag}_valid.npz", logits=models.predict(net, xv), labels=yv)
    (out / f"{tag}.json").write_text(json.dumps({"settings": s, "seed": seed, "train_size": len(x), "valid_size": len(xv), "seconds": time.time() - start, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "curve": curve}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), "--pilot" in sys.argv)
