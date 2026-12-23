"""Fit the classical comparison on clean training data (runs on Colab). Usage: train_classical.py NAME"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from warnlight import classical  # noqa: E402
from warnlight.data import load_part  # noqa: E402

name, work, start = sys.argv[1], Path("/content/work"), time.time()
x, y, _ = load_part(work, name, "train")
if len(x) > 10000:  # a fixed random 10,000 keeps this short; it is only a comparison
    pick = np.sort(np.random.default_rng(0).choice(len(x), 10000, replace=False))
    x, y = x[pick], y[pick]
model = classical.fit(x, y)
xv, yv, _ = load_part(work, name, "valid")
p = classical.predict(model, xv)
out = work / "models"
out.mkdir(exist_ok=True)
joblib.dump(model, out / f"{name}_classical.joblib")
np.savez(out / f"{name}_classical_valid.npz", logits=p, labels=yv)
row = {"train_size": len(x), "valid_acc": float((p.argmax(1) == yv).mean()), "valid_balanced": float(balanced_accuracy_score(yv, p.argmax(1))), "seconds": time.time() - start}
(out / f"{name}_classical.json").write_text(json.dumps(row))
print(name, row)
