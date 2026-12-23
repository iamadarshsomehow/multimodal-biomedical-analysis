"""Turn the saved predictions into results/results.json, following docs/protocol.md (runs on the laptop)."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warnlight.data import ECG_CLASSES  # noqa: E402
from warnlight.experiment import evaluate  # noqa: E402

NAMES = ("xray", "ct", "ultrasound", "ecg")


def load(name, leave_out=()):
    z = np.load(ROOT / f"results/predictions/{name}.npz")
    d = {k: z[k] for k in z.files}
    for k in ("logits", "valid_logits"):
        d[k] = d[k].astype(np.float32) / 1000
    use = (d["labels"] < len(ECG_CLASSES) if name == "ecg" else np.ones(len(d["labels"]), bool)) & ~np.isin(d["group"], leave_out)
    f_beats = d["logits"][list(d["conditions"]).index("clean")][:, d["labels"] == len(ECG_CLASSES)] if name == "ecg" else None
    d |= {"labels": d["labels"][use], "group": d["group"][use], "logits": d["logits"][:, :, use], "quality": d["quality"][:, use]}
    return d, f_beats


def one(job):
    name, leave_out = job
    d, f_beats = load(name, leave_out)
    r = evaluate(d)
    r["models"] = str(d["models"])
    if f_beats is not None:
        r["f_beats_called"] = dict(zip(ECG_CLASSES, np.bincount(f_beats.argmax(-1).ravel(), minlength=3) / f_beats[..., 0].size))
    return r


def tidy(x):
    if isinstance(x, dict):
        return {k: tidy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [tidy(v) for v in x]
    return round(float(x), 8) if isinstance(x, (float, np.floating)) else x


if __name__ == "__main__":
    jobs = {n: (n, ()) for n in NAMES} | {"ecg_without_232": ("ecg", (232,))}
    with ProcessPoolExecutor(3) as pool:
        results = dict(zip(jobs, pool.map(one, jobs.values())))
    (ROOT / "results/results.json").write_text(json.dumps(tidy(results), indent=1), encoding="utf-8", newline="\n")
    for n, r in results.items():
        m = r["main"]
        print(f"{n:16} accuracy clean {r['accuracy']['clean']:.3f} damaged {r['accuracy']['damaged']:.3f} | AUGRC x1000 calibrated {1e3 * r['scores']['calibrated']['augrc']:.1f} combined {1e3 * r['scores']['combined']['augrc']:.1f} | difference {1e3 * m['difference']:+.2f} [{1e3 * m['low']:+.2f}, {1e3 * m['high']:+.2f}] {m['verdict']}")
