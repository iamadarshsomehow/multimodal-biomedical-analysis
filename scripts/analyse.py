"""Turn the saved predictions into results/results.json, following docs/protocol.md (runs on the laptop).

Usage: python scripts/analyse.py [FOLDER]    FOLDER holds the prediction files (default results/predictions)
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warnlight import experiment, outline, scores, store  # noqa: E402
from warnlight.data import ECG_CLASSES  # noqa: E402

NAMES = ("xray", "ct", "ultrasound", "ecg")
MAIN_K = 10


def load(folder, name):
    """Predictions with logits as numbers again, and familiarity for the chosen number of neighbours."""
    d = store.load(folder, name)
    for k in [k for k in d if k.endswith("logits") and d[k].dtype == np.int16]:
        d[k] = d[k].astype(np.float32) / 1000
    ks = d["neighbours"].tolist()
    d |= {f"familiarity_{k}": d["near"][:, i] for i, k in enumerate(ks)} | {f"valid_familiarity_{k}": d["valid_near"][i] for i, k in enumerate(ks)}
    return d | {"familiarity": d[f"familiarity_{MAIN_K}"], "valid_familiarity": d[f"valid_familiarity_{MAIN_K}"]}


def keep(d, use):
    """Only some of the test inputs."""
    d = d | {"labels": d["labels"][use], "group": d["group"][use], "logits": d["logits"][:, :, use], "quality": d["quality"][:, use]}
    return d | {k: d[k][:, :, use] for k in d if k.startswith("familiarity")}


def familiarity_check(d):
    """AUGRC of familiarity alone for other numbers of neighbours."""
    w = experiment.mix_weights(list(d["conditions"]), len(d["labels"]), 0.5).ravel()
    wrong = d["logits"].argmax(-1) != d["labels"]
    return {str(k): float(np.mean([scores.augrc(d[f"familiarity_{k}"][:, i].ravel(), wrong[:, i].ravel(), w) for i in range(wrong.shape[1])])) for k in d["neighbours"]}


def outside(d, name):
    """Clean images from another hospital: no damage, one condition."""
    near = d[f"{name}_near"]
    e = d | {"conditions": np.array(["clean"]), "logits": d[f"{name}_logits"][None], "quality": d[f"{name}_quality"][None], "labels": d[f"{name}_labels"],
             "group": np.arange(len(d[f"{name}_labels"])), "familiarity": near[list(d["neighbours"]).index(MAIN_K)][None]}
    for k in [k for k in e if k.startswith("learn")]:
        del e[k]
    return experiment.evaluate_clean(e)


def one(job):
    folder, name, leave_out = job
    d = load(folder, name)
    extra = {}
    if name == "ecg":
        f = d["logits"][list(d["conditions"]).index("clean")][:, d["labels"] == len(ECG_CLASSES)]
        extra["f_beats_called"] = dict(zip(ECG_CLASSES, np.bincount(f.argmax(-1).ravel(), minlength=3) / f[..., 0].size))
        hits = d["detector"].sum(1)
        extra["detector"] = {str(c): {"missed": h[1] / (h[0] + h[1]), "false_per_beat": h[2] / (h[0] + h[1])} for c, h in zip(d["conditions"], hits.astype(float))}
        d = keep(d, (d["labels"] < len(ECG_CLASSES)) & ~np.isin(d["group"], leave_out))
    r = experiment.evaluate(d) | extra | {"models": str(d["models"])}
    if leave_out:
        return r
    r["agreement"] = experiment.agreement(r)
    r["change"] = experiment.changes(r)
    r["one_kind"] = experiment.one_kind_at_a_time(d)
    r["families"] = experiment.families(d)
    r["sure_mistakes"] = experiment.sure_mistakes(d, r["temperature"])
    r["familiarity_by_neighbours"] = familiarity_check(d)
    right = d["classical_logits"].argmax(1)
    labels = np.load(folder / f"{name}.npz")["labels"]
    known = labels < d["logits"].shape[-1]
    r["classical"] = {"clean": float((right == labels)[known].mean()), "clean_balanced": float(np.mean([(right == labels)[labels == k].mean() for k in np.unique(labels[known])]))}
    if name == "ultrasound":
        clean = d["logits"][list(d["conditions"]).index("clean")].argmax(-1) == d["labels"]
        r["scanners"] = {str(s): {"images": int((d["device"] == s).sum()), "accuracy": float(clean[:, d["device"] == s].mean())} for s in np.unique(d["device"])}
        large = [s["accuracy"] for s in r["scanners"].values() if s["images"] > 30]
        r["scanner_range"] = {"low": min(large), "high": max(large)}
        r["outside"] = {n: outside(d, n) for n in ("busi", "breast") if f"{n}_labels" in d}
    if name == "ecg":
        clean = d["logits"][list(d["conditions"]).index("clean")].argmax(-1) == d["labels"]
        q = scores.QualityScore(d["quality_reference"])
        limit = scores.alarm_limit(q(d["quality_reference"]))
        low = q(d["quality"][list(d["conditions"]).index("clean")]) < limit
        r["patients"] = {str(p): {"beats": int((d["group"] == p).sum()), "accuracy": float(clean[:, d["group"] == p].mean()), "flagged_by_quality": float(low[d["group"] == p].mean())} for p in np.unique(d["group"])}
        flagged = [p["flagged_by_quality"] for p in r["patients"].values()]
        r["patient_range"] = {"low": min(flagged), "high": max(flagged)}
    return r


def tidy(x):
    if isinstance(x, dict):
        return {str(k): tidy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [tidy(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 8) if np.isfinite(x) else None
    return x.item() if isinstance(x, np.generic) else x


def main(folder):
    target = ROOT / "results/results.json" if folder == ROOT / "results/predictions" else folder / "results.json"
    part = target.with_suffix(".part")  # becomes results.json only when every input is done
    jobs = {n: (folder, n, ()) for n in NAMES if (folder / f"{n}.npz").exists()}
    if "ecg" in jobs:
        jobs["ecg_without_232"] = (folder, "ecg", (232,))
    results = {"lungs": outline.evaluate(dict(np.load(folder / "lungs.npz")))} if (folder / "lungs.npz").exists() else {}
    with ProcessPoolExecutor(3) as pool:
        for n, r in zip(jobs, pool.map(one, jobs.values())):
            results[n] = r
            part.write_text(json.dumps(tidy(results), indent=1), encoding="utf-8", newline="\n")  # saved as soon as it is ready
            print(f"{n:16} accuracy clean {r['accuracy']['clean']:.3f} damaged {r['accuracy']['damaged']:.3f} | AUGRC x1000 calibrated {1e3 * r['scores']['calibrated']['augrc']:.1f}")
            for k, m in r["main"].items():
                print(f"    {k:9} {1e3 * m['difference']:+7.2f} [{1e3 * m['low']:+.2f}, {1e3 * m['high']:+.2f}] {m['relative']:+.0%} {m['verdict']}", flush=True)
    part.replace(target)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "results/predictions")
