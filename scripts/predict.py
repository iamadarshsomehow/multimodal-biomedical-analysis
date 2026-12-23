"""Run the final AIs on the clean and damaged test set and save every score (runs on Colab).

Usage: python scripts/predict.py NAME MODELS     NAME is xray, ct, ultrasound or ecg; MODELS is the
model file name without the seed, such as ecg or ecgplus. Refuses to run until docs/protocol.md is approved.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warnlight import damage, ecg, models  # noqa: E402
from warnlight.data import ECG_CLASSES, load_part  # noqa: E402
from warnlight.quality import IMAGE_MEASURES, image_quality  # noqa: E402

WORK = Path("/content/work")
SEEDS = range(5)
CT_SAMPLE, CT_SEED = 2000, 2026


def measure(x):
    q = image_quality(x)
    return [q[k] for k in IMAGE_MEASURES]


def hurt_and_measure(job, name, kind, level):
    index, image = job
    out = damage.damage_image(image, name, kind, level, seed=index)
    return out, measure(out)


def store(logits):
    """Thousandths as 16-bit integers: small files and exact repeats."""
    assert np.abs(logits).max() < 32, np.abs(logits).max()
    return np.rint(logits * 1000).astype(np.int16)


def image_conditions(name):
    x, y, patient = load_part(WORK, name, "test")
    index = np.arange(len(x))
    if name == "ct":
        index = np.sort(np.random.default_rng(CT_SEED).choice(len(x), CT_SAMPLE, replace=False))
        x, y = x[index], y[index]
    group = index if patient is None else patient
    yield "labels", y.astype(np.int64), group.astype(np.int64)
    with ProcessPoolExecutor(2) as pool:
        yield "clean", x, np.array(list(pool.map(measure, x, chunksize=64)))
        for kind in damage.IMAGE_SETTINGS[name]:
            for level in range(1, 6):
                work = partial(hurt_and_measure, name=name, kind=kind, level=level)
                out, q = zip(*pool.map(work, zip(index.tolist(), x), chunksize=32))
                yield f"{kind}:{level}", np.stack(out), np.array(q)


def ecg_conditions():
    z = np.load(WORK / "ecg.npz")
    names = (*ECG_CLASSES, "F")  # F beats are saved to see how they are labelled, then left out
    keep = {r: np.isin(z[f"group_{r}"], names) for r in ecg.TEST}
    label = np.concatenate([[names.index(g) for g in z[f"group_{r}"][keep[r]]] for r in ecg.TEST])
    yield "labels", label.astype(np.int64), np.repeat(ecg.TEST, [keep[r].sum() for r in ecg.TEST]).astype(np.int64)
    noises = {k: z[f"noise_{k}"].astype(float) for k in ecg.RECORDED_NOISE}
    signals = {r: z[f"sig_{r}"].astype(float) for r in ecg.TEST}
    beats = {r: z[f"beat_{r}"] for r in ecg.TEST}
    for kind, level in [("clean", 0)] + [(k, s) for k in ecg.ECG_KINDS for s in range(1, 6)]:
        xs, qs = [], []
        for r in ecg.TEST:
            sig = signals[r] if kind == "clean" else ecg.damage_ecg(signals[r], beats[r], kind, level, noises, seed=r)
            xs.append(ecg.beat_windows(ecg.filter_ecg(sig), beats[r][keep[r]]))
            qs.append(ecg.ecg_quality(sig, beats[r][keep[r]]))
        yield "clean" if kind == "clean" else f"{kind}:{level}", np.concatenate(xs), np.concatenate(qs)


def valid_quality(name):
    if name != "ecg":
        return np.array([measure(i) for i in load_part(WORK, name, "valid")[0]])
    z = np.load(WORK / "ecg.npz")
    return np.concatenate([
        ecg.ecg_quality(z[f"sig_{r}"].astype(float), z[f"beat_{r}"][np.isin(z[f"group_{r}"], ECG_CLASSES)]) for r in ecg.VALID
    ])


def main(name, tag):
    assert "Status: approved" in (ROOT / "docs/protocol.md").read_text(encoding="utf-8"), "rules not approved"
    start, kind = time.time(), "ecg" if name == "ecg" else "image"
    nets = []
    for s in SEEDS:
        state = torch.load(WORK / f"models/{tag}_{s}.pt")
        net = models.build(kind, {"xray": 2, "ct": 11, "ultrasound": 2, "ecg": 3}[name], pretrained=False)
        net.load_state_dict(state)
        nets.append(net.cuda().eval())
    saved = [np.load(WORK / f"models/{tag}_{s}_valid.npz") for s in SEEDS]
    out = {"valid_logits": store(np.stack([v["logits"] for v in saved])), "valid_labels": saved[0]["labels"], "valid_quality": valid_quality(name).astype(np.float32)}
    names, logits, quality = [], [], []
    for condition, x, q in ecg_conditions() if name == "ecg" else image_conditions(name):
        if condition == "labels":
            out["labels"], out["group"] = x, q
            continue
        names.append(condition)
        logits.append(store(np.stack([models.predict(n, x, batch=512) for n in nets])))
        quality.append(q.astype(np.float32))
        print(name, condition, round(time.time() - start), "s", flush=True)  # no accuracy is printed here
    (WORK / "predictions").mkdir(exist_ok=True)
    np.savez_compressed(WORK / f"predictions/{name}.npz", conditions=np.array(names), logits=np.stack(logits), quality=np.stack(quality), models=tag, **out)
    print(name, "saved", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
