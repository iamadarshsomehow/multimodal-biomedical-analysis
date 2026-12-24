"""Run the final AIs on clean and damaged inputs and save every score (runs on Colab).

Usage: python scripts/predict.py NAME [PART]
NAME is xray, ct, ultrasound or ecg. PART is test (default), or valid for a rehearsal that leaves the test
set closed. Every finished step is kept in predictions/parts, so a stopped run continues where it was. Steps made
with other models or data are not reused. Refuses to run until docs/protocol.md is approved and unless every model
and prepared data file matches docs/frozen.json.
"""
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warnlight import classical, damage, ecg, models, neighbours  # noqa: E402
from warnlight.data import ECG_CLASSES, load_part  # noqa: E402
from warnlight.quality import IMAGE_MEASURES, image_quality  # noqa: E402

WORK = Path("/content/work")
SEEDS = range(5)
SEED = 2026  # every random choice of a subset
MOST = {"test": 2000, "learn": 1000}  # CT images used
REFERENCE, BANK, BEATS = 5000, 20000, 300  # clean inputs for normal quality, training examples, beats per patient
NEIGHBOURS = (1, 10, 50)
CLASSES = {"xray": 2, "ct": 11, "ultrasound": 2, "ecg": 3}


def some(count, most):
    return np.sort(np.random.default_rng(SEED).choice(count, most, replace=False)) if count > most else np.arange(count)


def measure(x):
    q = image_quality(x)
    return [q[k] for k in IMAGE_MEASURES]


def hurt_and_measure(job, name, kind, level):
    index, image = job
    out = image if kind == "clean" else damage.damage_image(image, name, kind, level, seed=index)
    return out, measure(out)


def image_step(pool, name, x, index, kind, level):
    out, q = zip(*pool.map(partial(hurt_and_measure, name=name, kind=kind, level=level), zip(index.tolist(), x), chunksize=32))
    return np.stack(out), np.array(q), None


@lru_cache(1)
def heart():
    z = np.load(WORK / "ecg.npz")
    return {k: z[k] for k in z.files}, {k: z[f"noise_{k}"].astype(float) for k in ecg.RECORDED_NOISE}


def ecg_record(job, kind, level):
    """Beat windows, quality, and how many beats an automatic detector finds on the same signal."""
    r, rows = job
    z, noises = heart()
    sig, beats = z[f"sig_{r}"].astype(float), z[f"beat_{r}"]
    if kind != "clean":
        sig = ecg.damage_ecg(sig, beats, kind, level, noises, seed=r)
    hits = ecg.match_beats(beats, ecg.detect_beats(sig))
    return ecg.beat_windows(ecg.filter_ecg(sig), beats[rows]), ecg.ecg_quality(sig, beats[rows]), [hits[k] for k in ("found", "missed", "false")]


def ecg_step(pool, rows, kind, level):
    x, q, hits = zip(*pool.map(partial(ecg_record, kind=kind, level=level), rows.items()))
    return np.concatenate(x), np.concatenate(q), np.array(hits)


def beat_rows(records, names, most=None):
    """Which beats of each record are used, with their class numbers. F is number 3 where it is asked for."""
    z, _ = heart()
    rows = {r: np.nonzero(np.isin(z[f"group_{r}"], names))[0] for r in records}
    if most:
        rows = {r: v[ecg.spread_out(len(v), most)] for r, v in rows.items()}
    label = np.concatenate([[names.index(g) for g in z[f"group_{r}"][v]] for r, v in rows.items()])
    return rows, label.astype(np.int64), np.repeat(list(rows), [len(v) for v in rows.values()]).astype(np.int64)


def check_files(name, tag):
    """Stop if a model or prepared data file is not the frozen one. Returns a short code for this set of files."""
    frozen = json.loads((ROOT / "docs/frozen.json").read_text())
    data = [f"{name}.npz"] + [f"extra_{name}.npz"] * (tag.endswith("plus") or name == "ultrasound") + ["outside_breast.npz"] * (name == "ultrasound")
    want = {f"models/{tag}_{s}.pt": frozen["models"][f"{tag}_{s}.pt"] for s in SEEDS} | {f: frozen["prepared_data"].get(f) for f in data}
    found = []
    for path, checksum in want.items():
        with open(WORK / path, "rb") as f:
            found.append(hashlib.file_digest(f, "sha256").hexdigest())
        if checksum is None:
            print(path, "has no recorded checksum:", found[-1], flush=True)
        elif found[-1] != checksum:
            sys.exit(f"{path} is not the file listed in docs/frozen.json")
    return hashlib.sha256("".join(found).encode()).hexdigest()[:12]


def load_nets(name, tag):
    nets = []
    for s in SEEDS:
        path = WORK / f"models/{tag}_{s}.pt"
        net = models.build("ecg" if name == "ecg" else "image", CLASSES[name], pretrained=False)
        net.load_state_dict(torch.load(path))
        nets.append(net.cuda().eval())
    return nets


def main(name, part="test"):
    if part == "test":
        assert "Status: approved" in (ROOT / "docs/protocol.md").read_text(encoding="utf-8"), "rules not approved"
    tag = json.loads((ROOT / "docs/frozen.json").read_text())["chosen"][name]
    start, folder = time.time(), WORK / ("predictions" if part == "test" else "rehearsal")
    parts = folder / "parts" / check_files(name, tag)
    parts.mkdir(parents=True, exist_ok=True)
    nets = load_nets(name, tag)
    is_ecg = name == "ecg"
    clean_only = [("clean", 0)]
    steps = clean_only + [(k, s) for k in (ecg.ECG_KINDS if is_ecg else damage.IMAGE_SETTINGS[name]) for s in range(1, 6)]
    pool = ProcessPoolExecutor(2)

    x, _, _ = load_part(WORK, name, "train", extra=tag.endswith("plus"))
    x = x[some(len(x), BANK)]
    banks = [neighbours.predict_with_features(n, x)[1] for n in nets]

    def score(x):
        logits, near = [], []
        for net, bank in zip(nets, banks):
            z, f = neighbours.predict_with_features(net, x)
            logits.append(z)
            near.append([neighbours.familiarity(f, bank, k) for k in NEIGHBOURS])
        logits = np.stack(logits)
        assert np.abs(logits).max() < 32, np.abs(logits).max()
        return {"logits": np.rint(logits * 1000).astype(np.int16), "near": np.array(near, np.float32).transpose(1, 0, 2)}

    def run(label, wanted, make):
        rows = []
        for kind, level in wanted:
            path = parts / f"{name}_{label}_{kind}_{level}.npz"
            if not path.exists():
                x, q, hits = make(kind, level)
                extra = {} if hits is None else {"detector": hits}
                np.savez(path.with_suffix(".tmp.npz"), quality=q.astype(np.float32), **score(x), **extra)
                path.with_suffix(".tmp.npz").rename(path)
                print(name, label, kind, level, round(time.time() - start), "s", flush=True)  # no accuracy is printed
            rows.append(dict(np.load(path)))
        return {k: np.stack([r[k] for r in rows]) for k in rows[0]}

    def inputs(part, use):
        """Labels, groups and a maker of damaged versions for one part of the data."""
        if is_ecg:
            rows, y, group = beat_rows(getattr(ecg, part.upper()), ECG_CLASSES + (("F",) if use == "test" else ()), 1000 if use == "learn" else None)
            return y, group, lambda kind, level: ecg_step(pool, rows, kind, level)
        x, y, patient = load_part(WORK, name, part)
        index = some(len(x), MOST[use]) if name == "ct" and use in MOST else np.arange(len(x))
        x, y, group = x[index], y[index].astype(np.int64), index if patient is None else patient[index]
        return y, group, lambda kind, level: image_step(pool, name, x, index, kind, level)

    out = {"conditions": np.array(["clean" if k == "clean" else f"{k}:{s}" for k, s in steps]), "models": tag, "neighbours": np.array(NEIGHBOURS)}
    out["valid_labels"], _, make = inputs("valid", "limits")
    got = run("valid", clean_only, make)
    out |= {"valid_logits": got["logits"][0], "valid_quality": got["quality"][0], "valid_near": got["near"][0]}
    out["learn_labels"], _, make = inputs("valid", "learn")
    got = run("learn", steps, make)
    out |= {"learn_logits": got["logits"], "learn_quality": got["quality"]}

    if is_ecg:  # normal quality: the same number of clean beats from each of the 21 patients not in the test set
        rows, _, _ = beat_rows(ecg.TRAIN + ecg.VALID, ECG_CLASSES, BEATS)
        out["quality_reference"] = ecg_step(pool, rows, "clean", 0)[1].astype(np.float32)
    else:
        x = np.concatenate([load_part(WORK, name, p)[0] for p in ("train", "valid")])
        out["quality_reference"] = np.array(list(pool.map(measure, x[some(len(x), REFERENCE)], chunksize=64)), np.float32)

    out["labels"], out["group"], make = inputs(part, "test")
    got = run("test", steps, make)
    out |= {k: got[k] for k in got}
    simple = joblib.load(WORK / f"models/{name}_classical.joblib")
    out["classical_logits"] = classical.predict(simple, make("clean", 0)[0]).astype(np.float32)

    if name == "ultrasound":
        import pandas as pd

        rows = np.load(WORK / "ultrasound.npz")["part"] == part
        out["device"] = pd.read_csv("/content/data/BUSBRA/BUSBRA/bus_data.csv")["Device"].to_numpy(str)[rows]
        for other in ("busi", "breast"):
            z = np.load(WORK / {"busi": "extra_ultrasound.npz", "breast": "outside_breast.npz"}[other])
            if part == "test":
                got = run(other, clean_only, lambda kind, level: image_step(pool, name, z["x"], np.arange(len(z["x"])), kind, level))
                out |= {f"{other}_{k}": got[k][0] for k in got} | {f"{other}_labels": z["y"]}
    np.savez_compressed(folder / f"{name}.npz", **out)
    print(name, "saved", round(time.time() - start), "s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
