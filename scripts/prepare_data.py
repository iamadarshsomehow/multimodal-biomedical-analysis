"""Turn the downloads into model-ready arrays and audit them (runs on Colab).

Usage: python scripts/prepare_data.py PART     PART is xray, ultrasound, ecg, lungs or ct
Writes WORK/PART.npz and WORK/PART.json, and says whether PART.npz equals the file used in the study (on
Windows it never does: zip files record the system). Test images are used here only for counting and for
the copy search; no model or limit is chosen from them.
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warnlight import ecg  # noqa: E402
from warnlight.data import drop_copies, find_copies, split_patients  # noqa: E402

DATA, WORK = Path("/content/data"), Path("/content/work")
PARTS = ("train", "valid", "test")
SPLIT_SEED = 2026


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def counts(y):
    return {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}


def copy_report(images, labels, part):
    """Exact and near copies within and between parts, with the number whose labels disagree."""
    out = {}
    for a, b in (("train", "train"), ("valid", "valid"), ("test", "test"), ("train", "valid"), ("train", "test"), ("valid", "test")):
        ia, ib = np.nonzero(part == a)[0], np.nonzero(part == b)[0]
        pairs = find_copies(images[ia]) if a == b else find_copies(images[ia], images[ib])
        pairs = [(int(ia[i]), int(ib[j]), round(s, 5)) for i, j, s in pairs]
        out[f"{a}-{b}"] = {
            "near": len(pairs),
            "exact": sum(bool((images[i] == images[j]).all()) for i, j, _ in pairs),
            "labels_disagree": sum(bool(labels[i] != labels[j]) for i, j, _ in pairs),
            "second_part_images": len({j for _, j, _ in pairs}),
            "top_pairs": sorted(pairs, key=lambda p: -p[2])[:20],
        }
    return out


def medmnist(name, source):
    z = np.load(DATA / source)
    images = np.concatenate([z[f"{p}_images"] for p in ("train", "val", "test")])
    labels = np.concatenate([z[f"{p}_labels"][:, 0] for p in ("train", "val", "test")]).astype(np.int64)
    part = np.repeat(PARTS, [len(z[f"{p}_labels"]) for p in ("train", "val", "test")])
    report = {"source": source, "sha256": sha256(DATA / source)}
    if name == "ct":
        # Slices from one scan look alike, so only copies between parts matter; a scan-level split
        # should give none. Every 4th training image keeps the search short.
        tr, te = np.nonzero(part == "train")[0][::4], np.nonzero(part == "test")[0]
        pairs = find_copies(images[tr], images[te], threshold=0.995)
        report["copies"] = {"train(every 4th)-test": {"near": len(pairs), "exact": sum(bool((images[tr[i]] == images[te[j]]).all()) for i, j, _ in pairs)}}
    else:
        report["copies"] = copy_report(images, labels, part)
        part = drop_copies(images, part)
        report["removed_copies"] = int((part == "copy").sum())
    return images, labels, part, None, report


def ultrasound():
    import pandas as pd

    folder = DATA / "BUSBRA/BUSBRA"
    t = pd.read_csv(folder / "bus_data.csv")
    images = np.stack([
        cv2.resize(cv2.imread(str(folder / "Images" / f"{i}.png"), cv2.IMREAD_GRAYSCALE), (224, 224), interpolation=cv2.INTER_AREA)
        for i in t["ID"]
    ])
    labels = (t["Pathology"] == "malignant").to_numpy(np.int64)
    patient = t["Case"].to_numpy(np.int64)
    part = split_patients(patient, labels, seed=SPLIT_SEED)
    report = {"source": "BUSBRA.zip", "sha256": sha256(DATA / "BUSBRA.zip"), "patients": {p: len(np.unique(patient[part == p])) for p in PARTS}}
    report["patients_in_two_parts"] = int(sum(len(set(part[patient == p])) > 1 for p in np.unique(patient)))
    report["patients_with_both_labels"] = int(sum(len(set(labels[patient == p])) > 1 for p in np.unique(patient)))
    report["copies"] = copy_report(images, labels, part)
    report["copies_between_patients"] = sum(
        patient[i] != patient[j] for i, j, _ in find_copies(images)
    )
    return images, labels, part, patient, report


def ecg_records():
    import wfdb

    root = next((DATA / "mitdb").glob("*"))
    noise_root = next((DATA / "nstdb").glob("*"))
    arrays, report = {}, {"source": ["mitdb.zip", "nstdb.zip"], "sha256": [sha256(DATA / "mitdb.zip"), sha256(DATA / "nstdb.zip")], "records": {}}
    for part, records in (("train", ecg.TRAIN), ("valid", ecg.VALID), ("test", ecg.TEST)):
        total = Counter()
        for r in records:
            signal = wfdb.read_record(root / str(r), layout="uniform", channel_names=["MLII"])
            marks = wfdb.read_annotations(root / f"{r}.atr")
            groups = [ecg.beat_group(s) for s in marks.symbol]
            keep = np.array([g is not None for g in groups])
            values = np.asarray(signal.signals.values)[:, 0]
            assert len(values) == 650000 and np.isfinite(values).all(), r
            arrays[f"sig_{r}"] = values.astype(np.float32)
            arrays[f"beat_{r}"] = np.asarray(marks.sample)[keep].astype(np.int64)
            arrays[f"group_{r}"] = np.array([g for g in groups if g])
            total.update(g for g in groups if g)
            report["records"][str(r)] = {"part": part, **counts(arrays[f"group_{r}"])}
        report[part] = dict(total)
    for kind, name in ecg.RECORDED_NOISE.items():
        noise = wfdb.read_record(noise_root / name, layout="uniform", channels=[0])
        arrays[f"noise_{kind}"] = np.asarray(noise.signals.values)[:, 0].astype(np.float32)
        assert len(arrays[f"noise_{kind}"]) == 650000
    return arrays, report


def lungs():
    size = 256
    folder = DATA / "montgomery"
    names = sorted(p.name for p in (folder / "CXR_png").glob("*.png"))
    images, masks, area = [], [], []
    for n in names:
        x = cv2.imread(str(folder / "CXR_png" / n), cv2.IMREAD_GRAYSCALE)
        m = sum((cv2.imread(str(folder / "ManualMask" / side / n), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8) for side in ("leftMask", "rightMask"))
        assert x.shape == m.shape, n
        side = max(x.shape)  # pad to a square with black so lungs keep their shape
        square = [np.zeros((side, side), np.uint8) for _ in range(2)]
        top, left = (side - x.shape[0]) // 2, (side - x.shape[1]) // 2
        for s, source in zip(square, (x, (m > 0).astype(np.uint8) * 255)):
            s[top : top + x.shape[0], left : left + x.shape[1]] = source
        images.append(cv2.resize(square[0], (size, size), interpolation=cv2.INTER_AREA))
        masks.append((cv2.resize(square[1], (size, size), interpolation=cv2.INTER_AREA) >= 128).astype(np.uint8))
        area.append(float(masks[-1].mean()))
    labels = np.array([int(n[-5]) for n in names])  # 1 means tuberculosis
    part = split_patients(np.arange(len(names)), labels, seed=SPLIT_SEED)
    images = np.stack(images)
    report = {"images": len(names), "mask_area_min_max": [min(area), max(area)], "copies": copy_report(images, labels, part)}
    return images, np.stack(masks), labels, part, np.array(names), report


def main(name):
    WORK.mkdir(exist_ok=True)
    if name == "ecg":
        arrays, report = ecg_records()
        np.savez(WORK / "ecg.npz", **arrays)
    elif name == "lungs":
        images, masks, labels, part, names, report = lungs()
        report.update({p: counts(labels[part == p]) for p in PARTS})
        np.savez(WORK / "lungs.npz", images=images, masks=masks, labels=labels, part=part, names=names)
    else:
        images, labels, part, patient, report = ultrasound() if name == "ultrasound" else medmnist(name, {"xray": "pneumoniamnist_224.npz", "ct": "organamnist_224.npz"}[name])
        report.update({p: counts(labels[part == p]) for p in PARTS})
        extra = {} if patient is None else {"patient": patient}
        np.savez(WORK / f"{name}.npz", images=images, labels=labels, part=part, **extra)
    (WORK / f"{name}.json").write_text(json.dumps(report, indent=1, default=int), encoding="utf-8")
    frozen = json.loads((ROOT / "docs/frozen.json").read_text())["prepared_data"]
    same = sha256(WORK / f"{name}.npz") == frozen[f"{name}.npz"]
    print(name, "done:", "same file as in the study" if same else "NOT the file listed in docs/frozen.json")


if __name__ == "__main__":
    main(sys.argv[1])
