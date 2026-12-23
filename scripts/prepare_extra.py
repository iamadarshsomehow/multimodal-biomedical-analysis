"""Prepare outside training data (runs on Colab). Usage: python scripts/prepare_extra.py ultrasound|ecg

ultrasound  Curated BUSI, Zenodo 19047974, CC BY 4.0
ecg         MIT-BIH Supraventricular Arrhythmia Database and St Petersburg INCART, PhysioNet, ODC-By
None of it is used for validation or testing.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from warnlight import ecg  # noqa: E402
from warnlight.data import ECG_CLASSES, find_copies  # noqa: E402

DATA, WORK = Path("/content/data"), Path("/content/work")
MOST_NORMAL = 500  # N beats kept per recording; every S and V beat is kept


def ultrasound():
    files = sorted((DATA / "busi/Curated BUSI/images").glob("*.png"))
    files = [f for f in files if f.name.startswith(("benign", "malignant"))]
    x = np.stack([cv2.resize(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), (224, 224), interpolation=cv2.INTER_AREA) for f in files])
    y = np.array([int(f.name.startswith("malignant")) for f in files])
    old = np.load(WORK / "ultrasound.npz")
    report = {f"copies_with_{p}": len(find_copies(x, old["images"][old["part"] == p])) for p in ("train", "valid", "test")}
    report["copies_inside"] = len(find_copies(x))
    return x, y, report


def heart():
    import wfdb

    xs, ys, report = [], [], {}
    for name, rate, lead in (("svdb", 128, "ECG1"), ("incartdb", 257, "II")):
        heads = sorted((DATA / name).glob("*.hea"))
        for i, h in enumerate(heads):
            stem = h.with_suffix("")
            sig = np.asarray(wfdb.read_record(stem, layout="uniform", channel_names=[lead]).signals.values)[:, 0]
            marks = wfdb.read_annotations(f"{stem}.atr")
            group = np.array([ecg.beat_group(s) or "" for s in marks.symbol])
            keep = ecg.thin_out(group, MOST_NORMAL, seed=i)
            sig, beats = ecg.change_rate(np.nan_to_num(sig, nan=float(np.nanmedian(sig))), np.asarray(marks.sample)[keep], rate)
            xs.append(ecg.beat_windows(ecg.filter_ecg(sig), beats))
            ys.append(np.array([ECG_CLASSES.index(g) for g in group[keep]], dtype=np.int64))
        report[name] = {"recordings": len(heads)}
    return np.concatenate(xs), np.concatenate(ys), report


name = sys.argv[1]
x, y, report = ultrasound() if name == "ultrasound" else heart()
report.update({"added": len(y), "by_class": np.bincount(y).tolist()})
np.savez(WORK / f"extra_{name}.npz", x=x, y=y)
(WORK / f"extra_{name}.json").write_text(json.dumps(report, indent=1))
print(name, report)
