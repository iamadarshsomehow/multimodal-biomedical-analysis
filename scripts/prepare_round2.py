"""Round two: download one new dataset and turn it into arrays (runs on Colab).

Usage: python scripts/prepare_round2.py NAME     NAME is ecg, ultrasound, xray or ct (or fetch, to download only)
Writes round2/NAME.npz (training and validation), round2/NAME_test.npz (closed until docs/calls.json exists) and
round2/NAME.json (counts and checksums). Rules: docs/protocol_2.md, details: docs/protocol_2_log.md.
"""
import ast
import gzip
import hashlib
import io
import json
import os
import shutil
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from warnlight import ecg, ecg12  # noqa: E402
from warnlight.data import split_patients  # noqa: E402
from warnlight.quality import IMAGE_MEASURES, image_quality  # noqa: E402

DATA, OUT = Path("/content/data2"), Path("/content/work/round2")
SEED, SIZE = 2026, 224
MOST = {"valid": 1000, "test": 2000}  # pictures
REFERENCE = 5000  # clean inputs that define normal quality
FIGSHARE, ZENODO = "https://ndownloader.figshare.com/files/", "https://zenodo.org/api/records/"
FILES = {  # name: address, published MD5
    "wrist.csv": (FIGSHARE + "35026432", "f2e996300443654faa62983b7ef1b4c1"),
    "wrist1.zip": (FIGSHARE + "34268828", "964fae38f2f2b6657463922838ddec0e"),
    "wrist2.zip": (FIGSHARE + "34268849", "4c0e859f24166584bbb34800040d9b71"),
    "wrist3.zip": (FIGSHARE + "34268864", "9c61c1acc2930d414d1e8141e265b01e"),
    "wrist4.zip": (FIGSHARE + "34268891", "d35abc668fcec0b5805048760fe448de"),
    "fetal.zip": (ZENODO + "3904280/files/FETAL_PLANES_ZENODO.zip/content", "2a5fcc2cefb789bcc0f6c1f73e0ea43f"),
    "ptbxl.zip": ("https://physionet.org/content/ptb-xl/get-zip/1.0.3/", None),
    **{f"nstdb_{r}.{end}": (f"https://physionet.org/files/nstdb/1.0.0/{r}.{end}", None) for r in ecg.RECORDED_NOISE.values() for end in ("hea", "dat")},
    "ct.zip": (ZENODO + "10047292/files/Totalsegmentator_dataset_v201.zip/content", None),  # MD5 is read from Zenodo
}
PLANES = ("Fetal abdomen", "Fetal brain", "Fetal femur", "Fetal thorax", "Maternal cervix", "Other")
LUNG = {"left": ("upper", "lower"), "right": ("upper", "middle", "lower")}
ORGANS = {  # class name: mask files
    "bladder": ["urinary_bladder"], "femur left": ["femur_left"], "femur right": ["femur_right"], "heart": ["heart"],
    "kidney left": ["kidney_left"], "kidney right": ["kidney_right"], "liver": ["liver"],
    **{f"lung {s}": [f"lung_{lobe}_lobe_{s}" for lobe in lobes] for s, lobes in LUNG.items()},
    "pancreas": ["pancreas"], "spleen": ["spleen"],
}


def checksum(path, kind="md5"):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, kind).hexdigest()


def fetch(name, piece=1 << 28):
    """Download in pieces, several at once, and compare with the published MD5 where there is one."""
    url, md5 = FILES[name]
    path = DATA / name
    if path.exists():
        return path
    if name == "ct.zip":
        md5 = requests.get(ZENODO + "10047292", timeout=60).json()["files"][0]["checksum"].removeprefix("md5:")
    DATA.mkdir(exist_ok=True)
    with requests.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=60) as r:
        size = int(r.headers["Content-Range"].split("/")[1]) if r.status_code == 206 else None
    part = path.with_name(name + ".part")
    part.touch()

    def get(start):
        end = min(start + piece, size) - 1 if size else None
        for i in range(6):
            try:
                with requests.get(url, headers={"Range": f"bytes={start}-{end}"} if size else {}, stream=True, timeout=60) as r, open(part, "r+b") as f:
                    r.raise_for_status()
                    f.seek(start)
                    got = sum(f.write(block) for block in r.iter_content(1 << 20))
                assert size is None or got == end - start + 1
                return
            except (requests.RequestException, OSError, AssertionError) as error:
                last = error
                time.sleep(5 * (i + 1))
        raise RuntimeError(f"{name} at {start}: {last}")

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(get, range(0, size, piece) if size else [0]))
    assert md5 is None or checksum(part) == md5, f"{name}: wrong checksum"
    part.rename(path)
    print(name, path.stat().st_size, "bytes", flush=True)
    return path


@lru_cache
def _zip(path, process):
    return zipfile.ZipFile(path)


def zipped(name):
    """An open archive. Every process opens its own, because a shared one mixes up reading positions."""
    return _zip(DATA / name, os.getpid())


def grey(x):
    return cv2.resize(x, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def some(rows, most):
    """At most this many random rows, in their old order."""
    return np.sort(np.random.default_rng(SEED).choice(rows, most, replace=False)) if len(rows) > most else rows


def measure(x):
    q = image_quality(x)
    return [q[k] for k in IMAGE_MEASURES]


def wrist_picture(job):
    name, member = job
    x = cv2.imdecode(np.frombuffer(zipped(name).read(member), np.uint8), cv2.IMREAD_UNCHANGED)
    assert x.dtype == np.uint16 and x.ndim == 2, member
    return grey(np.rint(x / 257).astype(np.uint8))


def xray(pool):
    t = pd.read_csv(fetch("wrist.csv"))
    names = [f"wrist{i}.zip" for i in range(1, 5)]
    for n in names:
        fetch(n)
    where = {Path(m).stem: (n, m) for n in names for m in zipped(n).namelist() if m.endswith(".png") and "__MACOSX" not in m}
    keep = t[["cast", "metal", "diagnosis_uncertain"]].isna().all(axis=1)
    use = t[keep]
    y, patient = use["fracture_visible"].eq(1).to_numpy(np.int64), use["patient_id"].to_numpy(np.int64)
    images = np.stack(list(pool.map(wrist_picture, [where[s] for s in use["filestem"]], chunksize=16)))
    return images, y, patient, split_patients(patient, y, SEED), {"left out": int((~keep).sum())}


def fetal_picture(member):
    return grey(cv2.imdecode(np.frombuffer(zipped("fetal.zip").read(member), np.uint8), cv2.IMREAD_GRAYSCALE))


def ultrasound(pool):
    fetch("fetal.zip")
    t = pd.read_csv(io.BytesIO(zipped("fetal.zip").read("FETAL_PLANES_DB_data.csv")), sep=";")
    t.columns = t.columns.str.strip()
    y, patient = np.array([PLANES.index(p) for p in t["Plane"]]), t["Patient_num"].to_numpy(np.int64)
    training = t["Train"].eq(1).to_numpy()
    both = set(patient[training]) & set(patient[~training])
    ids = np.unique(patient[training])
    valid = np.random.default_rng(SEED).permutation(ids)[: round(0.20 * len(ids))]
    part = np.where(~training, "test", np.where(np.isin(patient, valid), "valid", "train"))
    images = np.stack(list(pool.map(fetal_picture, [f"Images/{n}.png" for n in t["Image_name"]], chunksize=32)))
    return images, y, patient, part, {"patients in published training and test part": len(both), "machine": t["US_Machine"].value_counts().to_dict()}


def load_nifti(member):
    import nibabel as nib

    raw = gzip.decompress(zipped("ct.zip").read(member))
    return nib.as_closest_canonical(nib.Nifti1Image.from_bytes(raw))


def organ_slices(scan):
    """Square cuts around every complete organ at 25, 50 and 75 % of its height, seen as radiologists do."""
    ct, out = None, []
    for c, files in enumerate(ORGANS.values()):
        m = sum(np.asarray(load_nifti(f"{scan}/segmentations/{f}.nii.gz").dataobj) > 0 for f in files) > 0
        if m.sum() < 1000 or m[..., 0].any() or m[..., -1].any():
            continue
        if ct is None:
            ct = np.asarray(load_nifti(f"{scan}/ct.nii.gz").dataobj, dtype=np.float32)
        (x0, x1), (y0, y1), (z0, z1) = [(v.min(), v.max()) for v in np.nonzero(m)]
        side = int(max(x1 - x0, y1 - y0)) + 1
        left, front = (x0 + x1 + 1 - side) // 2, (y0 + y1 + 1 - side) // 2
        for height in (25, 50, 75):
            z = int(round(z0 + height / 100 * (z1 - z0)))
            big = np.pad(ct[..., z], side, constant_values=-1024)
            cut = big[left + side : left + 2 * side, front + side : front + 2 * side]
            cut = np.clip((cut + 160) / 400, 0, 1) * 255  # window from -160 to 240 HU
            picture = cv2.resize(cut[::-1, ::-1].T.copy(), (SIZE, SIZE), interpolation=cv2.INTER_LINEAR if side < SIZE else cv2.INTER_AREA)
            out.append((np.rint(picture).astype(np.uint8), c, height))
    return out


def ct(pool):
    fetch("ct.zip")
    scans = sorted({n.split("/")[0] for n in zipped("ct.zip").namelist() if n.endswith("ct.nii.gz")})
    split = split_patients(np.arange(len(scans)), np.zeros(len(scans), int), SEED)
    images, y, group, part, start = [], [], [], [], time.time()
    for i, found in enumerate(pool.map(organ_slices, scans)):
        for picture, organ, height in found:
            if split[i] != "test" or height == 50:
                images.append(picture), y.append(organ), group.append(int(scans[i][1:])), part.append(split[i])
        if i % 100 == 0:
            print("scan", i, "of", len(scans), round(time.time() - start), "s", flush=True)
    return np.stack(images), np.array(y), np.array(group), np.array(part), {"scans": len(scans)}


def ecg_record(job):
    r, need_signal = job
    z = zipped("ptbxl.zip")
    header, raw = z.read(f"{ptb_root()}{r}.hea").decode(), z.read(f"{ptb_root()}{r}.dat")
    lines = header.splitlines()
    assert lines[0].split()[1:4] == ["12", "500", "5000"] and all("1000.0(0)/mV" in x for x in lines[1:13]), header
    sig = ecg12.to_360(np.frombuffer(raw, "<i2").reshape(5000, 12).T / 1000.0)
    mv = sig / ecg.STEPS_PER_MV
    return sig if need_signal else None, ecg12.window(mv), ecg12.quality(mv).astype(np.float32)


@lru_cache
def ptb_root():
    return next(n for n in zipped("ptbxl.zip").namelist() if n.endswith("ptbxl_database.csv")).removesuffix("ptbxl_database.csv")


def ecg_labels(t, statements):
    """0 for only the class NORM, 1 for any of the four abnormal classes, -1 for a record without a class."""
    kind = statements.loc[statements["diagnostic"] == 1, "diagnostic_class"].to_dict()
    found = [{kind[c] for c in ast.literal_eval(codes) if c in kind} for codes in t["scp_codes"]]
    return np.array([-1 if not f else int(f != {"NORM"}) for f in found])


def ecg_set(pool):
    import wfdb

    for n in FILES:
        if n.startswith(("ptbxl", "nstdb")):
            fetch(n)
    z = zipped("ptbxl.zip")
    t = pd.read_csv(io.BytesIO(z.read(ptb_root() + "ptbxl_database.csv")))
    y = ecg_labels(t, pd.read_csv(io.BytesIO(z.read(ptb_root() + "scp_statements.csv")), index_col=0))
    marks = {c: t[c].notna().to_numpy() for c in ("baseline_drift", "static_noise", "burst_noise", "electrodes_problems")}
    marked = np.any(list(marks.values()), axis=0)
    fold = t["strat_fold"].to_numpy()
    part = np.where(fold >= 9, "test", np.where(marked, "marked", np.where(fold == 8, "valid", "train")))
    part[y < 0] = "none"  # at most 6 letters fit here
    use = np.isin(part, ("train", "valid", "test"))
    jobs = list(zip(t["filename_hr"][use], part[use] != "train"))
    sig, x, q = zip(*pool.map(ecg_record, jobs, chunksize=64))
    part_all, y, part, group = part, y[use], part[use], t["patient_id"].to_numpy(np.int64)[use]
    for f in DATA.glob("nstdb_*"):  # the header names its signal file without our prefix
        shutil.copy(f, DATA / f.name.removeprefix("nstdb_"))
    noise = {f"noise_{k}": np.asarray(wfdb.read_record(DATA / v, layout="uniform", channels=[0]).signals.values)[:, 0].astype(np.float32) for k, v in ecg.RECORDED_NOISE.items()}
    x, q, sig = np.stack(x), np.stack(q), np.array([s if s is not None else None for s in sig], object)
    rows = {p: np.nonzero(part == p)[0] for p in ("train", "valid", "test")}
    reference = some(np.concatenate([rows["train"], rows["valid"]]), REFERENCE)
    signals = lambda p: np.stack(sig[rows[p]].tolist())
    np.savez(OUT / "ecg.npz", x=x[rows["train"]], y=y[rows["train"]], valid_x=x[rows["valid"]], valid_y=y[rows["valid"]], valid_group=group[rows["valid"]], valid_sig=signals("valid"), quality_reference=q[reference], **noise)
    np.savez(OUT / "ecg_test.npz", sig=signals("test"), y=y[rows["test"]], group=group[rows["test"]], **{k: v[use][rows["test"]] for k, v in marks.items()})
    return {**count(y, group, part), "left out": {k: int((part_all == k).sum()) for k in ("marked", "none")}, "marked test records": int(marked[use][rows["test"]].sum())}


def count(y, group, part):
    return {p: {"inputs": int((part == p).sum()), "groups": len(np.unique(group[part == p])), "classes": np.bincount(y[part == p]).tolist()} for p in ("train", "valid", "test")}


def main(name):
    if name == "fetch":  # the two large downloads, while the small datasets are being prepared
        return [fetch(n) for n in FILES if n.startswith(("wrist", "ct"))]
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with ProcessPoolExecutor(2) as pool:
        if name == "ecg":
            report = ecg_set(pool)
        else:
            x, y, group, part, report = {"xray": xray, "ultrasound": ultrasound, "ct": ct}[name](pool)
            report |= count(y, group, part)
            rows = {p: some(np.nonzero(part == p)[0], MOST.get(p, len(part))) for p in ("train", "valid", "test")}
            reference = some(np.nonzero(part != "test")[0], REFERENCE)
            q = np.array(list(pool.map(measure, x[reference], chunksize=64)), np.float32)
            a, b, c = rows["train"], rows["valid"], rows["test"]
            np.savez(OUT / f"{name}.npz", x=x[a], y=y[a], valid_x=x[b], valid_y=y[b], valid_group=group[b], quality_reference=q)
            np.savez(OUT / f"{name}_test.npz", x=x[c], y=y[c], group=group[c])
            report["used"] = {p: len(r) for p, r in rows.items()}
            report["groups in two parts"] = int(sum(len(set(part[group == g])) > 1 for g in np.unique(group)))
    report["sha256"] = {p.name: checksum(p, "sha256") for p in (OUT / f"{name}.npz", OUT / f"{name}_test.npz")}
    report["seconds"] = round(time.time() - start)
    (OUT / f"{name}.json").write_text(json.dumps(report, indent=1))
    print(name, json.dumps(report), "PREPARED", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
