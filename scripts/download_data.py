"""Download the public datasets (runs on Colab, about 4 GB). Prints the SHA-256 of every file.

Each dataset keeps its own terms: see docs/data_report.md. The Montgomery X-rays and the CT images must
not be passed on.
"""
import hashlib
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

DATA = Path("/content/data")
ZENODO, PHYSIONET = "https://zenodo.org/api/records/", "https://physionet.org/content/"
OPEN = "https://physionet-open.s3.amazonaws.com/"
LUNGS = "https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/"
FILES = {
    "BUSBRA.zip": ZENODO + "8231412/files/BUSBRA.zip/content",
    "busi.zip": ZENODO + "19047974/files/Curated BUSI.zip/content",
    "BrEaST.zip": "https://www.cancerimagingarchive.net/wp-content/uploads/BrEaST-Lesions_USG-images_and_masks-Dec-15-2023.zip",
    "BrEaST.xlsx": "https://www.cancerimagingarchive.net/wp-content/uploads/BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx",
    "mitdb.zip": PHYSIONET + "mitdb/get-zip/1.0.0/",
    "nstdb.zip": PHYSIONET + "nstdb/get-zip/1.0.0/",
    "pneumoniamnist_224.npz": ZENODO + "10519652/files/pneumoniamnist_224.npz/content",
    "organamnist_224.npz": ZENODO + "10519652/files/organamnist_224.npz/content",
}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(url, name, tries=4):
    path = DATA / name
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for i in range(tries):
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(part, "wb") as f:
                    for block in r.iter_content(1 << 20):
                        f.write(block)
            part.rename(path)
            return path
        except (requests.RequestException, OSError) as error:
            last = error
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"{url}: {last}")


def one_file(name):
    path = get(FILES[name], name)
    if name.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            z.extractall(DATA / path.stem)
    print("OK", name, sha256(path), flush=True)


def lungs():
    names = sorted(set(re.findall(r"MCUCXR_[0-9]+_[01][.]png", requests.get(LUNGS + "CXR_png/index.html", timeout=60).text)))
    assert len(names) == 138, len(names)
    jobs = [(LUNGS + f + n, "montgomery/" + f + n) for n in names for f in ("CXR_png/", "ManualMask/leftMask/", "ManualMask/rightMask/")]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda j: get(*j), jobs))
    print("OK montgomery", len(jobs), "files", flush=True)


def recordings(name):
    lines = requests.get(f"{OPEN}{name}/1.0.0/SHA256SUMS.txt", timeout=60).text.splitlines()
    want = {line.split()[1]: line.split()[0] for line in lines if re.search(r"[.](dat|hea|atr)$", line)}
    with ThreadPoolExecutor(8) as pool:
        paths = list(pool.map(lambda n: get(f"{OPEN}{name}/1.0.0/{n}", f"{name}/{n}"), want))
    assert want and all(sha256(p) == h for p, h in zip(paths, want.values())), name
    print("OK", name, len(want), "files match their published checksums", flush=True)


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(one_file, n) for n in FILES] + [pool.submit(lungs)] + [pool.submit(recordings, n) for n in ("svdb", "incartdb")]
    for j in jobs:
        j.result()
    print("DONE", flush=True)
