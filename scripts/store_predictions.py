"""Bring downloaded predictions into the repository (runs on the laptop).

Usage: python scripts/store_predictions.py DOWNLOAD_FOLDER
Large files are cut into pieces (see src/warnlight/store.py) and compared with the download afterwards.
results/predictions.json lists the checksums that build.py checks.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warnlight import store  # noqa: E402

OUT = ROOT / "results/predictions"
for source in sorted(Path(sys.argv[1]).glob("*.npz")):
    whole = dict(np.load(source))
    store.save(OUT, source.stem, whole)
    back = store.load(OUT, source.stem)
    assert back.keys() == whole.keys() and all(np.array_equal(back[k], whole[k]) and back[k].dtype == whole[k].dtype for k in whole), source
listed = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob("*.npz"))}
(ROOT / "results/predictions.json").write_text(json.dumps(listed, indent=1), encoding="utf-8", newline="\n")
for name in listed:
    print(name, round((OUT / name).stat().st_size / 1e6, 1), "MB")
