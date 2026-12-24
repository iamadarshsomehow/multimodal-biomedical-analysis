"""Save arrays in files small enough for GitHub and a slow connection, and read them back unchanged."""
import re

import numpy as np

LIMIT = 18_000_000  # bytes before compression


def save(folder, name, arrays, limit=LIMIT):
    """NAME.npz holds the small arrays; NAME_2.npz and so on hold the rest. Large arrays are cut along the
    first axis into KEY@0, KEY@1 and so on."""
    pieces = {}
    for key, a in sorted(arrays.items(), key=lambda item: np.asarray(item[1]).nbytes):
        a = np.asarray(a)
        count = min(-(-a.nbytes // limit), len(a)) if a.ndim else 1
        pieces |= {key: a} if count <= 1 else {f"{key}@{i}": part for i, part in enumerate(np.array_split(a, count))}
    files = [{}]
    for key, a in pieces.items():
        if files[-1] and sum(x.nbytes for x in files[-1].values()) + a.nbytes > limit:
            files.append({})
        files[-1][key] = a
    for i, content in enumerate(files, 1):
        np.savez_compressed(folder / (f"{name}.npz" if i == 1 else f"{name}_{i}.npz"), **content)


def load(folder, name):
    d = {}
    for path in [folder / f"{name}.npz", *(p for p in folder.glob(f"{name}_*.npz") if re.fullmatch(rf"{name}_\d+", p.stem))]:
        d |= dict(np.load(path))
    for key in {k.split("@")[0] for k in d if "@" in k}:
        d[key] = np.concatenate([d.pop(f"{key}@{i}") for i in range(sum(k.startswith(f"{key}@") for k in d))])
    return d
