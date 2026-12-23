"""Patient-level splitting and a search for copied images."""
import cv2
import numpy as np

SPLIT = {"train": 0.60, "valid": 0.15, "test": 0.25}


def split_patients(patient, label, seed, shares=SPLIT):
    """Assign every image to train, valid or test so that no patient is in two parts.

    Patients are split separately within each label, so the parts have similar label rates. A patient
    with images of both labels counts as the higher one.
    """
    patient, label = np.asarray(patient), np.asarray(label)
    ids, where = np.unique(patient, return_inverse=True)
    top = np.zeros(len(ids), int)
    np.maximum.at(top, where, label.astype(int))
    rng = np.random.default_rng(seed)
    part = np.empty(len(ids), dtype="U5")
    edges = np.cumsum(list(shares.values()))[:-1]
    for value in np.unique(top):
        members = rng.permutation(np.nonzero(top == value)[0])
        for name, chunk in zip(shares, np.split(members, np.rint(edges * len(members)).astype(int))):
            part[chunk] = name
    return part[where]


def _fingerprint(images, size=64):
    small = np.stack([cv2.resize(i, (size, size), interpolation=cv2.INTER_AREA) for i in images])
    x = small.reshape(len(images), -1).astype(np.float32)
    x -= x.mean(1, keepdims=True)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)


def find_copies(a, b=None, threshold=0.99):
    """Pairs (i, j, similarity) of near-identical images between a and b, or within a if b is None.

    Similarity is the correlation of 64x64 versions, so it ignores brightness and contrast changes
    and small noise. It finds candidates; a person should look at them.
    """
    fa = _fingerprint(a)
    fb = fa if b is None else _fingerprint(b)
    pairs = []
    for start in range(0, len(fa), 1024):
        s = fa[start : start + 1024] @ fb.T
        for i, j in zip(*np.nonzero(s >= threshold)):
            if b is not None or start + i < j:
                pairs.append((int(start + i), int(j), float(s[i, j])))
    return pairs
