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


def drop_copies(images, part):
    """Mark repeated images as "copy" so they are not used. The copy kept is the one in the test set,
    then validation, then training; within one part it is the first."""
    rank = {"test": 0, "valid": 1, "train": 2}
    out = np.array(part, dtype="U5")
    for i, j, _ in find_copies(images):
        if "copy" in (out[i], out[j]):
            continue
        out[i if rank[out[i]] > rank[out[j]] else j] = "copy"
    return out


ECG_CLASSES = ("N", "S", "V")


def load_part(work, name, part, extra=False):
    """Model-ready inputs, class numbers and patient (None where the dataset gives no patients).

    extra=True adds the outside data in extra_NAME.npz to the training part, and only there.
    """
    if extra and part == "train":
        x, y, _ = load_part(work, name, part)
        more = np.load(f"{work}/extra_{name}.npz")
        return np.concatenate([x, more["x"]]), np.concatenate([y, more["y"]]), None
    z = np.load(f"{work}/{name}.npz")
    if name != "ecg":
        use = z["part"] == part
        return z["images"][use], z["labels"][use], z["patient"][use] if "patient" in z.files else None
    from . import ecg

    xs, ys, who = [], [], []
    for r in {"train": ecg.TRAIN, "valid": ecg.VALID, "test": ecg.TEST}[part]:
        group = z[f"group_{r}"]
        use = np.isin(group, ECG_CLASSES)  # F and Q beats are not classes of this task
        xs.append(ecg.beat_windows(ecg.filter_ecg(z[f"sig_{r}"]), z[f"beat_{r}"][use]))
        ys.append(np.array([ECG_CLASSES.index(g) for g in group[use]]))
        who.append(np.full(use.sum(), r))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(who)
