"""Round two: recompute the main changes with separate code, and count the mistakes made while sure (after the test).

Usage: python scripts/check_round2.py FOLDER     FOLDER holds NAME_learn_scores.npz and NAME_test_scores.npz
Uses nothing from warnlight: its own softmax, temperature search, quality score, gate and AUGRC. Stops if a main change
differs from results/results_2.json by more than 0.1 % of the AUGRC of confidence. Writes results/round2_check.json.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SURE = 0.9


def confidence(z, t):
    z = z.astype(np.float64) / t
    return 1 / np.exp(z - z.max(-1, keepdims=True)).sum(-1)


def temperature(z, y):
    """The temperature with the lowest log loss, by a coarse and then a fine search."""
    def loss(t):
        a = z.astype(np.float64) / t
        top = a.max(1)
        return np.mean(top + np.log(np.exp(a - top[:, None]).sum(1)) - a[np.arange(len(y)), y])

    grid = np.exp(np.linspace(-2, 3, 400))
    grid = grid[np.argmin([loss(t) for t in grid])] * np.exp(np.linspace(-0.02, 0.02, 81))
    return grid[np.argmin([loss(t) for t in grid])]


def augrc(score, wrong, weight):
    """Every mistake counts with the share of inputs that are trusted less than it; ties count half."""
    order = np.argsort(score)
    below = np.r_[0, np.cumsum(weight[order])]
    low, high = (below[np.searchsorted(score[order], score, side)] for side in ("left", "right"))
    return np.sum(weight * wrong * (low + high) / 2) / below[-1]


def rank(values, reference):
    return np.searchsorted(np.sort(reference), values, "right") / len(reference)


def one(job):
    folder, name, i = job
    learn, test = (dict(np.load(Path(folder) / f"{name}_{part}_scores.npz")) for part in ("learn", "test"))
    y, n, damaged = test["labels"], len(test["labels"]), len(test["conditions"]) - 1
    weight = np.r_[np.full(n, 0.5 / n), np.full(n * damaged, 0.5 / n / damaged)]
    normal = learn["quality_reference"].astype(float)
    middle, (low, high) = np.median(normal, 0), np.percentile(normal, [5, 95], 0)
    unusual = lambda m: np.max(np.where(m < middle, (middle - m) / np.maximum(middle - low, 1e-6), (m - middle) / np.maximum(high - middle, 1e-6)), -1)
    quality = rank(-unusual(test["quality"].astype(float)), -unusual(normal))
    areas, sure = [], []
    for r in range(test["logits"].shape[2]):
        valid, z = learn["logits"][0, i, r] / 1000, test["logits"][:, i, r] / 1000
        t = temperature(valid, learn["labels"])
        c, clean = confidence(z, t), confidence(valid, t)
        wrong = z.argmax(-1) != y
        gated = np.minimum(rank(c, clean), quality / 0.05) + c * 0.5 / len(clean) / len(normal)
        areas.append([augrc(s.ravel(), wrong.ravel(), weight) for s in (c, gated)])
        sure.append((c[1:][wrong[1:]] >= SURE).mean())
    plain, with_check = np.mean(areas, 0)
    return with_check / plain - 1, float(np.mean(sure))


def main(folder):
    found = json.loads((ROOT / "results/results_2.json").read_text(encoding="utf-8"))["inputs"]
    jobs = [(folder, n, i) for n in found for i in (0, 1)]
    out = {n: {} for n in found}
    with ProcessPoolExecutor(4) as pool:
        for (_, n, i), (change, sure) in zip(jobs, pool.map(one, jobs)):
            version = ("clean", "noise")[i]
            theirs = found[n][version]["main"]["relative"]
            assert abs(change - theirs) < 1e-3, (n, version, change, theirs)
            out[n][version] = {"change": round(float(change), 4), "sure_mistakes_damaged": sure}
            print(n, version, f"{100 * change:+.2f} % here, {100 * theirs:+.2f} % in results_2.json, sure mistakes {100 * sure:.0f} %")
    (ROOT / "results/round2_check.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(sys.argv[1])
