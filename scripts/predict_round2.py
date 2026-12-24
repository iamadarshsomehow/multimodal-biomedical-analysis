"""Round two: run every network on clean and damaged inputs (runs on Colab). Rules: docs/protocol_2.md.

Usage: python scripts/predict_round2.py NAME learn|test
learn uses validation inputs only. test refuses to open the test inputs until docs/calls.json is written, is
time-stamped, and matches the rules, the networks and the closed test file. Finished steps are kept, so a
stopped run continues where it was.
"""
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warnlight import damage, ecg, ecg12, models, neighbours  # noqa: E402
from warnlight.quality import IMAGE_MEASURES, image_quality  # noqa: E402

OUT = Path("/content/work/round2")
LEVELS = (1, 3, 5)
CLASSES = {"xray": 2, "ct": 11, "ultrasound": 6, "ecg": 2}
VERSIONS = ("clean", "noise")
NEIGHBOUR, BANK = 10, 20000


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def unlock(networks, closed):
    """Stop unless the trial's calls were fixed for exactly these rules, networks and test inputs."""
    calls = json.loads((ROOT / "docs/calls.json").read_text())
    assert (ROOT / "docs/calls.json.ots").exists(), "the calls have no time stamp"
    assert calls["protocol"] == sha256(ROOT / "docs/protocol_2.md"), "the rules have changed"
    assert {p.name: sha256(p) for p in networks}.items() <= calls["networks"].items(), "a network is not the one in the calls"
    assert calls["test_files"][closed.name] == sha256(closed), "the test inputs have changed"


def picture(job, name, kind, level):
    seed, image = job
    out = image if kind == "clean" else damage.damage_image(image, name, kind, level, seed=seed)
    q = image_quality(out)
    return out, [q[k] for k in IMAGE_MEASURES]


def recording(job, noises, kind, level):
    seed, steps = job
    sig = steps / ecg.STEPS_PER_MV
    if kind != "clean":
        sig = ecg12.damage(sig, kind, level, noises, seed)
    return ecg12.window(sig), ecg12.quality(sig)


def main(name, part):
    start, is_ecg = time.time(), name == "ecg"
    paths = {v: sorted((OUT / "models").glob(f"{name}_{v}_*.pt"), key=lambda p: int(p.stem.split("_")[-1])) for v in VERSIONS}
    everything = [p for v in VERSIONS for p in paths[v]]
    closed = OUT / f"{name}_test.npz"
    if part == "test":
        unlock(everything, closed)
    z = np.load(OUT / f"{name}.npz")
    source, prefix = (np.load(closed), "") if part == "test" else (z, "valid_")
    x, y, group = source[prefix + ("sig" if is_ecg else "x")], source[prefix + "y"], source[prefix + "group"]
    jobs = list(zip(range(10**6 * (part == "test"), 10**6 * (part == "test") + len(x)), x))  # test inputs get other random damage than validation inputs

    def network(path):
        net = models.build("ecg" if is_ecg else "image", CLASSES[name], pretrained=False, leads=12)
        net.load_state_dict(torch.load(path))
        return net.cuda().eval()

    nets = [network(p) for p in everything]
    familiar = torch.as_tensor(z["x"][np.sort(np.random.default_rng(2026).permutation(len(z["x"]))[:BANK])]).cuda()
    banks = [neighbours.predict_with_features(n, familiar)[1] for n in nets]
    tag = hashlib.sha256("".join(sha256(p) for p in everything).encode()).hexdigest()[:12]
    folder = OUT / "parts"
    folder.mkdir(exist_ok=True)
    kinds = ecg.ECG_KINDS if is_ecg else damage.IMAGE_SETTINGS[name]
    steps = [("clean", 0)] + [(k, s) for k in kinds for s in LEVELS]
    make = partial(recording, noises=ecg12.unit_noises({k: z[f"noise_{k}"].astype(float) for k in ecg.RECORDED_NOISE})) if is_ecg else partial(picture, name=name)
    rows = []
    with ProcessPoolExecutor(2) as pool, ThreadPoolExecutor(1) as ahead:  # inputs of the next step are made while this one is scored
        file = lambda kind, level: folder / f"{name}_{part}_{tag}_{kind}_{level}.npz"
        inputs = {s: ahead.submit(lambda s=s: list(pool.map(partial(make, kind=s[0], level=s[1]), jobs, chunksize=16))) for s in steps if not file(*s).exists()}
        for s in steps:
            if s in inputs:
                damaged, q = zip(*inputs.pop(s).result())
                damaged = torch.as_tensor(np.stack(damaged)).cuda()
                logits, near = [], []
                for net, bank in zip(nets, banks):
                    a, f = neighbours.predict_with_features(net, damaged)
                    logits.append(a)
                    near.append(neighbours.familiarity(f, bank, NEIGHBOUR))
                logits = np.stack(logits)
                shape = (len(VERSIONS), -1, *logits.shape[1:])
                np.savez(file(*s).with_suffix(".part.npz"), quality=np.array(q, np.float32), logits=np.rint(logits.clip(-32, 32) * 1000).astype(np.int16).reshape(shape), near=np.array(near, np.float32).reshape(shape[:3]))
                file(*s).with_suffix(".part.npz").rename(file(*s))
                print(name, part, *s, round(time.time() - start), "s, largest score", round(float(np.abs(logits).max()), 1), flush=True)  # no accuracy is printed
            rows.append(dict(np.load(file(*s))))
    out = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    marks = {k: source[k] for k in ("baseline_drift", "static_noise", "burst_noise", "electrodes_problems") if k in source.files}
    np.savez_compressed(OUT / f"{name}_{part}_scores.npz", conditions=np.array(["clean" if k == "clean" else f"{k}:{s}" for k, s in steps]), versions=np.array(VERSIONS), labels=y, group=group, quality_reference=z["quality_reference"], **out, **marks)
    print(name, part, "SCORED", round(time.time() - start), "s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
