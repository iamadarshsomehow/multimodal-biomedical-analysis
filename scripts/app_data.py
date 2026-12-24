"""Build the small data pack of the demo app (runs on the laptop, needs the prepared data and predictions).

Usage: python scripts/app_data.py PREPARED_DATA_FOLDER
Examples come from validation data, never from the test set. The ultrasound examples were chosen by eye so
that no text or age is visible. CT examples go to app/examples_ct.npz, which git ignores, because we do not
pass on CT images; without that file the app simply has no CT. Everything about the light is learned from clean inputs only.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warnlight import ecg, light  # noqa: E402

RECIPE = "gated"
SECONDS = 30
ULTRASOUND = (169, 214, 242, 103, 227, 16, 109, 302)
HEARTS = ((114, "S"), (122, "N"), (205, "V"), (220, "S"), (223, "V"), (223, "N"))


def hearts(z):
    """Thirty seconds around one beat of the wanted type, with every beat position in it."""
    out, half = [], SECONDS * ecg.FS // 2
    for r, wanted in HEARTS:
        beats, group = z[f"beat_{r}"], z[f"group_{r}"]
        inside = np.nonzero((group == wanted) & (beats > half) & (beats < 650000 - half))[0]
        b = beats[inside[len(inside) // 2]]
        near = (beats >= b - half) & (beats < b + half)
        out.append({"signal": z[f"sig_{r}"][b - half : b + half], "beats": beats[near] - (b - half), "label": "NSV".index(wanted), "seed": r})
    return out


def main(folder):
    pack, ct, settings = {}, {}, {}
    for name in ("xray", "ct", "ultrasound", "ecg"):
        if not (ROOT / f"results/predictions/{name}.npz").exists():
            continue
        p = np.load(ROOT / f"results/predictions/{name}.npz")
        s = light.settings(p["valid_logits"][0] / 1000, p["valid_labels"], p["valid_quality"], p["quality_reference"], RECIPE)
        s["model"] = f"{p['models']}_0.pt"
        for k in ("clean_confidence", "clean_quality"):  # 1,000 evenly spaced values are plenty for a rank
            v = np.array(s[k])
            s[k] = v[np.linspace(0, len(v) - 1, min(len(v), 1000)).round().astype(int)].round(6).tolist()
        settings[name] = s
        z = np.load(folder / f"{name}.npz")
        if name == "ecg":
            for i, h in enumerate(hearts(z)):
                pack |= {f"ecg_{k}_{i}": np.asarray(v) for k, v in h.items()}
            for k in ecg.RECORDED_NOISE:
                pack[f"noise_{k}"] = z[f"noise_{k}"][: SECONDS * ecg.FS]
            continue
        valid = np.nonzero(z["part"] == "valid")[0]
        if name == "ultrasound":
            pick = np.array(ULTRASOUND)
        else:  # the same number of each class, picked at random once
            rng, y = np.random.default_rng(2026), z["labels"][valid]
            classes = np.unique(y)
            each = max(1, 8 // len(classes))
            pick = np.concatenate([rng.choice(valid[y == k], each, replace=False) for k in classes])
        assert np.isin(pick, valid).all()
        (ct if name == "ct" else pack).update({f"{name}_images": z["images"][pick], f"{name}_labels": z["labels"][pick]})
    np.savez_compressed(ROOT / "app/examples.npz", **pack)
    np.savez_compressed(ROOT / "app/examples_ct.npz", **ct)
    (ROOT / "app/settings.json").write_text(json.dumps(settings), encoding="utf-8", newline="\n")
    print({k: v.shape for k, v in pack.items() if k.endswith("images")}, (ROOT / "app/examples.npz").stat().st_size // 1000, "kB")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
