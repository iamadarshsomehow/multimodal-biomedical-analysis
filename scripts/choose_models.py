"""Apply the rule in docs/protocol.md: use outside training data only if it raises balanced validation
accuracy, averaged over the five AIs (runs on Colab). Writes choice.json and prints one line per input."""
import json
from pathlib import Path

import numpy as np

WORK = Path("/content/work")


def balanced(tag):
    return [json.loads((WORK / f"models/{tag}_{s}.json").read_text())["curve"][-1]["valid_balanced"] for s in range(5)]


out = {}
for name in ("xray", "ct", "ultrasound", "ecg"):
    out[name] = {"without_extra": balanced(name), "models": name}
    if name in ("ultrasound", "ecg"):
        out[name]["with_extra"] = balanced(f"{name}plus")
        if np.mean(out[name]["with_extra"]) > np.mean(out[name]["without_extra"]):
            out[name]["models"] = f"{name}plus"
    print(name, out[name]["models"])
(WORK / "choice.json").write_text(json.dumps(out, indent=1))
