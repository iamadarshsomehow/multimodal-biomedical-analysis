"""Write docs/model_card.md from the results, so its numbers are never typed by hand."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warnlight import tables  # noqa: E402

R = json.loads((ROOT / "results/results.json").read_text(encoding="utf-8"))
T = json.loads((ROOT / "results/training.json").read_text(encoding="utf-8"))
TASK = {"xray": "Normal or pneumonia, children's chest X-ray", "ct": "Which of 11 organs is in the middle of an abdominal CT slice", "ultrasound": "Benign or malignant breast lump", "ecg": "Normal, S or V heartbeat, one ECG lead"}
rows = []
for n in tables.used(R):
    a, t = R[n]["accuracy"], T[R[n]["models"]]
    rows.append([tables.INPUTS[n], TASK[n], f"{t['train_size']:,}", tables.pct(t["valid_accuracy_mean"]), tables.pct(a["clean"]), tables.pct(a["clean_balanced"]), tables.pct(a["damaged"])])
s_beats = tables.pct(R["ecg"]["accuracy"]["clean_by_class"][1], 0)
text = f"""# Model card

Written by `scripts/model_card.py` from the results files.

**What they are.** Five networks for each of four inputs, plus five lung-outlining networks. Images: ResNet-18, started from
ImageNet weights. ECG: a small one-dimensional network. Lungs: a small U-Net. Trained in December 2026 on public data.

**What they are for.** Research and teaching about warning lights for AI. **They must not be used for patients.** Nobody has
tested them in a clinic, and no regulator has approved them.

## Accuracy

{tables.markdown((["Input", "Task", "Training inputs", "Validation (%)", "Test, clean (%)", "Test, balanced (%)", "Test, damaged (%)"], rows))}

Balanced accuracy gives every class the same weight. Damaged means the average over all damage types and levels.
The lung networks reach a Dice overlap of {R['lungs']['clean']['unet']['mean']:.3f} on clean test images.

## Known weaknesses

- The X-ray AI calls almost every noisy picture pneumonia, with high confidence.
- The ECG AI finds only {s_beats} % of the rare S beats and is poor on a few patients.
- The ultrasound AI may use measuring marks on the pictures as a shortcut. Accuracy differs between scanners.
- The CT AI names organs. It does not look for disease.
- The X-ray data come from children at one hospital. Age, sex and origin of patients are mostly unknown, so
  fairness between groups could not be checked.

## Training data and checks

Sources, terms and class counts: [data report](data_report.md). Checksums of all models: [frozen.json](frozen.json). Rules of the
test: [protocol.md](protocol.md).
"""
(ROOT / "docs/model_card.md").write_text(text, encoding="utf-8", newline="\n")
