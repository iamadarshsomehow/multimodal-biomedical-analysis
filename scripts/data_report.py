"""Write docs/data_report.md from results/audit/*.json, so its numbers are never typed by hand."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = {n: json.loads((ROOT / f"results/audit/{n}.json").read_text(encoding="utf-8")) for n in ("xray", "ultrasound", "ecg", "lungs", "ct")}
CMP = {n: json.loads((ROOT / f"results/audit/compare_{n}.json").read_text(encoding="utf-8")) for n in ("xray", "ultrasound", "ct")}
NAMES = {"xray": {"0": "normal", "1": "pneumonia"}, "ultrasound": {"0": "benign", "1": "malignant"}, "lungs": {"0": "no TB", "1": "TB"}}
PARTS = ("train", "valid", "test")


def row(n):
    cells = []
    for p in PARTS:
        c = A[n][p]
        detail = f"{len(c)} organs" if n == "ct" else ", ".join(f"{NAMES.get(n, {}).get(k, k)} {v:,}" for k, v in c.items())
        cells.append(f"{sum(c.values()):,} ({detail})")
    return f"| {n} | " + " | ".join(cells) + " |"


x, u, e, c = A["xray"]["copies"], A["ultrasound"], A["ecg"], A["ct"]["copies"]["train(every 4th)-test"]
exact = [q["largest_pixel_difference"] for d in CMP.values() for rows in d.values() for q in rows if q["largest_pixel_difference"] is not None]
ratio = [q["our_change"] / q["their_change"] for d in CMP.values() for k, rows in d.items() if k != "motion_blur" for q in rows if q["largest_pixel_difference"] is None]
s_top = max((r for r in e["records"].items() if r[1]["part"] == "test"), key=lambda r: r[1].get("S", 0))
text = f"""# Data report

Written by `scripts/data_report.py` from the files in `results/audit/`. Test images were used here only
for counting and for the copy search.

| Input | Training | Validation | Test |
|---|---|---|---|
{chr(10).join(row(n) for n in ("xray", "ct", "ultrasound", "ecg", "lungs"))}

ECG rows count beats. F and Q beats are not classes of the task and are left out of training.

## Copies and shared patients

- **X-ray (PneumoniaMNIST).** {x["train-valid"]["second_part_images"]} validation images also appear in the training set, pixel for pixel.
  There are also {x["train-train"]["near"]} repeated pairs inside training and {x["test-test"]["near"]} inside the test set.
  {A["xray"]["removed_copies"]} images were removed, always keeping the test copy first, then the validation copy.
  Nothing is shared between the test set and the other two sets. The dataset has no patient numbers, so
  shared patients cannot be ruled out.
- **Ultrasound (BUS-BRA).** {u["copies_between_patients"]} copies between patients and {u["patients_in_two_parts"]} patients in two sets
  ({u["patients"]["train"]} / {u["patients"]["valid"]} / {u["patients"]["test"]} patients).
- **CT (OrganAMNIST).** {c["near"]} near copies between the test set and every fourth training image. The published split is by scan.
- **ECG (MIT-BIH).** No patient is in two sets. Record 201 is left out because it is the same man as test
  record 202. Test record {s_top[0]} alone holds {s_top[1]["S"]:,} of the {e["test"]["S"]:,} S beats.
- **Lungs (Montgomery).** One image per patient, and no copies.

The copy search compares 64x64 versions and reports pairs with a correlation of at least 0.99 (0.995 for CT).

## What the pictures show

Most ultrasound images contain burned-in measuring marks or Portuguese text: about 46 of the first 50
validation images, counted by eye. Some texts state the patient's age. An AI could learn these marks instead
of the tissue. They were left in, and this is a stated limit. Pictures with an age are not shown in our
figures or app.

## Sources and terms

| Input | Dataset | Terms |
|---|---|---|
| X-ray | PneumoniaMNIST, 224 pixels ([MedMNIST](https://medmnist.com), from Kermany et al. 2018) | CC BY 4.0 |
| CT | OrganAMNIST, 224 pixels (MedMNIST, from LiTS) | MedMNIST says CC BY 4.0; the LiTS scans are for non-commercial use, so we follow that and share no images |
| Ultrasound | [BUS-BRA](https://zenodo.org/records/8231412) | CC BY 4.0 |
| Ultrasound, outside tests | [Curated BUSI](https://zenodo.org/records/19047974) and [BrEaST](https://doi.org/10.1038/s41597-024-02984-z) | CC BY 4.0 |
| ECG | [MIT-BIH Arrhythmia](https://physionet.org/content/mitdb/) and [Noise Stress Test](https://physionet.org/content/nstdb/) databases | ODC-By 1.0 |
| ECG, extra training | [SVDB](https://physionet.org/content/svdb/) and [INCART](https://physionet.org/content/incartdb/) | ODC-By 1.0 |
| Lungs | Montgomery County chest X-rays, courtesy of the US National Library of Medicine | Research use; the images must not be passed on, so none are in this repository |
| X-ray, round two | [GRAZPEDWRI-DX](https://doi.org/10.6084/m9.figshare.14825193) (Nagy et al. 2022) | The record at figshare names no licence (checked on 25 December 2026). We pass on no images |
| CT, round two | [TotalSegmentator v2.0.1](https://zenodo.org/records/10047292) | CC BY 4.0; we pass on no images |
| Ultrasound, round two | [FETAL_PLANES_DB](https://zenodo.org/records/3904280) | CC BY 4.0; we pass on no images |
| ECG, round two | [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) | CC BY 4.0; we pass on no recordings |

The checks for copies and shared patients above concern round one. In round two, the published patient or scan numbers keep every
patient or scan in one part.

## Damage compared with the original MedMNIST-C code

On 12 training images per set, damage without randomness differs from the original by at most
{max(exact)} grey level out of 255. Random noise changes images by {min(ratio):.3f} to {max(ratio):.3f} times as much as the original.
"""
(ROOT / "docs/data_report.md").write_text(text, encoding="utf-8", newline="\n")
print(text)
