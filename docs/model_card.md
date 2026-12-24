# Model card

Written by `scripts/model_card.py` from the results files.

**What they are.** Five networks for each of four inputs, plus five lung-outlining networks. Images: ResNet-18, started from
ImageNet weights. ECG: a small one-dimensional network. Lungs: a small U-Net. Trained in December 2026 on public data.

**What they are for.** Research and teaching about warning lights for AI. **They must not be used for patients.** Nobody has
tested them in a clinic, and no regulator has approved them.

## Accuracy

| Input | Task | Training inputs | Validation (%) | Test, clean (%) | Test, balanced (%) | Test, damaged (%) |
|---|---|---|---|---|---|---|
| X-ray | Normal or pneumonia, children's chest X-ray | 4,682 | 98.9 | 94.0 | 92.2 | 80.0 |
| CT | Which of 11 organs is in the middle of an abdominal CT slice | 34,561 | 99.5 | 97.3 | 96.9 | 73.9 |
| Ultrasound | Benign or malignant breast lump | 1,126 | 85.8 | 80.8 | 78.1 | 70.7 |
| ECG | Normal, S or V heartbeat, one ECG lead | 157,616 | 97.6 | 89.4 | 72.4 | 85.5 |

Balanced accuracy gives every class the same weight. Damaged means the average over all damage types and levels.
The lung networks reach a Dice overlap of 0.977 on clean test images.

## Known weaknesses

- The X-ray AI calls almost every noisy picture pneumonia, with high confidence.
- The ECG AI finds only 30 % of the rare S beats and is poor on a few patients.
- The ultrasound AI may use measuring marks on the pictures as a shortcut. Accuracy differs between scanners.
- The CT AI names organs. It does not look for disease.
- The X-ray data come from children at one hospital. Age, sex and origin of patients are mostly unknown, so
  fairness between groups could not be checked.

## Training data and checks

Sources, terms and class counts: [data report](data_report.md). Checksums of all models: [frozen.json](frozen.json). Rules of the
test: [protocol.md](protocol.md).
