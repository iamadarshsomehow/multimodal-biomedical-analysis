# Data report

Written by `scripts/data_report.py` from the files in `results/audit/`. Test images were used here only
for counting and for the copy search.

| Input | Training | Validation | Test |
|---|---|---|---|
| xray | 4,682 (normal 1,213, pneumonia 3,469) | 524 (normal 135, pneumonia 389) | 621 (normal 234, pneumonia 387) |
| ct | 34,561 (11 organs) | 6,491 (11 organs) | 17,778 (11 organs) |
| ultrasound | 1,126 (benign 763, malignant 363) | 282 (benign 190, malignant 92) | 467 (benign 315, malignant 152) |
| ecg | 37,394 (N 33,365, Q 8, S 634, V 3,003, F 384) | 11,664 (N 10,866, V 587, S 182, F 29) | 49,712 (N 44,259, S 1,837, V 3,221, Q 7, F 388) |
| lungs | 83 (no TB 48, TB 35) | 21 (no TB 12, TB 9) | 34 (no TB 20, TB 14) |

ECG rows count beats. F and Q beats are not classes of the task and are left out of training.

## Copies and shared patients

- **X-ray (PneumoniaMNIST).** 8 validation images also appear in the training set, pixel for pixel.
  There are also 18 repeated pairs inside training and 3 inside the test set.
  29 images were removed, always keeping the test copy first, then the validation copy.
  Nothing is shared between the test set and the other two sets. The dataset has no patient numbers, so
  shared patients cannot be ruled out.
- **Ultrasound (BUS-BRA).** 0 copies between patients and 0 patients in two sets
  (638 / 160 / 266 patients).
- **CT (OrganAMNIST).** 0 near copies between the test set and every fourth training image. The published split is by scan.
- **ECG (MIT-BIH).** No patient is in two sets. Record 201 is left out because it is the same man as test
  record 202. Test record 232 alone holds 1,382 of the 1,837 S beats.
- **Lungs (Montgomery).** One image per patient, and no copies.

The copy search compares 64x64 versions and reports pairs with a correlation of at least 0.99 (0.995 for CT).

## What the pictures show

Looking at samples showed that some ultrasound images contain burned-in measuring marks and Portuguese
text. An AI could learn these instead of the tissue. They were left in, and this is a stated limit.

## Damage compared with the original MedMNIST-C code

On 12 training images per set, damage without randomness differs from the original by at most
1 grey level out of 255. Random noise changes images by 0.997 to 1.017 times as much as the original.
