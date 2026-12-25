# Log of changes to the rules of round two

Every change after the time stamp of [protocol_2.md](protocol_2.md), with date and reason.

## 24 December 2026, after reading only label tables and file lists

The tables confirm what the rules assume: the X-ray set has the tag `fracture_visible`, the CT set has 1,228 scans, the
ultrasound set has a published split, and no PTB-XL patient is in two folds. No rule changed. These details were left
open and are fixed here, before any picture or signal was opened:

- **ECG labels:** all diagnostic statements of a record count, whatever their stated likelihood, as in the published
  benchmark. A record with NORM and an abnormal class is abnormal.
- **ECG noise:** beats are found by the automatic detector in lead II, only to measure signal strength. Every lead gets
  its own stretch of the noise recording. The noise strength is set for each lead from its own beats.
- **ECG noise in training:** white noise passes the 0.5-40 Hz filter, is scaled to the lead's spread, and each lead is
  then scaled again to mean 0 and spread 1.
- **CT cut:** the square has the longer side of the organ's box in the axial plane and is filled with air outside the
  scan. The heights are measured over the whole organ. The patient's right is on the left of the picture.
- **Random damage:** test inputs use other random numbers than validation inputs.
- **Networks** are stored with half the number of digits. The stored files are the networks that are tested.
- **Familiarity:** distance to the 10th nearest of at most 20,000 training inputs.

## 24 December 2026, before any network was trained

- **Entry check for ultrasound:** the breast settings contain no Gaussian noise, so the check uses speckle noise instead.
- **Entry check, accuracy lost:** clean accuracy minus the average accuracy at levels 1, 3 and 5 of that noise, averaged
  over the training runs.
- **Analysis code corrected** (evening, no network trained, nothing scored): it printed a verdict even if the entry check
  failed, and it did not say that test 6b counts only if 6a succeeds. Both rules were already in protocol_2.md; the code
  now follows them.
- **Machine** (evening, before any network was trained): Colab had no free graphics processor, so preparation, training and
  scoring run on Kaggle, also on T4 processors. Code, settings and random seeds stay the same. The two datasets of a job
  run side by side, each on its own processor. The test files stay on Kaggle and stay closed until the calls are fixed.

## After the test

Added on 25 December 2026. `docs/calls.json` holds the checksum of this log as it was before the test, so an exact check needs
the version in commit 4fca488.

- **The order was kept.** The calls were committed and time-stamped at 22:19 on 24 December; the one-time test job was
  sent at 22:20. All networks, test files and rules matched their checksums.
- **Entry check:** all eight cases passed the first part. Noise training failed the second part on ECG only.
- **Left out for lack of time:** the noise version on the old test sets (a second look without a verdict). This departs from the rules.
- **Added after the test:** `scripts/check_round2.py`, a second program that repeats the main changes and counts the mistakes
  made with a confidence of at least 90 %. Also added: the comparison of plain confidence with and without noise training.
