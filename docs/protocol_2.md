# Rules of round two

**Status: written and committed on 24 December 2026, before any of the four new datasets was downloaded.** An AI
assistant designed these rules; one author approved the plan behind them. A fingerprint (SHA-256) of this file is
time-stamped with OpenTimestamps: see `protocol_2.md.ots`. Later changes go only into the log at the bottom of
[protocol_2_log.md](protocol_2_log.md), each with its reason. This file does not change.

## The claim

Round one suggested that a small trial shows in advance whether a quality check helps: damage some of your own
validation inputs, try the check, and use it only if it lowered AUGRC. That was found after the test set was
opened, so it is only a lead. Round two tests it on new data, with networks that never saw noise and with networks
that were trained on noise.

## Data

| Input | Dataset and task | Groups | Training / validation / test |
|---|---|---|---|
| X-ray | GRAZPEDWRI-DX: is a fracture visible? Images tagged with cast, metal or uncertain diagnosis are left out | patient | 60 / 15 / 25 % of patients |
| CT | TotalSegmentator v2.0.1: which of 11 organs (heart, left and right lung, liver, spleen, pancreas, left and right kidney, bladder, left and right femur)? | scan | 60 / 15 / 25 % of scans |
| Ultrasound | FETAL_PLANES_DB: which of 6 views? | patient | published test patients; 20 % of the training patients validate |
| ECG | PTB-XL v1.0.3: only the class NORM, or any of MI, STTC, CD, HYP? Records without a class are left out | patient | folds 1-7 / 8 / 9 and 10 |

- **Pictures** are 8-bit grey, stretched to 224 x 224 pixels. X-rays: the 16-bit files divided by 257. CT: window
  -160 to 240 HU; axial slices at 25, 50 and 75 % of the organ's height (test: 50 % only), cut to a square around the
  organ. Organs that touch the top or bottom of the scan, or have under 1,000 voxels, are left out.
- **ECG:** all 12 leads, 10 seconds, brought from 500 to 360 samples per second and stored in steps of 5 microvolts. The
  network sees them after the 0.5-40 Hz filter, at 180 samples per second, each lead scaled to mean 0 and spread 1.
- **Noise marks (ECG):** a record is marked if baseline_drift, static_noise, burst_noise or electrodes_problems is not
  empty. Marked records are left out of training and validation. All records of folds 9 and 10 are test records.
- **Sizes:** at most 2,000 random test pictures and 1,000 random validation pictures per input. All random choices use
  seed 2026.
- If the fracture tag does not exist, a fracture box in the annotation counts. If a dataset cannot be used, the
  fallbacks are RSNA Pneumonia (X-ray), 600 random scans (CT), leaving ultrasound out, and Chapman-Shaoxing (ECG;
  test 5 is then lost).

## Networks

- ResNet-18 from ImageNet weights for pictures, the small one-dimensional network of round one with 12 input leads for
  ECG. Settings as in round one. Passes over the data: X-ray 8, CT 4, ultrasound 8, ECG 20. The last network is kept.
- **Clean version:** no noise, blur or brightness change in training.
- **Noise version:** the same, but every training input gets Gaussian noise with probability 0.5. Its strength is drawn
  evenly between 0 and 0.20 of the grey range. ECG gets white noise after the same filter, between 0 and 0.5 of each
  lead's spread. These numbers are not tuned.
- **Training runs per version:** 15 for X-ray and CT, 10 for ultrasound and ECG, with seeds 0, 1, 2 and so on.
- **Entry check,** on validation data. (1) Mean accuracy must be at least 10 percentage points above always giving the
  commonest answer; otherwise that input and version gets no verdict. (2) The noise version must lose at most half
  the accuracy that the clean version loses to Gaussian noise (ECG: to muscle noise); otherwise we say that the
  objection "never trained on noise" stays open for that input.

## Damage

- The types and strengths of round one, at levels 1, 3 and 5: the X-ray and CT settings for the new X-rays and CT, the
  breast settings for the new ultrasound.
- **ECG:** baseline drift, muscle and electrode noise and mains hum at 24, 12 and 0 dB, scaled for each lead; a
  coarse converter with 8, 6 and 4 bits; and a gap of 1, 3 or 5 seconds in all leads at once.
- Results are always split into noise used in training (Gaussian), related noise (shot, speckle), impulse noise, and all
  other damage.

## Scores

- Calibrated confidence and **recipe B (the gate)**, exactly as in [round one](protocol.md). Recipe A is not used.
- Quality for ECG: the four measures on each of the 12 leads; the most unusual of the 48 values counts. "Flat" is
  measured over all 10 seconds.
- Normal quality is learned from clean training and validation inputs, at most 5,000. Marked ECG records are not used.

## The trial

For every input, version and damage type, on validation data only: `log(AUGRC of recipe B / AUGRC of confidence)`,
each averaged over the training runs, with clean and damaged inputs half and half. **Below zero means "use the
check"; otherwise "leave it off".** All calls are written to `docs/calls.json`, committed and time-stamped together
with the checksums of all networks, before any network is run on a test input.

## Six tests

1. X-ray, clean version: recipe B minus confidence. Clean and damaged half and half, all types and levels equal.
2. CT, clean version: the same.
3. X-ray, noise version: the same.
4. CT, noise version: the same.
5. **Real noise:** all ECG test records as recorded, nothing added, clean version. The expected direction is the sign of the
   trial over all artificial ECG damage together. It is written into `docs/calls.json`.
6. **The trial's advice:** a rule earns the measured log change where it says "use" and 0 elsewhere, averaged over the damage
   types of each input and version, then over the eight combinations.
   - 6a: the trial against never using the check.
   - 6b, only if 6a succeeds: the trial against "use it for Gaussian, shot, speckle and impulse noise, and only on networks
     that never saw noise".

**Error bars.** Estimate plus and minus t times the total error. Its square is the variance over 2,000 bootstrap draws of
patients (CT: scans) plus the leave-one-out variance over training runs. Degrees of freedom: training runs minus one;
in test 6 the smallest number of runs minus one. The level is 99.17 %, which is 95 % corrected for six tests.

**Verdicts for tests 1 to 5,** as in round one: "no useful difference" if the whole bar is within 10 % of the AUGRC of
confidence; otherwise "helps" if it is all below zero, "harms" if it is all above zero, "unclear" in every other
case. Test 6 succeeds if the whole bar is below zero. "Unclear" never means "no effect".

## Also reported, without a verdict

- Ultrasound and ECG with artificial damage, both versions. Written expectation: the check will not help.
- Familiarity in place of quality.
- The trial with only 200 validation inputs.
- Marked against unmarked ECG records.
- Accuracy on clean and damaged inputs for both versions, and mistakes that slip through per 1,000 inputs when 20 % are
  checked again.
- The noise version on the old test sets, called a second look.

## If time runs short

Cut in this order, and only before any test input is scored: familiarity, the trial with 200 inputs, CT to 600 scans, 15
runs to 10, ultrasound.

## Known before starting

- All results of round one, including that the trial would have been right for 18 of the 19 damage types with a clear
  effect there.
- With round one's differences between training runs, we expect error bars of about 17 points for X-ray and 15 for CT.
- The trial uses the same damage code on validation and test inputs. It covers damage one can imitate, not surprises.
- Validation and test inputs come from the same hospitals. The new tasks differ from the old ones, so a different result may
  come from the task.
- A noise mark was set by one technical expert and does not mean that a record cannot be read.
