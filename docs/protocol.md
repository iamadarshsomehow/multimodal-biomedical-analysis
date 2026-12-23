# Rules of the experiment

**Status: approved on 23 December 2026.** This page was committed before any AI was run on
the test set. Any later change is listed at the bottom with its reason.

## The question

On a mix of clean and damaged inputs, does adding an input-quality check to the AI's confidence lower
the risk of a missed mistake?

## Data used

| Input | Test inputs | Error bars drawn by |
|---|---|---|
| X-ray | all test images, repeated ones removed | image |
| CT | 2,000 test images picked at random once (seed 2026) | image |
| Ultrasound | all images of the 266 test patients | patient |
| ECG | all N, S and V beats of the 22 test records | patient |

Every test input is used clean and at every damage type and level. Clean inputs carry half the total
weight. The other half is shared equally between all damage types and levels.

## Warning scores (higher means "more trustworthy")

1. **Confidence:** the AI's highest softmax value.
2. **Calibrated confidence:** the same after dividing the logits by one temperature, fitted on clean
   validation data.
3. **Quality:** each measure's distance from the clean validation median, in units of the distance from
   the median to the 5th or 95th percentile on that side. The score is minus the largest distance.
4. **Confidence + quality:** turn scores 2 and 3 into ranks among clean validation inputs and take the
   lower rank. Ties are broken by calibrated confidence.
5. **Committee:** average the five AIs' softmax values, then repeat 2 and 4 on the average.

No setting is tuned on damaged inputs.

## Main result

- **Measure:** AUGRC (Traub et al. 2024). Lower is better.
- **Comparison:** score 4 minus score 2, for a single AI, averaged over the five AIs. One comparison per
  input, four in total.
- **Error bars:** 2,000 bootstrap draws. The interval is 98.75 %, which is 95 % corrected for four
  comparisons.
- **Verdict per input:** "helps" if the whole interval is below zero, "harms" if it is all above zero,
  otherwise "unclear". The recipe "works for all four" only if it helps in all four.

## Also reported, without a verdict

- The alarm: its limit flags 10 % of clean validation inputs. We report mistakes caught, false alarms on
  clean inputs and false alarms on damaged inputs.
- Every score against every other, including quality alone, the committee, and a random score that should
  show no benefit.
- Results within each damage type and level, and for mixes with 10 % and 100 % damaged inputs.
- Accuracy, balanced accuracy, AURC, AUROC of mistakes, and calibration error before and after damage.
- ECG with and without record 232, and how F beats are labelled by the AI.
- The classical method's accuracy on clean inputs.

## Lung outlining

U-Net against a brightness-threshold method on the 34 test images. Measure: Dice, averaged over both
lungs together, with 95 % bootstrap intervals by patient, on clean images and at each X-ray damage level.

## Known limits, stated before seeing results

- ECG has 5 validation patients and 22 test patients, so its alarm limit and error bars are rough.
- X-ray and CT have no patient numbers, so their error bars may be too narrow.
- Some ultrasound images contain burned-in measuring marks and text that an AI could learn from.
- Damage is artificial.

## Changes after approval

- **23 December 2026, before the test set was opened: more training data.** Outside ultrasound images
  (Curated BUSI) and ECG recordings (MIT-BIH Supraventricular and St Petersburg INCART) may be added to
  training. Reason: these two inputs had the weakest validation results. They are used only if they raise
  balanced validation accuracy, averaged over the five AIs. Validation and test data do not change.
