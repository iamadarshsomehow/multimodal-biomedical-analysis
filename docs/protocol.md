# Rules of the experiment

**Status: approved on 23 December 2026, revised on 24 December 2026 after an internal review.** Both
versions were committed before any AI was run on the test set. The text below is the revised version;
every change is listed at the bottom with its reason.

What had been seen before: the pilot models and most final models were already trained, and their
validation scores known, when the rules were first approved. Test images had been used only for counting
and for the search for copies. The commit times come from our own computer and a private repository, so we
do not call this a preregistration.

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
3. **Quality:** each measure's distance from the clean median, in units of the distance from the median to
   the 5th or 95th percentile on that side. The score is minus the largest distance. "Clean" here means
   training and validation inputs together: up to 5,000 random images, or 300 beats from each of the 21
   ECG patients who are not in the test set. The AI plays no part in this score, so training inputs are fair.
4. **Recipe A, lower rank:** turn score 2 into a rank among clean validation inputs and score 3 into a rank
   among the clean inputs of point 3. Take the lower rank. Ties are broken by calibrated confidence.
5. **Recipe B, gate:** the same, but quality counts only when it is among the worst 5 % of clean inputs
   (its rank is divided by 0.05 before taking the lower one). The 5 % was fixed on made-up data.
6. **Committee:** average the five AIs' softmax values, then repeat 2, 4 and 5 on the average.

No setting is tuned on damaged inputs.

## Main result

- **Measure:** AUGRC (Traub et al. 2024). Lower is better.
- **Comparison:** recipe A minus score 2, and recipe B minus score 2, for a single AI, averaged over the
  five AIs. Two comparisons per input, eight in total.
- **Error bars:** the wider of two intervals: 2,000 bootstrap draws, and leave-one-patient-out (or
  one-image-out) with a t distribution. The level is 99.375 %, which is 95 % corrected for eight comparisons.
- **Verdict per input and recipe:** a change smaller than 10 % of the AUGRC of score 2 is too small to matter.
  "No useful difference" if the whole interval is inside that margin; otherwise "helps" if it is all below
  zero, "harms" if it is all above zero, and "unclear" (too little data) in every other case. A recipe
  "works for all four" only if it helps in all four.

## Also reported, without a verdict

- The alarm: its limit flags 10 % of clean validation inputs. We report mistakes caught, false alarms on
  clean inputs and false alarms on damaged inputs.
- Mistakes caught when every score flags the same share (10, 20 and 30 %) of the mix. Only this table is used
  to compare scores by mistakes caught.
- Every score against every other, including quality alone, the committee, and a random score that should
  show no benefit.
- Rivals: the average of the two ranks; the average of the two z-scores; and familiarity, minus the distance
  to the 10th nearest of 20,000 random training examples on the AI's inner features (1st and 50th as a check),
  alone and in place of quality in both recipes.
- Two references that are not fair competitors. The upper reference is logistic regression on confidence and
  the quality distances, trained on damaged validation inputs, always leaving out the damage type it is
  judged on; it is compared with the same model without quality. The damage detector knows for certain which
  inputs were damaged. They show how much quality could add.
- Where each AUGRC difference comes from: mistakes and right answers, each on clean or damaged inputs.
- Outside ultrasound sets, clean images only: Curated BUSI and BrEaST. Clean accuracy per scanner in BUS-BRA.
- Beats found, missed and falsely found by an automatic detector on every damaged ECG.
- Results within each damage type and level, and for mixes with 10 % and 100 % damaged inputs.
- Accuracy, balanced accuracy, AURC, AUROC of mistakes, and calibration error before and after damage.
- ECG with and without record 232, and how F beats are labelled by the AI.
- The classical method's accuracy on clean inputs.

## Lung outlining

U-Net against two simple baselines on the 34 test images: a brightness-threshold method, and the average
training outline, which ignores the picture. Measure: Dice, averaged over both
lungs together, with 95 % bootstrap intervals by patient, on clean images and at each X-ray damage level.

## Known limits, stated before seeing results

- ECG has 5 validation patients and 22 test patients, so its alarm limit is rough and only large effects can
  be shown.
- ECG beat positions come from the experts, also on damaged signals. Missed and false beats are not counted, so
  real use would be worse. Damage levels describe the signal before filtering; the filter weakens hum
  by about 11.5 dB before the AI sees it, while the quality check sees all of it.
- X-ray and CT have no patient numbers, so their error bars may be too narrow.
- X-ray validation images are easier than the official test images: published models score about 91 to 94 % on
  that test set, ours 99 % on validation. The temperature rests on 5 to 9 validation mistakes. We do not
  expect the alarm to flag exactly 10 % of clean test images, and we report the real share.
- Most ultrasound images contain burned-in measuring marks or text (about 46 of the first 50 validation
  images), sometimes the patient's age. An AI could learn from them. The images were stretched to a square,
  which alters the shape of a lesion.
- The four image quality measures were chosen with the damage list in mind. On training images they barely
  react to X-ray pixelation, CT JPEG compression and mild changes of tone.
- CT is an organ-naming task, not a diagnosis. Damage levels are not comparable between inputs.
- The error bars describe new patients or images for these five AIs. They do not cover training new AIs.
- With two classes, calibration cannot change the order of confidence, so scores 1 and 2 give the same AUGRC
  for X-ray and ultrasound by definition.
- Damage is artificial.

## Known before testing

- Steinmetz et al. (2026, medRxiv 10.64898/2026.05.04.26350496) tested eight confidence scores and their averages
  on damaged medical images, including our X-ray and CT sets. No single score won everywhere.
- Sathvik et al. (2026, github.com/harisathvikk/ecg-abstention-sqi) already asked our question for ECG, on the same
  recordings and noise. Adding signal quality to confidence did slightly worse than confidence alone. Our ECG
  arm is a partly independent check of a recipe that learns from clean inputs only. It is not a new question.
- The whole chain was rehearsed once on the five ECG validation patients. Both recipes did worse than
  confidence alone there (AUGRC 87 % and 55 % higher). Nothing was changed after seeing this.
- On made-up data, recipe A does harm whenever damage is visible but does not cause mistakes. Recipe B
  was added for that reason.

## Changes after approval

- **23 December 2026, before the test set was opened: more training data.** Outside ultrasound images
  (Curated BUSI) and ECG recordings (MIT-BIH Supraventricular and St Petersburg INCART) may be added to
  training. Reason: these two inputs had the weakest validation results. They are used only if they raise
  balanced validation accuracy, averaged over the five AIs. Validation and test data do not change.
- **24 December 2026, before the test set was opened: internal review.** Independent AI reviewers checked the
  rules and code using made-up, training and validation data only. We changed:
  1. *ECG damage is stored in the recorder's 5 microvolt steps.* Before, added noise of any strength, however
     tiny, removed these steps, and the quality check could recognise damage by its number format alone.
  2. *Normal quality is learned from 21 ECG patients, not 5.* The five validation patients alone would have
     flagged about 72 % of clean beats of the 16 training patients instead of 10 %. For one rule everywhere,
     images also use training and validation inputs together.
  3. *Flat signal is judged over the 3 seconds the AI sees,* not over 10 seconds.
  4. *ECG noise strength follows PhysioNet's nst tool* (first 300 beats, first 300 seconds), and each patient gets
     another stretch of the noise recording.
  5. *Recipe B, the 10 % margin and the verdict "no useful difference" were added,* and the correction now covers
     eight comparisons instead of four.
  6. *Error bars take the wider of two methods,* because 22 patients make the bootstrap alone too narrow.
  7. *Rivals, references, outside ultrasound sets and the average lung outline were added,* all without a verdict.
  8. *Models and data are frozen:* their checksums are in frozen.json. The models are the half-precision copies kept
     as a backup, and the outside data rule gave: ultrasound without, ECG with.
- **Check of the closed test set.** On 23 December a script that would start the tests after training was queued and
  then stopped on purpose. When training had finished, no predictions folder existed on that machine.

## After opening the test set

Nothing above this line was changed after the test set was opened.

- **24 December 2026, 04:01 UTC: test set opened.** The rules above are those of commit 0864bf2. GitHub's record of the
  automatic checks shows that this commit was pushed at 03:59:50 UTC. The first test output, for the lung
  outlines, was saved on the Colab machine at 04:01 UTC.
- **Storage only.** Large prediction files are cut into pieces, because GitHub refuses files above 100 MB. The arrays are
  identical to the tested ones; the script that cuts them checks this.
- **Analyses added after the test set was opened.** They have no verdict and are marked in the papers: how well "looks
  bad" matches "accuracy lost" (`agreement`), the share of mistakes made with at least 90 % confidence
  (`sure_mistakes`), the main comparison with one damage type at a time (`one_kind_at_a_time`), and with pixel noise
  against all other damage (`families`). They explain the main result. They do not change it.
