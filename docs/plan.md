# Plan

**Question:** when medical inputs are damaged, does checking input quality as well as the AI's confidence
catch more of its mistakes, and does one recipe work for X-ray, CT, ultrasound and ECG? A "no" is published too.
The fixed rules are in [protocol.md](protocol.md). What happened on each day is in the work logs of
[23 December](worklog_2026-12-23.md) and [24 December](worklog_2026-12-24.md).

## Round one: done
- [x] Data prepared, split and checked for copies
- [x] Damage, quality, scoring and analysis code
- [x] Training: 25 final classifiers (5 per input, plus the ultrasound and ECG versions with extra data) and 5 lung U-Nets
- [x] Rules approved, then revised after an internal review (eight changes) and rehearsed on validation patients
- [x] Added by that review: familiarity as a rival score, two more ways to combine scores, two references, two outside
  ultrasound sets and a second error bar
- [x] CT, X-ray and ultrasound damage compared with the original code
- [x] Test set opened once, on 24 December 2026: damage tests for all four inputs and the lung outlines
- [x] Analysis, tables, figures, data report and model card
- [x] Demo app with four pages
- [x] ECG circuit designed and simulated (not built)
- [x] Complete drafts of the short paper and the long manuscript

## Round one: still open
- [ ] Both authors read and approve both papers
- [ ] A way for others to get the trained models
- [ ] The missing steps of the full rebuild (see "Level 2" in the [README](../README.md))

## Round two
- [x] Rules written, committed and time-stamped before any new data were downloaded: [protocol_2.md](protocol_2.md)
- [x] Prepare the four new datasets
- [x] Train the clean and the noise versions
- [x] Run the trial on validation data; commit and time-stamp its advice (`docs/calls.json`)
- [x] Open the new test inputs, run the six tests and add the results to the papers
- [ ] The noise version on the old test sets (a second look, no verdict): left out for lack of time

## Must appear in the papers
- Credit Steinmetz et al. 2026 first. Credit Sathvik et al. 2026, who already tested confidence with signal quality on ECG
  and found the combination worse. Do not call the ECG question new.
- Public data and artificial damage only; no clinical validation; education and research only.

## Needed from the authors
- Names, affiliations and order; contributions and funding statement; the teacher's approval of the
  final text
- A separate yes before the repository is made public, anything goes to Zenodo, or anyone is contacted

## Later
Build the ECG circuit with a lower gain, test scans that are poor by nature, study how doctors use the light.
