# Plan

**Question:** when medical inputs are damaged, does checking input quality as well as the AI's confidence
catch more of its mistakes, and does one recipe work for X-ray, CT, ultrasound and ECG? A "no" is published too.
The fixed rules are in [protocol.md](protocol.md).

## Done
- [x] Data prepared, split and checked for copies
- [x] Damage, quality, scoring and analysis code
- [x] Rules approved before opening the test set
- [x] Training: 25 final classifiers (5 per input, plus the ultrasound and ECG versions with extra data) and 5 lung U-Nets
- [x] ECG circuit designed and simulated (not built)

## Next, in this order
1. [ ] Run the design review again (method, ECG, imaging and licences, code). No findings were reported before it was stopped.
2. [ ] Decide the upgrades and log each one in protocol.md **before** opening the test set:
   - nearest-neighbour rival score (`neighbours.py` is written, not yet used by `predict.py`)
   - other ways to combine scores: mean of ranks, mean of z-scores
   - upper reference trained on damaged validation data, leaving one damage type out
   - outside ultrasound test on Curated BUSI, which was not used in the chosen models
   - extra error-bar checks for ECG, which has only 22 test patients
3. [ ] Check CT damage against the original code: `python scripts/compare_medmnistc.py ct`
4. [ ] Run `choose_models.py`, then the damage tests with tags `xray`, `ct`, `ultrasound`, `ecgplus`; then `analyse.py`
5. [ ] Run `outline.py test`. Recompute the brightness method's scores first: those in `lungs.json` came from an old faulty version
6. [ ] Data report and figures
7. [ ] Demo app: damage an input, see the warning light, draft report, doctor's approval
8. [ ] Short paper, then long manuscript with the CLAIM 2024 checklist and the 11 objectives of the original draft
9. [ ] Update README, final checks, both authors read and approve

## Must appear in the papers
- Credit Steinmetz et al. 2026 first. Credit Sathvik et al. 2026, who already tested confidence with signal quality on ECG
  and found the combination worse. Do not call the ECG question new.
- Public data and artificial damage only; no clinical validation; education and research only.

## Needed from the authors
- Names, affiliations and order; a licence both agree on; the teacher's approval of the final text
- A separate yes before the repository is made public, anything goes to Zenodo, or anyone is contacted

## Season 2
Build the ECG circuit with a lower gain, use full CT scans, test naturally poor scans, study how doctors use the light.
