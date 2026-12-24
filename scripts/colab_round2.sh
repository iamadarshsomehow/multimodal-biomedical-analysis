#!/bin/bash
# Round two on a Colab T4: prepare the four new datasets, train both versions of every AI, and score the
# validation inputs. The test inputs stay closed. Can be started again; finished steps are skipped.
cd "$(dirname "$0")/.."
W=/content/work/round2
mkdir -p $W
pip install -q wfdb nibabel
ready() { [ -f $W/$1.json ] || python scripts/prepare_round2.py $1; }
(python scripts/prepare_round2.py fetch) & big=$!
(ready ecg; ready ultrasound; wait_for=$big; while kill -0 $wait_for 2>/dev/null; do sleep 3; done; ready xray; ready ct) &
prepare=$!
for n in ecg ultrasound xray ct; do
  until [ -f $W/$n.json ]; do kill -0 $prepare 2>/dev/null || { echo "FAILED prepare $n"; break; }; sleep 3; done
  python scripts/train_round2.py $n && python scripts/predict_round2.py $n learn || echo "FAILED $n"
done
sha256sum $W/models/*.pt $W/*_test.npz > $W/checksums.txt
echo ROUND2-LEARN-DONE
