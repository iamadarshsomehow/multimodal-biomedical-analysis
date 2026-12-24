#!/bin/bash
# Trains every AI from the prepared data (runs on Colab after colab_setup.sh, about one hour on a T4).
cd "$(dirname "$0")/.."
mkdir -p /content/work/models
for s in 0 1 2 3 4; do
  for n in xray ct ultrasound ecg; do python scripts/train.py $n $s || echo "FAILED $n $s"; done
  for n in ultrasound ecg; do python scripts/train.py $n $s --extra || echo "FAILED $n $s extra"; done
done
python scripts/outline.py train
python scripts/choose_models.py
sha256sum /content/work/models/*.pt
echo TRAIN-DONE
