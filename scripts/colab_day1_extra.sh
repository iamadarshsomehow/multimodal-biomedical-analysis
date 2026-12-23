#!/bin/bash
# Runs on Colab in the background: outside data, the with/without comparison, then the final CT models.
cd "$(dirname "$0")/.."
W=/content/work
rm -f $W/finished2
for n in ultrasound ecg; do python scripts/prepare_extra.py $n; done > $W/extra.txt 2>&1
until [ -f $W/finished ]; do sleep 3; done
for s in 0 1 2 3 4; do for n in ultrasound ecg; do python scripts/train.py $n $s --extra; done; done > $W/plus.txt 2>&1
for s in 0 1 2 3 4; do python scripts/train.py ct $s; done > $W/final_ct.txt 2>&1
echo ALL > $W/finished2
