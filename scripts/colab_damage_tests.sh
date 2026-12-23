#!/bin/bash
# Runs on Colab in the background: wait for training, choose the models by the rule, then predict.
cd "$(dirname "$0")/.."
W=/content/work
rm -f $W/finished3
until [ -f $W/finished2 ]; do sleep 5; done
python scripts/choose_models.py > $W/choice.txt 2>&1
while read -r name tag; do python scripts/predict.py "$name" "$tag" || echo "FAILED $name"; done < $W/choice.txt > $W/predict.txt 2>&1
for n in ct; do python scripts/compare_medmnistc.py $n; done > $W/logc_ct.txt 2>&1
echo ALL > $W/finished3
