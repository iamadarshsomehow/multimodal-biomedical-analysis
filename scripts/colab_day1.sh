#!/bin/bash
# Runs on Colab in the background: final models for three inputs, then CT once its download is done.
cd /content/proj
W=/content/work
rm -f $W/finished
for s in 0 1 2 3 4; do
  for n in ultrasound ecg xray; do python scripts/train.py $n $s; done
done > $W/final.txt 2>&1
until grep -qE "^(OK|FAIL) organamnist" /content/data/download.log; do sleep 5; done
python scripts/prepare_data.py ct > $W/log_ct.txt 2>&1
python scripts/train.py ct 99 --pilot > $W/pilot_ct.txt 2>&1
echo ALL > $W/finished
