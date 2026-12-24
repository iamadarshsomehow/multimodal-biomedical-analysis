#!/bin/bash
# Runs on a fresh Colab machine: packages, downloads, prepared arrays, checksums.
cd "$(dirname "$0")/.."
W=/content/work
mkdir -p $W/models
pip install -q wfdb wand
apt-get -qq install -y libmagickwand-dev > /dev/null 2>&1
[ -d /content/medmnistc-api ] || { git clone -q https://github.com/francescodisalvo05/medmnistc-api /content/medmnistc-api && git -C /content/medmnistc-api checkout -q 8acfd271; }
python scripts/download_data.py || exit 1
(for n in xray ultrasound lungs; do python scripts/prepare_data.py $n; done; python scripts/prepare_extra.py ultrasound; python scripts/prepare_extra.py breast) &
(python scripts/prepare_data.py ecg && python scripts/prepare_extra.py ecg)
wait
python scripts/prepare_data.py ct
python scripts/compare_medmnistc.py ct
for n in xray ct ultrasound ecg; do python scripts/train_classical.py $n; done
sha256sum $W/*.npz
echo SETUP-DONE
