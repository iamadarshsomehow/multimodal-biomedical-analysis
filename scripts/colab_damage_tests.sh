#!/bin/bash
# Runs on Colab: the damage tests with the frozen models. Finished steps are kept, so it can be run again
# after a dropped session. Before it: colab_setup.sh, and the model files in /content/work/models.
cd "$(dirname "$0")/.."
for n in ultrasound xray ecg ct; do python scripts/predict.py $n || echo "FAILED $n"; done
python scripts/outline.py test || echo "FAILED lungs"
echo TESTS-DONE
