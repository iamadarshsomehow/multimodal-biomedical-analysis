# Work by others in this repository

- **Damage settings for images** in `src/warnlight/damage.py` follow MedMNIST-C by Francesco Di Salvo, Sebastian
  Doerrich and Christian Ledig ([medmnistc-api](https://github.com/francescodisalvo05/medmnistc-api), Apache
  License 2.0). We rewrote the functions for current Python packages and kept the published strengths.
  `scripts/compare_medmnistc.py` compares our version with theirs.
- **ECG noise strength** follows the rule of PhysioNet's `nst` program (WFDB software package). No code was copied.
- **Starting weights** of the image networks are torchvision's ResNet-18 weights, trained on ImageNet.
- **Datasets** keep their own terms, listed in `docs/data_report.md`.
- **Example inputs** in `app/examples.npz`, `app/warning-light-demo.html`, `docs/images/` and the figures: chest X-rays from PneumoniaMNIST (Kermany et al. 2018; CC BY 4.0),
  breast ultrasound from BUS-BRA (Gómez-Flores et al. 2024; CC BY 4.0), ECG from the MIT-BIH Arrhythmia and Noise Stress
  Test databases (Moody and Mark; ODC-By 1.0). The images were resized, and some are shown with artificial damage.
