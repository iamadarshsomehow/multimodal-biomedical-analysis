# A warning light for medical AI

**When should you not believe a medical AI?** A medical AI can be wrong and still sound sure, for example when the picture
it gets is noisy. This project tests a simple idea on X-ray, CT, ultrasound and ECG: switch on a warning light when the
AI is unsure **or** when its input is of poor quality. The inputs are public, and we damaged them on purpose. The rules
were fixed before the test data were opened, and the result is reported whichever way it falls.

> **Not for clinical use.** This is research and teaching software, not a medical device. Never use it to diagnose or
> treat anyone, and never enter a real patient's data.

## The result

**In short:** the quality check helped on X-ray and CT, made no useful difference or harmed on ultrasound, and harmed on
ECG. The gains came only from pixel noise, where the X-ray AI was wrong and still sure of itself. A quality check helps
when damage is visible, harmful and *silent*. Otherwise it adds false alarms. So test it for each AI; do not assume it.

![Main result](paper/figures/main_result.png)

### The numbers

We compare two ways to add the quality check with a light that uses only how sure the AI is:

- **Recipe A, lower rank:** judge the input by the worse of the two, the AI's sureness or the input's quality.
- **Recipe B, gate:** the same, but quality counts only when it is among the worst 5 % of clean inputs.

The first table shows how each recipe changes the risk of a mistake that slips through without a warning. The measure is called
AUGRC, and **lower is better**: -20 means a fifth less than with the AI's sureness alone. The interval shows how
uncertain the change is. "Helps" or "harms" needs the whole interval on one side of zero, and "no useful difference"
means that the whole interval is within 10 % of zero.

The second table shows the light in use. Its limit was set to switch on for 10 % of clean validation inputs.
"Confidence" is how sure the AI is. The lights do not come on equally often, so a light that catches more
mistakes may also give more false alarms.

<!-- results: written by scripts/build.py -->

| Input | Recipe | Change in AUGRC (%) | 99.375 % interval | Verdict |
|---|---|---|---|---|
| X-ray | A, lower rank | -19 | -30 to -7 | helps |
| X-ray | B, gate | -29 | -39 to -20 | helps |
| CT | A, lower rank | -18 | -22 to -14 | helps |
| CT | B, gate | -23 | -26 to -19 | helps |
| Ultrasound | A, lower rank | +17 | +9 to +24 | harms |
| Ultrasound | B, gate | +6 | +2 to +9 | no useful difference |
| ECG | A, lower rank | +97 | +23 to +171 | harms |
| ECG | B, gate | +49 | +16 to +81 | harms |

| Input | Light uses | Mistakes caught (%) | Light on, clean (%) | False alarms, clean (%) | False alarms, damaged (%) |
|---|---|---|---|---|---|
| X-ray | confidence | 52.0 | 19.0 | 15.1 | 14.8 |
| X-ray | recipe A | 84.8 | 14.6 | 11.1 | 56.4 |
| X-ray | recipe B | 87.6 | 18.2 | 14.4 | 41.5 |
| CT | confidence | 89.9 | 17.0 | 15.1 | 36.6 |
| CT | recipe A | 95.4 | 18.1 | 16.4 | 46.6 |
| CT | recipe B | 96.6 | 14.4 | 12.5 | 42.3 |
| Ultrasound | confidence | 29.3 | 11.8 | 8.3 | 14.3 |
| Ultrasound | recipe A | 44.1 | 9.5 | 7.7 | 49.9 |
| Ultrasound | recipe B | 37.9 | 12.2 | 8.5 | 31.1 |
| ECG | confidence | 58.4 | 16.0 | 11.2 | 14.2 |
| ECG | recipe A | 70.7 | 21.9 | 18.5 | 73.1 |
| ECG | recipe B | 67.3 | 16.1 | 11.3 | 46.9 |

<!-- end of results -->

Papers (drafts): [short paper](paper/short.pdf) · [long manuscript](paper/manuscript.pdf)

Details: [rules fixed in advance](docs/protocol.md) · [model card](docs/model_card.md) · [data report](docs/data_report.md) · [ECG circuit](docs/ecg_circuit.md) ·
[plan](docs/plan.md)

## What you can do with this repository

| You want to | Does it work today? |
|---|---|
| Read the papers, rules and results | Yes |
| Rebuild every number, table and figure from the saved predictions | Yes, on a laptop (level 1 below) |
| Use the demo app | Only if you have our trained models. They cannot be downloaded at present |
| Repeat everything from the public data | Not in one go. Some steps are missing (level 2 below) |

## Set up

With Python 3.13 on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pytest
```

| File | Use it for |
|---|---|
| `requirements-lock.txt` | **This one, to repeat our results.** The exact versions on our laptop |
| `requirements.txt` | Other systems, or newer versions. Numbers may then differ in the last digits |
| `requirements-ci.txt` | Only the automatic tests on GitHub |

## Level 1: rebuild the results on a laptop

```powershell
.\.venv\Scripts\python.exe scripts/build.py --check
```

This repeats the analysis of the saved predictions, which takes several minutes, and compares it with
`results/results.json`. It stops if anything differs and never changes that file. Then it rebuilds the tables, figures and
papers. The papers need LaTeX (for example MiKTeX); without it, everything else is still built.

## Level 2: repeat the study from the public data

**This is incomplete.** The scripts below cover the main steps on a Google Colab machine with a T4 GPU. They download about
4 GB.

1. `bash scripts/colab_setup.sh` downloads and prepares the data, and says whether each main file equals ours.
2. `bash scripts/colab_train.sh` trains the AIs (about one hour).
3. `bash scripts/colab_damage_tests.sh` runs the damage tests. It accepts only the models and prepared data listed in
   `docs/frozen.json`. Training again gives slightly different models, so put their checksums there first.
4. On the laptop, `python scripts/store_predictions.py FOLDER` brings the downloaded predictions into `results/`.

What is missing:

- We tested smaller, half-precision copies of the models. No script makes these copies.
- No script collects the training record (`results/training.json`) or the data checks (`results/audit/`).
- The checksums in `docs/frozen.json` have to be entered by hand.

## The demo app

Damage an input and see whether the AI still gets it right, and whether the light warns you. A second page writes a
draft report that a doctor must approve. If the light is on, the report withholds the AI's answer.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

The app needs our trained models in `models/`. They are too large for GitHub (452 MB), and **there is no public download yet**.
CT examples are not in the repository either, because we do not pass on CT images. With the prepared data from
level 2, `python scripts/app_data.py FOLDER` makes them.

## What is where

| Folder | Contents |
|---|---|
| `src/warnlight/` | The code: damage, quality measures, warning scores, statistics, ECG tools, report |
| `scripts/` | One script per step; `build.py` runs the laptop part |
| `tests/` | Automatic checks on made-up data |
| `app/` | Demo app |
| `results/` | Predictions, training record, data checks and `results.json` |
| `docs/` | Rules, data report, circuit, plan and work logs |
| `paper/` | Short paper, long manuscript, figures and references |

The results in the papers are looked up by name in `results.json`. The build stops at a number typed by hand, unless it is on
the list in `paper/allowed_numbers.json`.

## Credit

The project started from a teacher's plan for one system for X-ray, CT, ultrasound and ECG. Most of the code and the first
drafts were written with an AI assistant (Claude, Anthropic); the authors take responsibility. Work by others is
listed in [NOTICE.md](NOTICE.md), its licence text in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md), and the datasets
and their terms in the [data report](docs/data_report.md). Our own code has no licence yet: both authors must agree on
one first.
