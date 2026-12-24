# A warning light for medical AI

**When should you not believe a medical AI?** This project tests a simple idea on X-ray, CT, ultrasound and ECG:
switch on a warning light when the AI is unsure **or** when its input is of poor quality. The rules were fixed before
the test data were opened, and the result is reported whichever way it falls.

> **Not for clinical use.** This is research and teaching software, not a medical device. Never use it to diagnose or
> treat anyone, and never enter a real patient's data.

## The result

The table shows how much a quality check changes the risk of a missed mistake (AUGRC, lower is better) compared
with the AI's confidence alone. A verdict needs the whole error bar on one side of zero.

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

Mistakes caught and false alarms are for a light whose limit was set to flag 10 % of clean validation inputs.

**In short:** the quality check helped on X-ray and CT, made no useful difference or harmed on ultrasound, and harmed on
ECG. The gains came only from pixel noise, where the X-ray AI was wrong and still sure of itself. A quality check helps
when damage is visible, harmful and *silent*. Otherwise it adds false alarms. So test it for each AI; do not assume it.

![Main result](paper/figures/main_result.png)

Papers: [short paper](paper/short.pdf) · [long manuscript](paper/manuscript.pdf)

Details: [rules fixed in advance](docs/protocol.md) · [model card](docs/model_card.md) · [data report](docs/data_report.md) · [ECG circuit](docs/ecg_circuit.md) ·
[plan](docs/plan.md)

## Try the demo

Damage an input and see whether the AI still gets it right, and whether the light warns you. A second page writes a
draft report that a doctor must approve. If the light is on, the report withholds the AI's answer.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

The trained models (452 MB) are too large for GitHub. Copy them into `models/`; their checksums are in
[docs/frozen.json](docs/frozen.json). CT examples are not in the repository, because we do not pass on CT images. To
make them, prepare the data (below) and run `python scripts/app_data.py FOLDER`.

## Rebuild everything

Setup on Windows with Python 3.13:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest
```

**Level 1, on a laptop.** Rebuild every number, table, figure and paper from the saved predictions:

```powershell
.\.venv\Scripts\python.exe scripts/build.py --check
```

`--check` stops if the rebuilt `results/results.json` differs from the one in the repository. The papers need LaTeX
(for example MiKTeX); without it, everything else is still built.

**Level 2, from the public downloads** (about 4 GB, on a Google Colab machine with a T4 GPU). In this folder:

1. `bash scripts/colab_setup.sh` downloads the data, prepares it and prints checksums.
2. `bash scripts/colab_train.sh` trains the AIs (about one hour).
3. `bash scripts/colab_damage_tests.sh` runs the damage tests. It accepts only the models listed in
   `docs/frozen.json`. Training again gives slightly different models, so put their checksums there first.

## What is where

| Folder | Contents |
|---|---|
| `src/warnlight/` | The code: damage, quality measures, warning scores, statistics, ECG tools, report |
| `scripts/` | One script per step; `build.py` runs the laptop part |
| `tests/` | Automatic checks on made-up data |
| `app/` | Demo app |
| `results/` | Predictions, training record, data checks and `results.json` |
| `docs/` | Rules, data report, circuit, plan and work log |
| `paper/` | Short paper, long manuscript, figures and references |

Every number in the papers is looked up by name in `results.json`. The build fails on a number typed by hand.

## Credit

The project started from a teacher's plan for one system for X-ray, CT, ultrasound and ECG. Most of the code and the first
drafts were written with an AI assistant (Claude, Anthropic); the authors take responsibility. Work by others is
listed in [NOTICE.md](NOTICE.md), and the datasets and their terms in the [data report](docs/data_report.md).
A licence for our own code will be added once both authors have agreed on one.
