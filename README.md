<div align="center">

<img src="docs/images/hero.png" alt="A warning light for medical AI. Two phone screens: an X-ray with added noise, where the AI is wrong and the light is on, and a chart of the findings." width="100%">

[![check](https://github.com/iamadarshsomehow/multimodal-biomedical-analysis/actions/workflows/check.yml/badge.svg)](https://github.com/iamadarshsomehow/multimodal-biomedical-analysis/actions/workflows/check.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-0b5c63)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-0b5c63)](LICENSE)
![Status: draft](https://img.shields.io/badge/status-draft%2C%20not%20peer%20reviewed-f2741b)

**[Short paper](paper/short.pdf)** (8 pages) &nbsp;·&nbsp; **[Long manuscript](paper/manuscript.pdf)** (82 pages) &nbsp;·&nbsp; **[Phone demo](app/warning-light-demo.html)** (one file) &nbsp;·&nbsp; **[ECG circuit](docs/ecg_circuit.md)**

</div>

An AI can be wrong and still sound sure, for example when its picture is noisy. We tested a simple idea on X-ray, CT,
ultrasound and ECG: switch on a warning light when the AI is unsure **or** when its input is of poor quality.

**The idea looked good, and then failed when we tested it again on new data.** This repository holds both rounds, everything we
learned from them, and a circuit design that brings the light to a small ECG device.

> [!WARNING]
> **Not for clinical use.** This is research and teaching software, not a medical device. Never use it to diagnose or
> treat anyone, and never enter a real patient's data.

## What we found

![Change in risk with the quality check in both rounds](paper/figures/two_rounds.png)

| Input | Round one: five AIs, none trained with noise | Round two: new data, 100 new AIs |
|---|---|---|
| X-ray | Helped, but only against pixel noise | **Harmed**, most of all for AIs trained with noise |
| CT | Helped, but only against pixel noise | **Harmed**, most of all for AIs trained with noise |
| Ultrasound | No useful difference, or harm | Risk went up (not a planned test) |
| ECG | Harmed | **No useful difference** on recordings with natural noise |

1. **Do not add a quality check by default.** It helps only when an AI is wrong *and* sure of itself. The new AIs became unsure
   when a picture was too poor, so the check mostly added false alarms.
2. **Practice on noisy inputs worked better.** It lowered the risk of a missed mistake with almost no loss of accuracy on clean
   inputs. This was not one of the planned tests.
3. **A small trial** on your own damaged inputs foresaw nearly every clear effect. But following its advice was no better than
   never using the check.

## Try it on your phone

**Can you fool the AI?** Damage an X-ray, an ultrasound picture or an ECG, and find the cases where the AI is wrong while the light
stays off.

![Four screens of the phone demo: the game, a fooled AI, the draft report and the findings](docs/images/phone.png)

The demo is one file of 5 MB: [`app/warning-light-demo.html`](app/warning-light-demo.html). Download it and open it in Chrome or
Safari. It needs no installation and no internet, and it sends nothing. Every answer in it was worked out beforehand by our trained AIs.
CT is missing because we do not pass on CT images.

<details>
<summary>The full demo app for a computer</summary>

It runs the AIs live and adds a page with simple image tools:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

The app needs our trained models in `models/`. They are too large for GitHub (452 MB), and **there is no public download yet**.
With the prepared data from level 2 below, `python scripts/app_data.py FOLDER` makes the CT examples.
`python scripts/phone_app.py` makes the phone version again.

</details>

## How it works

```mermaid
flowchart LR
  I[Clean or damaged input] --> A[AI: answer and confidence]
  I --> Q[Input quality, without the answer]
  A --> W[Warning score]
  Q --> W
  W --> L{Light}
  L -- off --> S[Answer is shown]
  L -- on --> D[Answer is withheld, a doctor reads the input]
```

We trained AIs for each input on public data: five in round one, 20 to 30 in round two, half of these with noise. We damaged
the test inputs on purpose, in up to 13 ways and at three to five strengths, and counted which light catches more of the AI's
mistakes. The rules were fixed before the test data were opened ([round one](docs/protocol.md), [round two](docs/protocol_2.md)),
and the result is reported whichever way it falls.

![X-ray, ultrasound and ECG examples with growing damage](paper/figures/gallery.png)

<sub>Examples from the training data of [Kermany et al.](https://doi.org/10.1016/j.cell.2018.02.010),
[BUS-BRA](https://doi.org/10.1002/mp.16812) and the [MIT-BIH Arrhythmia Database](https://doi.org/10.13026/C2F305).</sub>

## The ECG circuit

A design for a small device that records an ECG and tells the light what it knows: is an electrode loose, was data lost, is the
mains humming? It comes with [draft programs](firmware/) for both boards. **It is designed and simulated, not built.**

![The simulated signal at five steps, from the electrodes to the input of the AI](paper/figures/ecg_chain.png)

The simulation showed a trap. The circuit delays the slow parts of a heartbeat, which bends its shape, and our AI recognised fewer
of the dangerous V beats. The delay is known, so the laptop can take it back. We found and tried this repair on the same five
patients, so it still needs a test on others:

![A V beat before the circuit, after it, and with the delays undone](paper/figures/beat_in_step.png)

Read the [design notes](docs/ecg_circuit.md), or the circuit section of the [manuscript](paper/manuscript.pdf).

## All numbers of round one

<details>
<summary>Tables, with an explanation of the columns</summary>

![Main result of round one](paper/figures/main_result.png)

We compare two ways to add the quality check with a light that uses only how sure the AI is:

- **Recipe A, lower rank:** judge the input by the worse of the two, the AI's sureness or the input's quality.
- **Recipe B, gate:** the same, but quality counts only when it is among the worst 5 % of clean inputs.

The first table shows how each recipe changes the risk of a mistake that slips through without a warning. The measure is called
AUGRC, and **lower is better**: -20 means a fifth less than with the AI's sureness alone. "Helps" or "harms" needs the
whole interval on one side of zero, and "no useful difference" means that the whole interval is within 10 % of zero.

The second table shows the light in use, with its limit set to switch on for 10 % of clean validation inputs. The lights do
not come on equally often. The last column is therefore the fair comparison: mistakes caught when every light flags
exactly 20 % of the inputs.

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

| Input | Light uses | Light on, mix (%) | Mistakes caught (%) | False alarms, clean (%) | False alarms, damaged (%) | Same share: mistakes caught (%) |
|---|---|---|---|---|---|---|
| X-ray | confidence | 20 | 52 | 15 | 15 | 52 |
| X-ray | recipe A | 39 | 85 | 11 | 56 | 54 |
| X-ray | recipe B | 35 | 88 | 14 | 42 | 59 |
| CT | confidence | 34 | 90 | 15 | 37 | 70 |
| CT | recipe A | 39 | 95 | 16 | 47 | 79 |
| CT | recipe B | 36 | 97 | 12 | 42 | 81 |
| Ultrasound | confidence | 15 | 29 | 8 | 14 | 37 |
| Ultrasound | recipe A | 31 | 44 | 8 | 50 | 29 |
| Ultrasound | recipe B | 24 | 38 | 9 | 31 | 32 |
| ECG | confidence | 18 | 58 | 11 | 14 | 63 |
| ECG | recipe A | 48 | 71 | 18 | 73 | 28 |
| ECG | recipe B | 34 | 67 | 11 | 47 | 39 |

<!-- end of results -->

</details>

Round two's numbers are in [results_2.json](results/results_2.json) and in the papers.

## Where the project stands

| Part | State |
|---|---|
| Both rounds, papers and demo apps | Done, as drafts |
| Rules of round two | [Time-stamped](docs/protocol_2.md) before the data were downloaded; the trial's [advice](docs/calls.json) before any test input was scored |
| Reading and approval by both authors | Still open |
| ECG hardware | Designed and simulated, not built |
| Test with doctors | Not done |

## Run it yourself

| You want to | Does it work today? |
|---|---|
| Read the papers, rules and results, or play the phone demo | Yes |
| Rebuild every number, table and figure of round one from the saved predictions | Yes, on a laptop (level 1) |
| Rebuild round two's analysis | Not from this repository alone. Its network outputs (144 MB) are not included; its results are |
| Use the full demo app | Only if you have our trained models |
| Repeat everything from the public data | Not in one go. Some steps are missing (level 2) |

<details>
<summary><b>Set-up and rebuild steps</b></summary>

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

### Level 1: rebuild the results on a laptop

```powershell
.\.venv\Scripts\python.exe scripts/build.py --check
```

This repeats the analysis of the saved predictions, which takes several minutes, and compares it with
`results/results.json`. It stops if anything differs and never changes that file. Then it rebuilds the tables, figures and
papers. The papers need LaTeX (for example MiKTeX); without it, everything else is still built.

### Level 2: repeat the study from the public data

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

</details>

## What is where

| Folder | Contents |
|---|---|
| [`src/warnlight/`](src/warnlight) | The code: damage, quality measures, warning scores, statistics, ECG tools, report |
| [`scripts/`](scripts) | One script per step; `build.py` runs the laptop part |
| [`firmware/`](firmware) | Draft programs for the ECG boards; tested on a computer, never on a board |
| [`tests/`](tests) | Automatic checks |
| [`app/`](app) | Phone demo and full demo app |
| [`results/`](results) | Predictions, training record, data checks and results |
| [`docs/`](docs) | Rules, [model card](docs/model_card.md), [data report](docs/data_report.md), circuit, [plan](docs/plan.md) and work logs |
| [`paper/`](paper) | Short paper, long manuscript, figures and references |

The results in the papers are looked up by name in the results files. The build stops at a number typed by hand, unless it is on
the list in `paper/allowed_numbers.json`.

## Licence and credit

- **Our own code** is under the [MIT licence](LICENSE).
- **Not covered by it:** the papers, the datasets, the example inputs and predictions made from them, and work by others. These keep their
  own terms: see [NOTICE.md](NOTICE.md), [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) and the
  [data report](docs/data_report.md).
- **Origin:** the project started from a teacher's plan for one system for X-ray, CT, ultrasound and ECG.
- **AI use:** most of the code and the first drafts were written with an AI assistant (Claude, Anthropic). The papers describe
  how. The authors take responsibility.
