# Multimodal biomedical analysis (working title)

Research software for analysing four kinds of biomedical data: X-ray, CT,
ultrasound and ECG.

**Status:** early setup. There are no results yet.

**Not for clinical use.** This is a research project, not a medical device, and it
must not be used to diagnose or treat anyone.

## Setup (Windows, Python 3.13)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest
```

`requirements.txt` lists the packages the project uses directly.
`requirements-lock.txt` records the exact versions installed on the development machine.

## Folders

| Folder | Contents |
|---|---|
| `src/` | Project code |
| `tests/` | Automated checks |
| `paper/` | Short paper and long manuscript |
| `docs/` | Notes and design documents |
| `data/` | Datasets; kept on your computer, never committed |
