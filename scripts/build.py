"""Rebuild every result, table, figure and paper from the saved predictions, with one command.

    python scripts/build.py           everything (the analysis takes several minutes)
    python scripts/build.py --quick   keep results.json, rebuild tables, figures and papers
    python scripts/build.py --check   repeat the analysis, stop if it differs from results.json, then rebuild the rest

--check never writes results.json, so it can be run again and again.

Every number in the papers is looked up by name in results.json. The build stops if a name is missing or
if a number was typed by hand without a listed reason (paper/allowed_numbers.json).
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warnlight import paper, tables  # noqa: E402

RESULTS, PAPER = ROOT / "results/results.json", ROOT / "paper"
PAPERS = ("short", "manuscript")
SNIPPETS = {  # code shown in the manuscript, copied from the source at every build
    "rank": ("src/warnlight/scores.py", "rank"), "gate": ("src/warnlight/scores.py", "gate"), "augrc": ("src/warnlight/scores.py", "augrc"),
    "quality": ("src/warnlight/scores.py", "QualityScore"), "image_quality": ("src/warnlight/quality.py", "image_quality"),
    "scale_noise": ("src/warnlight/ecg.py", "scale_noise"), "familiarity": ("src/warnlight/neighbours.py", "familiarity"),
    "bar": ("src/warnlight/trial.py", "bar"), "calls": ("src/warnlight/trial.py", "calls"), "unlock": ("scripts/predict_round2.py", "unlock"),
    "judge": ("src/warnlight/light.py", "judge"), "low_pass": ("src/warnlight/front_end.py", "low_pass"), "convert": ("src/warnlight/front_end.py", "convert"),
    "notch": ("src/warnlight/front_end.py", "notch_design"), "forced": ("src/warnlight/stream.py", "light_forced"), "assemble": ("src/warnlight/stream.py", "assemble"),
    "isr": ("firmware/nano_ecg/nano_ecg.ino", ("ISR(TIMER1", "}")), "setup": ("firmware/nano_ecg/nano_ecg.ino", ("void setup", "}")),
    "loop": ("firmware/nano_ecg/nano_ecg.ino", ("void loop", "}")), "crc": ("firmware/nano_ecg/packet.h", ("inline uint16_t crc16", "}")),
}
START, END = "<!-- results: written by scripts/build.py -->", "<!-- end of results -->"


def script(*jobs):
    """Run scripts that do not depend on each other at the same time. A job is [script name, arguments...]."""
    running = {n: subprocess.Popen([sys.executable, str(ROOT / "scripts" / n), *options], cwd=ROOT) for n, *options in jobs}
    failed = [n for n, j in running.items() if j.wait()]
    if failed:
        sys.exit(f"failed: {', '.join(failed)}")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def checksums():
    """The predictions must be the ones listed in results/predictions.json."""
    listed = load(ROOT / "results/predictions.json")
    for name, want in listed.items():
        if hashlib.sha256((ROOT / "results/predictions" / name).read_bytes()).hexdigest() != want:
            sys.exit(f"results/predictions/{name} is not the file that was tested")


def analysis_again():
    """Both results files of a new analysis, made in a temporary folder."""
    with tempfile.TemporaryDirectory() as folder:
        shutil.copytree(ROOT / "results/predictions", folder, dirs_exist_ok=True)
        script(["analyse.py", folder])
        script(["training_luck.py", f"{folder}/training_luck.json"])
        return [(Path(folder) / name).read_bytes() for name in ("results.json", "training_luck.json")]


def write_tables(r):
    audit = {n: load(ROOT / f"results/audit/{n}.json") for n in ("xray", "ct", "ultrasound", "ecg", "lungs")}
    made = {n: getattr(tables, n)(r) for n in ("main", "alarm", "luck", "accuracy", "scores", "same_share", "ledger", "outside", "sure", "families", "detector", "lungs")}
    made |= {n: getattr(tables, n)(r["two"]) for n in ("round2", "round2_groups", "round2_kinds")}
    made |= {"data": tables.data(audit), "settings": tables.settings()} | {f"damage_{n}": tables.by_damage(r, n) for n in tables.used(r)}
    out = PAPER / "tables"
    out.mkdir(exist_ok=True)
    for name, t in made.items():
        (out / f"{name}.tex").write_text(tables.latex(t), encoding="utf-8", newline="\n")
    return made


def write_snippets():
    out = PAPER / "code"
    out.mkdir(exist_ok=True)
    for name, (path, what) in SNIPPETS.items():
        (out / f"{name}.txt").write_text(paper.snippet((ROOT / path).read_text(encoding="utf-8"), what), encoding="ascii", newline="\n")


def write_readme(made):
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    if START in text:
        block = "\n\n".join([START, tables.markdown(made["main"]), tables.markdown(made["alarm"]), END])
        path.write_text(re.sub(re.escape(START) + ".*?" + re.escape(END), lambda _: block, text, flags=re.S), encoding="utf-8", newline="\n")


def latex_tool(name):
    local = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/MiKTeX/miktex/bin/x64" / f"{name}.exe"
    return shutil.which(name) or (str(local) if local.exists() else None)


def compile_paper(name):
    """pdflatex, bibtex, pdflatex twice. Stops on any undefined reference or citation."""
    env = os.environ | {"SOURCE_DATE_EPOCH": "1798070400", "FORCE_SOURCE_DATE": "1"}
    run = lambda tool, *a: subprocess.run([latex_tool(tool), *a], cwd=PAPER, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace")
    for step in ("pdflatex", "bibtex", "pdflatex", "pdflatex"):
        done = run(step, name) if step == "bibtex" else run(step, "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex")
        if done.returncode:
            sys.exit(f"{step} {name} failed:\n" + done.stdout[-2500:])
    log = (PAPER / f"{name}.log").read_text(encoding="utf-8", errors="replace")
    bad = re.findall(r"LaTeX Warning: (?:Reference|Citation).*?undefined.*", log)
    if bad:
        sys.exit("\n".join(bad))
    wide = [float(w) for w in re.findall(r"Overfull \\hbox \(([\d.]+)pt", log) if float(w) > 5]
    print(f"{name}.pdf: {re.search(r'Output written on .*?[(](.*?)[)]', log.replace(chr(10), ''))[1]}" + (f", {len(wide)} lines too wide (up to {max(wide)} pt)" if wide else ""))


def papers(r):
    sources = {n: (PAPER / f"{n}.tex").read_text(encoding="utf-8") for n in PAPERS if (PAPER / f"{n}.tex").exists()}
    if not sources:
        return
    parts = {p.stem: p.read_text(encoding="utf-8") for p in sorted((PAPER / "parts").glob("*.tex"))}
    r = r | {"data": {n: load(ROOT / f"results/audit/{n}.json") for n in ("xray", "ct", "ultrasound", "ecg", "lungs", "extra_ecg")}, "training": load(ROOT / "results/training.json")}
    beats = r["data"]["ecg"]["test"]
    r["ecg_majority"] = {"share": beats["N"] / sum(beats[k] for k in "NSV")}  # right answers of a program that always says N
    (PAPER / "numbers.tex").write_text(paper.definitions(r, [*sources.values(), *parts.values()]), encoding="utf-8", newline="\n")
    allowed = load(PAPER / "allowed_numbers.json")
    for n, text in (sources | parts).items():
        body = text.split(r"\begin{document}", 1)[-1]
        stray = paper.stray_numbers(body, paper.allowed_for(allowed, n))
        if stray:
            sys.exit(f"{n}.tex has numbers without a source: {sorted(set(stray))}")
    if not latex_tool("pdflatex"):
        print("No LaTeX found: the papers were checked but not compiled.")
        return
    for n in sources:
        compile_paper(n)


def main(options):
    if "--quick" not in options:
        checksums()
        if "--check" not in options:
            script(["analyse.py"])
            script(["training_luck.py"])
        elif analysis_again() != [RESULTS.read_bytes(), (ROOT / "results/training_luck.json").read_bytes()]:
            sys.exit("the new analysis does not match results/results.json or training_luck.json, which were left as they are")
        script(["data_report.py"])
    r = load(RESULTS) | {"luck": load(ROOT / "results/training_luck.json"), "two": load(ROOT / "results/results_2.json"), "two_check": load(ROOT / "results/round2_check.json"),
                          "front": load(ROOT / "results/ecg_front_end.json"), "circuit": load(ROOT / "results/ecg_circuit.json")}
    made = write_tables(r)
    write_readme(made)
    script(["figures.py"], ["model_card.py"])
    write_snippets()
    papers(r)
    print("BUILD-DONE")


if __name__ == "__main__":
    main(sys.argv[1:])
