"""Draw every result figure from results/results.json (runs on the laptop).

Usage: python scripts/figures.py [PREPARED_DATA_FOLDER]    the folder is only needed for the picture gallery
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warnlight import look  # noqa: E402
from warnlight.look import AQUA, AXIS, BLUE, GREY, INK, ORANGE, SOFT, WIDTH, YELLOW, plt  # noqa: E402

OUT = ROOT / "paper/figures"
NAMES = {"xray": "X-ray", "ct": "CT", "ultrasound": "Ultrasound", "ecg": "ECG"}
RECIPE = {"combined": ("A, lower rank", ORANGE), "gated": ("B, gate", BLUE)}
KIND = {"gaussian_noise": "Gaussian noise", "speckle_noise": "speckle", "shot_noise": "shot noise", "impulse_noise": "impulse noise", "gaussian_blur": "blur", "motion_blur": "motion blur",
        "brightness_up": "brighter", "brightness_down": "darker", "contrast_up": "more contrast", "contrast_down": "less contrast", "gamma_up": "gamma up", "gamma_down": "gamma down",
        "pixelate": "pixelated", "jpeg": "JPEG", "baseline_wander": "baseline drift", "muscle": "muscle", "electrode_motion": "electrode", "mains_hum": "mains hum", "dropout": "gaps", "coarse_adc": "coarse converter"}
LEVELS = "12345"
R = json.loads((ROOT / "results/results.json").read_text(encoding="utf-8")) if (ROOT / "results/results.json").exists() else {}
USED = {k: v for k, v in NAMES.items() if k in R}


def panels(rows=1, height=2.0, **kw):
    fig, axes = plt.subplots(rows, len(USED), figsize=(WIDTH, height), layout="constrained", squeeze=False, **kw)
    return fig, axes


def main_result():
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7), layout="constrained")
    ax.axvspan(-10, 10, color="#efefef", lw=0)
    ax.axvline(0, color=AXIS, lw=1)
    rows = list(USED)[::-1]
    for i, n in enumerate(rows):
        for shift, (k, (_, colour)) in zip((0.17, -0.17), RECIPE.items()):
            m = R[n]["main"][k]
            low, mid, high = (100 * m[c] for c in ("relative_low", "relative", "relative_high"))
            ax.plot([low, high], [i + shift] * 2, color=colour, lw=2)
            ax.plot(mid, i + shift, "o", color=colour, ms=7, mec="white", mew=1.2)
            ax.annotate(m["verdict"], (1.01, i + shift), xycoords=("axes fraction", "data"), va="center", fontsize=7.5, color=INK)
    for k, (label, colour) in RECIPE.items():
        ax.plot([], [], "o-", color=colour, ms=6, label=f"Recipe {label}")
    ax.set(yticks=range(len(rows)), yticklabels=[NAMES[n] for n in rows], ylim=(-0.55, len(rows) - 0.45), xlabel="Change in the risk of a missed mistake, compared with confidence alone (%)")
    ax.tick_params(axis="y", labelcolor=INK, length=0)
    ax.grid(axis="y", visible=False)
    ax.legend(ncols=2, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    ax.text(1.01, len(rows) - 0.5, "Verdict", transform=ax.get_yaxis_transform(), fontsize=7.5, color=SOFT, va="bottom")
    ax.annotate("\u2190 quality check helps", (0, -0.27), xycoords="axes fraction", fontsize=7.5, color=SOFT)
    ax.annotate("quality check harms \u2192", (1, -0.27), xycoords="axes fraction", fontsize=7.5, color=SOFT, ha="right")
    look.save(fig, OUT, "main_result")


def two_rounds():
    """Recipe B in both rounds. Error bars count new patients and new training runs in every row (95 %)."""
    one, two = (json.loads((ROOT / f"results/{f}.json").read_text(encoding="utf-8")) for f in ("training_luck", "results_2"))
    sets = (("round one, trained without noise", GREY, 0.24, lambda n: one[n]["95"]), ("round two, trained without noise", BLUE, 0, lambda n: two["inputs"][n]["clean"]["main_95"]),
            ("round two, trained with noise", ORANGE, -0.24, lambda n: two["inputs"][n]["noise"]["main_95"]))
    fig, ax = plt.subplots(figsize=(WIDTH, 3.1), layout="constrained")
    ax.axvspan(-10, 10, color="#efefef", lw=0)
    ax.axvline(0, color=AXIS, lw=1)
    rows, edge = list(USED)[::-1], 150
    for label, colour, shift, get in sets:
        ax.plot([], [], "o-", color=colour, ms=6, label=label)
        for i, n in enumerate(rows):
            m = get(n)
            low, mid, high = (100 * m[c] for c in ("relative_low", "relative", "relative_high"))
            if mid > edge:  # far outside the picture: say so instead of stretching the axis
                ax.annotate(f"{mid:+.0f} % ({low:+.0f} to {high:+.0f}) \u2192", (edge - 2, i + shift), ha="right", va="center", fontsize=7.5, color=INK)
                continue
            ax.plot([low, high], [i + shift] * 2, color=colour, lw=2)
            ax.plot(mid, i + shift, "o", color=colour, ms=6.5, mec="white", mew=1.1)
    ax.set(yticks=range(len(rows)), yticklabels=[NAMES[n] for n in rows], ylim=(-0.5, len(rows) - 0.5), xlim=(-70, edge), xlabel="Change in the risk of a missed mistake with recipe B (%)")
    ax.tick_params(axis="y", labelcolor=INK, length=0)
    ax.grid(axis="y", visible=False)
    ax.legend(ncols=3, loc="lower left", bbox_to_anchor=(-0.02, 1.0), borderaxespad=0.2, columnspacing=1.2, handlelength=1.6)
    ax.annotate("\u2190 quality check helps", (0, -0.23), xycoords="axes fraction", fontsize=7.5, color=SOFT)
    ax.annotate("quality check harms \u2192", (1, -0.23), xycoords="axes fraction", fontsize=7.5, color=SOFT, ha="right")
    look.save(fig, OUT, "two_rounds")


def levels():
    fig, axes = panels(2, 3.4, sharex=True, sharey="row")
    show = {"calibrated": ("confidence alone", GREY), "gated": ("recipe B", BLUE), "quality": ("quality alone", YELLOW)}
    for j, n in enumerate(USED):
        x = range(6)
        cell = [R[n]["levels"][str(i)] for i in x]
        axes[0, j].plot(x, [100 * c["accuracy"] for c in cell], "o-", color=INK, ms=4)
        axes[0, j].set(title=NAMES[n], ylim=(0, 102))
        for k, (label, colour) in show.items():
            axes[1, j].plot(x, [100 * c[k]["flagged"] for c in cell], "o-", color=colour, ms=4, label=label)
        axes[1, j].set(xticks=x, ylim=(0, 102))
    axes[0, 0].set_ylabel("AI is right (%)")
    axes[1, 0].set_ylabel("Light is on (%)")
    fig.supxlabel("Damage level (0 is undamaged)", fontsize=8, color=SOFT)
    fig.legend(*axes[1, 0].get_legend_handles_labels(), ncols=3, loc="outside upper center")
    look.save(fig, OUT, "levels")


def damage_map():
    fig, axes = panels(1, 3.3)
    top = max(abs(1e3 * (c["gated"]["augrc"] - c["calibrated"]["augrc"])) for n in USED for k in R[n]["kinds"].values() for c in k.values())
    paint = plt.matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#0e3d7e", "#338ced", "#efefef", "#eb6263", "#8f1d1e"])
    for ax, n in zip(axes[0], USED):
        kinds = list(R[n]["kinds"])
        v = np.array([[1e3 * (R[n]["kinds"][k][lv]["gated"]["augrc"] - R[n]["kinds"][k][lv]["calibrated"]["augrc"]) for lv in LEVELS] for k in kinds])
        im = ax.imshow(v, cmap=paint, vmin=-top, vmax=top, aspect="auto")
        ax.set(title=NAMES[n], xticks=range(5), xticklabels=LEVELS, yticks=range(len(kinds)), yticklabels=[KIND[k] for k in kinds])
        ax.set_xticks(np.arange(4) + 0.5, minor=True)
        ax.set_yticks(np.arange(len(kinds) - 1) + 0.5, minor=True)
        ax.grid(False)
        ax.grid(which="minor", color="white", lw=1.2)
        ax.tick_params(which="both", length=0, labelsize=6.3)
        ax.spines[:].set_visible(False)
    bar = fig.colorbar(im, ax=axes[0], location="bottom", shrink=0.5, aspect=35, pad=0.03)
    bar.set_label("AUGRC \u00d7 1000, recipe B minus confidence alone (blue: B is better)", fontsize=7.5)
    bar.outline.set_visible(False)
    look.save(fig, OUT, "damage_map")


def one_kind():
    fig, axes = panels(1, 3.2, sharex=True)
    for ax, n in zip(axes[0], USED):
        v = R[n]["one_kind"]
        order = sorted(v, key=lambda k: -v[k]["gated"])
        ax.axvspan(-10, 10, color="#efefef", lw=0)
        ax.axvline(0, color=AXIS, lw=1)
        for r, (label, colour) in RECIPE.items():
            ax.plot([100 * v[k][r] for k in order], range(len(order)), "o", color=colour, ms=5, mec="white", mew=0.8, label=f"Recipe {label}")
        ax.set(title=NAMES[n], yticks=range(len(order)), yticklabels=[KIND[k] for k in order], ylim=(-0.6, len(order) - 0.4))
        ax.tick_params(axis="y", length=0, labelsize=6.3, labelcolor=INK)
        ax.grid(axis="y", visible=False)
    fig.supxlabel("Change in AUGRC on clean inputs mixed with one damage type (%)", fontsize=8, color=SOFT)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncols=2, loc="outside upper center")
    look.save(fig, OUT, "one_kind")


def why():
    fig, axes = panels(1, 2.2, sharey=True, sharex=True)
    for ax, n in zip(axes[0], USED):
        base = R[n]["levels"]["0"]["accuracy"]
        lost = [100 * (base - c["accuracy"]) for k in R[n]["kinds"].values() for c in k.values()]
        seen = [100 * c["quality"]["flagged"] for k in R[n]["kinds"].values() for c in k.values()]
        ax.plot(lost, seen, "o", color=BLUE, ms=5, mec="white", mew=0.7, alpha=0.9)
        ax.axhline(100 * R[n]["levels"]["0"]["quality"]["flagged"], color=SOFT, lw=1, ls=(0, (6, 4)))
        ax.set(title=NAMES[n], ylim=(0, 104))
    axes[0, 0].set_ylabel("Flagged by quality (%)")
    fig.supxlabel("Accuracy lost to the damage (percentage points)", fontsize=8, color=SOFT)
    look.save(fig, OUT, "why")


def mix():
    """AUGRC of a mix is an exact quadratic in the damaged share, so three known values give the whole curve."""
    share = np.linspace(0, 1, 101)
    fig, axes = panels(1, 2.1, sharey=True, sharex=True)
    for ax, n in zip(axes[0], USED):
        curve = lambda k: np.polyval(np.polyfit([0, 0.5, 1], [R[n]["scores"][k][c] for c in ("augrc_clean", "augrc", "augrc_damaged")], 2), share)
        base = curve("calibrated")
        ax.axhspan(-10, 10, color="#efefef", lw=0)
        ax.axhline(0, color=AXIS, lw=1)
        for k, (label, colour) in RECIPE.items():
            ax.plot(100 * share, 100 * (curve(k) / base - 1), color=colour, label=f"Recipe {label}")
        ax.set(title=NAMES[n], xticks=(0, 50, 100))
    axes[0, 0].set_ylabel("Change in AUGRC (%)")
    fig.supxlabel("Share of damaged inputs (%)", fontsize=8, color=SOFT)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncols=2, loc="outside upper center")
    look.save(fig, OUT, "mix")


SCORES = {"random": "random", "quality": "quality alone", "familiarity": "familiarity alone", "combined": "A: confidence + quality", "gated": "B: confidence, quality gate", "mean_rank": "mean of ranks", "mean_z": "mean of z-scores",
          "familiarity_combined": "A with familiarity", "familiarity_gated": "B with familiarity", "calibrated": "confidence (calibrated)", "committee": "committee of five", "committee_gated": "committee, quality gate", "damage_detector": "perfect damage detector*",
          "reference_confidence": "reference, no quality*", "reference": "reference, with quality*"}


def all_scores():
    fig, axes = panels(1, 3.4, sharey=True)
    names = list(SCORES)[::-1]
    for ax, n in zip(axes[0], USED):
        s = R[n]["scores"]
        ax.axvline(1e3 * s["calibrated"]["augrc"], color=SOFT, lw=1, ls=(0, (6, 4)))
        for i, k in enumerate(names):
            colour = {"gated": BLUE, "combined": ORANGE, "calibrated": INK}.get(k, GREY)
            ax.plot(1e3 * np.array(s[k]["augrc_95"]), [i, i], color=colour, lw=1.6)
            ax.plot(1e3 * s[k]["augrc"], i, "o", color=colour, ms=5, mec="white", mew=0.8)
        ax.set(title=NAMES[n], yticks=range(len(names)), yticklabels=[SCORES[k] for k in names], xlim=(0, None))
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0, labelsize=7, labelcolor=INK)
    fig.supxlabel("AUGRC \u00d7 1000, with 95 % bootstrap intervals (lower is better)", fontsize=8, color=SOFT)
    look.save(fig, OUT, "all_scores")


def calibration():
    fig, axes = panels(1, 2.0, sharey=True, sharex=True)
    for ax, n in zip(axes[0], USED):
        ax.plot(range(6), [100 * R[n]["levels"][str(i)]["calibration_error"] for i in range(6)], "o-", color=BLUE, ms=4)
        ax.set(title=NAMES[n], xticks=range(6))
    axes[0, 0].set_ylim(0, None)  # after all four inputs are drawn, since they share the axis
    axes[0, 0].set_ylabel("Calibration error (%)")
    fig.supxlabel("Damage level (0 is undamaged)", fontsize=8, color=SOFT)
    look.save(fig, OUT, "calibration")


def lungs():
    r = R["lungs"]
    names = {"unet": ("U-Net", BLUE), "threshold": ("brightness method", ORANGE), "template": ("average shape", AQUA)}
    worst = min(r["kinds"], key=lambda k: r["kinds"][k]["5"]["unet"]["mean"])
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.2), layout="constrained", sharey=True)
    for ax, (title, cells) in zip(axes, (("All damage types", r["levels"]), ("Pixelated", r["kinds"]["pixelate"]), (KIND[worst].capitalize(), r["kinds"][worst]))):
        for k, (label, colour) in names.items():
            c = [r["clean"][k]] + [cells[lv][k] for lv in LEVELS]
            ax.fill_between(range(6), [v["low"] for v in c], [v["high"] for v in c], color=colour, alpha=0.12, lw=0)
            ax.plot(range(6), [v["mean"] for v in c], "o-", color=colour, ms=4, label=label)
        ax.set(title=title, xticks=range(6), ylim=(0.5, 1.0))
    axes[0].set_ylabel("Dice (1 is perfect)")
    fig.supxlabel("Damage level (0 is undamaged)", fontsize=8, color=SOFT)
    fig.legend(*axes[0].get_legend_handles_labels(), ncols=3, loc="outside upper center")
    look.save(fig, OUT, "lungs")


def patients():
    p = R["ecg"]["patients"]
    order = sorted(p, key=lambda k: p[k]["accuracy"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 3.0), layout="constrained", sharey=True)
    for ax, k, colour, title in ((a, "accuracy", INK, "AI is right, clean signal (%)"), (b, "flagged_by_quality", YELLOW, "Clean beats flagged by quality (%)")):
        ax.barh(range(len(order)), [100 * p[r][k] for r in order], height=0.62, color=colour)
        ax.set(xlim=(0, 100), xlabel=title, yticks=range(len(order)), yticklabels=order)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0, labelsize=6.5)
    b.axvline(10, color=SOFT, lw=1, ls=(0, (6, 4)))
    b.text(12, len(order) - 0.6, "10 % was intended", color=SOFT, fontsize=7, va="center")
    a.set_ylabel("Test recording")
    look.save(fig, OUT, "patients")


def gallery(folder):
    """Training pictures only, chosen by eye; no ultrasound text is visible. CT is left out because we share no CT images."""
    from warnlight import damage, ecg

    rows = [("xray", "gaussian_noise"), ("xray", "contrast_down"), ("ultrasound", "motion_blur")]
    fig, axes = plt.subplots(4, 4, figsize=(WIDTH, 6.2), layout="constrained")
    for ax, level in zip(axes[0], (0, 1, 3, 5)):
        ax.set_title("Undamaged" if level == 0 else f"Level {level}")
    for i, (n, kind) in enumerate(rows):
        z = np.load(folder / f"{n}.npz")
        index = np.nonzero(z["part"] == "train")[0][5] if n == "xray" else GALLERY_ULTRASOUND
        assert z["part"][index] == "train"
        x = z["images"][index]
        for ax, level in zip(axes[i], (0, 1, 3, 5)):
            ax.imshow(damage.damage_image(x, n, kind, level, seed=0) if level else x, cmap="gray", vmin=0, vmax=255)
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
        axes[i, 0].set_ylabel(f"{NAMES[n]}\n{KIND[kind]}", color=INK)
    z = np.load(folder / "ecg.npz")
    sig, beats = z["sig_119"].astype(float), z["beat_119"]
    noises = {"muscle": z["noise_muscle"].astype(float)}
    s = slice(60 * ecg.FS, 63 * ecg.FS)
    for ax, level in zip(axes[3], (0, 1, 3, 5)):
        ax.plot(np.arange(3 * ecg.FS) / ecg.FS, ecg.damage_ecg(sig, beats, "muscle", level, noises, seed=119)[s], color=BLUE, lw=0.9)
        ax.set(ylim=(-4, 4), yticks=[], xticks=(0, 1, 2, 3), xlabel="seconds")
        ax.grid(False)
    axes[3, 0].set_ylabel("ECG\nmuscle", color=INK)
    look.save(fig, OUT, "gallery")


GALLERY_ULTRASOUND = 144


def recipes():
    """The warning score of both recipes for every pair of ranks. Lines: equal scores. Dark: least trusted."""
    c, q = np.meshgrid(np.linspace(0, 1, 401), np.linspace(0, 1, 401))
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.4), layout="constrained", sharey=True)
    paint = plt.matplotlib.colors.LinearSegmentedColormap.from_list("t", ["#0e3d7e", "#338ced", "#f3f7fc"])
    for ax, v, title in zip(axes, (c, np.minimum(c, q), np.minimum(c, q / 0.05)), ("Confidence alone", "Recipe A, lower rank", "Recipe B, gate")):
        ax.imshow(np.minimum(v, 1), origin="lower", extent=(0, 1, 0, 1), cmap=paint, vmin=0, vmax=1, aspect="auto")
        ax.contour(c, q, v, levels=[0.1], colors=ORANGE, linewidths=1.6)
        ax.set(title=title, xlabel="Rank of confidence", xticks=(0, 0.5, 1), yticks=(0, 0.5, 1))
        ax.grid(False)
    axes[0].set_ylabel("Rank of quality")
    look.save(fig, OUT, "recipes")


def toy_curves():
    """The invented example of the background section: ten answers, of which b, h and j are wrong."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.2), layout="constrained", sharey=True)
    for ax, order, colour, title in zip(axes, ("abcdefghij", "acdefghibj"), (ORANGE, BLUE), ("First score: b is trusted early", "Second score: b is trusted late")):
        risk = np.r_[0, np.cumsum([x in "bhj" for x in order])] / 10
        cover = np.arange(11) / 10
        ax.fill_between(cover, risk, color=colour, alpha=0.18, lw=0)
        ax.plot(cover, risk, "o-", color=colour, ms=4)
        for i, x in enumerate(order, 1):
            if x in "bhj":
                ax.annotate(x, (cover[i], risk[i]), (-3, 5), textcoords="offset points", fontsize=8, ha="right")
        ax.text(0.03, 0.31, f"area {np.trapezoid(risk, cover):.3f}", fontsize=8, color=SOFT)
        ax.set(title=title, xlabel="Share of answers accepted", ylim=(0, 0.35))
    axes[0].set_ylabel("Accepted and wrong")
    look.save(fig, OUT, "toy_curves")


def silent():
    """Mistakes on damaged inputs that were made while sure, in both rounds (networks trained without noise)."""
    check = json.loads((ROOT / "results/round2_check.json").read_text(encoding="utf-8"))
    two = json.loads((ROOT / "results/results_2.json").read_text(encoding="utf-8"))["inputs"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.5), width_ratios=(1, 1.25), layout="constrained")
    for i, n in enumerate(list(USED)[::-1]):
        for shift, v, colour in ((0.19, R[n]["sure_mistakes"]["damaged"], GREY), (-0.19, check[n]["clean"]["sure_mistakes_damaged"], BLUE)):
            a.barh(i + shift, 100 * v, height=0.34, color=colour)
            a.text(100 * v + 1.5, i + shift, f"{100 * v:.0f}", va="center", fontsize=7)
    a.set(title="Mistakes made while sure (%)", yticks=range(len(USED)), yticklabels=[USED[n] for n in list(USED)[::-1]], xlim=(0, 95))
    a.grid(axis="y", visible=False)
    a.tick_params(axis="y", length=0, labelcolor=INK)
    a.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (GREY, BLUE)], ["round one", "round two"], loc="lower right")
    for n, style in (("xray", "-"), ("ct", "--")):
        for v, colour, words in (("clean", GREY, "trained without noise"), ("noise", ORANGE, "trained with noise")):
            y = [two[n][v]["accuracy"]["clean"]] + [two[n][v]["kinds"]["gaussian_noise"]["accuracy"][lv] for lv in "135"]
            b.plot((0, 1, 3, 5), 100 * np.array(y), style, marker="o", ms=4, color=colour, label=f"{USED[n]}, {words}")
    b.set(title="Right answers under Gaussian noise, round two (%)", xlabel="Level of noise (0 is none)", xticks=(0, 1, 3, 5), ylim=(40, 102))
    b.legend(fontsize=6.5, loc="lower left")
    look.save(fig, OUT, "silent")


def foretold():
    """Round two: the change that the trial saw on validation inputs against the change measured on test inputs."""
    two = json.loads((ROOT / "results/results_2.json").read_text(encoding="utf-8"))["inputs"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.8), layout="constrained")
    for ax, version, title in zip(axes, ("clean", "noise"), ("Networks trained without noise", "Networks trained with noise")):
        for (n, words), colour in zip(NAMES.items(), (BLUE, ORANGE, AQUA, YELLOW)):
            k = two[n][version]["kinds"].values()
            ax.plot([c["trial"] for c in k], [c["measured"] for c in k], "o", color=colour, ms=5, mec="white", mew=0.7, label=words)
        ends = ax.get_xlim()
        ax.axhline(0, color=AXIS, lw=1)
        ax.axvline(0, color=AXIS, lw=1)
        ax.plot(ends, ends, color=SOFT, lw=1, ls=(0, (6, 4)))
        ax.set(title=title, xlabel="Foretold by the trial (log change)")
    axes[0].set_ylabel("Measured on test inputs")
    axes[0].legend(loc="upper left")
    look.save(fig, OUT, "foretold")

if __name__ == "__main__":
    for draw in (main_result, recipes, toy_curves, silent, foretold, two_rounds, levels, damage_map, one_kind, why, mix, all_scores, calibration):
        draw()
    if "lungs" in R:
        lungs()
    if "ecg" in R:
        patients()
    if len(sys.argv) > 1:
        gallery(Path(sys.argv[1]))
    print("drawn:", ", ".join(sorted(p.stem for p in OUT.glob("*.pdf"))))
