"""Pictures of real examples for the long manuscript (runs on the laptop).

Usage: python scripts/pictures.py PREPARED_DATA_FOLDER     the folder holds xray.npz, ultrasound.npz and ecg.npz
Shows training or validation inputs only. CT is left out because we share no CT images. Needs models/xray_0.pt.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from figures import GALLERY_ULTRASOUND, KIND  # noqa: E402
from warnlight import damage, ecg, light, look, scores, store  # noqa: E402
from warnlight.look import BLUE, GREY, INK, ORANGE, SOFT, WIDTH, plt  # noqa: E402

OUT, LEVEL = ROOT / "paper/figures", 4


def frame(ax, x, title):
    ax.imshow(x, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=7, loc="center", weight="normal")
    ax.set(xticks=[], yticks=[])
    ax.spines[:].set_visible(False)


def every_kind(folder, name, rows, columns, height):
    """One training picture, undamaged and with every kind of damage at level 4."""
    z = np.load(folder / f"{name}.npz")
    index = GALLERY_ULTRASOUND if name == "ultrasound" else np.nonzero(z["part"] == "train")[0][5]
    assert z["part"][index] == "train"
    x = z["images"][index]
    fig, axes = plt.subplots(rows, columns, figsize=(WIDTH, height), layout="constrained")
    kinds = [None, *damage.IMAGE_SETTINGS[name]]
    for ax, kind in zip(axes.flat, kinds):
        frame(ax, x if kind is None else damage.damage_image(x, name, kind, LEVEL, seed=0), "undamaged" if kind is None else KIND[kind])
    for ax in axes.flat[len(kinds):]:
        ax.set_visible(False)
    look.save(fig, OUT, f"every_{name}")


def every_ecg(folder):
    """Five seconds of training record 119, undamaged and with every kind of damage at level 4."""
    z = np.load(folder / "ecg.npz")
    sig, beats = z["sig_119"].astype(float), z["beat_119"]
    noises = {k: z[f"noise_{k}"].astype(float) for k in ecg.RECORDED_NOISE}
    s, t = slice(60 * ecg.FS, 65 * ecg.FS), np.arange(5 * ecg.FS) / ecg.FS
    fig, axes = plt.subplots(7, 1, figsize=(WIDTH, 6.0), sharex=True, layout="constrained")
    for ax, kind in zip(axes, [None, *ecg.ECG_KINDS]):
        y = sig if kind is None else ecg.damage_ecg(sig, beats, kind, LEVEL, noises, seed=119)
        ax.plot(t, y[s] - np.median(sig[s]), color=GREY if kind is None else BLUE, lw=0.9)
        ax.set_ylabel("undamaged" if kind is None else KIND[kind], fontsize=7, rotation=0, ha="right", va="center", color=INK)
        ax.set(yticks=[], ylim=(-3.5, 4.5))
    axes[-1].set_xlabel("Time (s)")
    look.save(fig, OUT, "every_ecg")


def through_the_light():
    """One healthy validation X-ray and what the AI, both ranks and the light make of it as noise grows."""
    import torch

    from warnlight import models
    from warnlight.quality import IMAGE_MEASURES, image_quality

    pack, s = np.load(ROOT / "app/examples.npz"), json.loads((ROOT / "app/settings.json").read_text())["xray"]
    net = models.build("xray", 2, pretrained=False)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(ROOT / "models/xray_0.pt", map_location="cpu").items()})
    net.eval()
    x = pack["xray_images"][np.nonzero(pack["xray_labels"] == 0)[0][0]]  # the first healthy example of the app
    q = light.quality_score(s)
    fig, axes = plt.subplots(3, 4, figsize=(WIDTH, 4.9), layout="constrained", height_ratios=(2.2, 1, 1.1))
    for j, level in enumerate((0, 1, 3, 5)):
        y = damage.damage_image(x, "xray", "gaussian_noise", level, seed=0)
        with torch.no_grad():
            logits = net(models.to_input(torch.tensor(y[None])))[0].numpy()
        found = image_quality(y)
        measures = np.array([found[k] for k in IMAGE_MEASURES])
        verdict, p = light.judge(logits, measures, s), scores.softmax(logits / s["temperature"])
        frame(axes[0, j], y, "undamaged" if level == 0 else f"Gaussian noise, level {level}")
        axes[0, j].set_xlabel(f"AI: {('normal', 'pneumonia')[verdict['answer']]}, {100 * verdict['confidence']:.0f} % sure\nlight {'ON' if verdict['light_on'] else 'off'}", color=INK, fontsize=7)
        axes[1, j].barh((1, 0), 100 * p, color=(BLUE, ORANGE), height=0.6)
        axes[1, j].set(yticks=(1, 0), yticklabels=("normal", "pneumonia") if j == 0 else ("", ""), xlim=(0, 100), xlabel="Confidence (%)")
        d = q.parts(measures).reshape(2, -1).max(0)
        axes[2, j].barh(range(len(d)), np.minimum(d, 12), color=[ORANGE if v > 1 else GREY for v in d], height=0.6)
        axes[2, j].axvline(1, color=SOFT, lw=1, ls=(0, (6, 4)))
        axes[2, j].set(yticks=range(len(d)), yticklabels=[m.replace("_", " ") for m in IMAGE_MEASURES] if j == 0 else [""] * len(d), xlim=(0, 12), xlabel="Distance from normal")
        for ax in axes[1:, j]:
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="y", length=0, labelcolor=INK, labelsize=7)
        print(level, verdict, measures.round(3), d.round(1))
    look.save(fig, OUT, "through_the_light")


def risk_curves():
    """Generalised risk against the share accepted on the main mix, averaged over the five networks."""
    from warnlight.experiment import mix_weights

    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.3), layout="constrained")
    share = np.linspace(0, 1, 201)
    for ax, n in zip(axes, ("xray", "ct", "ultrasound", "ecg")):
        d = store.load(ROOT / "results/predictions", n)
        q, qr = (scores.QualityScore(d["quality_reference"])(d[k]) for k in ("quality", "quality_reference"))
        w, lines = mix_weights([str(c) for c in d["conditions"]], len(d["labels"]), 0.5).ravel(), {"confidence alone": [], "recipe B": []}
        for i in range(5):
            z, valid = d["logits"][:, i] / 1000, d["valid_logits"][i] / 1000
            t = scores.fit_temperature(valid, d["valid_labels"])
            c, cv = scores.softmax(z / t).max(-1), scores.softmax(valid / t).max(-1)
            wrong = (z.argmax(-1) != d["labels"]).ravel()
            for k, v in zip(lines, (c, scores.gate(c, q, cv, qr))):
                accepted, missed = scores._accept_curve(v.ravel(), wrong, w)
                lines[k].append(np.interp(share, accepted, missed))
        for (k, v), colour in zip(lines.items(), (GREY, BLUE)):
            ax.plot(100 * share, 100 * np.mean(v, 0), color=colour, label=k)
        ax.set(title={"xray": "X-ray", "ct": "CT", "ultrasound": "Ultrasound", "ecg": "ECG"}[n], xticks=(0, 50, 100), ylim=(0, None))
    axes[0].set_ylabel("Accepted and wrong (%)")
    fig.supxlabel("Share of inputs accepted (%)", fontsize=8, color=SOFT)
    fig.legend(*axes[0].get_legend_handles_labels(), ncols=2, loc="outside upper center")
    look.save(fig, OUT, "risk_curves")


def beat_in_step(folder):
    """How long the circuit delays each frequency, and a wide (V) beat of validation record 223 before and after."""
    from scipy.signal import freqz

    from warnlight import front_end as fe

    f = np.geomspace(0.5, 45, 400)
    turn = lambda h, h_next: -np.angle(h_next / h) / (2 * np.pi * f * 1e-4) * 1000
    seen = lambda f, both: fe.response(f) * (freqz(*fe.notch_design(), f, fs=360)[1] if both else 1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.6), width_ratios=(1, 1.4), layout="constrained")
    for both, colour, words in ((True, BLUE, "circuit and 50 Hz filter"), (False, GREY, "circuit")):
        a.loglog(f, turn(seen(f, both), seen(f * 1.0001, both)), color=colour, label=words)
    a.set(title="Delay (ms)", xlabel="Frequency (Hz)", xticks=(1, 10), xticklabels=("1", "10"), yticks=(10, 100), yticklabels=("10", "100"))
    a.legend(loc="upper right")
    z = np.load(folder / "ecg.npz")
    sig, at = z["sig_223"].astype(float), z["beat_223"][np.nonzero(z["group_223"] == "V")[0][20]]
    volts = fe.amplify(sig, ecg.FS) / 1000
    late = fe.notch(fe.to_millivolts(fe.convert(volts, fe.CONVERTERS["nano"]), fe.CONVERTERS["nano"]))
    t = np.arange(-180, 288) / ecg.FS
    for x, colour, style, words in ((sig, GREY, "-", "recording"), (late, ORANGE, "-", "after circuit and 50 Hz filter"), (fe.undo_delay(late, ecg.FS), BLUE, (0, (4, 2)), "the same, delays undone")):
        x = ecg.filter_ecg(x)[at - 180 : at + 288]
        b.plot(t, x, color=colour, ls=style, lw=1.6, label=words)
    b.set(title="A V beat (mV)", xlabel="Time (s)", ylim=(None, b.get_ylim()[1] * 2.3))
    b.legend(loc="upper right")
    look.save(fig, OUT, "beat_in_step")


if __name__ == "__main__":
    data = Path(sys.argv[1])
    every_kind(data, "xray", 2, 7, 2.3)
    every_kind(data, "ultrasound", 2, 4, 3.5)
    every_ecg(data)
    through_the_light()
    risk_curves()
    beat_in_step(data)
