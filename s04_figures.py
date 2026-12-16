# Figures: W1 against instrument time, one sample's distributions, the reactor-log prior, and
# what the microscope sees (a survey frame and a zoom frame with the measured tubes).
import json
import pathlib
import re
import tomllib
import warnings
import numpy as np
import matplotlib
import temtwin
from scipy import ndimage as ndi
from skimage.filters import sato
from skimage.morphology import skeletonize
from skimage.transform import probabilistic_hough_line
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# --- settings ---
DATA = "data"
RES = "results"
FIG = "figures"
DPI = 150
INK = "#222222"
MUTED = "#9a9a9a"
BLUE = "#2a6fdb"
ORANGE = "#e07b28"
GREEN = "#2e9d5b"
EXAMPLE = "eval/S2"
FRAME_SAMPLE = ("train", "S4")
FRAME_SEED = 5

warnings.filterwarnings("ignore")
pathlib.Path(FIG).mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED})
est = json.load(open(RES + "/estimates.json"))
prior = json.load(open(RES + "/prior.json"))
summ = est["summary"]["eval"]
T = summ["checkpoints"]

# --- figure 1: mean W1 against instrument time on the eval samples ---
fig, ax = plt.subplots(figsize=(5.6, 3.8))
ax.plot(T, summ["prior"], "-", color=ORANGE, lw=2, label="reactor-log prior (no imaging)")
ax.plot(T, summ["prior_recalibrated"], "--", color=ORANGE, lw=1.5, label="prior, recalibrated on train")
mt = [t for t, v in zip(T, summ["measured"]) if v is not None]
mv = [v for v in summ["measured"] if v is not None]
ax.plot(mt, mv, "o-", color=MUTED, label="measured diameters only")
ax.plot(T, summ["fused"], "o-", color=BLUE, lw=2, label="fused (weights learned on train)")
ax.plot([summ["stop_mean_t"]], [summ["stop_mean_w1"]], "*", color=GREEN, ms=14,
        label="stopping rule (mean over samples)")
ax.set_xlabel("instrument time per sample (s)")
ax.set_ylabel("1-Wasserstein distance to truth (nm)")
ax.set_title("25 eval samples (other syntheses than training)", fontsize=9)
ax.legend(frameon=False, fontsize=7.5)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG + "/fig1_w1_vs_time.png", dpi=DPI)
plt.close(fig)

# --- figure 2: how good the reactor-log prior is, before any imaging ---
fig, ax = plt.subplots(figsize=(4.2, 3.8))
w1p = [est["per_sample"][k]["curves"]["prior"][0] for k in est["per_sample"]]
ax.hist([w for k, w in zip(est["per_sample"], w1p) if k.startswith("eval")], bins=12, color=BLUE,
        alpha=0.85, label="eval")
ax.hist([w for k, w in zip(est["per_sample"], w1p) if k.startswith("train")], bins=12,
        histtype="step", color=INK, label="train (leave-one-out)")
ax.set_xlabel("W1 of the prior alone (nm)")
ax.set_ylabel("samples")
ax.set_title("Prior from the reactor log, before any imaging", fontsize=9)
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG + "/fig2_prior.png", dpi=DPI)
plt.close(fig)

# --- figure 3: one eval sample's distributions after 120 s ---
run = json.load(open(RES + "/runs/" + EXAMPLE.replace("/", "_") + ".json"))
d_meas = np.array([m["d_nm"] for m in run["measurements"]])
per = est["per_sample"][EXAMPLE]
fig, ax = plt.subplots(figsize=(5.2, 3.6))
bins = np.linspace(0, 16, 65)
if len(d_meas):
    ax.hist(d_meas, bins=bins, density=True, color=MUTED, alpha=0.6,
            label="measured tubes (n = %d)" % len(d_meas))
txt = pathlib.Path(DATA, EXAMPLE + ".toml").read_text()

kinds = [k for c in tomllib.loads(txt)["cnt"] for k in c["kind"]]
xx = np.linspace(0.3, 16, 400)
dens = np.zeros_like(xx)
for k in kinds:
    m, s_ = k["d"]
    dens += k["weight"] * np.exp(-0.5 * ((np.log(xx) - np.log(m)) / s_) ** 2) / (xx * s_ * np.sqrt(2 * np.pi))
dens /= sum(k["weight"] for k in kinds)
ax.plot(xx, dens, color=INK, lw=2, label="truth")
ax.set_xlabel("outer diameter (nm)")
ax.set_ylabel("density")
ax.set_title("%s: W1 prior %.2f, measured %s, fused %.2f nm" % (
    EXAMPLE, per["curves"]["prior"][-1],
    "%.2f" % per["curves"]["measured"][-1] if per["curves"]["measured"][-1] is not None else "-",
    per["curves"]["fused"][-1]), fontsize=8.5)
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG + "/fig3_example.png", dpi=DPI)
plt.close(fig)

# --- figure 4: what the agent sees: a survey frame and a zoom frame with detected lines ---
folder, name = FRAME_SAMPLE
scope, _t = temtwin.open(folder + "-" + name,
                         samples=[pathlib.Path(DATA, folder, name + ".toml").read_text()], n=512)
rng = np.random.default_rng(FRAME_SEED)
frames = []
for attempt in range(30):
    pos = rng.uniform(-2e-5, 2e-5, 2)
    scope.move_to(float(pos[0]), float(pos[1]))
    scope.set({"mag": 2e4, "obj.focus": -1e-6, "c2": 21.2})
    fr = scope.acquire(0.25)
    a = fr.data.astype(float)
    a = a / np.maximum(ndi.gaussian_filter(a, 30), 1e-9)
    a = ndi.gaussian_filter(a, 1.0)
    r = sato(a, sigmas=[1, 2], black_ridges=True)
    lines = probabilistic_hough_line(skeletonize(r > np.percentile(r, 99.0)), threshold=15,
                                     line_length=60, line_gap=3, rng=1)
    if len(lines) >= 2:
        (x0, y0), (x1, y1) = max(lines, key=lambda L: np.hypot(L[1][0] - L[0][0], L[1][1] - L[0][1]))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        scope.move_to(float(pos[0] + (cx - 256) * fr.dx), float(pos[1] + (cy - 256) * fr.dx))
        scope.set({"mag": 5e4, "obj.focus": -3e-7, "c2": 21.2})
        zf = scope.acquire(0.25)
        frames = [(fr, lines, (cx, cy)), (zf, None, None)]
        break
fig, ax = plt.subplots(1, 2, figsize=(9, 4.6))
if frames:
    fr, lines, c = frames[0]
    ax[0].imshow(fr.data, cmap="gray")
    for (x0, y0), (x1, y1) in lines:
        ax[0].plot([x0, x1], [y0, y1], color=ORANGE, lw=1)
    ax[0].plot([c[0]], [c[1]], "o", mfc="none", mec=BLUE, ms=18, mew=2)
    ax[0].set_title("survey 20 000x, 512 nm field: detected tube lines; blue: next zoom", fontsize=8)
    ax[1].imshow(frames[1][0].data, cmap="gray")
    ax[1].set_title("zoom 50 000x, 0.4 nm pixels: walls and fringes resolved", fontsize=8)
for k in range(2):
    ax[k].axis("off")
fig.tight_layout()
fig.savefig(FIG + "/fig4_frames.png", dpi=DPI)
plt.close(fig)
print("figures written")

# --- figure 5: where the imaging works: measured against true median diameter ---
fig, ax = plt.subplots(figsize=(4.4, 4.0))
for name, s in est["per_sample"].items():
    folder, sample = name.split("/")
    run = json.load(open(RES + "/runs/" + folder + "_" + sample + ".json"))
    d = np.array([m["d_nm"] for m in run["measurements"]])
    if len(d) < 5:
        continue
    txt = pathlib.Path(DATA, folder, sample + ".toml").read_text()
    kinds = [k for c in tomllib.loads(txt)["cnt"] for k in c["kind"]]
    single = len(kinds) == 1
    w = np.array([k["weight"] for k in kinds])
    med = np.array([k["d"][0] for k in kinds])
    true_med = float(med[np.argmax(w)]) if single else float(np.exp(np.sum(w * np.log(med)) / w.sum()))
    ax.plot(true_med, np.median(d), "o", ms=5,
            color=BLUE if single else ORANGE, alpha=0.85)
ax.plot([0, 16], [0, 16], color=MUTED, lw=1, ls="--")
ax.plot([], [], "o", color=BLUE, label="one tube population")
ax.plot([], [], "o", color=ORANGE, label="mixed (thin SW + others)")
ax.set_xlabel("true median outer diameter (nm)")
ax.set_ylabel("measured median (nm)")
ax.set_title("Imaging works for one-population samples;\nthin-tube mixtures are swamped by bundles", fontsize=8.5)
ax.legend(frameon=False, fontsize=7.5)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG + "/fig5_measured_vs_true.png", dpi=DPI)
plt.close(fig)
print("figure 5 written")
