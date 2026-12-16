import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# --- settings ---
FIG = "figures/"
OUT = "work/video/"
W, H, DPI = 19.2, 10.8, 100
BG = "#0f1115"
FG = "#f2f2f2"
ACC = "#ffb347"
# each scene: (seconds, title, [image files], [caption lines])
SCENES = [
    (8, "Read the reactor log before you image",
     [], ["MIC Hackathon 3  |  Challenge 3.6  |  Autonomous TEM of carbon nanotubes",
          "Sakibul Islam Sazzad, University of Central Florida",
          "Estimate each sample's tube-diameter distribution in the least instrument time"]),
    (13, "An autonomous survey-and-zoom agent",
     ["fig4_frames.png"],
     ["Survey at 20 000x finds tube lines; zoom at 50 000x reads walls and Fresnel fringes",
      "About 85 tubes measured per sample in 120 s of instrument time, no truth used"]),
    (14, "Zero seconds: the synthesis log already knows a lot",
     ["fig2_prior.png|0.0|1.0", "fig1_w1_vs_time.png|0.0|1.0"],
     ["Reactor-log prior: W1 0.55 nm on 25 eval samples (pooled guess: 3.03 nm)",
      "Learned fusion gives the measurements no weight: imaging does not beat the prior"]),
    (13, "Where imaging works, and where it fails",
     ["fig5_measured_vs_true.png|0.0|1.0"],
     ["One tube population: measured medians track the truth from 3 to 12 nm",
      "Thin single-walled mixtures: bundles and soot dominate, medians 2-4x too large"]),
    (9, "Takeaways",
     [], ["Use what the lab already knows: the prior is the zero-time answer",
          "Image only where the measurement is trustworthy; zoom further for sub-2 nm tubes",
          "github.com/SakibulIslamSazzad/mic3-autonomous-cnt-tem"]),
]

# --- draw one frame per scene ---
plan = []
for i, (sec, title, imgs, lines) in enumerate(SCENES):
    fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor=BG)
    fig.text(0.04, 0.92, title, color=ACC, fontsize=40, weight="bold", va="center")
    if len(imgs) == 0:
        y0 = 0.62
        for j, ln in enumerate(lines):
            size = 40 if (j == 0 and i == 0) else 30
            fig.text(0.06, y0 - j * 0.11, ln, color=FG, fontsize=size, va="center")
    else:
        n = len(imgs)
        for k, f in enumerate(imgs):
            parts = f.split("|")
            im = mpimg.imread(FIG + parts[0])
            if len(parts) == 3:
                c0 = int(float(parts[1]) * im.shape[1])
                c1 = int(float(parts[2]) * im.shape[1])
                im = im[:, c0:c1]
            ax = fig.add_axes([0.03 + k * 0.94 / n, 0.20, 0.94 / n - 0.01, 0.65])
            ax.imshow(im)
            ax.axis("off")
        for j, ln in enumerate(lines):
            fig.text(0.04, 0.12 - j * 0.06, ln, color=FG, fontsize=26, va="center")
    path = OUT + "scene%02d.png" % i
    fig.savefig(path, dpi=DPI, facecolor=BG)
    plt.close(fig)
    plan.append({"png": path, "sec": sec})
json.dump(plan, open(OUT + "plan.json", "w"), indent=1)
print("frames:", len(plan), "total seconds:", sum(p["sec"] for p in plan))
