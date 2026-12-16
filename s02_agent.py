# The autonomous microscope: find nanotubes, measure their outer diameters, log every measurement
# with the instrument time at which it was made. Decisions use only the images (no truth).
# Loop: jump to a random stage position, take a 20 000x survey frame (0.5 um field); if it shows
# tubes, move onto up to K_ZOOM of them and take 50 000x frames (0.4 nm pixels), where each tube's
# outer diameter is read from its wall profile. Empty survey frames cost little and are skipped.
# Usage: python s02_agent.py FOLDER [SAMPLE ...]     (FOLDER: train, eval or test)
import json
import pathlib
import sys
import time
import warnings
import numpy as np
import temtwin
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from skimage.filters import sato
from skimage.morphology import skeletonize
from skimage.transform import probabilistic_hough_line

# --- settings ---
DATA = "data"
FOLDER = sys.argv[1] if len(sys.argv) > 1 else "eval"
ONLY = [a for a in sys.argv[2:] if not a.startswith("results/")]
OUT_DIR = sys.argv[-1] if sys.argv[-1].startswith("results/") else "results/runs"
N_PIX = 512
MAX_TIME = 120.0             # instrument seconds per sample
FIELD = 2.0e-5                # stage positions drawn within +-20 um
SEED = 36
SURVEY = {"mag": 2e4, "obj.focus": -1e-6, "c2": 21.2}
ZOOM = {"mag": 5e4, "obj.focus": -3e-7, "c2": 21.2}
EXPOSURE_SURVEY = 0.25
EXPOSURE_ZOOM = 0.25
K_ZOOM = 2                    # tubes visited per survey frame
SURVEY_RIDGE_PCT = 99.0
SURVEY_MIN_LEN = 60           # px (60 nm at 20 000x)
ZOOM_RIDGE_PCT = 98.5
ZOOM_MIN_LEN = 50             # px (20 nm at 50 000x)
MIN_SNR = 15.0                # fringe heights + wall depth over background noise
STEP_SD = 10.0                # background difference across the line: a film or hole edge
PAIR_RATIO = 0.4              # the two fringes of one tube have similar heights
D_RANGE_NM = (0.6, 25.0)

warnings.filterwarnings("ignore")
pathlib.Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
files = sorted(pathlib.Path(DATA, FOLDER).glob("*.toml"), key=lambda p: int(p.stem[1:]))
if ONLY:
    files = [f for f in files if f.stem in ONLY]

for f in files:
    t_wall = time.time()
    txt = f.read_text()
    scope, _truth = temtwin.open(FOLDER + "-" + f.stem, samples=[txt], n=N_PIX)
    del _truth                # the agent never looks at the truth
    rng = np.random.default_rng(SEED)
    log = {"sample": f.stem, "folder": FOLDER, "reactor": txt.splitlines()[0],
           "measurements": [], "frames": []}
    while scope.t < MAX_TIME:
        # --- survey frame at a fresh random position ---
        pos = rng.uniform(-FIELD, FIELD, 2)
        scope.move_to(float(pos[0]), float(pos[1]))
        scope.set(SURVEY)
        fr = scope.acquire(EXPOSURE_SURVEY)
        a = fr.data.astype(float)
        a = a / np.maximum(ndi.gaussian_filter(a, 30), 1e-9)
        a = ndi.gaussian_filter(a, 1.0)
        r = sato(a, sigmas=[1, 2], black_ridges=True)
        sk = skeletonize(r > np.percentile(r, SURVEY_RIDGE_PCT))
        lines = probabilistic_hough_line(sk, threshold=15, line_length=SURVEY_MIN_LEN,
                                         line_gap=3, rng=1)
        log["frames"].append({"t": scope.t, "kind": "survey", "lines": len(lines)})
        if not lines:
            continue
        # visit the longest lines first, skipping ones close to a visited one
        lines = sorted(lines, key=lambda L: -np.hypot(L[1][0] - L[0][0], L[1][1] - L[0][1]))
        visited = []
        for (x0, y0), (x1, y1) in lines:
            if len(visited) >= K_ZOOM or scope.t >= MAX_TIME:
                break
            cx = (x0 + x1) / 2
            cy = (y0 + y1) / 2
            if any(np.hypot(cx - vx, cy - vy) < 150 for vx, vy in visited):
                continue
            visited.append((cx, cy))
            sx = float(pos[0] + (cx - N_PIX / 2) * fr.dx)
            sy = float(pos[1] + (cy - N_PIX / 2) * fr.dx)
            scope.move_to(sx, sy)
            scope.set(ZOOM)
            zf = scope.acquire(EXPOSURE_ZOOM)
            dx_nm = zf.dx * 1e9
            # --- tube lines in the zoom frame ---
            b = zf.data.astype(float)
            b = b / np.maximum(ndi.gaussian_filter(b, 30), 1e-9)
            b = ndi.gaussian_filter(b, 1.0)
            rz = sato(b, sigmas=[1, 2], black_ridges=True)
            skz = skeletonize(rz > np.percentile(rz, ZOOM_RIDGE_PCT))
            zl = probabilistic_hough_line(skz, threshold=15, line_length=ZOOM_MIN_LEN,
                                          line_gap=3, rng=1)
            found = []
            for (u0, v0), (u1, v1) in zl:
                vec = np.array([u1 - u0, v1 - v0], float)
                L = np.hypot(*vec)
                uu = vec / L
                nn = np.array([-uu[1], uu[0]])
                # central 60 px of the line: tubes bend, and a long average blurs the walls
                ts = np.arange(max(5.0, L / 2 - 30), min(L - 5, L / 2 + 30), 1.0)
                ss = np.arange(-45, 45.5, 0.5)
                X = u0 + ts[:, None] * uu[0] + ss[None, :] * nn[0]
                Y = v0 + ts[:, None] * uu[1] + ss[None, :] * nn[1]
                inside = ((X >= 0) & (X <= N_PIX - 1) & (Y >= 0) & (Y <= N_PIX - 1)).all(axis=1)
                if inside.sum() < 20:
                    continue
                P = ndi.map_coordinates(b, [Y, X], order=1)[inside].mean(0)
                # --- outer diameter from the wall profile ---
                # a tube is two dark wall dips of similar depth, each with a bright Fresnel fringe
                # outside it, on the same background on both sides (a film or hole edge is a step)
                P = ndi.gaussian_filter1d(P, 1.0)
                left = P[:12]
                right = P[-12:]
                bg = np.median(np.r_[left, right])
                sd = np.std(np.r_[left - np.median(left), right - np.median(right)]) + 1e-9
                if abs(np.median(left) - np.median(right)) > STEP_SD * sd:
                    continue
                # bright fringe pairs: each outer wall has a bright Fresnel fringe outside it
                pk, _ = find_peaks(P, height=bg + 3 * sd)
                best = None
                for i in range(len(pk)):
                    for j in range(i + 1, len(pk)):
                        sep = (pk[j] - pk[i]) * 0.5 * dx_nm
                        if sep < D_RANGE_NM[0] or sep > D_RANGE_NM[1]:
                            continue
                        hi_i = P[pk[i]] - bg
                        hi_j = P[pk[j]] - bg
                        if min(hi_i, hi_j) < PAIR_RATIO * max(hi_i, hi_j):
                            continue
                        mn = P[pk[i]:pk[j] + 1].min()
                        if mn > bg - 3 * sd:
                            continue
                        # the walls must be dark on both sides of the tube's centre
                        mid = (pk[i] + pk[j]) // 2
                        if P[pk[i]:mid + 1].min() > bg - 2 * sd or P[mid:pk[j] + 1].min() > bg - 2 * sd:
                            continue
                        centre = abs(mid - len(P) / 2) * 0.5 * dx_nm
                        sc = (hi_i + hi_j + bg - mn) / sd - 0.5 * centre
                        if best is None or sc > best[0]:
                            best = (sc, pk[i], pk[j], (hi_i + hi_j + bg - mn) / sd)
                if best is None or best[3] < MIN_SNR:
                    continue
                _, ia, ib, snr = best
                # outer edges: steepest slopes just inside the two fringes
                g = np.gradient(P)
                half = (ib - ia) // 2
                le = ia + int(np.argmin(g[ia:ia + max(half, 1) + 1]))
                re_ = ia + half + int(np.argmax(g[ia + half:ib + 1]))
                d_nm = (re_ - le) * 0.5 * dx_nm
                # one measurement per tube in a frame: merge parallel lines that are close
                mx = (u0 + u1) / 2
                my = (v0 + v1) / 2
                dup = False
                for q_ in found:
                    if np.hypot(mx - q_[0], my - q_[1]) < 3 * d_nm / dx_nm + 10 and \
                            abs(abs(np.dot(uu, q_[2])) - 1) < 0.02:
                        dup = True
                if dup:
                    continue
                found.append((mx, my, uu))
                log["measurements"].append({"t": scope.t, "d_nm": float(d_nm),
                                            "snr": float(snr), "len_px": float(L)})
            log["frames"].append({"t": scope.t, "kind": "zoom", "lines": len(zl),
                                  "measured": len(found)})
    out = pathlib.Path(OUT_DIR, FOLDER + "_" + f.stem + ".json")
    json.dump(log, open(out, "w"))
    print(f.stem, "measured %d tubes in %.0f s instrument time (%.0f s compute)"
          % (len(log["measurements"]), scope.t, time.time() - t_wall), flush=True)
