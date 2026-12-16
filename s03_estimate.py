# Turn the logged measurements into diameter-distribution estimates at every point in time, and
# score them against the truth with the challenge's 1-Wasserstein distance.
# Estimators (all use only data a lab would have at that time):
#   prior     : reactor-log model alone (zero microscope time)
#   measured  : the measured diameters alone
#   fused     : log-quantile fusion  logq_k = a_k + b_k*logq_prior_k + c_k*logq_measured_k, one
#               (a, b, c) per quantile level and checkpoint, ridge-fitted on the training samples'
#               runs (with leave-one-out priors) and applied unchanged to eval
# Stopping rule: stop at the first checkpoint where the fused estimate moved less than EPS_NM
# (W1 between successive estimates) and at least MIN_TUBES tubes were measured.
import json
import pathlib
import re
import tomllib
import numpy as np

# --- settings ---
DATA = "data"
RUNS = "results/runs"
PRIOR = "results/prior.json"
OUT = "results/estimates.json"
CHECKPOINTS = [0, 10, 20, 30, 45, 60, 90, 120]   # instrument seconds
N_DRAW = 200000
SEED = 0
MIN_MEAS = 5            # below this many measurements the fused estimate is the prior
EPS_NM = 0.05
MIN_TUBES = 20
RIDGE = 2.0             # strong: 33 training samples, 3 weights per level
MIN_TRAIN = 10

q = (np.arange(1000) + 0.5) / 1000
prior = json.load(open(PRIOR))
pq = np.array(prior["quantiles"])
coef = np.array(prior["coef"])
kq = np.searchsorted(q, pq)          # the 20 quantile levels inside the 1000

# --- truth (as score.py), prior and measured quantiles per sample and checkpoint ---
rng = np.random.default_rng(SEED)
samples = {}
for folder in ("train", "eval"):
    for run in sorted(pathlib.Path(RUNS).glob(folder + "_*.json")):
        r = json.load(open(run))
        txt = pathlib.Path(DATA, folder, r["sample"] + ".toml").read_text()
        kinds = [k for c in tomllib.loads(txt)["cnt"] for k in c["kind"]]
        w = np.array([k["weight"] for k in kinds])
        med, sig = np.array([k["d"] for k in kinds]).T
        i = rng.choice(len(w), N_DRAW, p=w / w.sum())
        tq = np.quantile(np.maximum(med[i] * np.exp(sig[i] * rng.standard_normal(N_DRAW)), 0.4), q)
        log = dict((k, float(v)) for k, v in re.findall(r"(\w+) = ([\d.]+)", r["reactor"]))
        x = np.array([1.0, np.log(log["catalyst_nm"]), log["temperature_C"] / 1000, log["feed"],
                      np.log(log["time_min"])])
        # training samples get their leave-one-out prior, so the fusion is not fitted on an
        # over-optimistic in-sample prior
        prior_lq = np.array(prior["loo_lq"][r["sample"]]) if folder == "train" else x @ coef
        t_m = np.array([m["t"] for m in r["measurements"]])
        d_m = np.array([m["d_nm"] for m in r["measurements"]])
        meas_lq = []
        n_meas = []
        for T in CHECKPOINTS:
            d = d_m[t_m <= T] if len(d_m) else np.array([])
            n_meas.append(int(len(d)))
            if len(d) >= MIN_MEAS:
                meas_lq.append(np.log(np.quantile(d, pq)))
            else:
                meas_lq.append(None)
        samples[folder + "/" + r["sample"]] = {"folder": folder, "truth_q": tq, "prior_lq": prior_lq,
                                               "meas_lq": meas_lq, "n": n_meas}

# --- fit the fusion weights per checkpoint and quantile level, on training samples only ---
fuse = {}
for ci, T in enumerate(CHECKPOINTS):
    rows = [s for s in samples.values() if s["folder"] == "train" and s["meas_lq"][ci] is not None]
    W = np.zeros((len(pq), 3))
    W[:, 1] = 1.0
    if len(rows) >= MIN_TRAIN:
        for k in range(len(pq)):
            A = np.array([[1.0, s["prior_lq"][k], s["meas_lq"][ci][k]] for s in rows])
            B = np.array([np.log(s["truth_q"][kq[k]]) for s in rows])
            # ridge pulls toward "trust the prior" (0, 1, 0), not toward zero
            target = np.array([0.0, 1.0, 0.0])
            W[k] = target + np.linalg.solve(A.T @ A + RIDGE * np.eye(3), A.T @ (B - A @ target))
    fuse[T] = W.tolist()
# the same recalibration without any measurement: separates what imaging adds from what a
# better-calibrated prior alone gives
recal = np.zeros((len(pq), 2))
recal[:, 1] = 1.0
rows = [s for s in samples.values() if s["folder"] == "train"]
for k in range(len(pq)):
    A = np.array([[1.0, s["prior_lq"][k]] for s in rows])
    B = np.array([np.log(s["truth_q"][kq[k]]) for s in rows])
    target = np.array([0.0, 1.0])
    recal[k] = target + np.linalg.solve(A.T @ A + RIDGE * np.eye(2), A.T @ (B - A @ target))
print("measured-quantile weight c (median over levels) per checkpoint:",
      {T: round(float(np.median(np.array(fuse[T])[:, 2])), 2) for T in fuse})

# --- estimates and scores ---
res = {}
for name, s in samples.items():
    curves = {"prior": [], "prior_recalibrated": [], "measured": [], "fused": []}
    est_prev = None
    stop = None
    for ci, T in enumerate(CHECKPOINTS):
        p = np.exp(np.interp(q, pq, s["prior_lq"]))
        if s["meas_lq"][ci] is None:
            m = None
            fz = p
        else:
            m = np.exp(np.interp(q, pq, s["meas_lq"][ci]))
            W = np.array(fuse[T])
            fz = np.exp(np.interp(q, pq, W[:, 0] + W[:, 1] * s["prior_lq"] + W[:, 2] * s["meas_lq"][ci]))
        fz = np.maximum(np.sort(fz), 0.4)
        curves["prior"].append(float(np.abs(p - s["truth_q"]).mean()))
        pr = np.maximum(np.sort(np.exp(np.interp(q, pq, recal[:, 0] + recal[:, 1] * s["prior_lq"]))), 0.4)
        curves["prior_recalibrated"].append(float(np.abs(pr - s["truth_q"]).mean()))
        curves["measured"].append(float(np.abs(m - s["truth_q"]).mean()) if m is not None else None)
        curves["fused"].append(float(np.abs(fz - s["truth_q"]).mean()))
        if stop is None and est_prev is not None and s["n"][ci] >= MIN_TUBES and \
                np.abs(fz - est_prev).mean() < EPS_NM:
            stop = {"t": T, "w1": curves["fused"][-1], "n": s["n"][ci]}
        est_prev = fz
    if stop is None:
        stop = {"t": CHECKPOINTS[-1], "w1": curves["fused"][-1], "n": s["n"][-1]}
    res[name] = {"curves": curves, "stop": stop, "n": s["n"]}

summary = {}
for folder in ("train", "eval"):
    names = [n for n in res if n.startswith(folder + "/")]
    if not names:
        continue
    summ = {"n_samples": len(names), "checkpoints": CHECKPOINTS}
    for key in ("prior", "prior_recalibrated", "measured", "fused"):
        vals = []
        for ci in range(len(CHECKPOINTS)):
            v = [res[n]["curves"][key][ci] for n in names]
            v = [x for x in v if x is not None]
            vals.append(float(np.mean(v)) if len(v) == len(names) else None)
        summ[key] = vals
    summ["stop_mean_t"] = float(np.mean([res[n]["stop"]["t"] for n in names]))
    summ["stop_mean_w1"] = float(np.mean([res[n]["stop"]["w1"] for n in names]))
    summary[folder] = summ
    print(folder, "mean W1 (nm) at", CHECKPOINTS)
    for key in ("prior", "prior_recalibrated", "measured", "fused"):
        print("  %-18s" % key, ["%.3f" % v if v is not None else "  -  " for v in summ[key]])
    print("  stopping rule: mean time %.0f s, mean W1 %.3f nm"
          % (summ["stop_mean_t"], summ["stop_mean_w1"]))
json.dump({"fusion": fuse, "summary": summary, "per_sample": res}, open(OUT, "w"), indent=1)
