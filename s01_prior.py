# Prior from the reactor log: what the lab knows before the sample enters the microscope.
# Each sample file's first line is the synthesis log (catalyst size, temperature, feed, time).
# A linear model on the log-quantiles of the training samples' true diameter distributions maps
# the log to a full predicted distribution, at zero microscope time.
import json
import pathlib
import re
import tomllib
import numpy as np

# --- settings ---
DATA = "data"
TRAIN = "train"
OUT = "results/prior.json"
N_Q = 20                 # quantiles kept for the regression (of 1000)
N_DRAW = 200000
SEED = 0
RIDGE = 1e-3

pathlib.Path("results").mkdir(exist_ok=True)
q = (np.arange(1000) + 0.5) / 1000
keep = np.arange(25, 1000, 1000 // N_Q)
rng = np.random.default_rng(SEED)

X = []
Y = []
names = []
for f in sorted(pathlib.Path(DATA, TRAIN).glob("*.toml"), key=lambda p: int(p.stem[1:])):
    txt = f.read_text()
    log = dict((k, float(v)) for k, v in re.findall(r"(\w+) = ([\d.]+)", txt.splitlines()[0]))
    # truth, exactly as the challenge's score.py builds it
    kinds = [k for c in tomllib.loads(txt)["cnt"] for k in c["kind"]]
    w = np.array([k["weight"] for k in kinds])
    med, sig = np.array([k["d"] for k in kinds]).T
    i = rng.choice(len(w), N_DRAW, p=w / w.sum())
    tq = np.quantile(np.maximum(med[i] * np.exp(sig[i] * rng.standard_normal(N_DRAW)), 0.4), q)
    X.append([1.0, np.log(log["catalyst_nm"]), log["temperature_C"] / 1000, log["feed"],
              np.log(log["time_min"])])
    Y.append(np.log(tq[keep]))
    names.append(f.stem)
X = np.array(X)
Y = np.array(Y)

# --- ridge least squares, and leave-one-out W1 on the training set ---
coef = np.linalg.solve(X.T @ X + RIDGE * np.eye(X.shape[1]), X.T @ Y)
loo = []
loo_lq = {}
for i in range(len(X)):
    m = np.ones(len(X), bool)
    m[i] = False
    c = np.linalg.solve(X[m].T @ X[m] + RIDGE * np.eye(X.shape[1]), X[m].T @ Y[m])
    loo_lq[names[i]] = (X[i] @ c).tolist()
    pred = np.interp(q, q[keep], np.exp(X[i] @ c))
    loo.append(float(np.abs(pred - np.interp(q, q[keep], np.exp(Y[i]))).mean()))
json.dump({"coef": coef.tolist(), "quantiles": q[keep].tolist(),
           "features": ["1", "log catalyst_nm", "temperature_C/1000", "feed", "log time_min"],
           "loo_w1_train": float(np.mean(loo)), "loo_lq": loo_lq}, open(OUT, "w"), indent=1)
print("prior fitted on %d samples; leave-one-out W1 %.3f nm" % (len(X), np.mean(loo)))
