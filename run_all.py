# Reproduce everything: prior, agent runs on train and eval (two processes), estimates, figures.
import os
import subprocess
import sys

# --- settings ---
PY = sys.executable
FOLDERS = ["train", "eval"]

env = dict(os.environ, OMP_NUM_THREADS="1")
subprocess.run([PY, "s01_prior.py"], check=True, env=env)
procs = []
for folder in FOLDERS:
    log = open("agent_" + folder + ".log", "w")
    procs.append(subprocess.Popen([PY, "s02_agent.py", folder], stdout=log,
                                  stderr=subprocess.STDOUT, env=env))
for p in procs:
    if p.wait() != 0:
        sys.exit("an agent run failed: see agent_*.log")
subprocess.run([PY, "s03_estimate.py"], check=True, env=env)
subprocess.run([PY, "s04_figures.py"], check=True, env=env)
print("done")
