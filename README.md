# Read the reactor log before you image: carbon-nanotube diameter distributions in zero to 120 s

**Microscopy Hackathon 3, challenge 3.6: Sample-Efficient Carbon Nanotube Characterization Using
Autonomous TEM.** Sakibul Islam Sazzad, University of Central Florida (solo, student team).

The goal is to estimate each sample's distribution of tube outer diameters in the shortest
instrument time. The tool is the `tem_sim` microscope (Chase Brown, cab-ucf). The score is the
1-Wasserstein distance (W1) to the truth, computed with the challenge's own `score.py` recipe. All
numbers below are on the **25 `eval` samples**, which come from other syntheses than the 33
training samples.

## Findings

1. **The reactor log is worth more than two minutes of imaging.** Each sample file starts with its
   synthesis log: catalyst size, temperature, feed and time, which is what a lab knows before the
   grid enters the microscope. A five-parameter linear model maps it to the full diameter
   distribution (its log-quantiles). At **zero instrument time** this gives **W1 = 0.55 nm on eval**
   (median 0.41, range 0.11–1.24) and 0.74 nm leave-one-out on train. Without the log, the
   pooled training distribution scores 3.03 nm.
2. **An autonomous survey-and-zoom agent finds and measures tubes.** It averages about 85 measured
   tubes in 120 s of instrument time, with no access to the truth. For samples with a single tube
   population, its measured median tracks the truth from 3 to 12 nm (figure 5).
3. **It fails on thin-tube mixtures, so its measurements do not beat the prior.** In samples rich in
   1–2 nm single-walled tubes, the strongest lines in a frame are bundles, soot and thicker tubes,
   and the measured medians come out 2–4× too large. Measured-only W1 stays near 2.8 nm. A fusion
   learned on the training samples gives the measurements almost no weight, so the fused estimate
   stays at the prior (0.55 nm at 120 s). A gate that trusts imaging only where the prior predicts
   thick tubes is also rejected on train. The honest stopping decision for this pipeline is
   **t = 0**: report the prior.
4. **What would change that.** Thin tubes are visible at 50 000× (wall dips at 10σ when the profile
   is taken along the true axis). The bottleneck is line selection, not optics. The next steps are
   to zoom to 120 000× when the prior predicts sub-2 nm tubes, and to split bundles by counting
   wall pairs.

## Results (eval, mean W1 in nm against instrument time per sample)

| Estimator | 0 s | 30 s | 60 s | 120 s |
|---|---:|---:|---:|---:|
| Pooled training distribution (no log) | 3.03 | 3.03 | 3.03 | 3.03 |
| **Reactor-log prior** | **0.55** | 0.55 | 0.55 | 0.55 |
| Prior recalibrated on train | 0.56 | 0.56 | 0.56 | 0.56 |
| Measured diameters only | – | 2.88 | 2.87 | 2.86 |
| Fused (per-quantile, learned on train) | 0.55 | 0.56 | 0.56 | 0.55 |

The fusion's stopping rule (stop once the estimate moves by less than 0.05 nm and at least 20 tubes
have been measured) stops at 55 s on average, with W1 0.57 nm.

## The agent (`s02_agent.py`, no truth access)

1. Jump to a random stage position within ±20 µm (each stage move costs 1 s).
2. Take a **survey frame** at 20 000× (1 nm pixels, 512 nm field, 0.25 s). Detect tube lines with a
   Sato ridge filter, skeletonization and a probabilistic Hough transform.
3. Move onto up to two of the longest lines and take **zoom frames** at 50 000× (0.4 nm pixels,
   0.25 s).
4. For every line in the zoom frame, average the perpendicular intensity profile over the central
   24 nm. A tube shows a pair of bright Fresnel fringes outside two dark walls on a flat background,
   so the agent rejects film and hole edges (background steps) and unbalanced fringe pairs. The
   outer diameter is the distance between the steepest slopes just inside the two fringes.
5. Log every diameter with the instrument time it was measured at, and repeat until 120 s.

On zoom frames centred on known tubes of training samples, an earlier version of the same
profile method agreed with the nearest true tube at r = 0.97, with a median error of 0.04 nm over
360 lines. The truth was used there only to choose where to look and to score. In the autonomous
loop, line selection is what limits the method.

## Estimation (`s01_prior.py`, `s03_estimate.py`)

- **Prior.** A ridge regression from (1, log catalyst, temperature, feed, log time) to 20 log-quantiles
  of the true distribution. It is fitted on train, and leave-one-out predictions are kept for
  fitting the fusion.
- **Fusion.** For each quantile level and each checkpoint,
  log q = a + b·log q_prior + c·log q_measured. It is ridge-fitted on the training runs with
  shrinkage toward "trust the prior", then applied unchanged to eval.
- **Controls.** The pooled distribution, the recalibrated prior (the same fit with c = 0), measured
  only, and the gated estimator described above.

## Figures

- `figures/fig1_w1_vs_time.png`: W1 against instrument time on eval.
- `figures/fig2_prior.png`: W1 of the prior alone, on train (leave-one-out) and eval.
- `figures/fig3_example.png`: one eval sample: truth, measured histogram and scores.
- `figures/fig4_frames.png`: a survey frame with detected lines and the zoom frame that follows.
- `figures/fig5_measured_vs_true.png`: where imaging works (one population) and where it fails
  (thin-tube mixtures).

## Run it

```bash
git clone https://github.com/cab-ucf/tem_sim && pip install ./tem_sim/py     # needs Rust
git clone https://github.com/cab-ucf/tem_cnt_data
git clone <this repo> && cd mic3-autonomous-cnt-tem && ln -s ../tem_cnt_data data
pip install -r requirements.txt
python run_all.py          # prior, agent on train and eval (~90 min on 2 cores), estimates, figures
```

`autonomous_cnt.ipynb` shows the results. `results/runs/` holds every logged measurement, so
`s03_estimate.py` and `s04_figures.py` rerun in seconds without the microscope.

## Files

| File | What it does |
|---|---|
| `s01_prior.py` | reactor-log prior and its leave-one-out predictions |
| `s02_agent.py` | the autonomous microscope agent; one JSON log per sample |
| `s03_estimate.py` | estimators, fusion fitted on train, W1 against time, stopping rule |
| `s04_figures.py` | the five figures |
| `run_all.py` | everything, in order |

## Credit and license

- `tem_sim` and `tem_cnt_data` are by Chase Brown and colleagues (cab-ucf), GPL-3.0-or-later.
- The scoring follows `tem_cnt_data/score.py`.
- The data are not copied here: `data` is a link to your clone of `tem_cnt_data`.
- Because this code uses `temtwin`, it is released under **GPL-3.0-or-later** too (see `LICENSE`).
- The test set (`test.tar.age`) stays encrypted until the organizers publish the passphrase.
  `s02_agent.py test` and `s03_estimate.py` will score it then.

All work was done during the official hackathon window (December 15–17, 2026).
