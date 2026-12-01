# two-tracer-sbi

Does a second tracer of the same matter field sharpen the constraints on the amplitude and the
spectral index of its power spectrum, and does a learned posterior reach the exact forecast?

A periodic 2D box holds a Gaussian (or log-normal) matter field with power spectrum
$P(k) = A (k / k_0)^n$. Tracer 1 is galaxy-like (bias, shot noise). Tracer 2 is
intensity-mapping-like (its own bias, thermal noise, a smooth foreground residual). The two tracers
see the same matter field with a cross-correlation coefficient $r$ that is exact by construction.

The repository compares three things on the same simulator: closed-form Fisher forecasts, the exact
grid posterior of the Gaussian simulator, and a small conditional spline flow trained on maps or on
binned auto and cross spectra. With both tracers the Fisher forecast is 27 percent tighter on the
amplitude and 32 percent tighter on the spectral index than with the better single tracer. With both
tracers (seed 0), the median of the per-map flow-to-exact posterior width ratios across 300 Gaussian
test maps was above 1 for both parameters. It was within 3 percent of 1 for the spectra flow and
within 10 percent for the maps flow. Both flows lose their coverage when the foreground amplitude
changes after training. The tables are under Results; Limits says what the toy box leaves out.

## What is in the repository

- `src/tracersbi/`: `lattice.py` (independent Fourier modes, weights, shells), `fields.py` (Gaussian
  and log-normal fields), `simulator.py` (prior, two tracer maps with noise and foreground),
  `fisher.py` (mode covariance, Fisher matrix, forecasts), `exact.py` (shell statistics, exact
  likelihood, grid posterior), `splines.py` and `flow.py` (rational-quadratic spline flow),
  `summaries.py` (binned spectra, map scaling), `encoders.py` (spectra MLP, circular CNN),
  `models.py` (size presets, saved models), `training.py` (online training), `metrics.py` (rank and
  coverage tests, KL, bootstrap), `experiments.py` (the functions behind the scripts), `util.py`.
- `scripts/`: `forecast.py` (Fisher tables and their checks), `train.py`, `evaluate.py`
  (`--part grids|calibration|exact|foreground|lognormal|timing`), `report.py` (the tables below),
  `figures.py` (the two figures, needs matplotlib), `common.py`.
  Every script takes `--smoke` (tiny, CPU, writes `results/smoke/`, ignored by git) or `--full`.
- `results/`: the JSON files and the two figures that every number and picture in this file comes
  from. Weights, the cache of exact grids and `results/smoke/` stay out of git.
- `tests/`: physics tests (a field recovers its spectrum, the cross-correlation is exactly `r`, the
  log-normal field has the requested two-point function, the Fisher matrix equals the numerical
  Hessian, a sharp exact posterior passes the rank test while a too wide or too narrow one fails
  it), tests of the flow, the training loop, the metrics and the scripts.

## Results

The tables are what `python scripts/report.py --full` prints from the files in `results/`; the
sentences under them are read from those tables. In the tables, tracers `1`, `2` and `12` mean
tracer 1 alone, tracer 2 alone and both. The statistics are defined in Method notes. Each neural
model comes from one training run: the two rows marked seed 1 continue from the seed 0 weights on
new simulations and are checked on another test set, so they are not independent replicates.

### Fisher forecast, 64 x 64 pixels

| case | tracers | free parameters | sigma(A) | sigma(A)/A | sigma(n) | corr(A, n) |
|---|---|---|---|---|---|---|
| b1_free | 1 | A, n, b1 | degenerate |  |  |  |
| b1_free | 12 | A, n, b1 | 0.088 | 0.088 | 0.078 | -0.79 |
| b1_free | 2 | A, n | 0.112 | 0.112 | 0.112 | -0.88 |
| both_biases_free | 1 | A, n, b1 | degenerate |  |  |  |
| both_biases_free | 12 | A, n, b1, b2 | degenerate |  |  |  |
| both_biases_free | 2 | A, n, b2 | degenerate |  |  |  |
| foreground_free | 1 | A, n | 0.105 | 0.105 | 0.112 | -0.50 |
| foreground_free | 12 | A, n, F | 0.079 | 0.079 | 0.077 | -0.81 |
| foreground_free | 2 | A, n, F | 0.134 | 0.134 | 0.129 | -0.91 |
| known | 1 | A, n | 0.105 | 0.105 | 0.112 | -0.50 |
| known | 12 | A, n | 0.077 | 0.077 | 0.076 | -0.80 |
| known | 2 | A, n | 0.112 | 0.112 | 0.112 | -0.88 |

With every nuisance parameter known, both tracers together give $\sigma(A) = 0.077$ and
$\sigma(n) = 0.076$. Tracer 1 alone gives 0.105 and 0.112 and tracer 2 alone 0.112 and 0.112, so
the pair is 27 percent tighter on $A$ and 32 percent tighter on $n$ than the better single tracer.
Freeing the bias of tracer 1 moves the pair from 0.077 to 0.088 on $A$. Freeing the foreground
amplitude $F$ moves tracer 2 alone from 0.112 to 0.134 (19 percent) and the pair from 0.077 to
0.079 (3 percent). The foreground is independent of the matter field, so only the auto spectrum of
tracer 2 contains it. With both biases free the matrix is singular: the three spectra depend on
$A$, $b_1$ and $b_2$ only through $A b_1^2$, $A b_2^2$ and $A b_1 b_2$, so a common rescaling of
the three leaves them unchanged.

### Checks of the Fisher matrix and of the exact posterior

| tracers | Fisher vs Hessian | grid / Fisher A | grid / Fisher n | SBC p A | SBC p n | HPD 0.68 | exact median sigma A / n |
|---|---|---|---|---|---|---|---|
| 1 | 2.6e-07 | 1.001 | 1.026 | 0.91 | 0.18 | 0.735 | 0.096 / 0.107 |
| 12 | 1.7e-07 | 1.008 | 1.012 | 0.99 | 0.91 | 0.720 | 0.070 / 0.072 |
| 2 | 3.2e-08 | 1.024 | 1.003 | 0.95 | 0.21 | 0.690 | 0.091 / 0.099 |

The Fisher matrix equals the numerical Hessian up to a relative gap of 2.6e-07. On 40 maps the
width of the exact grid posterior on a wide prior is within 3 percent of the Fisher forecast for
each tracer set. On 200 maps the exact posterior passes the rank test (p from 0.18 to 0.99) and
its 0.68 HPD region covers 0.735, 0.720 and 0.690 of the truths, within two standard errors (0.033)
of the level.

### Training

| model | input | tracers | field | noise scale | start | peak rate | steps | minutes | best validation NLL | parameters | skipped steps | device |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gaussian_maps_12 | maps | 12 | gaussian | 1.0 | random | 0.001 | 6057 | 19.3 | -3.144 | 278966 | 0 | cuda |
| gaussian_maps_12 (seed 1) | maps | 12 | gaussian | 1.0 | seed 0 weights | 0.0003 | 4000 | 8.2 | -3.144 | 278966 | 0 | cuda |
| gaussian_spectra_12 | spectra | 12 | gaussian | 1.0 | random | 0.001 | 4000 | 6.3 | -3.217 | 218726 | 0 | cuda |
| gaussian_spectra_12 (seed 1) | spectra | 12 | gaussian | 1.0 | seed 0 weights | 0.0003 | 4612 | 7.5 | -3.220 | 218726 | 0 | cuda |
| gaussian_spectra_1 | spectra | 1 | gaussian | 1.0 | random | 0.001 | 1760 | 2.9 | -2.313 | 214630 | 0 | cuda |
| gaussian_spectra_2 | spectra | 2 | gaussian | 1.0 | random | 0.001 | 2098 | 3.5 | -2.753 | 214630 | 0 | cuda |
| lognormal_maps_12_ns0.1 | maps | 12 | lognormal | 0.1 | random | 0.001 | 4500 | 12.9 | -3.571 | 278966 | 0 | cuda |
| lognormal_maps_12 | maps | 12 | lognormal | 1.0 | random | 0.001 | 3329 | 9.0 | -2.767 | 278966 | 0 | cuda |
| lognormal_spectra_12_ns0.1 | spectra | 12 | lognormal | 0.1 | random | 0.001 | 2340 | 4.7 | -3.571 | 218726 | 0 | cuda |
| lognormal_spectra_12 | spectra | 12 | lognormal | 1.0 | random | 0.001 | 2704 | 5.2 | -2.867 | 218726 | 0 | cuda |

From random weights the runs took 2.9 to 19.3 minutes on the T4: 1,760 to 6,057 steps at a peak
rate of 1e-3. The two seed 1 rows start from the seed 0 weights and run 4,000 and 4,612 steps at
3e-4. No step was skipped. On the fixed validation set the spectra model reaches a lower negative
log density than the maps model with both tracers (-3.217 against -3.144).

### Calibration on the test maps

| model | KS A (p) | KS n (p) | KS joint (p) | HPD 0.5 minus level | HPD 0.68 minus level | HPD 0.9 minus level | HPD 0.95 minus level |
|---|---|---|---|---|---|---|---|
| gaussian_maps_12 | 0.022 (0.69) | 0.013 (1.00) | 0.027 (0.47) | -0.017 | -0.015 | +0.003 | +0.003 |
| gaussian_maps_12 (seed 1) | 0.070 (0.00) | 0.044 (0.04) | 0.031 (0.30) | -0.001 | +0.017 | +0.004 | +0.004 |
| gaussian_spectra_12 | 0.022 (0.74) | 0.016 (0.96) | 0.023 (0.68) | -0.010 | -0.004 | +0.006 | +0.000 |
| gaussian_spectra_12 (seed 1) | 0.049 (0.02) | 0.034 (0.21) | 0.022 (0.74) | +0.006 | +0.010 | +0.009 | -0.003 |
| gaussian_spectra_1 | 0.017 (0.94) | 0.030 (0.34) | 0.039 (0.09) | -0.030 | -0.012 | -0.003 | -0.004 |
| gaussian_spectra_2 | 0.016 (0.96) | 0.017 (0.94) | 0.025 (0.57) | -0.007 | +0.003 | +0.010 | +0.011 |
| lognormal_maps_12_ns0.1 | 0.021 (0.75) | 0.029 (0.35) | 0.031 (0.29) | -0.015 | -0.016 | -0.005 | +0.002 |
| lognormal_maps_12 | 0.027 (0.44) | 0.043 (0.05) | 0.017 (0.94) | +0.011 | -0.007 | +0.003 | +0.006 |
| lognormal_spectra_12_ns0.1 | 0.033 (0.21) | 0.013 (0.99) | 0.029 (0.35) | -0.001 | -0.014 | +0.011 | +0.000 |
| lognormal_spectra_12 | 0.024 (0.62) | 0.021 (0.75) | 0.021 (0.77) | -0.004 | -0.010 | -0.001 | +0.003 |

![Rank histograms of the truth among the posterior samples, maps and spectra flows](results/ranks_gaussian.png)

With 1000 test maps the standard error of a coverage is at most 0.016, and every HPD gap is at most
0.030. Four of the 30 rank tests (10 models, $A$, $n$ and joint) have a p value of 0.05 or less.
They are $A$ and $n$ of the seed 1 maps model (0.000 and 0.039), $A$ of the seed 1 spectra model
(0.017) and $n$ of the log-normal maps model (0.047). If the tests were independent, 1.5 of 30 would
be expected by chance; three of the four belong to the continued runs. The figure shows the rank
histograms of the two seed 0 Gaussian models.

### Flow against the exact posterior (Gaussian maps)

| model | median KL(exact, flow) | mean KL | mean log density gap | std ratio A | std ratio n | area ratio | exact sigma A / n | flow sigma A / n | Fisher sigma A / n |
|---|---|---|---|---|---|---|---|---|---|
| gaussian_maps_12 | 0.078 [0.065, 0.087] | 0.106 | +0.106 | 1.096 [1.087, 1.108] | 1.087 [1.082, 1.095] | 1.152 [1.141, 1.160] | 0.069 / 0.072 | 0.076 / 0.079 | 0.077 / 0.076 |
| gaussian_maps_12 (seed 1) | 0.054 [0.050, 0.061] | 0.081 | +0.103 | 1.073 [1.065, 1.080] | 1.070 [1.063, 1.078] | 1.122 [1.114, 1.133] | 0.071 / 0.073 | 0.075 / 0.078 | 0.077 / 0.076 |
| gaussian_spectra_12 | 0.022 [0.019, 0.025] | 0.037 | +0.066 | 1.029 [1.022, 1.034] | 1.025 [1.018, 1.031] | 1.051 [1.047, 1.064] | 0.069 / 0.072 | 0.071 / 0.074 | 0.077 / 0.076 |
| gaussian_spectra_12 (seed 1) | 0.017 [0.015, 0.020] | 0.024 | +0.030 | 1.020 [1.015, 1.025] | 1.024 [1.019, 1.030] | 1.045 [1.034, 1.052] | 0.071 / 0.073 | 0.072 / 0.075 | 0.077 / 0.076 |
| gaussian_spectra_1 | 0.019 [0.017, 0.021] | 0.028 | +0.056 | 1.016 [1.008, 1.024] | 1.013 [1.008, 1.019] | 1.041 [1.034, 1.047] | 0.095 / 0.109 | 0.096 / 0.109 | 0.105 / 0.112 |
| gaussian_spectra_2 | 0.028 [0.026, 0.032] | 0.051 | +0.079 | 1.035 [1.029, 1.042] | 1.027 [1.020, 1.034] | 1.073 [1.061, 1.084] | 0.094 / 0.100 | 0.098 / 0.103 | 0.112 / 0.112 |

![Standard deviation of the flow posterior against the exact one for A and n](results/widths_gaussian.png)

On the same 300 maps the flow trained on binned spectra is closer to the exact posterior than the
flow trained on maps: a median KL of 0.022 against 0.078 (3.6 times more for maps, seed 0 models).
With both tracers (seed 0), the median of the per-map flow-to-exact posterior width ratios across
the 300 maps was above 1 for both parameters. It was within 3 percent of 1 for the spectra flow and
within 10 percent for the maps flow. The median area ratios are 1.05 and 1.15. In all six rows the
95 percent interval of both median width ratios lies above 1: median flow widths sit above the exact
posterior in all six runs.
Single maps can be narrower. With one tracer or the other the spectra flow reaches a median KL of
0.019 and 0.028. The continued runs have a lower KL (0.054 for maps, 0.017 for spectra) and the
worse rank tests listed above, so the two measures do not order the models in the same way. In the
figure the maps flow (blue) sits above the diagonal and the spectra flow (orange) close to it.

### Foreground shift, gaussian_maps_12

| F at test time | flow HPD 0.68 | KL to oracle | KL to fixed analysis | oracle HPD 0.68 | fixed analysis HPD 0.68 |
|---|---|---|---|---|---|
| 0.0 | 0.570 | 0.426 [0.392, 0.503] | 0.216 [0.187, 0.255] | 0.690 | 0.460 |
| 0.5 | 0.650 | 0.070 [0.055, 0.081] | 0.070 [0.055, 0.081] | 0.690 | 0.690 |
| 1.0 | 0.110 | 2.452 [2.199, 2.808] | 1.370 [1.167, 1.589] | 0.710 | 0.040 |
| 2.0 | 0.000 | 13.867 [13.448, 14.379] | 7.503 [7.029, 7.895] | 0.710 | 0.030 |

### Foreground shift, gaussian_spectra_12

| F at test time | flow HPD 0.68 | KL to oracle | KL to fixed analysis | oracle HPD 0.68 | fixed analysis HPD 0.68 |
|---|---|---|---|---|---|
| 0.0 | 0.440 | 0.677 [0.561, 0.867] | 0.106 [0.074, 0.156] | 0.690 | 0.460 |
| 0.5 | 0.720 | 0.026 [0.020, 0.028] | 0.026 [0.020, 0.028] | 0.690 | 0.690 |
| 1.0 | 0.030 | 3.787 [3.315, 4.464] | 0.164 [0.089, 0.229] | 0.710 | 0.040 |
| 2.0 | 0.010 | 9.770 [9.237, 10.611] | 0.886 [0.711, 0.982] | 0.710 | 0.030 |

Both flows were trained at $F = 0.5$. At $F = 1$ the 0.68 HPD coverage of the flow is 0.11 (maps) and
0.03 (spectra), and at $F = 2$ it is 0.00 and 0.01, while the exact analysis that knows $F$ keeps
0.71. The exact analysis that assumes $F = 0.5$ fails in the same way (0.04 and 0.03). At $F = 0$ the
coverage is 0.57 and 0.44, against 0.46 for the fixed analysis. Neither flow holds its coverage on a
foreground it was not trained on. At $F = 1$ the maps flow is further from the fixed analysis than
the spectra flow (KL 1.370 against 0.164).

### Log-normal maps: maps against spectra

| noise scale | ELPD maps | ELPD spectra | maps minus spectra | width ratio A | width ratio n | HPD 0.68 maps / spectra |
|---|---|---|---|---|---|---|
| 0.1 | 3.516 | 3.542 | -0.027 [-0.076, 0.024] | 1.064 [1.059, 1.071] | 1.019 [1.013, 1.026] | 0.664 / 0.666 |
| 1.0 | 2.731 | 2.827 | -0.095 [-0.134, -0.056] | 1.119 [1.113, 1.124] | 1.103 [1.099, 1.109] | 0.673 / 0.670 |

On the log-normal field the network on maps does not beat the one on binned spectra. The paired
difference of the mean log density at the truth, maps minus spectra, is -0.027 [-0.076, 0.024] at
noise scale 0.1: no difference can be claimed. At noise scale 1.0 it is -0.095 [-0.134, -0.056], in
favour of the spectra. The maps flow is wider than the spectra flow by 6 and 12 percent on $A$
and by 2 and 10 percent on $n$, and both reach about the nominal 0.68 coverage.

### Cost

| device | input | batch | seconds per step | of which simulation | seconds per 1000 samples | exact grid seconds per map | load average |
|---|---|---|---|---|---|---|---|
| Tesla T4 | maps | 512 | 0.139 | 0.022 | 0.039 | 1.55 | 1.7 |
| Tesla T4 | spectra | 512 | 0.070 | 0.023 | 0.022 | 1.55 | 1.7 |

At batch 512 on the Tesla T4 one training step takes 0.139 s for maps and 0.070 s for spectra, of
which 0.022 s and 0.023 s are the simulation. A set of 1000 posterior samples takes 0.039 s and
0.022 s. The exact grid takes 1.55 s per map; it is timed on the CPU at a load average of 1.7, so
the times are not a like-for-like speed comparison.

## Reproduce

CPU smoke run (the whole chain takes about a minute on a laptop CPU, no GPU, results in
`results/smoke/`):

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -q
python scripts/forecast.py --smoke
python scripts/train.py --smoke --input spectra
python scripts/train.py --smoke --input maps
python scripts/evaluate.py --smoke
python scripts/evaluate.py --smoke --part timing
python scripts/report.py --smoke
```

The runs behind `results/` used one free T4 for training and timing, and its CPU for the exact
grids: they are float64 and slow on a T4, so they ran in the background (one after the other,
cached under `cache/`) while the GPU trained:

```
OMP_NUM_THREADS=1 python scripts/forecast.py --full --device cpu
OMP_NUM_THREADS=1 python scripts/evaluate.py --full --device cpu --part grids
```

On the GPU, in this order. `--minutes` makes the training loop time 30 steps and choose the number
of steps that fills the budget, so the steps depend on the machine; the budgets below are the ones
recorded in `results/train_*.json`, next to the steps that ran:

```
python scripts/evaluate.py --full --part timing
python scripts/train.py --full --field gaussian --input maps --lr 1e-3 --minutes 24
python scripts/train.py --full --field gaussian --input spectra --lr 1e-3 --minutes 8
python scripts/evaluate.py --full --models gaussian_maps_12 gaussian_spectra_12
python scripts/train.py --full --field lognormal --input maps --lr 1e-3 --minutes 13
python scripts/train.py --full --field lognormal --input spectra --lr 1e-3 --minutes 6
python scripts/evaluate.py --full --models lognormal_maps_12 lognormal_spectra_12
python scripts/report.py --full
```

Also run: the log-normal pair with `--noise-scale 0.1` (4,500 steps for maps, 6 minutes for
spectra) and the Gaussian spectra model with `--tracers 1` and `--tracers 2` (4 minutes each), all
at `--lr 1e-3`; and both Gaussian models again with `--seed 1 --lr 3e-4 --init <seed 0 weights>`
(4,000 steps for maps, 10 minutes for spectra), evaluated with `evaluate.py --seed 1`. A model is
named `<field>_<input>_<tracers>[_ns<scale>]`, for example `lognormal_maps_12_ns0.1`; its weights go
under `checkpoints/`, which git ignores.

## Method notes

- Box: $N \times N$ pixels, periodic ($N = 64$ for full runs, 16 for smoke runs). Orthonormal FFT; a
  real field has $N^2 - 1$ independent real degrees of freedom (checked in a test); modes with the
  same $|k|$ form a shell. Pivot $k_0 = N / 8$.
- Matter field: $P(k) = A (k / k_0)^n$ with a uniform prior $A \in [0.6, 1.4]$, $n \in [-1.75, -0.25]$
  and fiducial values $(1, -1)$. Gaussian mode by mode, or log-normal with the same two-point
  function (the parent spectrum comes from $\ln(1 + \xi)$; its negative power is clipped, which
  changes the power by about $10^{-3}$, bounded in a test).
- Tracers: $t_1 = b_1 \delta_s + e_1$ and $t_2 = b_2 (r \delta_s + \sqrt{1 - r^2}\, \delta_i) + e_2 + f$,
  with $\delta_s$ and $\delta_i$ independent fields of the same spectrum, $b_1 = 1.5$, $b_2 = 1$,
  $r = 0.8$, white noise variances 3.0 and 0.5, and a Gaussian foreground $f$ with power
  $F^2 (k / k_0)^{-4}$, $F = 0.5$. Without noise and foreground the correlation coefficient is
  exactly $r$ at every mode, for both field types.
- Nuisance values: the biases, $r$, the noise levels, the foreground shape and $F$ are fixed at the
  values above in every simulation and are known to the exact posterior. Free biases or a free $F$
  appear only in the Fisher tables, where tracer 1 alone is degenerate in $(A, b_1)$.
- Fisher matrix: $F_{ij} = \sum_k w_k \,\mathrm{tr}(C^{-1} \partial_i C \, C^{-1} \partial_j C)$ over
  independent modes, with $C$ the $2 \times 2$ covariance of the two tracers at the mode. It is
  tested against the numerical Hessian of the expected negative log likelihood and against the width
  of the exact grid posterior on a wide prior.
- Exact posterior (Gaussian maps): the likelihood is a product over shells of sufficient statistics;
  the posterior is evaluated on a coarse grid over the prior box, then on a fine grid over its
  mean $\pm 6$ standard deviations, clipped to the box.
- Neural posterior: a flow on the unit square of $(A, n)$ with a uniform base, layers of monotone
  rational-quadratic splines (6 layers, 16 bins, 128 hidden units), fed by a context vector from
  either a CNN with circular padding on the normalised maps or an MLP on binned log auto spectra
  and the cross-correlation estimate (16 bins). Training uses fresh simulations at every step,
  Adam with a peak rate of 3e-4 by default (1e-3 in the runs from random weights), 200 warm-up
  steps then a cosine rate, gradient clipping at 1, and keeps the weights with the lowest loss on a
  fixed validation set (separate seed). Smoke runs use much smaller networks.
- Statistics, as computed in `metrics.py`: SBC rank = number of the $L$ posterior samples below the
  truth, tested against the uniform law with a Kolmogorov distance and its asymptotic p value
  (marginal ranks for $A$ and $n$, and a joint rank of $\log q$ at the truth among $\log q$ at the
  samples). HPD coverage at level $c$ = share of test maps whose truth has $\log q$ at least the
  $(1 - c)$ quantile of $\log q$ over the samples. KL(exact, flow) = sum over the exact fine grid
  cells of mass times $\log$(exact density / flow density at the cell centre). Width ratio =
  standard deviation of 1000 flow samples over the exact one; area ratio = square root of the ratio
  of covariance determinants. Medians and means over test maps carry 95 percent bootstrap
  intervals from 2000 resamples of maps. The log density at the truth (ELPD) is in unit-square
  coordinates, and differences between two methods are paired: same test maps, same resampling.
- Test sets: drawn on the CPU with seed `10000 + s` for training seed `s` (1000 maps; the exact
  comparisons use the first 300, the foreground part draws 100 maps per value of $F$), identical
  for every model that is compared. Weights are chosen on
  a validation set with another seed and nothing is tuned on the test maps. The foreground shift is
  applied at test time only: all random numbers except the foreground scale are shared between the
  values of $F$, and models are trained at $F = 0.5$.

## Limits

- A 2D toy box with periodic boundaries: no survey window or mask, no redshift-space distortions,
  no light cone, no instrument model for lensing or 21 cm.
- Linear deterministic bias, additive white Gaussian noise (no Poisson counts) and a foreground
  modelled as an independent Gaussian field with a steep power law, which is not a real foreground.
- Biases, $r$, noise levels and the foreground shape are fixed and known to the exact analysis; free
  biases appear only in the Fisher tables.
- The log-normal field is one non-Gaussian model, and an exact posterior exists for the Gaussian
  simulator only. Binned spectra lose the information inside a bin.
- Toy scale: 64 x 64 pixels, one architecture per input type and 2.9 to 19.3 minutes of training per
  model on one free T4. Each model comes from one training run, and the seed 1 runs continue from
  the seed 0 weights. The intervals therefore measure the variation over test maps only, not the
  variation between trainings.

## License

Apache-2.0, see `LICENSE`.
