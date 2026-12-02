# Part four: a hidden drive, repeated changes, and a glitchy sensor

Part three's DLinear explained almost all of the future: its development score,
`0.0088`, beat the physics reference. Part four removes what made that easy,
while keeping the future exactly determined by the hidden state.

## Task

The observed mass may sit in a double well, is pushed by a periodic force
that is never observed, and is coupled to a hidden partner:

```text
a1 = -k1 x1 - (c1 + e x1^2) v1 - q x1^2 - a x1^3 - mu tanh(v1 / 0.05)
     + kc (x2 - x1) + F cos(phase)
a2 = -k2 x2 - c2 v2 - kc (x2 - x1)
phase' = omega
```

- Methods see only `x1` through a sensor with per-episode Gaussian noise (std
  0.02 to 0.06), glitches on 2% of readings (magnitude 0.5 to 1.5, random sign)
  and 0.01 quantization. Training labels pass through the same sensor; scores
  use the clean `x1`.
- 256 observed states, 128 forecast states, interval 0.05, eight substeps.
- Zero to three changes inside the history, with probabilities 0.15, 0.35, 0.3
  and 0.2. The last leaves 64 to 120 states before the forecast; earlier
  changes are 24 to 64 states apart. Each change redraws the observed mass's six
  coefficients. The partner, coupling and drive persist. Methods are given no
  change times or count.
- Training ranges: `k1` in `[-1.5, 1.0]`, `c1` in `[0.02, 0.12]`, `a` in
  `[0.3, 1.2]`, `mu` in `[0, 0.05]`, `kc` in `[0.05, 0.4]`, `k2` in `[0.5, 2]`,
  `c2` in `[0.01, 0.1]`, `F` in `[0.3, 0.8]`, `omega` in `[0.6, 1.6]`. The
  asymmetric `q` and self-excitation `e` are zero in training.

`exp051` evaluates the training ranges. `exp052` audits four reserved families
generated after fitting: a chaotic forced double well, asymmetric restoring
(`q` 0.3 to 0.8), a self-excited limit cycle (`c1` -0.2 to -0.05, `e` 0.3 to
0.8), and a faster drive (`omega` 2.5 to 4).

The physics reference, `library_shooting`, fits the full library, the
partner's state and the drive phase to the newest 64 readings with a Cauchy
loss that discounts glitches. It is given no change time, coefficients, hidden
state or noise level. Scoring is unchanged from part three.

## Local run: 1 December 2026

Both declared campaigns completed on a local Apple CPU with one Torch thread,
32 episodes per family. Skill is `1 - MSE / MSE(zero forecast)`: one is
perfect, zero matches forecasting the resting position, and negative is worse.

| Method | Training ranges | Chaotic well | Asymmetric | Self-excited | Fast drive |
| --- | ---: | ---: | ---: | ---: | ---: |
| DLinear | 0.23 | 0.16 | 0.13 | 0.11 | -0.08 |
| History net | 0.02 | 0.04 | -1.74 | -0.18 | -0.73 |
| Ridge | -6.11 | -8.53 | -7.28 | -9.13 | -11.43 |
| Recent cubic physics | -2.61 | -1.36 | -5.81 | -2.02 | -6.98 |
| Last value | -1.13 | -0.82 | -0.73 | -0.34 | 0.24 |
| Library shooting | -1.25 | -0.74 | -15.82 | -9.66 | -2.53 |

DLinear's development scaled MSE rose from `0.0088` in part three to `1.154`.
No method explains more than a quarter of the future anywhere. On the fast
drive, only persistence beats the zero forecast.

The exact continuation from the hidden state reproduces every target. Small
errors in the state cost little; errors in the coefficients cost more
(`calibrate_joint --perturb`, 32 episodes, cost `1 - skill`):

| Error | Training ranges, median / max | Chaotic well, median / max |
| --- | ---: | ---: |
| State, Gaussian std 0.01 | `0.0001` / `0.29` | `0.0003` / `0.11` |
| Coefficients, 1% | `0.0004` / `3.20` | `0.0005` / `0.12` |
| Coefficients, 5% | `0.011` / `4.06` | `0.012` / `0.92` |

The typical episode is pinned down by its hidden state, but a few are not:
with 5% coefficient errors, 4 of 32 training episodes and 7 of 32 chaotic-well
episodes lose more than `0.1`. An earlier undeclared check reported `0.0004`
scaled MSE for the state and `0.016` for 5% coefficients; how it was computed
is not recorded, and it does not reproduce as a bound.

Single-window shooting, as declared calibrations of exp051 (scaled MSE; median
over episodes in brackets):

- exp060: fitting only the newest readings fails. The newest 24 readings
  score `13.8` [`2.21`] and the newest 48 `6.24` [`1.52`], against `3.35`
  [`1.32`] for the reference's 64.
- exp061: more random restarts on the newest 64 readings do not help. 64
  restarts score `4.20` [`1.43`] against `3.35` [`1.32`] for 16, though the
  95% interval of the difference (`-2.01` to `4.14`) includes zero.
- An earlier undeclared check started these fits at the true coefficients
  and reported a median of `0.054` at 48 readings, and `0.91` rising to `1.09`
  from 16 to 64 restarts. Those values do not reproduce from random starts.
  The restart effect keeps its direction; the 48-reading window does not.

No single-window fit suffices.

Joint calibration, which fits the whole history, knows every change time and
shares the partner and drive across regimes (`calibrate_joint --part four`,
eight development episodes, eight restarts of 1500 Adam steps):

- Two of eight fits went below the truth's robust loss (`0.329` against
  `0.341`, and `0.327` against `0.335`) yet forecast with skill `-1.74` and
  `-1.04`: matching the history does not identify the system.
- The six that stalled above the truth's loss scored from `-3.38` to `0.87`.
- An earlier undeclared version allowed one known change and reported that the
  truth's loss was never beaten, with forecasts at `0.10` to `0.12` scaled
  MSE for the fits that reached it. That does not reproduce.

On this calibration, a fit that locates every change and pools the persistent
partner and drive still does not reliably forecast. Every tested baseline falls
short as well.

## Limits

A sixteen-episode calibration with every change time known
([part five](PART_FIVE.md), `--part four`, seeds 777 and 778) found five
episodes where the best fit reached or beat the truth's loss yet forecast below
zero.

The future is deterministic given the hidden state, and the evaluator checks
that the exact continuation reproduces every target. The joint-fit
calibration knew every change time and used eight episodes, so it cannot prove
identifiability, and it is not a method that solves the benchmark.
No AI agent or pretrained forecaster (Chronos) has been evaluated yet.

## Reproduce

```bash
uv --quiet run --frozen python -m priml priml.baselines.oscillator.experiments.exp051
uv --quiet run --frozen python -m priml priml.baselines.oscillator.experiments.exp052
uv --quiet run --frozen python -m priml priml.baselines.oscillator.experiments.exp060
uv --quiet run --frozen python -m priml priml.baselines.oscillator.experiments.exp061
uv --quiet run --frozen python -m priml.baselines.oscillator.scripts.calibrate_joint --part four --seed 777
uv --quiet run --frozen python -m priml.baselines.oscillator.scripts.calibrate_joint --perturb --part four --episodes 32
uv --quiet run --frozen python -m priml.baselines.oscillator.scripts.calibrate_joint --perturb --part four --family chaotic_well --episodes 32
uv --quiet run --frozen python -m priml.baselines.oscillator.scripts.calibrate_joint --perturb --part four --coefficient-error 0.01 --episodes 32
uv --quiet run --frozen python -m priml.baselines.oscillator.scripts.calibrate_joint --perturb --part four --family chaotic_well --coefficient-error 0.01 --episodes 32
```
