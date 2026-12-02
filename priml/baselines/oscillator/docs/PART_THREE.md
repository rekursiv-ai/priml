# Part three: a hidden partner, sensor noise, and unannounced changes

Part two's best method fitted a cubic law to the newest 24 noiseless positions.
Part three removes every assumption that made that easy, while keeping the
future predictable from the observations.

## Task

The observed mass is coupled by a spring to a second mass that is never
observed:

```text
a1 = -k1 x1 - c1 v1 - a x1^3 - mu tanh(v1 / 0.05) + kc (x2 - x1)
a2 = -k2 x2 - c2 v2 - kc (x2 - x1)
```

- Methods see only `x1`, with per-episode Gaussian sensor noise (std 0.01 to
  0.04). Training labels are noisy too; scores use the clean `x1`.
- 160 observed states, 64 forecast states, interval 0.05, eight substeps.
- A quarter of the episodes have no change. The rest change the observed mass's
  coefficients with 48 to 112 states remaining. The partner and coupling persist.
  Methods are given neither the change time nor whether there was one.
- Training ranges: `k1, k2` in `[0.5, 2.0]`, `c1` in `[0.02, 0.15]`, `a` in
  `[0, 0.6]`, `mu` in `[0, 0.02]`, `kc` in `[0.05, 0.3]`, `c2` in `[0.01, 0.1]`.

`exp049` evaluates the training ranges. `exp050` audits four reserved families
generated after fitting: strong coupling (`kc` 0.6 to 1.0), dry friction (`mu`
0.06 to 0.12), a resonant lightly damped partner, and hardening (`k1` 2 to 3,
`a` 0.8 to 1.5).

The learnability reference, `library_shooting`, fits the full equation form and
the hidden partner's state to the newest 96 noisy observations with 16 restarts.
It is given no change time, coefficients, hidden state, or noise level.

Scoring, attempt records, and bootstrap intervals are unchanged from part two.
The only shared change scores against the clean position held by the evaluator.
That target is identical to part two's labels, so part two's results do not move.

## Local run: 1 December 2026

Both declared campaigns completed on a local Apple CPU with one Torch thread,
32 episodes per family. Skill is `1 - MSE / MSE(zero forecast)` on the clean
future position: one is perfect, zero matches forecasting the resting position,
and negative is worse.

| Method | Training ranges | Strong coupling | Dry friction | Resonant partner | Hardening |
| --- | ---: | ---: | ---: | ---: | ---: |
| DLinear | 0.96 | 0.33 | 0.96 | 0.95 | -1.38 |
| Ridge | 0.90 | 0.37 | 0.91 | 0.94 | -1.95 |
| History net | 0.85 | 0.49 | 0.94 | 0.88 | -1.43 |
| Recent cubic physics | -1.95 | -4.53 | -9.35 | -2.26 | -3.07 |
| Last value | -1.06 | -1.37 | -1.53 | -0.69 | -1.25 |
| Library shooting | 0.92 | 0.93 | 0.93 | 0.93 | 0.79 |

On the training ranges (scaled MSE, lower is better), DLinear scored `0.0088`
and ridge `0.024`. Part two's cubic fit to the newest 24 states scored `0.73`,
because noise breaks its finite differences. The shooting reference scored
`0.019`, and is the only method that keeps its skill on every reserved family.

Three calibration experiments change one thing each:

| Experiment | Change from exp049 | Shooting scaled MSE |
| --- | --- | ---: |
| exp059 | Every change at least 96 states back | `0.011` |
| exp057 | No change | `0.010` |
| exp058 | No change; fit all 160 readings | `0.0022` |

An earlier undeclared calibration reported `0.008` and `0.0011` for the first
and last rows; neither reproduces. What does reproduce is the ordering: keeping
the change out of the shooting window helps, and on stationary histories the
whole-history fit beats the 96-reading window by `0.0081` (95% interval
`0.0029` to `0.0147`). DLinear stays at `0.007` in all three, so the
reference's lead appears only when the fit may use the whole history.

The data therefore support forecasts far better than the baselines, but only
for a method that separates the old regime from the new one. Locating the change
under noise, with a hidden state, is the open problem the benchmark poses.

## Limits

Dry friction and the resonant partner barely affected DLinear in this
run. They may need stronger settings to add difficulty. No AI agent has
been evaluated on this task, so whether current frontier systems solve it is
unmeasured.

## Reproduce

```bash
uv --quiet run --frozen python -m priml priml.baselines.oscillator.experiments.exp049
uv --quiet run --frozen python -m priml priml.baselines.oscillator.experiments.exp050
uv --quiet run --frozen python -m priml priml.baselines.oscillator.experiments.exp057
uv --quiet run --frozen python -m priml priml.baselines.oscillator.experiments.exp058
uv --quiet run --frozen python -m priml priml.baselines.oscillator.experiments.exp059
```
