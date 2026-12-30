# Part nine: releasing the observed mass

Part eight could not stop blind agents, because continuing the recent motion
already scored 0.4 to 0.5 in the first forecast steps. Part nine removes that
motion: the observed mass is stopped when the forecast starts, then let go.
Generic learners fall to the zero forecast. Blind Claude Opus agents do not.
They rediscovered enough of the physics to beat it, so part nine does not meet
the goal of a task that blind agents fail.

The same work found that part six's solvability check was too weak; see the
last results section.

## Task

`exp057` keeps part six's equations, ranges, changes and sensor, and changes
the forecast:

- At the last step of the history the observed mass is placed at position 0
  with no velocity, then released. The hidden masses and both drive tones carry
  on untouched.
- There is no outage, and 64 steps are scored instead of 192.
- The training pool never contains a release. Its futures continue undisturbed.
- Episodes are pooled: one minus total squared error over the zero forecast's.

The task card, blind or full, describes the release. Nothing in the pool shows
its effect, so a solver has to separate the observed mass's own motion from
whatever is hidden behind it.

## How the design was chosen

Two settings were changed after seeing results, then checked on fresh episodes:

- **Horizon.** At 192 steps averaged physics fits had a median episode skill of
  0.45 but a mean of -0.72 on 24 episodes. At 64 steps the mean was 0.57.
- **Score.** On 96 fresh episodes (seed 7712) at 64 steps, the mean episode
  skill was still -0.91, with a median of 0.90 and one episode at -103. Of the
  16 episodes below zero, 14 had a target below 0.3 in root mean square: the
  released mass barely moved. Pooling stops those episodes from dominating.

The pooled score and its pass rules were fixed before drawing the final 96
episodes (seed 7713), which every result below uses unless stated.

## Results: 29 December 2026

Intervals are 95% bootstrap ranges over episodes.

| Solver | Told | Pooled skill | Median episode | Episodes above zero |
| --- | --- | ---: | ---: | ---: |
| Physics fits, averaged | equations, change times | 0.68 (0.42 to 0.85) | 0.93 | 82 |
| Opus, full card | equations | 0.85 (0.77 to 0.91) | 0.94 | 86 |
| Opus 1, blind | nothing | 0.29 (0.12 to 0.44) | 0.42 | 67 |
| Opus 2, blind | nothing | 0.20 (-0.33 to 0.61) | 0.79 | 74 |
| Opus 3, blind | nothing | 0.41 (0.27 to 0.54) | 0.45 | 69 |
| Learners, five settings | nothing | -0.18 to 0.07 | | |

The rule was that blind Opus fails if its range includes zero. Two of three
agents are clearly above it. Opus 2's range includes zero, but its median
episode is the best of the three; five rows cost it 0.47 of its score.

The learners are direct networks that take the mass's position and velocity as
separate inputs, set to zero for the release. No setting was clearly above
zero. The same networks score 0.46 to 0.52 on these episodes' undisturbed
futures, so the release is what stops them.

The benchmark's fixed methods, which are not told about the release, score
-1.28 (history net) to -5.13 (ridge) on `exp057`'s 32 development episodes.

## What the agents did

The agents were Claude Opus 5.6, under part eight's rules: own task folder, 75
minutes, no internet, no subagents, at most two heavy processes. Their tool
calls were searched afterwards and none opened anything outside its folder. One
process listing showed another agent's folder and log names, which that agent
reported.

All three blind agents tried explicit equations and kept them, unlike part
seven's. Each settled on a cubic spring coupled to hidden linear oscillators,
found abrupt changes inside the history, sampled the posterior, and applied the
release by zeroing position and velocity while leaving the hidden state alone.
Two included a periodic drive. None recovered the whole system. The average of
their three forecasts scores 0.51.

The agent with the equations beat the physics fits without being told when the
changes happened. It sampled each episode's posterior instead of averaging
optimizer runs.

## Part six's solvability check was too weak

Parts five to eight call a task well-posed when no fit within 0.01 of the
truth's loss forecasts badly. That check used 8 random restarts of Adam, and
most of them stalled. A Levenberg-Marquardt fitter with 24 starts per episode,
the same declared ranges and the same known change times, finds many more fits.
On the same 24 episodes (seeds 777 to 779):

| 192 steps | Part six | Release |
| --- | ---: | ---: |
| Fits within 0.01 of the truth's loss | 373 of 576 | 329 of 576 |
| Of those, forecasting below -0.2 | 122 | 119 |
| Episodes with such a fit | 20 of 24 | 24 of 24 |
| Averaged fits, mean episode skill | 0.37 | -0.72 |
| Averaged fits, median episode skill | 0.62 | 0.45 |

So part six fails its own check. Its future is still largely recoverable: fits
weighted by likelihood score 0.89 over the first 64 steps and 0.37 over all
192. A single good fit is not enough, and the late steps are often ambiguous.
Part eight rejected variants by this check, which its baseline does not pass
either, so those rejections do not separate the variants from part six.

## Conclusion

The release separates learners that extrapolate from solvers that model the
system. It does not separate people from language models. Withholding the
equations costs Opus about two thirds of its score, not all of it.

## Limits

Three blind agents and one control, on one set of 96 episodes. Earlier panels
ran an earlier Opus, so the change in behaviour may come from the model as well
as the task. The physics fits know every change time. No person attempted the
task. The fitter, the learners and the scoring intervals live outside the
repository.

## Reproduce

```bash
uv --quiet run --frozen python -m priml priml.baselines.oscillator.experiments.exp057 --override working_dir=/absolute/path/development
uv --quiet run --frozen python -m priml.baselines.oscillator.scripts.agent_eval export --part nine --blind --task /absolute/path/task --answers /absolute/path/answers --episodes 96 --seed 7713
uv --quiet run --frozen python -m priml.baselines.oscillator.scripts.agent_eval score --answers /absolute/path/answers --forecasts /absolute/path/task/forecast.csv
```
