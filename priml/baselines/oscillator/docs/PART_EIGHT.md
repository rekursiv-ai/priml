# Part eight: hardening part six against blind agents

> **Correction, 29 December 2026.** The well-posedness check used here is too
> weak, and part six itself fails it under a stronger fitter, so it does not
> separate the rejected variants from part six. See [part nine](PART_NINE.md).
> The agents' scores are unaffected.

Part seven's blind Opus agents scored about 0.2 on part six without the
equations. Part eight tried to harden the task until they score at or below
zero, while the history still pins down the future by part six's check. It
failed: every variant that passed the check left the agents above zero, and
every variant that took their gain away failed the check.

## Protocol

A variant changes exp055's generator or training pool. Each variant had to
pass two tests before an agent panel:

- **Stand-in learner.** A direct multi-horizon network written to copy what
  part seven's blind Opus agents did: it cleans each history, trains networks
  on every sliding window of the pool's histories and futures, adds sign-flipped
  copies, weights the loss like the score and averages over input lengths. On
  exp055 it scores 0.16 (standard error 0.04) on 96 episodes (seed 7709),
  against blind Opus's 0.17 to 0.21 on the same episodes. A second version
  shrinks each block of 16 forecast steps by a factor fitted on a held-out
  quarter of the pool.
- **Well-posedness.** Part six's privileged fit (change times known, declared
  ranges, eight restarts of 1500 Adam steps) on 24 episodes (seeds 777, 778,
  779). A fit within 0.01 of the truth's loss must not forecast badly.

## Variants: 20 December 2026

| Variant | Change from exp055 | Stand-in (standard error) | Well-posedness |
| --- | --- | ---: | --- |
| exp055 | none | 0.16 (0.04) | passed in part six |
| Longer outage | 512 readings, outage 48 to 64, last regime 176 to 240 | 0.11 (0.03) | rejected: part six's 32 to 48 outage already failed |
| Twice faster | step 0.10 | 0.12 (0.03) | rejected: the same outage spans twice the cycles |
| Three times faster | step 0.15 | 0.15 (0.04) | rejected, as above |
| Faster second tone | frequency 4.25 to 7.25, amplitude 1.2 to 3.6 | 0.16 (0.04)* | not run: no harder than exp055 |
| Quadratic term | quadratic 0.1 to 0.4 | 0.11 (0.04)* | failed |
| Small pool | 32 training episodes | -0.04 (0.06)* | same generator as exp055 |
| Quadratic, small pool | both | -0.10 (0.09)* | failed, as quadratic term |
| Faster tone, small pool | both | -0.22 (0.13)* | not run |

\* Shrinking version, trained on three quarters of the pool.

In the quadratic variant, 10 of 24 fits came within 0.01 of the truth's loss;
two of them, both below the truth's loss, forecast at -0.88 and -0.23. Part
six rejected a design for one such fit. The longer-outage fits that converged
(3 of 24) all forecast above zero, but part six had already found an ambiguous
episode at a shorter outage.

Every variant left the stand-in 0.26 to 0.69 skill in the first 32 forecast
steps. The small pools went negative only because the stand-in over-forecast
the later steps.

## Panel: small pool

Three Claude Opus agents, under part seven's rules (own task folder, 75
minutes, no internet, no subagents, at most two heavy processes, no killing
by name), got the blind card, a 32-episode pool (seed 1101) and 96 test
histories (seed 7711). The generator is exp055's, so part six's check covers
it. Their transcripts show no access outside their folders.

| Agent | Mean (standard error) | Above zero | Steps 0 to 32 | 32 to 64 | 64 to 96 | 96 to 192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Opus 1 | 0.12 (0.02) | 76 | 0.49 | 0.21 | -0.00 | -0.02 |
| Opus 2 | 0.07 (0.02) | 64 | 0.39 | 0.15 | 0.02 | -0.01 |
| Opus 3 | 0.09 (0.02) | 69 | 0.43 | 0.15 | 0.06 | -0.01 |

Each agent beat zero by three to six standard errors. All three trained on
windows cut from the 96 test histories as well as the pool, so a small pool
barely limits them. Opus 1 normalized each window by its amplitude; Opus 2
shrank later forecast blocks by cross-validated factors; Opus 3 fitted a ridge
model and networks on its residual. Each first tried per-episode physics fits
and dropped them.

## Conclusion

On this generator, the early forecast steps carry the learnable signal for
both routes. The history pins down the future only while the outage is short,
and a short outage lets a generic learner keep 0.4 to 0.5 skill over the first
32 steps. Shrinking later steps toward zero turns that into a positive mean.
Lengthening the outage or adding asymmetry cuts the stand-in only to about
0.11 and makes the future ambiguous inside the declared model. No variant tried
here is solvable through the physics but not by blind Opus.

## Limits

The stand-in screens variants; only the small pool went to real agents. The
well-posedness check knows every change time, covers 24 episodes and uses
part five's 0.01 margin, which is not a statistical test. No human attempted
the blind card, so "solvable" means the history pins down the future, not that
a person can extract it. The stand-in, the variant configs and the privileged
fit runs live outside the repository.

## Reproduce

```bash
uv --quiet run --frozen python -m priml.baselines.oscillator.scripts.agent_eval export --blind --train 32 --task /absolute/path/task --answers /absolute/path/answers --episodes 96 --seed 7711
uv --quiet run --frozen python -m priml.baselines.oscillator.scripts.agent_eval score --answers /absolute/path/answers --forecasts /absolute/path/task/forecast.csv
```
