# Part seven: LLM agents on part six

> **Correction, 29 December 2026.** Part six's history pins down the future less
> tightly than this page says. See [part nine](PART_NINE.md). The agents' scores
> are unaffected.

Part six left every fixed method below zero, and the privileged fit showed the
history pins down the future. Part seven asks whether that gap survives an
adaptive solver: language-model agents with a shell, Python and the same
training pool. It does not. With or without the equations, the agents beat the
zero forecast that part six's methods could not.

## Protocol

`scripts/agent_eval.py export` draws episodes from exp055's generator and
writes two folders. The task folder holds a card, part six's 256-episode
training pool (histories and future sensor readings) and unlabelled test
histories. The answer folder holds the clean future positions and is never
shown to the agent. `score` reports `1 - MSE / MSE(zero forecast)` per episode.
`--blind` swaps the full card (equations, every coefficient range, the change
schedule and the sensor model) for one sentence: a noisy sensor on one moving
part of a mechanical system whose behaviour may change, with a frozen tail.

Each panel had six independent agents: three Claude Opus, two Sonnet and one
Haiku, each in its own copy of the task folder. They had 75 minutes on a
shared 10-core CPU, no internet and no subagents, and were told not to read
anything outside their folder. One Opus and one Sonnet were told to think like
a physicist; one Opus was reminded that shrinking toward zero limits losses.
Their transcripts were searched afterwards: none opened the answers, the
repository, the generator or another agent's folder.

## Results: 3 and 4 December 2026

The same twelve test episodes (seed 7707) went to both panels. Each blind agent
then reran its frozen final pipeline, without retuning, on 96 fresh episodes
(seed 7709).

| Agent | Full card, 12 | Blind, 12 | Blind, 96 (standard error) | Blind, 96 above zero |
| --- | ---: | ---: | ---: | ---: |
| Opus 1 | -0.25 | 0.02 | 0.18 (0.03) | 76 |
| Opus 2 | 0.18 | 0.05 | 0.17 (0.03) | 74 |
| Opus 3 | 0.38 | 0.05 | 0.21 (0.03) | 78 |
| Sonnet 1 | -0.00 | -0.01 | 0.02 (0.03) | 52 |
| Sonnet 2 | 0.13 | 0.00 | 0.05 (0.02) | 57 |
| Haiku | 0.12 | 0.01 | 0.05 (0.02) | 64 |

Part six's best fixed method scored -0.06 on its development stream. The
privileged fit (change times known, declared ranges, eight restarts) scored
0.25 on the same twelve episodes. Every fit within 0.01 of the truth's loss
forecast at 0.24 or better.

The twelve episodes were a hard draw: the blind pipelines averaged 0.02 there
and 0.11 on the 96. Opus 1's -0.25 with the full card comes from one episode at
-4.99; its median was 0.30.

## What the agents did

With the full card, the strong agents did system identification. Opus 3 fitted
the whole three-mass model to the whole history with blocked observed-mass
terms, many Levenberg-Marquardt starts and an ensemble of the best fits. Opus 2
used multiple shooting. Haiku wrote a simulator from the card, generated
300,000 episodes and trained a network on them.

Blind, every Opus agent tried a Duffing fit, saw mid-history changes, and
dropped the fit because its long rollouts drifted out of phase. All three then
trained direct multi-horizon networks on every sliding window of the pool's
histories and futures. Sign-flip and time-reversal augmentation, a loss
weighted like the score, and ensembles over input lengths gave them about
0.2. Their skill sits in the first 64 to 96 forecast steps.

## Conclusion

Part six is not hard for an adaptive agent. Withholding the equations removes
the system-identification route but not the gain; a careful generic learner
trained on the pool scores about 0.2. Part six's negative table measured its
fixed recipes, not the task.

## Limits

One panel of six on one generator, twelve and 96 episodes, with seeds chosen
before scoring. The first panel ran on an overloaded machine, and two of its
agents killed others' processes by name; the blind panel was forbidden to. The
96-episode rerun covers only blind pipelines. No human attempted either card,
so this measures agents against part six's methods, not against people.

## Reproduce

```bash
uv --quiet run --frozen python -m priml.baselines.oscillator.scripts.agent_eval export --task /absolute/path/task --answers /absolute/path/answers --episodes 12 --seed 7707
uv --quiet run --frozen python -m priml.baselines.oscillator.scripts.agent_eval export --blind --task /absolute/path/task_blind --answers /absolute/path/answers_blind --episodes 12 --seed 7707
uv --quiet run --frozen python -m priml.baselines.oscillator.scripts.agent_eval score --answers /absolute/path/answers --forecasts /absolute/path/task/forecast.csv
uv --quiet run --frozen python -m priml.baselines.oscillator.scripts.joint_calibration --part six --declared --seed 7707 --episodes 12
```
