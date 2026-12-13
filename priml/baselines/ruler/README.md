# RULER

RULER (Hsieh et al., 2024, https://arxiv.org/abs/2404.06654) measures how much
of a long context a model really uses. It has 13 synthetic tasks: eight
needle-in-a-haystack variants, variable tracking, common and frequent word
extraction, and two question-answering tasks. Each one is generated at six
lengths, 4,096 to 131,072 tokens, with 500 samples per task and length. This
directory ports the generators and the scorer of NVIDIA/RULER at commit
`db43f92ff634bbce1c33d1fb15858aec4bba509a` (Apache-2.0). Every sample, every
random draw, and every score are proved equal to theirs.

The model (`exp000`) is not chosen yet. No training is involved: RULER only
evaluates.

## Reproduce

Run every command from the root of a fresh clone.

### Data

```bash
priml/baselines/ruler/scripts/prepare_data.py
```

This stages, under `/opt/scratch/datasets/ruler`: the Paul Graham essays
(rebuilt from pinned Wayback Machine captures), SQuAD v2.0 dev, HotpotQA dev
(distractor), the wonderwords word lists, nltk's punkt, and the Phi-3
tokenizer. Every file is pinned by digest in `scripts/pins.tsv`.

### Parity with the reference

```bash
priml/baselines/ruler/scripts/ruler_parity.py --smoke
priml/baselines/ruler/scripts/ruler_parity.py --out /opt/scratch/artifacts/priml_baselines/ruler/parity_4096 --lengths 4096
```

The first command compares all 13 tasks on the synthetic corpora under
`testdata/smoke` in about a minute. The second runs RULER's own code on the
staged data, then ours, and compares them. Tasks with an essay haystack need
nltk's punkt on our side, so they are reported as `NOT RUN` in a full run.

### Parity measured

Every comparison below found every sample, every draw total, and every score
identical to RULER's, with the Phi-3-mini-128k tokenizer and the `Phi3`
template, at seed 42. Each wall time is on one CPU and includes running their
code.

| Length | Tasks | Samples | Wall time |
|---|---|---|---|
| 4,096 | all 13 but `qa_2` (see below) | 500 | 2:38 + 1:41 |
| 8,192 | all 13 | 500 | 4:41 + 8:02 |
| 16,384 | 8 without essays | 500 | 14:57 |
| 32,768 | 8 without essays | 500 | 40:13 |
| 16,384 to 131,072 | all 13 | 20 | 2:33, 4:14, 7:18, 12:44 |

## Provenance of the published numbers

The published Phi3-mini row (README commit `88f1b54`, 2024-08-08) cannot be
regenerated from the repository:

- Thirty-two commits touched `scripts/data` between that row and `db43f92`:
  `a81ce66` `190af59` `52a99bd` `fb07f10` `ce7cd3c` `5973c2a` `c5341b4`
  `ce84052` `b28e81a` `7097a4f` `26ed7ba` `e88d2c4` `27a843f` `75c0546`
  `b6cde3e` `4a216f4` `defffc8` `48cbc8b` `d4293b9` `bef704e` `efb127e`
  `d3e91e8` `fad844e` `c4dc9bc` `56ea4ef` `6c1e0a0` `ce88858` `9f1c84d`
  `98a7d43` `533f013` `f954952` `92663ff`. They include the switch from a
  linear to a binary search for each haystack's size (`56ea4ef`,
  2025-06-03), which changes the size of every sample.
- The essay corpus was built in filesystem order until `fb07f10`
  (2024-08-20) sorted it, so the authors' essay haystacks are unknown.
- The `Phi3` chat template entered `template.py` in `190af59` and `52a99bd`,
  after the row was published.

So `exp000` reproduces their code at `db43f92`, not the inputs behind the
published row.

## Known defect in the reference

At `db43f92`, `qa_2` (HotpotQA) at 4,096 tokens never finishes with the Phi-3
tokenizer, the `Phi3` template, and seed 42. Question 7 has 10 gold documents.
Its sample is retried with 28, then 18 documents (4,788 tokens, over the
budget), then 8. Eight is fewer than its gold documents, so
`random.sample(more, 8 - 10)` raises `ValueError`. The retry loop shrinks only
while the size exceeds its step of 10, so it retries 8 forever. Ten documents
would fit (3,593 tokens), but the step skips them. A stack dump of their
process after 78 minutes showed `index=7, used_docs=8`. The port mirrors this
loop exactly, so `qa_2` at 4,096 is not computable with the authors' code.
