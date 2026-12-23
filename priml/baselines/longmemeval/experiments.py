"""LongMemEval experiments: the authors' BM25 memory recall, GPT-4o reading, and a smoke run.

Run one with the priml launcher, e.g. (exp000 reads the 2.7 GB LongMemEval_M):

    uv --quiet run --frozen python -m priml priml.baselines.longmemeval.experiments.exp000
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from priml.baselines.longmemeval.benchmark import Benchmark
from priml.baselines.longmemeval.judge import JUDGE_MODEL
from priml.baselines.longmemeval.reader import EncodingBudget, ReaderPrompt, Tiktoken
from priml.baselines.longmemeval.values import Turns


if TYPE_CHECKING:
    from priml.baselines.longmemeval import chat
else:
    from wrapt import lazy_import

    # Sagent comes from the export's longmemeval extra; only exp002 needs it.
    chat = lazy_import("priml.baselines.longmemeval.chat")


def exp000() -> Benchmark.Config:
    """Flat BM25 over whole sessions of LongMemEval_M, keys equal to values.

    Hypothesis:
      The authors' sparse baseline, ``run_retrieval.sh longmemeval_m flat-bm25
      session``, reproduces their memory recall: BM25 over each session's user
      messages ranks the evidence sessions of LongMemEval_M's 500 questions.

    References:
      https://arxiv.org/abs/2410.10813
        Wu et al., "LongMemEval: Benchmarking Chat Assistants on Long-Term
        Interactive Memory", ICLR 2025. Table 9, K = V, BM25, value = session:
        Recall@5 0.634, NDCG@5 0.516, Recall@10 0.710, NDCG@10 0.540.
      https://github.com/xiaowu0162/LongMemEval/tree/9e0b455f4ef0e2ab8f2e582289761153549043fc

    Results:
      Measured 2026-12-12, full size, CPU, 80 s. Every per-question metric and
      both averages below equal, bit for bit, what the authors' own
      ``run_retrieval.py`` and ``print_retrieval_metrics.py`` give at the pinned
      commit. Recall is ``metric.evaluate_retrieval``'s ``recall_all``; NDCG is
      its ``ndcg_any``.

      | average over                      | R@5    | NDCG@5 | R@10   | NDCG@10 |
      |-----------------------------------|--------|--------|--------|---------|
      | Table 9                           | 0.634  | 0.516  | 0.710  | 0.540   |
      | all 500 questions                 | 0.6340 | 0.5164 | 0.7100 | 0.5395  |
      | 470 non-abstention (``printed``)  | 0.6149 | 0.5344 | 0.6936 | 0.5583  |
      | 419, user evidence (``averaged``) | 0.5680 | 0.5995 | 0.6563 | 0.6263  |

      Table 9 is the mean over all 500 questions, abstention ones included;
      both of the authors' current report scripts drop questions that the
      paper's numbers kept, so neither prints the published values.

    """
    cfg = Benchmark.Config()
    cfg.experiment_name = "exp000"
    return cfg


def exp001() -> Benchmark.Config:
    """exp000 with each user message as its own item (value = round).

    Hypothesis:
      Indexing single user turns, the paper's round granularity, lowers BM25
      recall at a fixed cutoff, since a turn carries fewer of the question's
      words than its session.

    References:
      https://arxiv.org/abs/2410.10813
        Table 9, K = V, BM25, value = round: Recall@5 0.472, NDCG@5 0.352,
        Recall@10 0.538, NDCG@10 0.372.

    Results:
      Measured 2026-12-12, full size, CPU, 80 s; bit for bit the authors' code
      at the pinned commit, as in exp000. Recall is ``recall_all``, NDCG is
      ``ndcg_any``; turn rows score ``metric.evaluate_retrieval``, session rows
      ``metric.evaluate_retrieval_turn2session`` (the top k distinct sessions).

      | level, average over        | R@5    | NDCG@5 | R@10   | NDCG@10 |
      |----------------------------|--------|--------|--------|---------|
      | Table 9 (round)            | 0.472  | 0.352  | 0.538  | 0.372   |
      | session, all 500           | 0.4720 | 0.3520 | 0.5380 | 0.3720  |
      | session, 470 (``printed``) | 0.4489 | 0.3660 | 0.5170 | 0.3869  |
      | turn, all 500              | 0.4500 | 0.3478 | 0.5100 | 0.3692  |
      | turn, 470 (``printed``)    | 0.4255 | 0.3615 | 0.4894 | 0.3839  |

      Table 9's round row is the turn ranking scored at session level, averaged
      over all 500 questions. The hypothesis holds: every cutoff is lower than
      exp000's.

    """
    cfg = exp000()
    cfg.experiment_name = "exp001"
    cfg.values = Turns.Config()
    return cfg


def exp002() -> Benchmark.Config:
    """exp000 on LongMemEval_S, its whole history read and judged by GPT-4o.

    Hypothesis:
      The paper's long-context reading, ``run_generation.sh longmemeval_s gpt-4o
      full-history-session 1000 json false con``, judged by ``evaluate_qa.py
      gpt-4o``, reproduces its QA accuracy. The data, reader, and judge are one
      change: the paper reports this accuracy only for that combination.

    References:
      https://arxiv.org/abs/2410.10813
        Figure 3(b), GPT-4o on LongMemEval_S with Chain-of-Note: 0.640
        (0.606 without).
      https://github.com/xiaowu0162/LongMemEval/tree/9e0b455f4ef0e2ab8f2e582289761153549043fc
        ``README.md`` recommends top-k 1000, ``json``, all turns, ``con``;
        ``run_generation.py`` cuts the history at 128,000 - 800 - 1,000
        ``o200k_base`` tokens.

    Results:
      TBD. Two departures from the reference, both in ``chat.py``: OpenAI is
      reached over its Responses API instead of Chat Completions, and the
      greedy temperature is ``GreedyOpenAI``'s, not the request's.

    """
    cfg = exp000()
    cfg.experiment_name = "exp002"
    cfg.dataset.path = "/datasets/longmemeval/longmemeval/longmemeval_s"
    reader = cfg.reader = ReaderPrompt.Config()
    reader.topk_context = 1000
    reader.model = JUDGE_MODEL
    reader.reader = chat.SagentChat.Config()
    budget = reader.truncation = EncodingBudget.Config()
    budget.max_tokens = 128_000 - reader.answer_tokens - 1_000
    budget.encoding = Tiktoken.Config()
    cfg.judge = chat.SagentChat.Config()
    return cfg


def exp_smoke() -> Benchmark.Config:
    """exp000 on the oracle file, whose histories hold only the evidence sessions.

    Hypothesis:
      The staged data loads and every stage runs, in seconds.

    References:
      https://arxiv.org/abs/2410.10813

    Results:
      Installation check only.

    """
    cfg = exp000()
    cfg.experiment_name = "exp_smoke"
    cfg.dataset.path = "/datasets/longmemeval/longmemeval/longmemeval_oracle"
    return cfg
