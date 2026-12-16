"""CLRS-30, trained as the authors' ``examples/run.py`` trains it, one algorithm per run.

``exp000`` is google-deepmind/clrs ``clrs/examples/run.py`` at commit
67148904783a33e10183ec84de908c706031524f with every flag at its default: the
Triplet-GMPNN of Ibarz et al. 2022 ("A Generalist Neural Algorithmic
Learner"), single-task, on BFS. It is never edited. The CLRS benchmark
paper's own headline models (Memnet, MPNN, and PGN trained at n = 16 only,
Veličković et al. 2022) are NOT what ``run.py`` runs, and are not reproduced
here. ``exp001``-``exp029`` change one thing, the algorithm, in the
benchmark's order (``CLRS_30_ALGS``), BFS excepted; each target is the
paper's single-task Triplet-GMPNN test score (Ibarz et al. 2022, Table 2,
test micro-F1 at n = 64, mean of 10 seeds).

``scripts/clrs_parity.py`` proves every batch of all thirty algorithms, and
the evaluation, equal to theirs bit for bit. The model is plain torch
initialized by the authors' recipe; from their initial weights, on their
batch, its forward and five updates agree with their eager JAX to float32
rounding (``clrs_parity.py model`` reports the table).

Stage the test sets once, then launch::

    uv --quiet run --frozen python -m priml.baselines.clrs.scripts.prepare_data
    uv --quiet run --frozen python -m priml priml.baselines.clrs.experiments.exp000
"""

from __future__ import annotations

from dataclasses import field
from typing import TYPE_CHECKING, Self, cast, override

import logging

from configgle import Makes

from priml.baselines.clrs.data import TASKS, Clrs, as_batch, processed_spec
from priml.baselines.clrs.evaluation import evaluate
from priml.baselines.clrs.model import Pgn
from priml.baselines.clrs.probing import DataPoint
from priml.baselines.clrs.specs import CATEGORIES
from priml.baselines.clrs.train_step import ClrsTrainStep
from priml.runtime import SingleProcess
from priml.train.train_loop import TrainLoop


if TYPE_CHECKING:
    from collections.abc import Iterable

    from torch import Tensor

    import numpy as np

    from priml.baselines.clrs.samplers import Feedback
else:
    from wrapt import lazy_import

    np = lazy_import("numpy")  # ~90 ms; only joining a pass's batches uses it.


logger = logging.getLogger(__name__)


class ClrsLoop(TrainLoop):
    """``run.py``'s loop: validate after updates 1, 1 + E, ...; test the best weights."""

    class Config(
        Makes["ClrsLoop"],
        TrainLoop.Config[ClrsTrainStep.Config, Clrs.Config],
    ):
        """The step, the data, ``train_steps`` and ``eval_every``."""

        step: ClrsTrainStep.Config = field(default_factory=ClrsTrainStep.Config)
        """The network and its update."""

        dataset: Clrs.Config = field(default_factory=Clrs.Config)
        """The task's samplers and test set."""

        max_steps: float = 10_000
        """Updates (``--train_steps``)."""

        num_steps_eval: float = 50
        """Updates between validations (``--eval_every``)."""

        @override
        def finalize(self) -> Self:
            # The data's preprocessing decides the probes the network encodes
            # and decodes; the task decides its categorical widths.
            self.step.model.spec = processed_spec(self.dataset)
            self.step.model.categories = CATEGORIES.get(self.dataset.task.name, {})
            return super().finalize()

    def __init__(self, config: Config) -> None:
        self.best_score = -1.0
        """The best validation score so far (``best_score``)."""
        self.best_state: dict[str, Tensor] | None = None
        """The weights that scored it (``best.pkl``)."""
        super().__init__(config)

    @override
    def eval(self) -> dict[str, object]:
        """Validate: score as many batches as the split holds, joined (``collect_and_eval``).

        Returns:
          metrics: Each output's score and their mean, ``score``.

        """
        step = self.step
        assert isinstance(step, ClrsTrainStep)
        return dict(score_pass(step, self.dataset_split("val")))

    def dataset_split(self, split: str) -> Iterable[Feedback]:
        """Return one evaluation pass over ``split``."""
        return cast(Clrs, self.dataset).eval_dataloader(split)

    @override
    def _maybe_eval(self, *, is_final: bool = False, force: bool = False) -> None:
        """Validate after updates 1, 1 + E, ...; after training, test the best weights."""
        del force
        step = self.step.global_step
        if is_final:
            # ``main`` validates inside its last step, then tests.
            self._maybe_eval()
            train_step = self.step
            assert isinstance(train_step, ClrsTrainStep)
            if self.best_state is not None:
                train_step.model.load_state_dict(self.best_state)
            tested: dict[str, object] = {
                **score_pass(train_step, self.dataset_split("test")),
            }
            self._publish_eval_metrics(tested, eval_time=0.0, step=step, is_final=True)
            logger.info("RESULT: test after %d updates: %s", step, tested)
            return
        due = (step - 1) % self.num_steps_eval == 0 and step != self._last_eval_step
        if not due:
            return
        metrics = self.eval()
        self._publish_eval_metrics(metrics, eval_time=0.0, step=step, is_final=False)
        logger.info("Validation after %d updates: %s", step, metrics)
        self.keep_if_best(step, cast(float, metrics["score"]))
        self._last_eval_step = step

    def keep_if_best(self, step: int, score: float) -> None:
        """Keep the weights when they validate best so far, or after the first update.

        Args:
          step: Updates taken.
          score: Their validation score.

        """
        if score > self.best_score or step == 1:
            train_step = self.step
            assert isinstance(train_step, ClrsTrainStep)
            self.best_score = score
            self.best_state = {
                k: v.detach().clone() for k, v in train_step.model.state_dict().items()
            }


def score_pass(step: ClrsTrainStep, batches: Iterable[Feedback]) -> dict[str, float]:
    """Predict every batch, join outputs and predictions, and ``evaluate`` them.

    Args:
      step: Predicts.
      batches: One evaluation pass.

    Returns:
      scores: Each output's score, and ``score``, their mean.

    """
    outputs: list[tuple[DataPoint, ...]] = []
    preds: list[dict[str, DataPoint]] = []
    for feedback in batches:
        outputs.append(feedback.outputs)
        preds.append(step.predict(**step.preprocess_batch({**as_batch(feedback)})))
    joined_outputs = tuple(join_points(points) for points in zip(*outputs, strict=True))
    joined_preds = {
        name: join_points(tuple(p[name] for p in preds)) for name in preds[0]
    }
    return evaluate(joined_outputs, joined_preds)


def join_points(points: tuple[DataPoint, ...]) -> DataPoint:
    """Join per-batch points into one ``DataPoint``.

    Args:
      points: One point per batch, all of one name, location and type.

    Returns:
      joined: Their values concatenated on the batch axis.

    """
    first = points[0]
    return DataPoint(
        name=first.name,
        location=first.location,
        type_=first.type_,
        data=np.concatenate([p.data for p in points]),
    )


def exp000() -> ClrsLoop.Config:
    """BFS, with every flag of ``run.py`` at its default: the Triplet-GMPNN baseline.

    - Data: on-the-fly samples of 4, 7, 11, 13, and 16 nodes, a length per
      batch in turn, edge rates drawn from 0.1-0.9; batches of 32; ``pos``
      redrawn as sorted uniforms; validation on 64 fixed 16-node graphs,
      batches drawn with replacement; test on the benchmark's 32 64-node
      graphs. Seed 42.
    - Model: hidden width 128; MPNN over the full graph with max
      aggregation, triplet messages of width 8, an update gate biased shut,
      layer norm; hints encoded and decoded, fed back soft; scalar-hint
      encoders at ``1 / sqrt(128)``, others LeCun; no teacher forcing, no
      dropout.
    - Update: summed output and hint losses; global-norm clip 1.0, Adam at
      1e-3 (optax); 10,000 updates; validate after every 50th from the
      first, test the best-validating weights.

    Hypothesis:
      The port draws the same data, initializes and scores the same way,
      and updates to the last float32 bits of theirs, so its test score
      lands within seed spread of the paper's Triplet-GMPNN BFS score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. A Generalist Neural Algorithmic Learner, LoG 2022.
        Table 2, Triplet-GMPNN, BFS: 99.73% +- 0.04.
      https://arxiv.org/abs/2205.15659
        Veličković et al. The CLRS Algorithmic Reasoning Benchmark, ICML 2022.
      https://github.com/google-deepmind/clrs
        Commit 67148904783a33e10183ec84de908c706031524f, ``examples/run.py``.

    Results:
      TBD.

    """
    cfg = ClrsLoop.Config()
    cfg.study_name = "clrs"
    cfg.experiment_name = "exp000"
    return cfg


def exp001() -> ClrsLoop.Config:
    """exp000 on Articulation Points.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 88.32% +- 2.01.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp001"
    cfg.dataset.task = TASKS["articulation_points"]
    return cfg


def exp002() -> ClrsLoop.Config:
    """exp000 on Activity Selector.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 95.18% +- 0.45.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp002"
    cfg.dataset.task = TASKS["activity_selector"]
    return cfg


def exp003() -> ClrsLoop.Config:
    """exp000 on Bellman-Ford.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 97.39% +- 0.19.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp003"
    cfg.dataset.task = TASKS["bellman_ford"]
    return cfg


def exp004() -> ClrsLoop.Config:
    """exp000 on Binary Search.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 77.58% +- 2.35.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp004"
    cfg.dataset.task = TASKS["binary_search"]
    return cfg


def exp005() -> ClrsLoop.Config:
    """exp000 on Bridges.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 93.99% +- 2.07.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp005"
    cfg.dataset.task = TASKS["bridges"]
    return cfg


def exp006() -> ClrsLoop.Config:
    """exp000 on Bubble Sort.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 67.68% +- 5.50.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp006"
    cfg.dataset.task = TASKS["bubble_sort"]
    return cfg


def exp007() -> ClrsLoop.Config:
    """exp000 on DAG Shortest Paths.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 98.19% +- 0.30.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp007"
    cfg.dataset.task = TASKS["dag_shortest_paths"]
    return cfg


def exp008() -> ClrsLoop.Config:
    """exp000 on DFS.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 47.79% +- 4.19.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp008"
    cfg.dataset.task = TASKS["dfs"]
    return cfg


def exp009() -> ClrsLoop.Config:
    """exp000 on Dijkstra.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 96.05% +- 0.60.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp009"
    cfg.dataset.task = TASKS["dijkstra"]
    return cfg


def exp010() -> ClrsLoop.Config:
    """exp000 on Kadane's maximum subarray.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN, Find Max. Subarray: 76.36% +- 0.43.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp010"
    cfg.dataset.task = TASKS["find_maximum_subarray_kadane"]
    return cfg


def exp011() -> ClrsLoop.Config:
    """exp000 on Floyd-Warshall.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 48.52% +- 1.04.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp011"
    cfg.dataset.task = TASKS["floyd_warshall"]
    return cfg


def exp012() -> ClrsLoop.Config:
    """exp000 on Graham Scan.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 93.62% +- 0.91.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp012"
    cfg.dataset.task = TASKS["graham_scan"]
    return cfg


def exp013() -> ClrsLoop.Config:
    """exp000 on Heapsort.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 31.04% +- 5.82.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp013"
    cfg.dataset.task = TASKS["heapsort"]
    return cfg


def exp014() -> ClrsLoop.Config:
    """exp000 on Insertion Sort.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 78.14% +- 4.64.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp014"
    cfg.dataset.task = TASKS["insertion_sort"]
    return cfg


def exp015() -> ClrsLoop.Config:
    """exp000 on Jarvis' March.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 91.01% +- 1.30.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp015"
    cfg.dataset.task = TASKS["jarvis_march"]
    return cfg


def exp016() -> ClrsLoop.Config:
    """exp000 on Knuth-Morris-Pratt, validated on 20-node strings.

    Not ``run.py``'s 16: its ``main`` passes ``val_lengths=[16]``, and with
    ``--length_needle -8`` a needle of 8 makes ``MatcherSampler`` call
    ``rng.choice(0)``, which raises ("a must be greater than 0") while the
    validation set is built, so their run cannot start (``clrs_parity.py``
    shows both sides raise it). 20 is what ``create_samplers`` picks when
    not overridden (5/4 of the longest training length). The algorithm and
    the length are one change: the algorithm cannot run without it.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 19.51% +- 4.57.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp016"
    cfg.dataset.task = TASKS["kmp_matcher"]
    cfg.dataset.val_length = 20
    return cfg


def exp017() -> ClrsLoop.Config:
    """exp000 on LCS Length.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 80.51% +- 1.84.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp017"
    cfg.dataset.task = TASKS["lcs_length"]
    return cfg


def exp018() -> ClrsLoop.Config:
    """exp000 on Matrix Chain Order.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 91.68% +- 0.59.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp018"
    cfg.dataset.task = TASKS["matrix_chain_order"]
    return cfg


def exp019() -> ClrsLoop.Config:
    """exp000 on Minimum.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 97.78% +- 0.55.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp019"
    cfg.dataset.task = TASKS["minimum"]
    return cfg


def exp020() -> ClrsLoop.Config:
    """exp000 on MST-Kruskal.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 89.80% +- 0.77.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp020"
    cfg.dataset.task = TASKS["mst_kruskal"]
    return cfg


def exp021() -> ClrsLoop.Config:
    """exp000 on MST-Prim.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 86.39% +- 1.33.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp021"
    cfg.dataset.task = TASKS["mst_prim"]
    return cfg


def exp022() -> ClrsLoop.Config:
    """exp000 on Naive String Matcher, validated on 20-node strings.

    Not ``run.py``'s 16, for exp016's reason: with ``val_lengths=[16]`` their
    run raises while building the validation set. The algorithm and the
    length are one change.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 78.67% +- 4.99.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp022"
    cfg.dataset.task = TASKS["naive_string_matcher"]
    cfg.dataset.val_length = 20
    return cfg


def exp023() -> ClrsLoop.Config:
    """exp000 on Optimal BST.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 73.77% +- 1.48.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp023"
    cfg.dataset.task = TASKS["optimal_bst"]
    return cfg


def exp024() -> ClrsLoop.Config:
    """exp000 on Quickselect.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 0.47% +- 0.25.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp024"
    cfg.dataset.task = TASKS["quickselect"]
    return cfg


def exp025() -> ClrsLoop.Config:
    """exp000 on Quicksort.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 64.64% +- 5.12.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp025"
    cfg.dataset.task = TASKS["quicksort"]
    return cfg


def exp026() -> ClrsLoop.Config:
    """exp000 on Segments Intersect.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 97.64% +- 0.09.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp026"
    cfg.dataset.task = TASKS["segments_intersect"]
    return cfg


def exp027() -> ClrsLoop.Config:
    """exp000 on strongly connected components.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN, SCC: 43.43% +- 3.15.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp027"
    cfg.dataset.task = TASKS["strongly_connected_components"]
    return cfg


def exp028() -> ClrsLoop.Config:
    """exp000 on Task Scheduling.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 87.25% +- 0.35.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp028"
    cfg.dataset.task = TASKS["task_scheduling"]
    return cfg


def exp029() -> ClrsLoop.Config:
    """exp000 on Topological Sort.

    Hypothesis:
      The baseline recipe lands within seed spread of the paper's score.

    References:
      https://arxiv.org/abs/2209.11142
        Ibarz et al. 2022, Table 2, Triplet-GMPNN: 87.27% +- 2.67.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp029"
    cfg.dataset.task = TASKS["topological_sort"]
    return cfg


def exp_smoke() -> ClrsLoop.Config:
    """exp000 at minimum size, for checking that the loop runs.

    Hypothesis:
      Three updates on 2- and 3-node graphs through a 6-wide network with
      5-wide triplets, two
      validations, and the test pass exercise every path the full run
      takes: sampling, staged test data, training, validation, the best
      weights, and the final test.

    References:
      None.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp_smoke"
    cfg.step.model.hidden_dim = 6
    processor = cfg.step.model.processor
    assert isinstance(processor, Pgn.Config)
    processor.nb_triplet_fts = 5
    cfg.dataset.train_lengths = [2, 3]
    cfg.dataset.val_length = 3
    cfg.dataset.batch_size = 4
    cfg.dataset.eval_batch_size = 16
    cfg.max_steps = 3
    cfg.num_steps_eval = 2
    runtime = cfg.runtime = SingleProcess.Config()
    runtime.device = "cpu"
    cfg.checkpointer = None
    return cfg
