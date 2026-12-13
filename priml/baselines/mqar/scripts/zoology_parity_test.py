"""Unit tests of the parity HARNESS, not of parity.

The proofs run against the real Zoology at the pinned commit
(``zoology_parity.py``; measurements under
``/opt/scratch/artifacts/priml_baselines/mqar``), which CI does not have. Here
our own code, under Zoology's parameter names, plays the reference at tiny
sizes, so these tests show that each proof compares what it says (a changed
example, draw, loss, test, or rate is reported) and that ``main`` runs the
nine. They prove nothing about agreement with Zoology, except SCHEDULE: its
reference here is torch's own ``CosineAnnealingLR``, as theirs is.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import argparse
import contextlib
import subprocess
import sys

from torch import Tensor, nn

import pytest
import torch

from priml.baselines.mqar.data import Mqar, MqarSegment
from priml.baselines.mqar.data_test import tiny_data
from priml.baselines.mqar.experiments import MqarLoop, exp000, exp_smoke
from priml.baselines.mqar.model import ZoologyLm
from priml.baselines.mqar.model_test import LAYERS, LENGTH, VOCAB, tiny_model
from priml.baselines.mqar.scripts import zoology_parity, zoology_reference
from priml.baselines.mqar.scripts.zoology_reference import DrawLog, PinnedDraws
from priml.baselines.mqar.train_step import MqarTrainStep
from priml.math.probability import weyl_randint


if TYPE_CHECKING:
    from collections.abc import Generator


ROWS: Final = 3


def _data() -> Mqar.Config:
    """data_test's segments, every one of one length, as exp000's are."""
    config = tiny_data()
    config.train[1] = config.train[0].copy_tree()
    config.train[1].num_examples = 3
    return config


class _Saved:
    """Measurements held in memory, as ``Reference`` reads them from files."""

    def __init__(self, records: dict[str, object]) -> None:
        self.records = records

    def load(self, name: str) -> object:
        return self.records[name]


def _theirs(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """Our parameters under Zoology's names, in our order."""
    mapping = zoology_parity.name_map(LAYERS)
    return {mapping[name]: value.detach().clone() for name, value in state.items()}


def _state(model: nn.Module) -> dict[str, Tensor]:
    return _theirs(dict(model.named_parameters()))


def _small_loop(tmp_path: Path) -> MqarLoop.Config:
    """exp_smoke with the tiny model on four-token examples of one pair."""
    cfg = exp_smoke()
    cfg.base_dir = tmp_path
    cfg.step.model = tiny_model()
    for segment in (*cfg.dataset.train, *cfg.dataset.test):
        segment.vocab_size = VOCAB
        segment.seq_len = LENGTH - 1
        segment.num_kv_pairs = 1
    cfg.dataset.train[0].num_examples = 7
    cfg.dataset.test[0].num_examples = 4
    cfg.dataset.batch_size = cfg.dataset.eval_batch_size = 3
    return cfg


@contextlib.contextmanager
def _loop(tmp_path: Path) -> Generator[MqarLoop]:
    loop = _small_loop(tmp_path).make()
    assert isinstance(loop, MqarLoop)
    try:
        yield loop
    finally:
        loop.close()


def _seeded() -> dict[str, Tensor]:
    torch.manual_seed(123)
    return _state(tiny_model().make())


def _updates(tmp_path: Path, seeded: dict[str, Tensor]) -> dict[str, object]:
    """Our own two updates and test, recorded in the reference's format."""
    with _loop(tmp_path) as loop:
        step = loop.step
        assert isinstance(step, MqarTrainStep)
        mapping = zoology_parity.name_map(LAYERS)
        with torch.no_grad():
            for name, parameter in step.model.named_parameters():
                parameter.copy_(seeded[mapping[name]])
        batches = list(cast(Mqar, loop.dataset).train_dataloader())
        states: list[dict[str, Tensor]] = []
        logged: list[dict[str, object]] = []
        log = DrawLog()
        optimizer = cast(torch.optim.Optimizer, step.optimizer)
        for index in range(2):
            torch.manual_seed(zoology_reference.STEP_SEED + index)
            with log:
                loss = step.train_step(**batches[index])["loss"].item()
            logged.append({"train/loss": loss, "epoch": 0})
            state = _state(step.model)
            moments = cast(dict[Tensor, dict[str, Tensor]], optimizer.state)
            for name, parameter in step.model.named_parameters():
                for key in ("exp_avg", "exp_avg_sq", "step"):
                    state[f"{mapping[name]}[{key}]"] = moments[parameter][key].clone()
            state["lr"] = torch.tensor([1e-4], dtype=torch.float64)
            states.append(state)
        metrics = loop.eval()
        logged.append(
            {"valid/loss": metrics["loss"], "valid/accuracy": metrics["accuracy"]},
        )
    return {"states": states, "logged": logged, "draws": log.draws, "sites": {}}


def _schedule() -> Tensor:
    """Torch's ``CosineAnnealingLR`` over exp000's 64 epochs, as their ``fit`` steps it."""
    parameter = nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.SGD([parameter], lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=64)
    rates: list[float] = []
    for _ in range(zoology_reference.SCHEDULE_EPOCHS):
        rates.append(cast(float, optimizer.param_groups[0]["lr"]))
        optimizer.step()
        scheduler.step()
    return torch.tensor(rates, dtype=torch.float64)


def _records(tmp_path: Path) -> dict[str, object]:
    """Every measurement, made by our own code under the reference's names."""
    data = _data().make()
    record: dict[str, object] = {}
    flat: dict[str, Tensor] = {}
    for split, batches in (
        ("train", list(data.train_dataloader())),
        ("test", list(data.eval_dataloader())),
    ):
        flat[f"{split}_inputs"] = torch.cat([b["media"] for b in batches])
        flat[f"{split}_labels"] = torch.cat([b["label"] for b in batches])
        flat[f"{split}_sizes"] = torch.tensor([len(b["media"]) for b in batches])
    record["data"] = flat
    segment = MqarSegment.Config(vocab_size=64, num_examples=7, seq_len=16)
    segment.num_kv_pairs = 3
    torch.manual_seed(5)
    record["variant"] = MqarSegment(segment).generate(11)
    with PinnedDraws() as pins:
        pinned = tiny_model().make()
    record["init"] = {
        "state": _state(pinned),
        "draws": list(pins.draws),
        "sites": dict[str, int](),
        "moved": 0,
    }
    seeded = record["seeded"] = _seeded()
    model = tiny_model().make()
    zoology_parity.copy_weights(_Saved(record), model, zoology_parity.name_map(LAYERS))
    rows = weyl_randint(0, VOCAB, (ROWS, LENGTH))
    with torch.no_grad():
        forward = {"inputs": rows, "eval": model.eval()(rows)}
        torch.manual_seed(zoology_reference.FORWARD_SEED)
        forward["train"] = model.train()(rows)
    record["forward"] = forward
    record["updates"] = _updates(tmp_path / "updates", seeded)
    label = torch.cat([b["label"] for b in data.eval_dataloader()])
    preds = torch.where(
        torch.arange(label.numel()).reshape(label.shape) % 3 == 0,
        label,
        -1,
    )
    record["metric"] = {"preds": preds, "accuracy": 1.0}
    record["schedule"] = _schedule()
    return record


@pytest.fixture
def saved(tmp_path: Path) -> _Saved:
    return _Saved(_records(tmp_path))


def test_data_init_and_forward_compared_with_themselves_are_identical(
    saved: _Saved,
) -> None:
    assert zoology_parity.prove_data(saved, _data().make()) == []
    assert zoology_parity.prove_init_pinned(saved, tiny_model()) == []
    assert zoology_parity.prove_init_seeded(saved, tiny_model()) == []
    assert zoology_parity.prove_forward(saved, tiny_model()) == []


def test_a_changed_example_draw_or_weight_is_reported(saved: _Saved) -> None:
    data = cast(dict[str, Tensor], saved.records["data"])
    data["train_inputs"][1, 2] += 1
    problems = zoology_parity.prove_data(saved, _data().make())
    assert [p.split(":")[0] for p in problems] == ["train inputs"]
    assert "DIFFERS in 1 of" in problems[0]
    init = cast(dict[str, list[object]], saved.records["init"])
    init["draws"][3] = ("normal_", (2,), (0.0, 1.0))
    assert zoology_parity.prove_init_pinned(saved, tiny_model())[0] == (
        f"draws: {len(init['draws'])} theirs, {len(init['draws'])} ours, first "
        "difference at 3"
    )
    seeded = cast(dict[str, Tensor], saved.records["seeded"])
    seeded["backbone.ln_f.bias"] += 1
    (problem,) = zoology_parity.prove_init_seeded(saved, tiny_model())
    assert problem.startswith("seeded backbone.norm_out.bias: DIFFERS in")


def test_updates_and_the_test_compared_with_themselves_are_identical(
    saved: _Saved,
    tmp_path: Path,
) -> None:
    with _loop(tmp_path / "ours") as loop:
        updates, evaluation = zoology_parity.prove_updates_and_eval(saved, loop)
    assert (updates, evaluation) == ([], [])


def test_a_changed_loss_and_test_are_reported(saved: _Saved, tmp_path: Path) -> None:
    record = cast(dict[str, list[dict[str, float]]], saved.records["updates"])
    record["logged"][1]["train/loss"] += 1
    record["logged"][2]["valid/accuracy"] = 2.0
    with _loop(tmp_path / "ours") as loop:
        updates, evaluation = zoology_parity.prove_updates_and_eval(saved, loop)
    assert [p.split(":")[0] for p in updates] == ["update 1 loss"]
    assert [p.split(":")[0] for p in evaluation] == ["accuracy"]


def test_the_schedule_is_torch_s_cosine_annealing(saved: _Saved) -> None:
    assert zoology_parity.prove_schedule(saved, exp000()) == []
    rates = cast(Tensor, saved.records["schedule"])
    rates[7] = rates[7] * (1 + 2**-40)
    (problem,) = zoology_parity.prove_schedule(saved, exp000())
    assert problem.startswith("rate: DIFFERS in 1 of 65, first at flat 7")


def test_the_metric_reports_an_accuracy_other_than_ours(saved: _Saved) -> None:
    (problem,) = zoology_parity.prove_metric(saved, _data().make())
    assert problem.startswith("accuracy: theirs 1.0 ours ")
    metric = cast(dict[str, object], saved.records["metric"])
    metric["accuracy"] = float(problem.split("ours ")[1])
    assert zoology_parity.prove_metric(saved, _data().make()) == []


def _integration(base_dir: Path, names: list[str]) -> dict[str, dict[str, object]]:
    """Our own integration runs ``names`` in the reference's format."""
    runs: dict[str, dict[str, object]] = {}
    for name in names:
        config = zoology_parity.tiny_experiment(
            zoology_reference.INTEGRATION_RUNS[name],
        )
        config.base_dir = base_dir / name
        losses: list[float] = []
        tests: list[dict[str, object]] = []
        log = DrawLog()
        with log:
            loop = config.make()
            zoology_parity._record(loop, losses, tests)
            loop.train()
        logged: list[dict[str, object]] = [{"train/loss": x} for x in losses]
        logged += [
            {"valid/loss": t["loss"], "valid/accuracy": t["accuracy"]} for t in tests
        ]
        step = cast(MqarTrainStep, loop.step)
        runs[name] = {
            "state": _theirs(dict(step.model.named_parameters())),
            "logged": logged,
            "draws": log.draws,
            "sites": {},
        }
    return runs


def test_the_integration_reports_only_what_differs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recorded run changed four ways reports those four and nothing else.

    The stopped run alone, since each run's comparison is the same code; the
    unchanged parameters reporting nothing is the identity case.
    """
    monkeypatch.setitem(
        cast(dict[str, int], zoology_reference.TINY),
        "train_examples",
        4,
    )
    runs = _integration(tmp_path / "theirs", ["stopped"])
    saved = _Saved({"integration": runs})
    logged = cast(list[dict[str, float]], runs["stopped"]["logged"])
    logged[0]["train/loss"] += 1
    logged[-1]["valid/loss"] += 1
    cast(list[object], runs["stopped"]["draws"]).pop()
    cast(dict[str, Tensor], runs["stopped"]["state"])["backbone.ln_f.bias"] += 1
    problems = zoology_parity.prove_integration(saved, tmp_path / "ours")
    assert [p.split(":")[0] for p in problems] == [
        "stopped losses",
        "stopped tests",
        "stopped draws",
        "stopped final backbone.norm_out.bias",
    ]


def test_compare_reports_shape_dtype_values_and_ulps() -> None:
    a = torch.zeros(2, 3)
    assert zoology_parity.compare("x", a, a.clone()) is None
    assert (
        zoology_parity.compare("x", a, torch.zeros(3, 2)) == "x: SHAPE (2, 3) vs (3, 2)"
    )
    assert zoology_parity.compare("x", a, a.double()) == (
        "x: DTYPE torch.float32 vs torch.float64"
    )
    b = a.clone()
    b[1, 2] = torch.nextafter(torch.tensor(0.0), torch.tensor(1.0)) * 3
    assert zoology_parity.compare("x", a, b) == (
        "x: DIFFERS in 1 of 6, first at flat 5: theirs 0.0 ours 4.203895392974451e-45, "
        "max_ulp=3"
    )
    assert (
        zoology_parity.ulps(
            torch.ones(2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int64),
        )
        == "n/a"
    )
    negative = torch.tensor([-0.0, 1.0], dtype=torch.float64)
    assert (
        zoology_parity.ulps(negative, torch.tensor([0.0, 1.0], dtype=torch.float64))
        == 0
    )
    assert zoology_parity.compare("t", torch.tensor([True]), torch.tensor([False])) == (
        "t: DIFFERS in 1 of 1, first at flat 0: theirs True ours False, max_ulp=n/a"
    )


def test_the_name_map_covers_our_model_in_order() -> None:
    model = tiny_model().make()
    mapping = zoology_parity.name_map(LAYERS)
    assert list(mapping) == [name for name, _ in model.named_parameters()]
    theirs = _state(model)
    assert zoology_parity.compare_parameters("t", theirs, model, mapping) == []
    shuffled = dict(reversed(list(theirs.items())))
    (problem,) = zoology_parity.compare_parameters("t", shuffled, model, mapping)
    assert problem.startswith("t: parameter order or names differ")


def test_main_runs_the_dump_then_the_nine_proofs_and_reports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[tuple[object, ...]] = []
    verdicts: list[list[str]] = [["update differs"]]

    def clone(root: Path, *, url: str, commit: str) -> Path:
        calls.append((url, commit))
        return root

    def run(python: Path, root: Path, out: Path) -> None:
        calls.append((python, root, out))

    def updates(*proof: object) -> tuple[list[str], list[str]]:
        del proof
        return verdicts[0], []

    def none(*proof: object) -> list[str]:
        del proof
        return []

    @contextlib.contextmanager
    def small(experiment: MqarLoop.Config, base_dir: Path) -> Generator[MqarLoop]:
        del experiment
        with _loop(base_dir) as loop:
            yield loop

    monkeypatch.setattr(zoology_parity, "clone_upstream", clone)
    monkeypatch.setattr(zoology_parity, "run_reference", run)
    monkeypatch.setattr(zoology_parity, "_cpu_loop", small)
    monkeypatch.setattr(zoology_parity, "prove_updates_and_eval", updates)
    for name in (
        "prove_data",
        "prove_init_pinned",
        "prove_init_seeded",
        "prove_forward",
        "prove_metric",
        "prove_schedule",
        "prove_integration",
    ):
        monkeypatch.setattr(zoology_parity, name, none)
    monkeypatch.setattr(sys, "argv", ["zoology_parity", "--clone", str(tmp_path)])
    assert zoology_parity.main() == 1
    out = capsys.readouterr().out
    assert "[UPDATES] 1 DIFFERENCE(S)\n    update differs" in out
    for label in ("DATA", "INIT-PINNED", "INIT-SEEDED", "FORWARD", "EVAL", "METRIC"):
        assert f"[{label}] BIT-IDENTICAL" in out
    assert "[INTEGRATION] BIT-IDENTICAL" in out
    assert calls[0] == (zoology_parity.UPSTREAM_URL, zoology_parity.UPSTREAM_COMMIT)
    assert len(calls) == 2
    verdicts[0] = list[str]()
    argv = ["zoology_parity", "--reuse", "--clone", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    assert zoology_parity.main() == 0
    assert len(calls) == 3


def test_the_reference_runs_under_their_interpreter_on_the_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, object] = {}

    def run(argv: list[str], *, env: dict[str, str], check: bool) -> None:
        seen.update(argv=argv, env=env, check=check)

    monkeypatch.setattr(subprocess, "run", run)
    out = tmp_path / "nested" / "out"
    zoology_parity.run_reference(Path("/venv/python"), Path("/clone"), out)
    assert out.is_dir()
    zoology_parity.run_reference(Path("/venv/python"), Path("/clone"), out)
    argv = cast(list[str], seen["argv"])
    assert argv[:2] == ["/venv/python", "-P"]
    assert argv[2].endswith("zoology_reference.py")
    assert argv[3:] == ["/clone", str(out)]
    env = cast(dict[str, str], seen["env"])
    assert (env["PYTHONPATH"], env["CUDA_VISIBLE_DEVICES"]) == ("/clone", "")
    assert seen["check"] is True


def test_the_saved_reference_reads_each_measurement_file(tmp_path: Path) -> None:
    torch.save({"x": torch.ones(2)}, tmp_path / "data.pt")
    loaded = cast(dict[str, Tensor], zoology_parity.Reference(tmp_path).load("data"))
    assert torch.equal(loaded["x"], torch.ones(2))


def test_the_flags_default_to_the_pinned_clone_and_environment() -> None:
    parser = argparse.ArgumentParser()
    zoology_parity._add_arguments(parser)
    flags = cast(zoology_parity.Flags, parser.parse_args([]))
    assert flags.clone == Path("/opt/scratch/caches/reference/zoology")
    assert flags.python == Path("/opt/scratch/caches/reference/zoology-venv/bin/python")
    assert flags.out == Path("/opt/scratch/artifacts/priml_baselines/mqar/reference")
    assert flags.reuse is False


def test_the_cpu_loop_is_closed_after_the_proofs(tmp_path: Path) -> None:
    with zoology_parity._cpu_loop(_small_loop(tmp_path), tmp_path) as loop:
        assert loop.runtime.device == torch.device("cpu")
        assert loop.checkpointer is None
    with pytest.raises(RuntimeError, match="closed"):
        loop.train()


def test_tiny_experiment_is_exp000_at_the_reference_s_tiny_sizes() -> None:
    config = zoology_parity.tiny_experiment(0.5)
    tiny = zoology_reference.TINY
    model = config.step.model
    assert (model.vocab_size, model.channels_in, model.max_seq_len) == (
        tiny["vocab_size"],
        tiny["d_model"],
        tiny["input_seq_len"],
    )
    assert config.early_stopping_threshold == 0.5
    assert isinstance(config.step.model, ZoologyLm.Config)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
