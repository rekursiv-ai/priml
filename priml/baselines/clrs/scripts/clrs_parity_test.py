"""Unit tests of the parity HARNESS: comparisons, caching, reports; not the reference.

The reference runs under its own interpreter; these tests stand fake records and
a fake interpreter in for it, proving the harness reports what differs and
nothing else. ``clrs_parity.py`` itself proves the port against the reference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

import json
import sys

import numpy as np
import pytest
import torch

from priml.baselines.clrs import experiments
from priml.baselines.clrs.algorithms.tie_inputs import tie_inputs
from priml.baselines.clrs.data import TASKS, Clrs
from priml.baselines.clrs.evaluation import evaluate
from priml.baselines.clrs.model import Pgn
from priml.baselines.clrs.net import ClrsNet
from priml.baselines.clrs.samplers import build_sampler
from priml.baselines.clrs.scripts import clrs_parity
from priml.baselines.clrs.scripts.clrs_parity import Mismatch, ModelReport
from priml.baselines.clrs.train_step import ClrsTrainStep


if TYPE_CHECKING:
    from priml.baselines.clrs.probing import DataPoint


@dataclass(kw_only=True, slots=True)
class _Flags:
    """The parsed flags :class:`clrs_parity.Flags` names, as a test builds them."""

    out: Path
    python: Path
    dataset_path: Path
    clone: Path = Path("/clone")
    proof: str = "data"
    algorithms: list[str] = field(default_factory=lambda: ["bfs"])
    rerun: bool = False


def _interpreter(tmp_path: Path, script: str) -> Path:
    path = tmp_path / "python"
    path.write_text(f"#!/bin/sh\n{script}\n")
    path.chmod(0o755)
    return path


def _flags(tmp_path: Path, script: str = "exit 0") -> _Flags:
    return _Flags(
        out=tmp_path / "out",
        python=_interpreter(tmp_path, script),
        dataset_path=tmp_path / "datasets",
    )


def test_compare_names_the_first_difference_and_its_ulps() -> None:
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    b = a.copy()
    assert clrs_parity.compare(a, b) is None
    b[1:2] = np.nextafter(b[1:2], np.float32(9))
    assert clrs_parity.compare(a, b) == (
        "1 of 3 differ; first at (1,): np.float32(2.0) vs "
        "np.float32(2.0000002); max ULP 1"
    )
    assert clrs_parity.compare(a, a.astype(np.float64)) == "dtype float32 vs float64"
    assert clrs_parity.compare(a, a[:2]) == "shape (3,) vs (2,)"


def test_max_ulp_counts_steps_across_zero() -> None:
    tiny = np.nextafter(np.zeros(1, dtype=np.float32), np.float32(1))
    assert clrs_parity.max_ulp(tiny, np.negative(tiny)) == 2
    double = np.array([1.0])
    assert clrs_parity.max_ulp(double, np.nextafter(double, 2.0)) == 1
    assert clrs_parity.max_ulp(np.array([1]), np.array([2])) == "n/a"


def test_compare_records_reports_one_sided_and_differing_keys() -> None:
    found = clrs_parity.compare_records(
        "A",
        {"same": np.zeros(2), "diff": np.zeros(2), "theirs": np.zeros(1)},
        {"same": np.zeros(2), "diff": np.ones(2), "ours": np.zeros(1)},
    )
    assert [(m.field, m.detail.split(";")[0]) for m in found] == [
        ("diff", "2 of 2 differ"),
        ("ours", "only ours"),
        ("theirs", "only theirs"),
    ]
    assert str(found[1]) == "[A] ours: only ours"


def test_draws_compare_per_method_whatever_the_site() -> None:
    found = clrs_parity.compare_draws(
        "A",
        {"uniform a.py:1": 2, "choice a.py:2": 1, "choice a.py:3": 1},
        {"uniform ours.py:9": 2, "choice ours.py:7": 3},
    )
    assert found == [Mismatch(component="A", field="draws choice", detail="2 vs 3")]


def test_run_reference_returns_their_last_error_line(tmp_path: Path) -> None:
    flags = _flags(tmp_path)
    assert clrs_parity.run_reference(flags, "data") == ""
    flags.python = _interpreter(
        tmp_path,
        'echo "Trace" >&2; echo "ValueError: x" >&2; exit 1',
    )
    assert clrs_parity.run_reference(flags, "data") == "ValueError: x"
    flags.python = _interpreter(tmp_path, "exit 3")
    assert clrs_parity.run_reference(flags, "data") == "exit 3"


def test_run_reference_passes_the_clone_and_arguments(tmp_path: Path) -> None:
    seen = tmp_path / "seen"
    script = f'echo "$PYTHONPATH $CUDA_VISIBLE_DEVICES $JAX_DISABLE_JIT|$*" > {seen}'
    flags = _flags(tmp_path, script)
    clrs_parity.run_reference(flags, "model", "bfs")
    assert seen.read_text().strip().endswith("clrs_reference.py model bfs")
    assert seen.read_text().startswith("/clone  1|-P ")
    clrs_parity.run_reference(flags, "model", "bfs", eager=False)
    assert seen.read_text().startswith("/clone  0|-P ")


def test_data_config_follows_mains_validation_length(tmp_path: Path) -> None:
    config = clrs_parity.data_config("bfs", tmp_path, "create_samplers")
    assert (config.task, config.working_dir, config.val_length) == (
        TASKS["bfs"],
        tmp_path,
        16,
    )
    matcher = clrs_parity.data_config("kmp_matcher", tmp_path, "create_samplers")
    assert matcher.val_length == 20
    assert clrs_parity.data_config("kmp_matcher", tmp_path, "main").val_length == 16


def _tiny(dataset_path: Path) -> Clrs.Config:
    """BFS on 2- and 3-node graphs, a 3-trajectory staged test set."""
    config = clrs_parity.data_config("bfs", dataset_path, "main")
    config.train_lengths = [2, 3]
    config.val_length = 3
    config.batch_size = 4
    config.eval_batch_size = 5
    config.max_steps_samples = 3
    dataset_path.mkdir(parents=True)
    count, n, steps = 3, 2, 2
    np.savez(
        dataset_path / "bfs_test.npz",
        allow_pickle=False,
        input_pos=np.tile(np.array([0.0, 0.5]), (count, 1)),
        input_s=np.tile(np.array([1.0, 0.0]), (count, 1)),
        input_A=np.ones((count, n, n)),
        input_adj=np.ones((count, n, n)),
        hint_pi_h=np.zeros((count, steps, n)),
        hint_reach_h=np.ones((count, steps, n)),
        output_pi=np.zeros((count, n)),
        lengths=np.full(count, steps, dtype=np.float64),
    )
    return config


def test_our_events_follow_mains_draw_order(tmp_path: Path) -> None:
    events = clrs_parity.our_events(
        _tiny(tmp_path / "datasets"),
        train_steps=3,
        eval_every=2,
    )
    kinds = [key.split("|")[1] for key in events if key.split("|")[2] == "lengths"]
    # Dummy; step 0 trains then validates (13 batches of 5); 1; 2 validates; test.
    assert kinds == [
        "dummy",
        "train",
        *["predict"] * 13,
        "train",
        "train",
        *["predict"] * 13,
        "predict",
    ]
    evaluations = {
        key.split("|")[0] for key in events if key.split("|")[1] == "evaluate"
    }
    assert len(evaluations) == 3


def _cache(flags: _Flags, mode: str, record: dict[str, np.ndarray]) -> Path:
    out = flags.out / "data" / mode / "main"
    out.mkdir(parents=True)
    np.savez(out / "bfs.npz", allow_pickle=False, **record)
    return out


def test_prove_data_compares_against_their_cached_record(tmp_path: Path) -> None:
    flags = _flags(tmp_path, "exit 9")
    config = _tiny(flags.dataset_path)
    ours = clrs_parity.our_events(config, train_steps=5, eval_every=2)
    _cache(flags, "production", ours)
    assert clrs_parity.prove_data(config, "production", flags) == []
    key = next(iter(ours))
    ours[key] = ours[key] + 1
    out = flags.out / "data" / "production" / "main"
    np.savez(out / "bfs.npz", allow_pickle=False, **ours)
    (found,) = clrs_parity.prove_data(config, "production", flags)
    assert found.field == key


def test_prove_data_runs_them_once_and_compares_their_error(tmp_path: Path) -> None:
    flags = _flags(tmp_path, 'echo "ValueError: theirs" >&2; exit 1')
    config = _tiny(flags.dataset_path)
    found = clrs_parity.prove_data(config, "production", flags)
    assert (flags.out / "data" / "production" / "main" / "bfs.error").read_text() == (
        "ValueError: theirs"
    )
    assert {m.detail for m in found} == {"only theirs", "only ours"}


def test_prove_data_reads_what_their_run_saved(tmp_path: Path) -> None:
    flags = _flags(tmp_path)
    config = _tiny(flags.dataset_path)
    saved = tmp_path / "saved.npz"
    np.savez(
        saved,
        allow_pickle=False,
        **clrs_parity.our_events(config, train_steps=5, eval_every=2),
    )
    # Their runner's arguments: -P, the runner, data, mode, algorithm, out, ...
    flags.python = _interpreter(tmp_path, f'cp {saved} "$6/$5.npz"')
    assert clrs_parity.prove_data(config, "production", flags) == []


def test_our_error_is_compared_with_theirs(tmp_path: Path) -> None:
    flags = _flags(tmp_path)
    config = clrs_parity.data_config("naive_string_matcher", flags.dataset_path, "main")
    config.train_lengths = [2]
    config.max_steps_samples = 3
    out = flags.out / "data" / "production" / "main"
    out.mkdir(parents=True)
    (out / "naive_string_matcher.error").write_text("ValueError: theirs")
    (found,) = clrs_parity.prove_data(config, "production", flags)
    assert found.field == "error"
    assert found.detail.startswith("dtype <U18 vs <U")


def test_pinned_data_counts_each_methods_draws(tmp_path: Path) -> None:
    flags = _flags(tmp_path)
    config = _tiny(flags.dataset_path)
    out = flags.out / "data" / "pinned" / "main"
    out.mkdir(parents=True)
    (out / "bfs.error").write_text("ValueError: theirs")
    (out / "bfs.sites.json").write_text(json.dumps({"uniform run.py:1": 1}))
    found = clrs_parity.prove_data(config, "pinned", flags)
    draws = {m.field: m.detail for m in found if m.field.startswith("draws ")}
    assert draws["draws uniform"].startswith("1 vs ")
    assert "draws binomial" in draws


def _smoke_step() -> ClrsTrainStep:
    step = experiments.exp_smoke().copy_tree().finalize().step.make()
    assert isinstance(step, ClrsTrainStep)
    return step


def _theirs(step: ClrsTrainStep) -> dict[str, np.ndarray]:
    """Return a record shaped as ``clrs_reference.model`` saves one, from our own step."""
    model = cast(ClrsNet, step.model)
    names = clrs_parity.haiku_names(model)
    record: dict[str, np.ndarray] = {}
    params = dict(model.named_parameters())
    for ours, haiku in names.items():
        value = params[ours].detach()
        value = (value.T if haiku.endswith("/w") else value).numpy().copy()
        record[f"init/{haiku}"] = value
        record[f"grad/{haiku}"] = np.zeros_like(value)
        for index in range(5):
            record[f"step/{index}/{haiku}"] = value
    record["grad/loss"] = np.array(1.0, dtype=np.float32)
    for index in range(5):
        record[f"step/{index}/loss"] = np.array(1.0, dtype=np.float32)
        feedback = build_sampler(
            "bfs",
            -1,
            seed=index,
            length=3,
            track_max_steps=False,
        ).next(4)
        record |= _prefixed(f"batch/{index}", clrs_parity._feedback_record(feedback))
    # Nodes x nodes: net._decode_node gives a node pointer a logit per target node.
    record["forward/output/pi"] = np.zeros((4, 3, 3), dtype=np.float32)
    outputs: list[DataPoint] = []
    for index in range(2):
        feedback = build_sampler(
            "bfs",
            -1,
            seed=9 + index,
            length=3,
            track_max_steps=False,
        ).next(4)
        record |= _prefixed(
            f"eval/batch/{index}",
            clrs_parity._feedback_record(feedback),
        )
        outputs.append(feedback.outputs[0])
    joined = clrs_parity._joined(tuple(outputs))
    record[f"eval/pred/pi|{joined.location}|{joined.type_}"] = joined.data
    for name, value in evaluate((joined,), {"pi": joined}).items():
        record[f"eval/score/{name}"] = np.asarray(value, dtype=np.float64)
    return record


def _prefixed(prefix: str, record: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {f"{prefix}/{key}": value for key, value in record.items()}


def test_model_report_loads_their_weights_and_proves_the_scores() -> None:
    torch.manual_seed(0)
    theirs = _theirs(_smoke_step())
    torch.manual_seed(1)
    step = _smoke_step()
    report = clrs_parity.model_report(step, theirs, "bfs")
    assert report.exact == []
    # Forward, loss, gradient, and five updates' loss and weights.
    assert len(report.rows) == 1 + 1 + 1 + 10
    assert report.rows[0].startswith("forward bfs: 1 arrays, 36 elements")
    count = len(list(step.model.parameters()))
    assert report.rows[2].startswith(f"grad bfs: {count} arrays")
    theirs["eval/score/pi"] = np.asarray(0.5)
    broken = clrs_parity.model_report(_smoke_step(), theirs, "bfs")
    assert [m.component for m in broken.exact] == ["C eval bfs"]


def test_loaded_weights_are_their_weights_transposed() -> None:
    torch.manual_seed(0)
    source = _smoke_step()
    theirs = _theirs(source)
    torch.manual_seed(1)
    target = cast(ClrsNet, _smoke_step().model)
    names = clrs_parity.haiku_names(target)
    clrs_parity._load(dict(target.named_parameters()), names, theirs, "init")
    for (name, ours), (_, original) in zip(
        target.named_parameters(),
        source.model.named_parameters(),
        strict=True,
    ):
        assert torch.equal(ours, original), name


def test_haiku_names_follow_construction_order() -> None:
    model = cast(ClrsNet, clrs_parity._our_step("floyd_warshall").model)
    names = clrs_parity.haiku_names(model)
    prefix = "net/~_construct_encoders_decoders/algo_0_"
    assert names["encoders.Pi_h.1.weight"] == f"{prefix}Pi_h_enc_linear_1/w"
    assert names["decoders.Pi.4.bias"] == f"{prefix}Pi_dec_linear_4/b"
    processor = "net/mpnn_aggr_clrs_processor"
    assert names["processor.m_1.weight"] == f"{processor}/linear/w"
    assert names["processor.o3.weight"] == f"{processor}/linear_13/w"
    assert names["processor.gates.2.bias"] == f"{processor}/linear_16/b"
    assert names["processor.mlp.1.weight"] == f"{processor}/mlp/~/linear_1/w"
    assert names["processor.ln.weight"] == f"{processor}/layer_norm/scale"
    assert names["processor.ln.bias"] == f"{processor}/layer_norm/offset"
    step = experiments.exp_smoke().copy_tree().finalize().step
    assert isinstance(step.model.processor, Pgn.Config)
    step.model.processor.nb_triplet_fts = 0
    step.model.processor.gated = False
    names = clrs_parity.haiku_names(cast(ClrsNet, step.make().model))
    assert names["processor.o2.weight"] == f"{processor}/linear_5/w"
    assert not any(".gates." in n or ".triplets." in n for n in names)


def test_prove_model_reads_their_cache_and_pins_torchs_draws(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flags = _flags(tmp_path, "exit 0")
    seen: list[str] = []

    def report(step: object, theirs: dict[str, np.ndarray], label: str) -> ModelReport:
        del step
        seen.append(label)
        assert theirs["x"].tolist() == [1]
        assert torch.rand(2).tolist() == [0.5, 0.5]
        return ModelReport(exact=[], rows=["row"])

    def our_step(algorithm: str) -> str:
        return algorithm

    monkeypatch.setattr(clrs_parity, "model_report", report)
    monkeypatch.setattr(clrs_parity, "_our_step", our_step)
    saved = tmp_path / "saved.npz"
    np.savez(saved, x=np.array([1]))
    # Their runner's arguments: -P, the runner, model, algorithm, out, dataset.
    flags.python = _interpreter(tmp_path, f'cp {saved} "$5/model_$4.npz"')
    assert clrs_parity.prove_model("bfs", flags).rows == ["row"]
    # Cached now: a failing runner is never started.
    flags.python = _interpreter(tmp_path, "exit 5")
    assert clrs_parity.prove_model("bfs", flags).rows == ["row"]
    assert seen == ["bfs", "bfs"]
    (tmp_path / "failing").mkdir()
    with pytest.raises(RuntimeError, match="Their model run failed: exit 4"):
        clrs_parity.prove_model("bfs", _flags(tmp_path / "failing", "exit 4"))
    # An eager zero-length scan reruns them jitted; the label says so.
    np.savez(saved, x=np.array([1]), jit=np.array(True))
    (tmp_path / "scan").mkdir()
    flags = _flags(tmp_path / "scan")
    flags.python = _interpreter(
        tmp_path / "scan",
        f'[ "$JAX_DISABLE_JIT" = 1 ] && {{ echo "ValueError: zero-length scan" >&2; '
        f'exit 1; }}; cp {saved} "$5/model_$4.npz"',
    )
    clrs_parity.prove_model("lcs_length", flags)
    assert seen[-1] == "lcs_length (jit)"


def test_our_step_is_exp000s_network_for_the_task() -> None:
    model = cast(ClrsNet, clrs_parity._our_step("bfs").model)
    assert model.hidden_dim == 128
    assert set(model.encoder_layers) == {"pos", "A", "adj", "s", "pi_h", "reach_h"}


@pytest.mark.parametrize(
    ("found", "exit_code"),
    [([], 0), ([Mismatch(component="A", field="f", detail="d")], 1)],
)
def test_main_runs_the_data_proof_per_mode_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    found: list[Mismatch],
    exit_code: int,
) -> None:
    calls: list[tuple[str, str, str]] = []

    def prove(
        config: Clrs.Config,
        mode: str,
        flags: object,
        validation: str,
    ) -> list[Mismatch]:
        del flags
        calls.append((config.task.name, mode, validation))
        return found[: len(calls) == 1]

    monkeypatch.setattr(clrs_parity, "prove_data", prove)
    argv = ["data", "--algorithms", "bfs", "kmp_matcher", "--out", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", ["clrs_parity.py", *argv])
    assert clrs_parity.main() == exit_code
    assert calls == [
        ("bfs", "production", "main"),
        ("bfs", "pinned", "main"),
        ("kmp_matcher", "production", "main"),
        ("kmp_matcher", "production", "create_samplers"),
        ("kmp_matcher", "pinned", "main"),
        ("kmp_matcher", "pinned", "create_samplers"),
    ]
    printed = capsys.readouterr().out
    assert ("[DATA] BIT-IDENTICAL" in printed) == (not found)


@pytest.mark.parametrize(
    "exact",
    [[], [Mismatch(component="B", field="w", detail="d")]],
)
def test_main_runs_the_model_proof_per_algorithm(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    exact: list[Mismatch],
) -> None:
    def prove(algorithm: str, flags: object) -> ModelReport:
        del flags
        return ModelReport(exact=exact, rows=[f"{algorithm} row"])

    monkeypatch.setattr(clrs_parity, "prove_model", prove)
    argv = ["model", "--algorithms", "bfs", "dfs"]
    monkeypatch.setattr(sys, "argv", ["clrs_parity.py", *argv])
    assert clrs_parity.main() == (1 if exact else 0)
    printed = capsys.readouterr().out
    assert "  dfs row" in printed
    assert ("[EVAL bfs] BIT-IDENTICAL" in printed) == (not exact)
    assert ("    [B] w: d" in printed) == bool(exact)


def test_prove_ties_reads_their_record_and_compares_every_key(tmp_path: Path) -> None:
    # Their record: minimum's first input unchanged, its first output wrong.
    (keys,) = tie_inputs("minimum", 0)
    saved = tmp_path / "theirs.npz"
    np.savez(
        saved,
        allow_pickle=False,
        **{
            "minimum|0/args|0": np.asarray(keys),
            "minimum|0/outputs|00|min|node|mask_one": np.zeros((1, 5)),
        },
    )
    # Their runner's arguments: -P, the runner, ties, out, seeds, algorithms.
    flags = _flags(tmp_path, f'cp {saved} "$4/ties.npz"')
    flags.algorithms = ["minimum"]
    found = clrs_parity.prove_ties(flags)
    fields = {m.field: m.detail for m in found}
    assert "minimum|0/args|0" not in fields
    assert fields["minimum|0/outputs|00|min|node|mask_one"].startswith("1 of 5 differ")
    assert fields["minimum|7/args|0"] == "only ours"
    # Per seed: inputs pos and key, output min, hints pred_h, min_h, and i, one arg.
    assert len(fields) == clrs_parity.TIE_SEEDS * (2 + 1 + 3 + 1) - 2 + 1
    (tmp_path / "failing").mkdir()
    with pytest.raises(RuntimeError, match="Their tie run failed: exit 3"):
        clrs_parity.prove_ties(_flags(tmp_path / "failing", "exit 3"))


@pytest.mark.parametrize(
    "found",
    [[], [Mismatch(component="TIES", field="k", detail="d")]],
)
def test_main_runs_the_ties_proof(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    found: list[Mismatch],
) -> None:
    def prove(flags: object) -> list[Mismatch]:
        del flags
        return found

    monkeypatch.setattr(clrs_parity, "prove_ties", prove)
    monkeypatch.setattr(sys, "argv", ["clrs_parity.py", "ties"])
    assert clrs_parity.main() == (1 if found else 0)
    printed = capsys.readouterr().out
    assert ("[TIES] BIT-IDENTICAL" in printed) == (not found)
    assert ("    [TIES] k: d" in printed) == bool(found)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
