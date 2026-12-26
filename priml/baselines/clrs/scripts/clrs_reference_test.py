"""Unit tests of the reference RUNNER, not of google-deepmind/clrs.

The pinned clone needs JAX, Haiku, and TensorFlow, which the monorepo does not
carry. Fake modules with the names the runner reaches stand in for theirs;
these tests prove the runner pins, records, and saves what it is handed, not
that the arrays are theirs (``clrs_parity.py`` proves that).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Final, cast
from unittest.mock import Mock

import sys

from numpy.lib.npyio import NpzFile
from treekle import json_loads

import numpy as np
import pytest

from priml.baselines.clrs.algorithms.tie_inputs import tie_inputs
from priml.baselines.clrs.scripts import clrs_reference
from priml.baselines.clrs.scripts.clrs_reference import PinnedRandomState


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from numpy.typing import NDArray


SEED: Final = 7


def _weyl(*k: int) -> NDArray[np.float64]:
    """Draws ``k`` of the sequence, exactly as the docstring states them."""
    return np.mod(np.array(k, dtype=np.float64) * 0.6180339887498949, 1.0)


def test_uniform_continues_one_weyl_sequence() -> None:
    draws = PinnedRandomState(SEED)
    first = draws.uniform()
    assert type(first) is float
    assert first == _weyl(SEED + 1).item(0)
    later = draws.uniform(-1.0, 1.0, size=(2,))
    assert isinstance(later, np.ndarray)
    assert np.array_equal(later, -1 + 2 * _weyl(SEED + 2, SEED + 3))
    assert PinnedRandomState(SEED + 9973).uniform() == first
    assert PinnedRandomState().uniform() == _weyl(1).item(0)
    # Far along, where ``k * 1.618...`` would round apart from ``k * 0.618...``.
    far = PinnedRandomState(9972).uniform(size=(64,))
    assert np.array_equal(far, _weyl(*range(9973, 9973 + 64)))


def test_each_method_maps_its_own_draws_and_is_counted_by_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(PinnedRandomState, "sites", Counter[str]())
    draws = PinnedRandomState(0)
    below = draws.randint(3)
    assert type(below) is int
    # Draws are positive, so ``int`` floors them.
    assert below == int(_weyl(1).item(0) * 3)
    assert draws.randint(5, 9) == 5 + int(_weyl(2).item(0) * 4)
    # A draw equal to ``p`` is a failure: success is ``u < p``.
    trial = draws.binomial(1, _weyl(3).item(0))
    assert (type(trial), trial) == (int, 0)
    pick = draws.choice([0.25, 0.5, 0.75])
    assert (type(pick), pick) == (float, [0.25, 0.5, 0.75][int(_weyl(4).item(0) * 3)])
    assert np.array_equal(draws.permutation(3), np.argsort(_weyl(5, 6, 7)))
    assert {site.split()[0] for site in PinnedRandomState.sites} == {
        "binomial",
        "choice",
        "permutation",
        "randint",
    }


def test_randint_floors_into_its_range() -> None:
    assert PinnedRandomState(0).randint(10) == 6
    values = PinnedRandomState(0).randint(5, 7, size=(3, 2))
    assert isinstance(values, np.ndarray)
    assert values.dtype == np.int64
    assert values.shape == (3, 2)
    assert set(values.ravel().tolist()) <= {5, 6}


def test_binomial_pins_one_trial() -> None:
    assert PinnedRandomState(0).binomial(1, 0.7) == 1
    assert PinnedRandomState(0).binomial(1, 0.5) == 0
    trials = PinnedRandomState(0).binomial(1, 0.5, size=4)
    assert isinstance(trials, np.ndarray)
    assert trials.dtype == np.int64
    with pytest.raises(ValueError, match="not 2"):
        PinnedRandomState(0).binomial(2, 0.5)


def test_permutation_orders_its_draws() -> None:
    order = PinnedRandomState(0).permutation(4)
    assert np.array_equal(np.sort(order), [0, 1, 2, 3])
    assert order.dtype == np.int64


@pytest.mark.parametrize("x", [[2, 3], np.array([2, 3])], ids=["list", "array"])
def test_permutation_refuses_a_sequence(x: object) -> None:
    with pytest.raises(TypeError):
        PinnedRandomState(0).permutation(cast(int, x))


def test_choice_takes_from_a_pool_or_a_range() -> None:
    assert PinnedRandomState(0).choice(10) == 6
    assert PinnedRandomState(0).choice([0.25, 0.5, 0.75]) == 0.5
    picks = PinnedRandomState(0).choice(np.int64(3), size=(2,))
    assert isinstance(picks, np.ndarray)
    assert picks.tolist() == [1, 0]
    with pytest.raises(ValueError, match="replacement"):
        PinnedRandomState(0).choice(3, replace=False)


def test_every_draw_is_counted_at_its_call_site(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(PinnedRandomState, "sites", Counter[str]())
    draws = PinnedRandomState(0)
    for _ in range(2):
        draws.uniform()
    ((site, count),) = PinnedRandomState.sites.items()
    # The caller's frame, never the runner's own; a wrapper (mutation testing's
    # trampoline) may stand between them.
    assert site.startswith("uniform ")
    assert "clrs_reference.py" not in site
    assert count == 2


class _Point:
    """Their ``DataPoint``: built positionally, as theirs is."""

    def __init__(
        self,
        name: str,
        location: str,
        type_: str,
        data: NDArray[np.float64],
    ) -> None:
        self.name = name
        self.location = location
        self.type_ = type_
        self.data = data


@dataclass(slots=True, kw_only=True)
class _Features:
    inputs: list[_Point]
    hints: list[_Point]
    lengths: np.ndarray


@dataclass(slots=True, kw_only=True)
class _Feedback:
    features: _Features
    outputs: list[_Point]


POS: Final = np.array([[0.0, 0.25, 0.5], [0.0, 0.25, 0.5]])
"""Two graphs of three nodes; ``shift`` tags a batch by its first value."""


def _feedback(shift: float = 0.0) -> _Feedback:
    return _Feedback(
        features=_Features(
            inputs=[_Point("pos", "node", "scalar", POS + shift)],
            hints=[_Point("pi_h", "node", "pointer", np.zeros((4, 2, 3)))],
            lengths=np.array([2.0, 4.0]),
        ),
        outputs=[_Point("pi", "node", "pointer", np.zeros_like(POS))],
    )


def _module(name: str, **attributes: object) -> ModuleType:
    module = ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


def _install(monkeypatch: pytest.MonkeyPatch, *modules: ModuleType) -> None:
    for module in modules:
        monkeypatch.setitem(sys.modules, module.__name__, module)


@dataclass(slots=True, kw_only=True)
class _RunFlags:
    """Their absl ``FLAGS``: parsed by a call, read as attributes."""

    argv: list[str] = field(default_factory=list)
    seed: int = 42
    train_lengths: list[str] = field(default_factory=lambda: ["4", "7"])
    algorithms: list[str] = field(default_factory=lambda: ["bfs"])
    batch_size: int = 1
    processor_type: str = "triplet_gmpnn"
    use_ln: bool = True
    nb_triplet_fts: int = 8
    nb_heads: int = 1
    hidden_size: int = 2
    encoder_init: str = "xavier_on_scalars"
    use_lstm: bool = False
    learning_rate: float = 1e-3
    grad_clip_max_norm: float = 1.0
    freeze_processor: bool = False
    dropout_prob: float = 0.0
    hint_teacher_forcing: float = 0.0
    hint_repred_mode: str = "soft"
    nb_msg_passing_steps: int = 1

    def __call__(self, argv: list[str]) -> list[str]:
        self.argv = argv
        return argv


def test_data_records_every_batch_their_main_draws(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(clrs_reference._Recorder, "events", [])
    monkeypatch.setattr(np.random, "RandomState", np.random.RandomState)
    monkeypatch.setattr(PinnedRandomState, "sites", Counter[str]())
    models = _module("clrs.models")
    clrs = _module("clrs")
    asked: list[object] = []

    def create_samplers(*args: object, **kwargs: object) -> None:
        asked.append((args, kwargs["val_lengths"]))

    def main(argv: list[str]) -> None:
        assert argv == []
        cast(Callable[..., object], run.create_samplers)("rng", val_lengths=[16])
        np.random.RandomState(3).uniform()
        build = cast(type[clrs_reference._Recorder], models.BaselineModel)
        model = build(dummy_trajectory=[_feedback()], spec=None)
        model.init(None, 0)
        assert model.feedback(None, _feedback(1.0), 0) == 0.0
        assert model.predict(None, _feedback(2.0).features, 0) == ({}, None)
        model.save_model("best.pkl")
        model.restore_model("best.pkl", only_load_processor=False)
        evaluate = cast(Callable[..., dict[str, float]], clrs.evaluate)
        assert evaluate(_feedback().outputs, {}) == {"score": 0.0}

    flags = _RunFlags()
    run = _module(
        "clrs.examples.run",
        FLAGS=flags,
        main=main,
        create_samplers=create_samplers,
    )
    _install(monkeypatch, clrs, models, run)
    clrs_reference.data("pinned", "bfs", tmp_path, tmp_path / "data", "create_samplers")
    assert asked == [(("rng",), None)]
    assert flags.argv == [
        "run",
        "--algorithms=bfs",
        "--train_steps=5",
        "--eval_every=2",
        f"--dataset_path={tmp_path / 'data'}",
        f"--checkpoint_path={tmp_path}",
    ]
    sites = json_loads((tmp_path / "bfs.sites.json").read_text(), dict[str, int])
    assert sum(sites.values()) == 1
    with cast(NpzFile, np.load(tmp_path / "bfs.npz")) as saved:
        kinds = sorted({key.split("|")[1] for key in saved.files})
        assert kinds == ["dummy", "evaluate", "predict", "train"]
        pos = saved["001|train|inputs|00|pos|node|scalar"]
        assert np.array_equal(pos, POS + 1.0)
        assert np.array_equal(saved["002|predict|lengths"], [2.0, 4.0])
        assert "002|predict|hints|00|pi_h|node|pointer" in saved.files
        assert "003|evaluate|outputs|00|pi|node|pointer" in saved.files


def test_data_in_production_keeps_numpys_generator_and_mains_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(clrs_reference._Recorder, "events", [])
    monkeypatch.setattr(np.random, "RandomState", np.random.RandomState)
    asked: list[object] = []

    def create_samplers(**kwargs: object) -> None:
        asked.append(kwargs["val_lengths"])

    def main(argv: list[str]) -> None:
        del argv
        assert np.random.RandomState is not PinnedRandomState
        cast(Callable[..., object], run.create_samplers)(val_lengths=[16])

    run = _module(
        "clrs.examples.run",
        FLAGS=_RunFlags(),
        main=main,
        create_samplers=create_samplers,
    )
    _install(monkeypatch, _module("clrs"), _module("clrs.models"), run)
    clrs_reference.data("production", "bfs", tmp_path, tmp_path, "main")
    assert asked == [[16]]


def test_data_saves_their_draws_even_when_main_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(clrs_reference._Recorder, "events", [])

    def main(argv: list[str]) -> None:
        del argv
        raise ValueError("a must be greater than 0")

    run = _module("clrs.examples.run", FLAGS=_RunFlags(), main=main)
    _install(monkeypatch, _module("clrs"), _module("clrs.models"), run)
    with pytest.raises(ValueError, match="greater than 0"):
        clrs_reference.data("production", "bfs", tmp_path, tmp_path, "main")
    assert (tmp_path / "bfs.sites.json").exists()
    assert not (tmp_path / "bfs.npz").exists()


def test_data_refuses_to_pickle_an_object_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(clrs_reference._Recorder, "events", [])

    def main(argv: list[str]) -> None:
        del argv
        clrs_reference.record_evaluate([_object_point()], predictions=None)

    run = _module("clrs.examples.run", FLAGS=_RunFlags(), main=main)
    _install(monkeypatch, _module("clrs"), _module("clrs.models"), run)
    with pytest.raises(ValueError, match="allow_pickle"):
        clrs_reference.data("production", "bfs", tmp_path, tmp_path, "main")


def test_ties_refuses_to_pickle_an_object_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_minimum(monkeypatch, stages=([_object_point()], [], []))
    with pytest.raises(ValueError, match="allow_pickle"):
        clrs_reference.ties(tmp_path, seeds=1, names=["minimum"])


def test_ties_refuses_a_run_missing_a_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_minimum(monkeypatch, stages=([], []))
    with pytest.raises(ValueError, match="shorter"):
        clrs_reference.ties(tmp_path, seeds=1, names=["minimum"])


def test_ties_records_their_probes_and_the_arguments_after(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def minimum(keys: np.ndarray) -> tuple[None, str]:
        keys[0] = -1.0
        return None, "probes"

    def split_stages(probes: object, spec: object) -> tuple[list[_Point], ...]:
        assert (probes, spec) == ("probes", "minimum spec")
        # One run: their probing.split_stages gives each stage a batch axis of 1.
        return (
            [_Point("key", "node", "scalar", np.zeros((1, 5)))],
            [_Point("min", "node", "mask_one", np.zeros((1, 5)))],
            [_Point("min_h", "node", "mask_one", np.zeros((2, 1, 5)))],
        )

    _install(
        monkeypatch,
        _module("clrs._src.algorithms", minimum=minimum),
        _module("clrs._src.probing", split_stages=split_stages),
        _module("clrs._src.specs", SPECS={"minimum": "minimum spec"}),
    )
    clrs_reference.ties(tmp_path, 2, ["minimum"])
    with cast(NpzFile, np.load(tmp_path / "ties.npz")) as saved:
        assert sorted(saved.files) == [
            f"minimum|{seed}/{key}"
            for seed in (0, 1)
            for key in (
                "args|0",
                "hints|00|min_h|node|mask_one",
                "inputs|00|key|node|scalar",
                "outputs|00|min|node|mask_one",
            )
        ]
        for seed in (0, 1):
            (keys,) = tie_inputs("minimum", seed)
            expected = np.array(keys, dtype=np.float64)
            expected[0] = -1.0
            assert np.array_equal(saved[f"minimum|{seed}/args|0"], expected)


def _same[T](value: T) -> T:
    """Their ``jit``: runs the function as given."""
    return value


class _Net:
    """Their transformed network: ``apply`` predicts and logs what it was given."""

    def __init__(self, model: _Model, steps: int) -> None:
        self.model = model
        self.steps = steps
        """Hint steps ``apply`` returns."""

    def apply(
        self,
        params: dict[str, dict[str, NDArray[np.float64]]],
        key: object,
        features: list[_Features],
        **kwargs: object,
    ) -> tuple[dict[str, object], list[dict[str, object]]]:
        (only,) = features
        weight = params["net/a"]["w"].item(0)
        self.model.calls.append(
            ("apply", weight, key, only.inputs[0].data.item(0), kwargs),
        )
        # Nodes x targets: their node-pointer decoder scores every node pair.
        logits = np.ones((2, 3, 3))
        return {"pi": logits}, [{"pi_h": np.zeros_like(logits)}] * self.steps


class _Model:
    """Their ``BaselineModel``, logging every call ``model`` makes."""

    def __init__(self, jax: clrs_reference._Jax, steps: int, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.calls: list[tuple[object, ...]] = []
        self.net_fn = _Net(self, steps)
        self.params: dict[str, dict[str, NDArray[np.float64]]] = {}
        self.opt_state = ((np.zeros(1),), np.ones(2))
        self.jax = jax

    def init(self, features: list[_Features], seed: int) -> None:
        (only,) = features
        self.calls.append(("init", only.inputs[0].data.item(0), seed))
        self.params = {"net/a": {"w": np.full((2, 3), float(seed))}}

    def compute_grad(
        self,
        rng_key: object,
        feedback: _Feedback,
    ) -> tuple[object, object]:
        self.calls.append(("grad", rng_key, feedback.features.inputs[0].data.item(0)))
        return np.float32(0.5), {"net/a": {"w": np.ones((2, 3))}}

    def feedback(
        self,
        rng_key: object,
        feedback: _Feedback,
        algorithm_index: int,
    ) -> object:
        self.calls.append(
            (
                "feedback",
                rng_key,
                feedback.features.inputs[0].data.item(0),
                algorithm_index,
            ),
        )
        self.params["net/a"]["w"] = np.asarray(self.params["net/a"]["w"]) - 1
        self.jax.random.uniform(None, (2,))
        self.jax.random.bernoulli(None, 0.3, (2,))
        return np.float32(0.25)

    def predict(
        self,
        rng_key: object,
        features: _Features,
        algorithm_index: int,
    ) -> tuple[dict[str, object], object]:
        tag = features.inputs[0].data.item(0)
        self.calls.append(("predict", rng_key, tag, algorithm_index))
        # The second batch's prediction sits elsewhere: the join reads the first's.
        if tag == VAL_TAGS[0]:
            return {"pi": _Point("pi", "node", "pointer", np.array([[tag]]))}, None
        return {"pi": _Point("pi", "edge", "mask", np.array([[tag]]))}, None


VAL_TAGS: Final = (101.0, 102.0)
"""The two validation batches scored; 100 is ``main``'s dummy trajectory."""


def _counted(start: float, *, edge_from: float = np.inf) -> Iterator[_Feedback]:
    """Batches tagged ``start``, ``start + 1``, ...; outputs on edges from ``edge_from``."""
    tag = start
    while True:
        feedback = _feedback(tag)
        if tag >= edge_from:
            (output,) = feedback.outputs
            output.location = "edge"
        yield feedback
        tag += 1


@dataclass(slots=True, kw_only=True)
class _Seen:
    """What the fakes of :func:`_model_modules` were handed."""

    models: list[_Model] = field(default_factory=list)
    samplers: list[dict[str, object]] = field(default_factory=list)
    factory: list[tuple[tuple[object, ...], dict[str, object]]] = field(
        default_factory=list,
    )
    evaluated: list[tuple[list[_Point], dict[str, _Point]]] = field(
        default_factory=list,
    )
    flattened: list[object] = field(default_factory=list)


def _model_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    steps: int,
    flags: _RunFlags,
) -> _Seen:
    seen = _Seen()

    def split(key: object) -> tuple[object, object]:
        return ("a", key), ("b", key)

    def flatten(
        state: object,
    ) -> tuple[list[tuple[tuple[str, ...], np.ndarray]], object]:
        seen.flattened.append(state)
        return [(("mu", "0"), np.zeros(1))], state

    module = _module(
        "jax",
        random=SimpleNamespace(
            PRNGKey=_same,
            split=split,
            uniform=None,
            bernoulli=None,
        ),
    )
    _install(
        monkeypatch,
        module,
        _module("jax.numpy", asarray=np.asarray, full=np.full),
        _module("jax.tree_util", tree_flatten_with_path=flatten),
    )
    jax = cast(clrs_reference._Jax, module)

    def create_samplers(**kwargs: object) -> object:
        seen.samplers.append(kwargs)
        return (
            [_counted(0.0)],
            [_counted(100.0, edge_from=VAL_TAGS[1])],
            list[int](),
            None,
            None,
            ["spec"],
        )

    def build(**kwargs: object) -> _Model:
        model = _Model(jax, steps, **kwargs)
        seen.models.append(model)
        return model

    def evaluate(outputs: list[_Point], preds: dict[str, _Point]) -> dict[str, object]:
        seen.evaluated.append((outputs, preds))
        return {"pi": np.float32(0.5), "score": np.float32(0.5)}

    def processor_factory(*args: object, **kwargs: object) -> str:
        seen.factory.append((args, kwargs))
        return "factory"

    _install(
        monkeypatch,
        _module("clrs", get_processor_factory=processor_factory),
        _module("clrs.examples.run", FLAGS=flags, create_samplers=create_samplers),
        _module("clrs.models", BaselineModel=build),
        _module("clrs._src.evaluation", evaluate=evaluate),
        _module("clrs._src.probing", DataPoint=_Point),
    )
    return seen


@pytest.mark.parametrize("steps", [2, 1])
def test_model_saves_every_stage_of_their_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    steps: int,
) -> None:
    flags = _RunFlags()
    seen = _model_modules(monkeypatch, steps=steps, flags=flags)
    monkeypatch.setenv("JAX_DISABLE_JIT", str(steps - 1))
    clrs_reference.model("bfs", tmp_path, tmp_path / "data")
    assert flags.argv == [
        "run",
        "--algorithms=bfs",
        f"--dataset_path={tmp_path / 'data'}",
        f"--checkpoint_path={tmp_path}",
        f"--batch_size={clrs_reference.MODEL_BATCH_SIZE}",
    ]
    (samplers,) = seen.samplers
    assert samplers.pop("rng") is not None
    assert samplers == {
        "train_lengths": [4, 7],
        "algorithms": ["bfs"],
        "val_lengths": [7],
        "test_lengths": [-1],
        "train_batch_size": 1,
        "val_batch_size": clrs_reference.MODEL_BATCH_SIZE,
    }
    assert seen.factory == [
        (("triplet_gmpnn",), {"use_ln": True, "nb_triplet_fts": 8, "nb_heads": 1}),
    ]
    (model,) = seen.models
    dummy = cast(list[_Feedback], model.kwargs.pop("dummy_trajectory"))
    assert [d.features.inputs[0].data.item(0) for d in dummy] == [100.0]
    assert model.kwargs == {
        "spec": ["spec"],
        "processor_factory": "factory",
        "hidden_dim": 2,
        "encode_hints": True,
        "decode_hints": True,
        "encoder_init": "xavier_on_scalars",
        "use_lstm": False,
        "learning_rate": 1e-3,
        "grad_clip_max_norm": 1.0,
        "checkpoint_path": str(tmp_path),
        "freeze_processor": False,
        "dropout_prob": 0.0,
        "hint_teacher_forcing": 0.0,
        "hint_repred_mode": "soft",
        "nb_msg_passing_steps": 1,
    }
    first = np.random.RandomState(42).randint(2**32)
    keys: list[object] = [first]
    for _ in range(7):
        keys.append(("b", keys[-1]))
    forward = {
        "repred": False,
        "algorithm_index": 0,
        "return_hints": True,
        "return_all_outputs": False,
    }
    assert model.calls == [
        ("init", 0.0, 43),
        ("apply", 43.0, first, 0.0, forward),
        ("grad", first, 0.0),
        *[("feedback", ("a", keys[i]), float(i), 0) for i in range(5)],
        ("predict", ("a", keys[5]), VAL_TAGS[0], 0),
        ("predict", ("a", keys[6]), VAL_TAGS[1], 0),
    ]
    assert seen.flattened == [model.opt_state]
    ((outputs, preds),) = seen.evaluated
    ((pi_name, pi),) = preds.items()
    (joined,) = outputs
    assert (joined.name, joined.location, joined.type_) == ("pi", "node", "pointer")
    assert np.array_equal(joined.data, np.zeros((4, 3)))
    assert (pi_name, pi.name, pi.location, pi.type_) == ("pi", "pi", "node", "pointer")
    assert np.array_equal(pi.data, [[VAL_TAGS[0]], [VAL_TAGS[1]]])
    with cast(NpzFile, np.load(tmp_path / "model_bfs.npz")) as saved:
        keys_saved = set(saved.files)
        assert np.array_equal(saved["init/net/a/w"], np.full((2, 3), 43.0))
        assert np.array_equal(saved["step/4/net/a/w"], np.full((2, 3), 38.0))
        assert saved["step/0/loss"] == np.float32(0.25)
        assert saved["grad/loss"] == np.float32(0.5)
        assert np.array_equal(saved["grad/net/a/w"], np.ones((2, 3)))
        assert np.array_equal(saved["adam/mu0"], [0.0])
        assert saved["eval/score/score"].dtype == np.float64
        assert saved["eval/score/score"] == 0.5
        assert np.array_equal(saved["eval/pred/pi|node|pointer"], pi.data)
        assert saved["pins/uniform"] == 5
        assert saved["pins/bernoulli"] == 5
        assert bool(saved["jit"]) == (steps == 1)
        assert ("forward/hint/1/pi_h" in keys_saved) == (steps > 1)
        # Nodes x targets, as _Net.apply returns them.
        assert np.array_equal(saved["forward/output/pi"], np.ones((2, 3, 3)))
        for index in range(5):
            pos = saved[f"batch/{index}/inputs|00|pos|node|scalar"]
            assert np.array_equal(pos, POS + index)
        assert np.array_equal(saved["batch/0/lengths"], [2.0, 4.0])
        assert "batch/0/hints|00|pi_h|node|pointer" in keys_saved
        assert "batch/4/outputs|00|pi|node|pointer" in keys_saved
        assert "eval/batch/0/outputs|00|pi|node|pointer" in keys_saved
        assert "eval/batch/1/outputs|00|pi|edge|pointer" in keys_saved


def test_model_refuses_to_pickle_an_object_leaf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _model_modules(monkeypatch, steps=1, flags=_RunFlags())

    def flatten(state: object) -> tuple[list[tuple[tuple[str], np.ndarray]], object]:
        return [(("o",), np.array([object()], dtype=object))], state

    _install(monkeypatch, _module("jax.tree_util", tree_flatten_with_path=flatten))
    with pytest.raises(ValueError, match="allow_pickle=False"):
        clrs_reference.model("bfs", tmp_path, tmp_path / "data")


def test_pins_return_one_half_and_a_coin_above_it() -> None:
    pins = clrs_reference._Pins(SimpleNamespace(asarray=np.asarray, full=np.full))
    half = pins.uniform(None, (2, 3))
    assert isinstance(half, np.ndarray)
    assert half.dtype == np.float32
    assert np.array_equal(half, np.full((2, 3), 0.5))
    # The default coin, and a coin of exactly one half, come up false.
    coins = [
        pins.bernoulli(None, 0.7, (2,)),
        pins.bernoulli(None),
        pins.bernoulli(None, 0.5, (3,)),
    ]
    assert all(isinstance(coin, np.ndarray) for coin in coins)
    assert [cast(np.ndarray, coin).tolist() for coin in coins] == [
        [True, True],
        False,
        [False] * 3,
    ]
    assert (pins.uniform_calls, pins.bernoulli_calls) == (1, 3)


def _object_point() -> _Point:
    return _Point("o", "node", "scalar", np.array([object()], dtype=object))


def _install_minimum(
    monkeypatch: pytest.MonkeyPatch,
    *,
    stages: tuple[list[_Point], ...],
) -> None:
    """Install their ``minimum``, its probes split into ``stages``."""
    _install(
        monkeypatch,
        _module("clrs._src.algorithms", minimum=Mock(return_value=(None, None))),
        _module("clrs._src.probing", split_stages=Mock(return_value=stages)),
        _module("clrs._src.specs", SPECS={"minimum": None}),
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
