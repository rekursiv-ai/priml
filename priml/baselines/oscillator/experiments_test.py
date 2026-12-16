"""Check that each oscillator experiment makes exactly its stated change."""

from pathlib import Path

from configgle import PartialConfig
from configgle.launch import resolve_config

import pytest
import torch

from priml.baselines.etth1.experiments import exp000 as etth1_exp000
from priml.baselines.oscillator import experiments
from priml.baselines.oscillator.adaptation import ObservedNeuralForecast
from priml.baselines.oscillator.benchmark import ForecastStudy
from priml.baselines.oscillator.calibration import CalibratedSimulator
from priml.baselines.oscillator.chained import (
    ChainedData,
    ChainedDomain,
    ChainedShooting,
)
from priml.baselines.oscillator.data import ForecastData, InitialStates
from priml.baselines.oscillator.delayed import (
    DelayedCalibration,
    DelayedData,
    DelayedOscillator,
    DelayedStudy,
    SignedHistory,
)
from priml.baselines.oscillator.discovery import SparseSimulator
from priml.baselines.oscillator.experiments import (
    exp000,
    exp001,
    exp002,
    exp003,
    exp004,
    exp005,
    exp006,
    exp007,
    exp008,
    exp_smoke,
)
from priml.baselines.oscillator.forced import ForcedData, ForcedDomain, ForcedShooting
from priml.baselines.oscillator.forces import (
    CorrectedOscillator,
    PowerForce,
    WeightedForce,
)
from priml.baselines.oscillator.hidden import HiddenData, HiddenDomain, LibraryShooting
from priml.baselines.oscillator.mechanisms import (
    CoupledDrag,
    SaturatingForce,
    SineForce,
    SystemFamily,
)
from priml.baselines.oscillator.nonlinear import (
    HistoryAblation,
    KernelCorrection,
    NeuralForecast,
    PolynomialKernel,
)
from priml.baselines.oscillator.pretrained import Chronos2Pipeline, PretrainedForecast
from priml.baselines.oscillator.regime_benchmark import (
    RegimeBenchmark,
    RegimeCampaign,
    RegimeFamily,
)
from priml.baselines.oscillator.regimes import (
    ObservedChange,
    PositionObservation,
    RegimeData,
)
from priml.baselines.oscillator.sequence import (
    PatchSequence,
    RbfKernel,
    RecurrentSequence,
)
from priml.baselines.oscillator.suite import (
    BenchmarkRecipe,
    BenchmarkSuite,
    ReferenceBudget,
)
from priml.baselines.oscillator.train_step import DLinearForecast, RidgeCorrection
from priml.model.init import unit_fan_in_uniform
from priml.model.sequential import Sequential
from priml.model.swiglu import SwiGLU
from priml.testing.golden import assert_pprint_golden


def test_config_is_printable_without_running_a_simulator(
    regenerate_golden: bool,
) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="exp000",
        config=exp000(),
    )


def test_each_experiment_names_itself_and_pins_no_seed() -> None:
    assert ForecastStudy.Config().experiment_name == ""
    assert ForecastStudy.Config().seed is None
    names = [name for name in vars(experiments) if name.startswith("exp")]
    assert set(names) == {f"exp{index:03d}" for index in range(62)} | {"exp_smoke"}
    for name in names:
        cfg = resolve_config(f"{experiments.__name__}.{name}")
        if isinstance(cfg, RegimeCampaign.Config | RegimeBenchmark.Config):
            assert cfg.working_dir == Path("/opt/scratch/artifacts/oscillator", name)
        if isinstance(cfg, RegimeCampaign.Config):
            assert name in {"exp045", "exp046", "exp047", "exp048"}
            continue
        if isinstance(cfg, RegimeBenchmark.Config):
            assert cfg.experiment_name == name
            continue
        if name == "exp040":
            assert isinstance(cfg, BenchmarkSuite.Config)
            assert all(recipe.study.seed is None for recipe in cfg.recipes)
            continue
        assert isinstance(cfg, ForecastStudy.Config)
        assert cfg.experiment_name == name
        assert cfg.seed is None


def test_exp000_changes_only_the_starting_rate() -> None:
    cfg = exp000()
    assert isinstance(cfg.method, DLinearForecast.Config)
    assert cfg.method.step.optimizer == PartialConfig(torch.optim.Adam, lr=1e-3)
    cfg.method.step.optimizer = DLinearForecast.Config().step.optimizer
    assert cfg.method == DLinearForecast.Config()


def test_transfer_task_keeps_the_method_and_changes_only_geometry_and_counts() -> None:
    before, after = exp000(), experiments.exp030()
    assert after.method == before.method
    assert after.seed == before.seed
    assert (after.data.seq_len, after.data.pred_len) == (64, 24)
    assert (after.data.cheap.substeps, after.data.reference.substeps) == (8, 8)
    assert [split.count for split in _splits(after.data)] == [64, 32, 256, 128, 128]
    after.data.seq_len = before.data.seq_len
    after.data.pred_len = before.data.pred_len
    after.data.cheap.substeps = before.data.cheap.substeps
    after.data.reference.substeps = before.data.reference.substeps
    for split, parent in zip(_splits(after.data), _splits(before.data), strict=True):
        split.count = parent.count
    assert after.data == before.data


@pytest.mark.parametrize("number", [32, 33, 34, 38])
def test_transfer_controls_replace_only_the_forecaster(number: int) -> None:
    parent = experiments.exp032() if number == 33 else experiments.exp031()
    cfg = resolve_config(f"{experiments.__name__}.exp{number:03d}")
    assert isinstance(cfg, ForecastStudy.Config)
    assert (
        cfg.method
        == {
            32: RidgeCorrection.Config(),
            33: KernelCorrection.Config(kernel=RbfKernel.Config()),
            34: SparseSimulator.Config(),
            38: PretrainedForecast.Config(),
        }[number]
    )
    cfg.method = parent.method
    cfg.experiment_name = parent.experiment_name
    assert cfg == parent


def test_history_net_control_keeps_the_update_budget() -> None:
    parent, cfg = experiments.exp031(), experiments.exp035()
    assert isinstance(parent.method, DLinearForecast.Config)
    assert isinstance(cfg.method, NeuralForecast.Config)
    assert cfg.method.updates == parent.method.updates
    assert cfg.method.step.model.block == Sequential.Config(
        elements=[
            SwiGLU.Config(
                channels_hidden=64,
                channels_out=64,
                bias=True,
                init_weight_out=unit_fan_in_uniform,
            ),
            SwiGLU.Config(channels_hidden=64, bias=True),
        ],
    )
    cfg.method.updates = NeuralForecast.Config().updates
    cfg.method.step.model.block = NeuralForecast.Config().step.model.block
    assert cfg.method == NeuralForecast.Config()
    cfg.method = parent.method
    cfg.experiment_name = parent.experiment_name
    assert cfg == parent


@pytest.mark.parametrize("number", [36, 37])
def test_sequence_controls_change_only_the_history_block(number: int) -> None:
    parent, child = {
        36: (experiments.exp035, experiments.exp036),
        37: (experiments.exp036, experiments.exp037),
    }[number]
    before, after = parent(), child()
    assert isinstance(before.method, NeuralForecast.Config)
    assert isinstance(after.method, NeuralForecast.Config)
    assert (
        after.method.step.model.block
        == {
            36: PatchSequence.Config(),
            37: PatchSequence.Config(block=RecurrentSequence.Config()),
        }[number]
    )
    after.method.step.model.block = before.method.step.model.block
    after.experiment_name = before.experiment_name
    assert after == before


def test_chronos2_fork_changes_only_the_pipeline() -> None:
    before, after = experiments.exp038(), experiments.exp039()
    assert isinstance(before.method, PretrainedForecast.Config)
    assert isinstance(after.method, PretrainedForecast.Config)
    assert after.method.pipeline == Chronos2Pipeline.Config()
    after.method.pipeline = before.method.pipeline
    after.experiment_name = before.experiment_name
    assert after == before


def test_exp040_freezes_the_transfer_recipes_on_held_out_force_laws() -> None:
    cfg, default = experiments.exp040(), BenchmarkSuite.Config()
    assert cfg.data == experiments.exp031().data
    assert cfg.budgets == [
        ReferenceBudget.Config(),
        ReferenceBudget.Config(name="large", train=256, validation=128),
    ]
    assert cfg.development == [
        SystemFamily.Config(name="matched", instances=1),
        SystemFamily.Config(
            name="cubic",
            seed=12_001,
            instances=1,
            reference=CorrectedOscillator.Config(cubic=0.4),
        ),
        SystemFamily.Config(
            name="quadratic_drag",
            seed=13_001,
            instances=1,
            reference=CorrectedOscillator.Config(
                corrections=[
                    WeightedForce.Config(
                        term=PowerForce.Config(axis=1, power=2),
                        coefficient=0.35,
                    ),
                ],
            ),
        ),
    ]
    assert cfg.audit == [
        SystemFamily.Config(
            name="combined",
            seed=21_001,
            reference=CorrectedOscillator.Config(
                cubic=0.4,
                corrections=[
                    WeightedForce.Config(
                        term=PowerForce.Config(axis=1, power=2),
                        coefficient=0.35,
                    ),
                ],
            ),
        ),
        SystemFamily.Config(
            name="saturating",
            seed=22_001,
            reference=CorrectedOscillator.Config(
                corrections=[
                    WeightedForce.Config(
                        term=SaturatingForce.Config(),
                        coefficient=1.2,
                    ),
                ],
            ),
        ),
        SystemFamily.Config(
            name="sine",
            seed=23_001,
            reference=CorrectedOscillator.Config(
                corrections=[
                    WeightedForce.Config(term=SineForce.Config(), coefficient=0.8),
                ],
            ),
        ),
        SystemFamily.Config(
            name="coupled_drag",
            seed=24_001,
            reference=CorrectedOscillator.Config(
                corrections=[
                    WeightedForce.Config(term=CoupledDrag.Config(), coefficient=0.45),
                ],
            ),
        ),
    ]
    assert cfg.recipes == [
        BenchmarkRecipe.Config(study=experiments.exp031()),
        BenchmarkRecipe.Config(name="ridge", study=experiments.exp032(), seeds=[2021]),
        BenchmarkRecipe.Config(name="rbf", study=experiments.exp033(), seeds=[2021]),
        BenchmarkRecipe.Config(
            name="force_library",
            study=experiments.exp034(),
            seeds=[2021],
        ),
        BenchmarkRecipe.Config(name="history_net", study=experiments.exp035()),
        BenchmarkRecipe.Config(name="patch_attention", study=experiments.exp036()),
        BenchmarkRecipe.Config(name="patch_mingru", study=experiments.exp037()),
        BenchmarkRecipe.Config(
            name="chronos_bolt_tiny",
            study=experiments.exp038(),
            seeds=[2021],
            access="zero-shot",
        ),
        BenchmarkRecipe.Config(
            name="chronos2",
            study=experiments.exp039(),
            seeds=[2021],
            access="zero-shot",
        ),
    ]
    cfg.data, cfg.budgets = default.data, default.budgets
    cfg.development, cfg.audit = default.development, default.audit
    cfg.recipes = default.recipes
    assert cfg == default


def test_transfer_training_budget_changes_only_the_update_limit() -> None:
    before = experiments.exp030()
    after = experiments.exp031()
    assert isinstance(before.method, DLinearForecast.Config)
    assert isinstance(after.method, DLinearForecast.Config)
    assert after.method.updates == 2400
    after.method.updates = before.method.updates
    after.experiment_name = before.experiment_name
    assert after == before


def test_pretraining_fork_changes_only_the_data_allocation() -> None:
    before = exp000()
    after = exp001()
    assert isinstance(before.method, DLinearForecast.Config)
    assert isinstance(after.method, DLinearForecast.Config)
    assert after.method.pretrain_updates == before.method.updates // 2
    assert isinstance(after.method.pretrain_updates, int)
    after.method.pretrain_updates = before.method.pretrain_updates
    after.experiment_name = before.experiment_name
    assert after == before


def test_ridge_fork_changes_only_the_method() -> None:
    before = exp000()
    after = exp002()
    assert after.method == RidgeCorrection.Config()
    after.method = before.method
    after.experiment_name = before.experiment_name
    assert after == before


def test_calibration_fork_changes_only_the_method() -> None:
    before = exp002()
    after = exp003()
    assert after.method == CalibratedSimulator.Config()
    after.method = before.method
    after.experiment_name = before.experiment_name
    assert after == before


def test_drag_fork_changes_only_the_reference() -> None:
    before = exp003()
    after = exp004()
    assert after.data.reference == CorrectedOscillator.Config(
        cubic=0.4,
        corrections=[
            WeightedForce.Config(
                term=PowerForce.Config(axis=1, power=2),
                coefficient=0.35,
            ),
        ],
    )
    after.data.reference = before.data.reference
    after.experiment_name = before.experiment_name
    assert after == before


@pytest.mark.parametrize("number", [5, 7, 8])
def test_harder_controls_change_only_the_method(number: int) -> None:
    before = exp004()
    after = {5: exp005, 7: exp007, 8: exp008}[number]()
    expected = {
        5: SparseSimulator.Config(),
        7: exp000().method,
        8: RidgeCorrection.Config(),
    }[number]
    assert after.method == expected
    after.method = before.method
    after.experiment_name = before.experiment_name
    assert after == before


def test_ablation_removes_only_the_quadratic_drag_candidate() -> None:
    before, after = exp005(), exp006()
    assert isinstance(before.method, SparseSimulator.Config)
    assert isinstance(after.method, SparseSimulator.Config)
    assert [term.make().name for term in after.method.terms] == [
        term.make().name
        for term in before.method.terms
        if term.make().name != "-velocity*abs(velocity)^1"
    ]
    after.method.terms = before.method.terms
    after.experiment_name = before.experiment_name
    assert after == before


def test_smoke_shrinks_only_sizes() -> None:
    cfg = exp_smoke()
    base = exp000()
    assert isinstance(cfg.method, DLinearForecast.Config)
    assert isinstance(base.method, DLinearForecast.Config)
    assert (cfg.data.seq_len, cfg.data.pred_len) == (5, 3)
    assert [split.count for split in _splits(cfg.data)] == [4, 4, 6, 4, 4]
    assert (cfg.method.updates, cfg.method.batch_size) == (2, 4)
    cfg.data.seq_len, cfg.data.pred_len = base.data.seq_len, base.data.pred_len
    for split, parent in zip(_splits(cfg.data), _splits(base.data), strict=True):
        split.count = parent.count
    cfg.method.updates = base.method.updates
    cfg.method.batch_size = base.method.batch_size
    cfg.experiment_name = base.experiment_name
    assert cfg == base


def test_new_geometry_does_not_change_etth1() -> None:
    old = etth1_exp000().copy_tree().finalize()
    cfg = exp000().copy_tree().finalize()
    assert isinstance(cfg.method, DLinearForecast.Config)
    assert cfg.method.step.model.seq_len == cfg.data.seq_len
    assert cfg.method.step.model.pred_len == cfg.data.pred_len
    assert cfg.method.step.model.channels == 2
    assert cfg.method.step.train_budget_steps == cfg.method.updates
    assert old.step.model.seq_len == 336
    assert old.step.model.pred_len == 96
    assert old.step.model.channels == 7


def test_delayed_task_keeps_the_exp000_method_and_swaps_only_the_data() -> None:
    before, after = exp000(), experiments.exp009()
    assert after.data == DelayedData.Config()
    assert after.method == before.method
    assert after.seed == before.seed


@pytest.mark.parametrize("number", [10, 11, 12, 13, 14, 15, 18, 20, 21, 22, 23, 24])
def test_delayed_controls_change_only_the_method(number: int) -> None:
    parents = {
        10: (experiments.exp009, experiments.exp010),
        11: (experiments.exp009, experiments.exp011),
        12: (experiments.exp009, experiments.exp012),
        13: (experiments.exp010, experiments.exp013),
        14: (experiments.exp009, experiments.exp014),
        15: (experiments.exp009, experiments.exp015),
        18: (experiments.exp015, experiments.exp018),
        20: (experiments.exp019, experiments.exp020),
        21: (experiments.exp019, experiments.exp021),
        22: (experiments.exp019, experiments.exp022),
        23: (experiments.exp019, experiments.exp023),
        24: (experiments.exp019, experiments.exp024),
    }
    expected = {
        10: RidgeCorrection.Config(),
        11: CalibratedSimulator.Config(),
        12: SparseSimulator.Config(),
        13: KernelCorrection.Config(),
        14: NeuralForecast.Config(),
        15: _known_equation(experiments.exp009()),
        18: HistoryAblation.Config(
            method=_known_equation(experiments.exp009()),
            visible_steps=32,
        ),
        20: RidgeCorrection.Config(),
        21: KernelCorrection.Config(),
        22: SparseSimulator.Config(),
        23: NeuralForecast.Config(),
        24: _known_equation(experiments.exp019()),
    }[number]
    parent, child = parents[number]
    before, after = parent(), child()
    assert after.method == expected
    after.method = before.method
    after.experiment_name = before.experiment_name
    assert after == before


@pytest.mark.parametrize("number", [16, 25])
def test_longer_training_fork_changes_only_update_budget(number: int) -> None:
    parent, child = {
        16: (experiments.exp014, experiments.exp016),
        25: (experiments.exp023, experiments.exp025),
    }[number]
    before, after = parent(), child()
    assert isinstance(before.method, NeuralForecast.Config)
    assert isinstance(after.method, NeuralForecast.Config)
    assert after.method.updates == before.method.updates * 10
    after.method.updates = before.method.updates
    after.experiment_name = before.experiment_name
    assert after == before


@pytest.mark.parametrize("number", [17, 27])
def test_more_data_fork_changes_only_the_reference_sample_counts(number: int) -> None:
    parent, child = {
        17: (experiments.exp016, experiments.exp017),
        27: (experiments.exp025, experiments.exp027),
    }[number]
    before, after = parent(), child()
    assert after.data.train.count == before.data.train.count * 8
    assert after.data.validation.count == before.data.validation.count * 8
    after.data.train.count = before.data.train.count
    after.data.validation.count = before.data.validation.count
    after.experiment_name = before.experiment_name
    assert after == before


def test_four_way_task_changes_only_data_and_keeps_independent_tuple_counts() -> None:
    before, after = experiments.exp009(), experiments.exp019()
    assert isinstance(before.data, DelayedData.Config)
    assert isinstance(after.data, DelayedData.Config)
    assert isinstance(before.data.reference, DelayedOscillator.Config)
    assert isinstance(after.data.reference, DelayedOscillator.Config)
    assert isinstance(after.data.history, SignedHistory.Config)
    groups = 1 << len(after.data.history.pulses)
    assert after.data.train.count // groups == before.data.train.count // 4
    assert after.data.validation.count // groups == before.data.validation.count // 4
    assert after.data.seq_len == 160
    assert after.data.history == SignedHistory.Config()
    assert after.data.reference.lags == [144, 112, 80, 48]
    assert [split.count for split in _splits(after.data)] == [
        4 * split.count for split in _splits(before.data)
    ]
    after.data.seq_len = before.data.seq_len
    after.data.history = before.data.history
    after.data.reference.lags = before.data.reference.lags
    for split, parent in zip(_splits(after.data), _splits(before.data), strict=True):
        split.count = parent.count
    after.experiment_name = before.experiment_name
    assert after == before


def test_quartic_control_changes_only_the_kernel_degree() -> None:
    before, after = experiments.exp021(), experiments.exp026()
    assert isinstance(before.method, KernelCorrection.Config)
    assert isinstance(after.method, KernelCorrection.Config)
    assert isinstance(before.method.kernel, PolynomialKernel.Config)
    assert isinstance(after.method.kernel, PolynomialKernel.Config)
    assert after.method.kernel.degree == 4
    after.method.kernel.degree = before.method.kernel.degree
    after.experiment_name = before.experiment_name
    assert after == before


@pytest.mark.parametrize("number", [28, 29])
def test_gate_capacity_controls_change_only_the_block(number: int) -> None:
    before = experiments.exp025()
    after = {28: experiments.exp028, 29: experiments.exp029}[number]()
    assert isinstance(before.method, NeuralForecast.Config)
    assert isinstance(after.method, NeuralForecast.Config)
    biased = before.method.step.model.block.copy_tree()
    assert isinstance(biased, SwiGLU.Config)
    biased.bias = True
    expected = {
        28: biased,
        29: Sequential.Config(
            elements=[
                SwiGLU.Config(
                    channels_hidden=64,
                    channels_out=64,
                    init_weight_out=unit_fan_in_uniform,
                ),
                SwiGLU.Config(channels_hidden=64),
            ],
        ),
    }[number]
    assert after.method.step.model.block == expected
    after.method.step.model.block = before.method.step.model.block
    after.experiment_name = before.experiment_name
    assert after == before


def _known_equation(task: DelayedStudy.Config) -> DelayedCalibration.Config:
    """Return the privileged control fitted to ``task``'s own delay equation."""
    assert isinstance(task.data.reference, DelayedOscillator.Config)
    simulator = task.data.reference.copy_tree()
    simulator.gain = 0.0
    return DelayedCalibration.Config(simulator=simulator)


def _splits(data: ForecastData.Config) -> list[InitialStates.Config]:
    """Return the five independently seeded splits in their declaration order."""
    return [data.train, data.validation, data.synthetic, data.test, data.shifted]


def test_exp044_golden_pins_hidden_velocity_propagation(
    regenerate_golden: bool,
) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="exp044",
        config=experiments.exp044(),
    )


@pytest.mark.parametrize(
    ("number", "parent", "attribute"),
    [(42, 41, "observation"), (43, 41, "schedule"), (44, 43, "observation")],
)
def test_regime_ablations_change_only_one_data_slot(
    number: int,
    parent: int,
    attribute: str,
) -> None:
    before = resolve_config(f"{experiments.__name__}.exp{parent:03d}")
    after = resolve_config(f"{experiments.__name__}.exp{number:03d}")
    assert isinstance(before, RegimeBenchmark.Config)
    assert isinstance(after, RegimeBenchmark.Config)
    assert isinstance(after.data, RegimeData.Config)
    assert isinstance(
        getattr(after.data, attribute),
        {"observation": PositionObservation.Config, "schedule": ObservedChange.Config}[
            attribute
        ],
    )
    setattr(after.data, attribute, getattr(before.data, attribute))
    after.experiment_name, after.working_dir = (
        before.experiment_name,
        before.working_dir,
    )
    assert after == before


def test_regime_campaigns_change_only_phase_data_or_training_budget() -> None:
    development, audit, large, longer = (
        experiments.exp045(),
        experiments.exp046(),
        experiments.exp047(),
        experiments.exp048(),
    )
    assert [s.experiment_name for s in development.studies] == [
        f"exp{i:03d}" for i in range(41, 45)
    ]
    for campaign, name in ((audit, "exp046"), (large, "exp047"), (longer, "exp048")):
        assert campaign.working_dir == development.working_dir.with_name(name)
    audit.working_dir = development.working_dir
    for before, after in zip(development.studies, audit.studies, strict=True):
        assert after.phase == "audit"
        after.phase = before.phase
    assert audit == development
    audit = experiments.exp046()
    large.working_dir = audit.working_dir
    for small, big in zip(audit.studies, large.studies, strict=True):
        assert big.train_episodes == small.train_episodes * 4
        assert big.validation_episodes == small.validation_episodes * 4
        assert big.scoring_episodes == small.scoring_episodes
        big.train_episodes, big.validation_episodes = (
            small.train_episodes,
            small.validation_episodes,
        )
    assert large == audit
    longer.working_dir = audit.working_dir
    for short, long in zip(audit.studies, longer.studies, strict=True):
        for a, b in zip(short.recipes, long.recipes, strict=True):
            if isinstance(a.method, ObservedNeuralForecast.Config):
                assert isinstance(b.method, ObservedNeuralForecast.Config)
                assert (
                    b.method.step.train_budget_steps
                    == 4 * a.method.step.train_budget_steps
                )
                b.method.step.train_budget_steps = a.method.step.train_budget_steps
    assert longer == audit


@pytest.mark.parametrize("number", [50, 52, 54, 56])
def test_regime_audits_change_only_the_phase(number: int) -> None:
    before = resolve_config(f"{experiments.__name__}.exp{number - 1:03d}")
    after = resolve_config(f"{experiments.__name__}.exp{number:03d}")
    assert isinstance(before, RegimeBenchmark.Config)
    assert isinstance(after, RegimeBenchmark.Config)
    assert after.phase == "audit"
    assert after.working_dir == before.working_dir.with_name(f"exp{number:03d}")
    after.phase = before.phase
    after.experiment_name, after.working_dir = (
        before.experiment_name,
        before.working_dir,
    )
    assert after == before


def test_exp049_pins_the_hidden_partner_benchmark() -> None:
    cfg = experiments.exp049()
    baseline = experiments.exp044()
    assert cfg.working_dir == baseline.working_dir.with_name("exp049")
    assert cfg.data == HiddenData.Config()
    assert cfg.recipes[:-1] == [
        recipe
        for recipe in baseline.recipes
        if recipe.name not in {"fixed_physics", "whole_history_physics"}
    ]
    shooting = cfg.recipes[-1]
    assert shooting.name == "library_shooting"
    assert shooting.method == LibraryShooting.Config()
    assert shooting.seeds == [2021]
    assert cfg.comparisons == [
        *((recipe.name, "dlinear") for recipe in cfg.recipes[1:]),
        ("library_shooting", "ridge"),
        ("library_shooting", "history_net"),
    ]
    assert cfg.development == [RegimeFamily.Config(domain=HiddenDomain.Config())]
    assert cfg.audit == [
        RegimeFamily.Config(
            name="strong_coupling",
            seed=20_261_101,
            domain=HiddenDomain.Config(coupling=(0.6, 1.0)),
        ),
        RegimeFamily.Config(
            name="dry_friction",
            seed=20_261_102,
            domain=HiddenDomain.Config(friction=(0.06, 0.12)),
        ),
        RegimeFamily.Config(
            name="resonant_partner",
            seed=20_261_103,
            domain=HiddenDomain.Config(
                stiffness=(0.95, 1.05),
                partner_stiffness=(0.95, 1.05),
                coupling=(0.3, 0.5),
                partner_damping=(0.0, 0.01),
            ),
        ),
        RegimeFamily.Config(
            name="hardening",
            seed=20_261_104,
            domain=HiddenDomain.Config(stiffness=(2.0, 3.0), cubic=(0.8, 1.5)),
        ),
    ]


def test_exp051_swaps_in_the_driven_task_its_shooting_form_and_families() -> None:
    cfg, parent = experiments.exp051(), experiments.exp049()
    assert cfg.working_dir == parent.working_dir.with_name("exp051")
    assert cfg.data == ForcedData.Config()
    assert cfg.recipes[-1].method == ForcedShooting.Config()
    assert cfg.development == [RegimeFamily.Config(domain=ForcedDomain.Config())]
    assert cfg.audit == [
        RegimeFamily.Config(
            name="chaotic_well",
            seed=20_261_201,
            domain=ForcedDomain.Config(
                stiffness=(-1.2, -0.8),
                damping=(0.1, 0.3),
                cubic=(0.8, 1.2),
                drive=(0.3, 0.6),
                frequency=(1.0, 1.4),
            ),
        ),
        RegimeFamily.Config(
            name="asymmetric",
            seed=20_261_202,
            domain=ForcedDomain.Config(quadratic=(0.3, 0.8)),
        ),
        RegimeFamily.Config(
            name="self_excited",
            seed=20_261_203,
            domain=ForcedDomain.Config(damping=(-0.2, -0.05), excitation=(0.3, 0.8)),
        ),
        RegimeFamily.Config(
            name="fast_drive",
            seed=20_261_204,
            domain=ForcedDomain.Config(drive=(0.3, 0.8), frequency=(2.5, 4.0)),
        ),
    ]
    cfg.data, cfg.recipes[-1].method = parent.data, parent.recipes[-1].method
    cfg.development, cfg.audit = parent.development, parent.audit
    cfg.experiment_name, cfg.working_dir = parent.experiment_name, parent.working_dir
    assert cfg == parent


def test_exp053_swaps_in_the_chained_task_its_shooting_form_and_families() -> None:
    cfg, parent = experiments.exp053(), experiments.exp051()
    assert cfg.working_dir == parent.working_dir.with_name("exp053")
    assert cfg.data == ChainedData.Config()
    assert cfg.recipes[-1].method == ChainedShooting.Config()
    assert cfg.development == [RegimeFamily.Config(domain=ChainedDomain.Config())]
    assert cfg.audit == [
        RegimeFamily.Config(
            name="chaotic_well",
            seed=20_261_301,
            domain=ChainedDomain.Config(
                stiffness=(-1.2, -0.8),
                damping=(0.1, 0.3),
                cubic=(0.8, 1.2),
                drive=(0.3, 0.6),
                frequency=(1.0, 1.4),
            ),
        ),
        RegimeFamily.Config(
            name="asymmetric",
            seed=20_261_302,
            domain=ChainedDomain.Config(quadratic=(0.3, 0.8)),
        ),
        RegimeFamily.Config(
            name="self_excited",
            seed=20_261_303,
            domain=ChainedDomain.Config(damping=(-0.2, -0.05), excitation=(0.3, 0.8)),
        ),
        RegimeFamily.Config(
            name="beating_drive",
            seed=20_261_304,
            domain=ChainedDomain.Config(second_frequency=(0.6, 1.6)),
        ),
        RegimeFamily.Config(
            name="stiff_far_mass",
            seed=20_261_305,
            domain=ChainedDomain.Config(
                far_stiffness=(4.0, 6.0),
                far_coupling=(0.5, 0.8),
            ),
        ),
    ]
    cfg.data, cfg.recipes[-1].method = parent.data, parent.recipes[-1].method
    cfg.development, cfg.audit = parent.development, parent.audit
    cfg.experiment_name, cfg.working_dir = parent.experiment_name, parent.working_dir
    assert cfg == parent


@pytest.mark.parametrize(
    ("number", "parent", "field", "value"),
    [(57, 49, "stationary", 1.0), (59, 49, "recent_steps", (96, 112))],
)
def test_hidden_calibrations_change_only_one_data_field(
    number: int,
    parent: int,
    field: str,
    value: object,
) -> None:
    before = resolve_config(f"{experiments.__name__}.exp{parent:03d}")
    after = resolve_config(f"{experiments.__name__}.exp{number:03d}")
    assert isinstance(before, RegimeBenchmark.Config)
    assert isinstance(after, RegimeBenchmark.Config)
    assert after.working_dir == before.working_dir.with_name(f"exp{number:03d}")
    assert getattr(after.data, field) == value
    setattr(after.data, field, getattr(before.data, field))
    after.experiment_name, after.working_dir = (
        before.experiment_name,
        before.working_dir,
    )
    assert after == before


@pytest.mark.parametrize(
    ("number", "parent", "added"),
    [
        (
            58,
            57,
            [("whole_history_shooting", LibraryShooting.Config(visible_steps=160))],
        ),
        (
            60,
            51,
            [
                ("shooting_24", ForcedShooting.Config(visible_steps=24)),
                ("shooting_48", ForcedShooting.Config(visible_steps=48)),
            ],
        ),
        (61, 51, [("shooting_64_restarts", ForcedShooting.Config(restarts=64))]),
    ],
)
def test_shooting_calibrations_only_add_compared_recipes(
    number: int,
    parent: int,
    added: list[tuple[str, object]],
) -> None:
    before = resolve_config(f"{experiments.__name__}.exp{parent:03d}")
    after = resolve_config(f"{experiments.__name__}.exp{number:03d}")
    assert isinstance(before, RegimeBenchmark.Config)
    assert isinstance(after, RegimeBenchmark.Config)
    assert after.working_dir == before.working_dir.with_name(f"exp{number:03d}")
    count = len(added)
    assert [(r.name, r.method, r.seeds) for r in after.recipes[-count:]] == [
        (name, method, [2021]) for name, method in added
    ]
    assert after.comparisons[-count:] == [
        (name, "library_shooting") for name, _ in added
    ]
    del after.recipes[-count:]
    del after.comparisons[-count:]
    after.experiment_name, after.working_dir = (
        before.experiment_name,
        before.working_dir,
    )
    assert after == before


def test_exp055_changes_only_the_outage_and_streams() -> None:
    cfg = experiments.exp055()
    baseline = experiments.exp053()
    assert cfg.working_dir == baseline.working_dir.with_name("exp055")
    assert cfg.data == ChainedData.Config(outage=(24, 32), recent_steps=(112, 176))
    assert cfg.development[0].seed == 3306
    assert [f.seed - 100 for f in cfg.audit] == [f.seed for f in baseline.audit]
    cfg.data = baseline.data
    cfg.development[0].seed = baseline.development[0].seed
    for family in cfg.audit:
        family.seed -= 100
    cfg.experiment_name, cfg.working_dir = (
        baseline.experiment_name,
        baseline.working_dir,
    )
    assert cfg == baseline


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
