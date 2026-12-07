"""Check the compiled particle tracker against its Python source; run explicitly.

``particles_test`` runs the tracker as Python, since a cold Numba cache compiles
it in about 6 s a process. This compiles it, by hand, with ``pytest -m '' -n 0``
and this file, and requires the records both write to agree bit for bit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from priml.baselines.wellbore_geology import particles
from priml.baselines.wellbore_geology.data import load_split
from priml.baselines.wellbore_geology.particles import (
    ParticlePrior,
    _track_numba,
    engine,
    particle_well,
)
from priml.baselines.wellbore_geology.testing import (
    numerical_tensors,
    write_training_wells,
)
from priml.testing.golden import mismatches


if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_the_compiled_tracker_writes_the_python_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Write each well's record compiled, then as Python; they must agree.

    Args:
      tmp_path: Holds the raw wells.
      monkeypatch: Swaps the Python tracker in for the second pass.

    """
    write_training_wells(tmp_path / "raw", count=2)
    wells = load_split(tmp_path / "raw")
    config = ParticlePrior.Config(
        prefix_rows=4,
        target_rows=6,
        downsample=2,
        reference_columns=7,
        reference_window=100.0,
        particles=3,
        seeds=5,
        paths=2,
    )
    prior = config.make()
    if engine() is _track_numba:
        raise TypeError("Expected the compiled tracker, got its Python source.")
    compiled = {
        name: prior(particle_well(well), has_target=True)
        for name, well in wells.items()
    }
    monkeypatch.setattr(particles, "engine", lambda: _track_numba)
    python = {
        name: prior(particle_well(well), has_target=True)
        for name, well in wells.items()
    }
    differences = mismatches(
        numerical_tensors(python),
        numerical_tensors(compiled),
        ulps=True,
    )
    if differences:
        raise ValueError(f"The compiled tracker differs: {differences}.")


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
