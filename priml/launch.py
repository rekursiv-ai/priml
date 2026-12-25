"""Example Usage.

```python
# foo.py
import argparse

from configgle import Fig, Makeable

class SomeJob:

    class Config(Fig["SomeJob"]):
        a: int = 123

    def __init__(self, config: Config):
        self.a = config.a

    def run(self, *args: str) -> None:
        parser = argparse.ArgumentParser(description="A specific job.")
        parser.add_argument('--verbose', type=bool, default=False)
        args = parser.parse_args(args)
        print(f"{args=} {self.a=}")

def experiment() -> Makeable[SomeJob]:
    return SomeJob.Config()
```

Then to execute (single process). ``--verbose`` is unknown to the launcher,
so it passes through to ``SomeJob.run``'s own argument parser:

```sh
uv --quiet run --frozen python -m priml foo.experiment --verbose=True
```

Override config fields with ``--override PATH=VALUE`` (cast to the field's
declared type; repeatable; nested paths allowed):

```sh
uv --quiet run --frozen python -m priml foo.experiment --override a=456
```

Multi-GPU runs under ``torch.distributed.run`` (the launcher reads the world
size it sets). Prefer ``python -m torch.distributed.run`` over the ``torchrun``
console script: the module form runs the ``torch`` from the resolved uv
environment, whereas the ``torchrun`` shim is a separate entry point that may
resolve to a different (e.g. global) install. To resume, point at the same
``name`` and enable ``resume``:

```sh
uv --quiet run --frozen python -m torch.distributed.run \
  --standalone --nproc_per_node=8 -m priml \
  your_project.experiments.my_experiment \
  --override name=my_run \
  --override resume=True \
  --override resume_step=-1 \
  --override eval_only=False
```

"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Protocol, cast

import argparse
import gc
import importlib
import inspect
import logging
import platform
import signal
import socket
import sys
import threading
import time
import traceback

from configgle import Makeable, apply_overrides
from configgle.launch import resolve_config
from torch.distributed.elastic.multiprocessing.errors import record

import torch

from priml.custom_types import JobProtocol, LaunchableExperiment
from priml.logger import setup_logging


if TYPE_CHECKING:
    from collections.abc import Generator


class _Flags(Protocol):
    """Parsed command-line flags."""

    config: str
    loglevel: str
    override: list[str]


@record
def main() -> int:
    """Run the program; return the process exit code.

    Returns:
      exit_code: 0 on successful training run.

    """
    t0 = time.perf_counter()
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=False,
    )
    flags, unparsed = _parse_args(parser)

    # Setup logging with specified level.
    setup_logging(level=flags.loglevel)

    _log_hardware()
    config_str = flags.config
    module_name, function_name = config_str.rsplit(".", 1)

    config = resolve_config(config_str)

    # Apply --override before the name auto-derive so an explicit
    # ``--override experiment_name=...`` wins (and derived fields key off it at
    # finalize).
    apply_overrides(config, flags.override)

    # ``resolve_config`` already imported the module, so this is a cache hit.
    # The factory's docstring is the experiment's contract; it is stamped onto
    # the config and logged below.
    function: object = getattr(  # pyright: ignore[reportAny] -- The factory name is supplied by the CLI.
        importlib.import_module(module_name),
        function_name,
    )
    docstring = inspect.getdoc(function) or ""
    _log_docstring(config_str, docstring)
    # A LaunchableExperiment gets its run identity + docstring stamped here when
    # unset; any other config (a standalone job) is launched untouched.
    if isinstance(config, LaunchableExperiment):
        _stamp_run_identity(
            config,
            module_name=module_name,
            function_name=function_name,
        )
        if docstring and not config.doc:
            config.doc = docstring
    _log_config(config_str, config)

    job = config.make()
    if not isinstance(job, JobProtocol):
        raise TypeError(
            f"'{config_str}' returned {type(job).__name__}, not a JobProtocol.",
        )

    with _graceful_sigterm():
        try:
            job.run(*unparsed)
        except BaseException as error:
            # The frames that failed still hold their update, and it its pinned memory.
            traceback.clear_frames(error.__traceback__)
            raise
        finally:
            del job
            _release_pinned_memory()
    logging.getLogger(__name__).info(
        "Total program time: %.1fs",
        time.perf_counter() - t0,
    )
    return 0


# The launcher owns only ``config`` / ``--loglevel`` / ``--override``; every other
# argument is forwarded verbatim to ``job.run`` so a job parses its own flags (hence
# ``parse_known_args``, and ``add_help=False`` on the parser -- a job may define its own
# ``--help``).
def _parse_args(
    parser: argparse.ArgumentParser,
    argv: list[str] | None = None,
) -> tuple[_Flags, list[str]]:
    """Register the launcher's flags; return ``(parsed, leftover)`` for the job."""
    _ = parser.add_argument(
        "config",
        type=str,
        help="Path to a callable which returns a Makeable[JobProtocol].",
    )
    _ = parser.add_argument(
        "--loglevel",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level (default: INFO)",
    )
    _ = parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help="Override a (possibly nested) config field, e.g. --override "
        "step.lr=3e-4. Repeatable. The value is cast to the field's type.",
    )
    parsed, remaining = parser.parse_known_args(argv)
    return cast(_Flags, parsed), remaining


# Logs every field (defaults included) of the launched config so a run's exact setup is
# recoverable from its log alone. ``pformat`` is a configgle ``Fig`` method; a non-Fig
# ``Makeable`` falls back to ``repr``.
def _log_config(config_str: str, config: Makeable[object]) -> None:
    """Pretty-print the full resolved experiment config to the log."""
    pformat = getattr(config, "pformat", None)
    if callable(pformat):
        body = pformat(finalize=True, hide_default_values=False)
    else:
        body = repr(config)
    logging.getLogger(__name__).info("experiment config %s:\n%s", config_str, body)


# ``experiment_name`` defaults to the factory function name; ``study_name`` to the run-
# family prefix derived from the module path (see :func:`_derive_study_name`). An
# explicit value on either field wins -- this only fills a blank, so the experiment
# stays the source of truth. The config's own ``finalize`` then keys its paths off these
# fields.
def _stamp_run_identity(
    config: LaunchableExperiment,
    *,
    module_name: str,
    function_name: str,
) -> None:
    """Fill a launchable experiment's run-identity fields when left unset."""
    if not config.experiment_name:
        config.experiment_name = function_name
    if not config.study_name:
        config.study_name = _derive_study_name(module_name)


# ``<pkg>.experimental.<a>.<b>.experiments`` -> ``"<a>/<b>/"``. A path without the
# ``experimental``/``experiments`` markers yields ``""`` (no prefix).
def _derive_study_name(module_name: str) -> str:
    """Derive the ``study_name`` prefix from an ``experimental`` module path."""
    parts = module_name.split(".")
    try:
        exp_idx = parts.index("experimental")
        between = parts[exp_idx + 1 : parts.index("experiments")]
    except ValueError:
        return ""
    study = "/".join(between)
    return f"{study}/" if study else ""


# The docstring is the experiment's contract -- hypothesis, changes, and (once finished)
# outcome. Printing it at launch makes a job log self-describing: a reader sees the
# intent next to the metrics, not just an opaque config.
def _log_docstring(config_str: str, docstring: str) -> None:
    """Print the experiment function's docstring so the run log says WHAT it is."""
    if not docstring:
        logging.getLogger(__name__).info(
            "experiment %s: no docstring (add hypothesis/changes/outcome)",
            config_str,
        )
        return
    logging.getLogger(__name__).info(
        "experiment %s docstring:\n%s",
        config_str,
        docstring,
    )


# A scheduler stops a job with SIGTERM, whose default action is an immediate process
# exit -- skipping the job's ``try/finally`` cleanup. That cleanup is what flushes
# buffered tracker state (e.g. ``WandbTracker.close`` -> ``run.finish``, which transmits
# history not yet sent under the W&B flush interval), so a hard SIGTERM silently drops
# the run's last metrics. Raising ``KeyboardInterrupt`` from the handler instead unwinds
# through the job's ``finally``, flushing before exit. Only rank-aware code below the
# job runs; the handler itself is reentrant-safe (it just raises). Restores the prior
# handlers on exit so nested/repeat launches are unaffected.
#
# Python drops what is raised in a weakref's callback or a ``__del__``, and the handler
# runs wherever the signal finds the job: of seven ranks stopped while torch.compile
# worked, three dropped it so and trained on until SIGKILL. The dropped interrupt is
# raised again a moment later, outside the callback.
@contextmanager
def _graceful_sigterm() -> Generator[None]:
    """Turn SIGTERM into KeyboardInterrupt so the job's cleanup can run."""
    logger = logging.getLogger(__name__)
    interrupt = KeyboardInterrupt()
    again = threading.Timer(0, signal.raise_signal, (signal.SIGTERM,))

    def _raise_on_sigterm(signum: int, frame: object) -> None:
        del frame
        logger.info("received signal %d; raising to run cleanup before exit", signum)
        # Slurm signals every process of a job, and torchrun its ranks again: a second
        # one would cut the cleanup short. SIGKILL ends a cleanup that hangs.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise interrupt

    def _raise_again_if_dropped(dropped: sys.UnraisableHookArgs) -> None:
        nonlocal again
        if dropped.exc_value is not interrupt:
            previous_hook(dropped)
            return
        logger.info("the interrupt was dropped by %r; raising again", dropped.object)
        signal.signal(signal.SIGTERM, _raise_on_sigterm)
        again = threading.Timer(0.1, signal.raise_signal, (signal.SIGTERM,))
        again.start()

    previous = signal.signal(signal.SIGTERM, _raise_on_sigterm)
    previous_hook, sys.unraisablehook = sys.unraisablehook, _raise_again_if_dropped
    try:
        yield
    finally:
        again.cancel()
        sys.unraisablehook = previous_hook
        signal.signal(signal.SIGTERM, previous)


# NVIDIA's driver unpins a dead process's host memory page by page, and one process of the
# machine at a time: eight ranks with 120 GB each took 69 s to die, their GPUs in use all
# along, and Slurm drains a machine whose step outlives its ``UnkillableStepTimeout``.
# Ranks that free it while they live do so side by side.
def _release_pinned_memory() -> None:
    """Give the driver back the pinned host memory that torch keeps for reuse."""
    if not torch.cuda.is_initialized():
        return
    start = time.perf_counter()
    gc.collect()
    try:
        # A block is not free before the device has made its last copy.
        torch.cuda.synchronize()
        torch._C._host_emptyCache()  # noqa: SLF001 -- ``torch.accelerator.empty_host_cache`` is newer than the oldest torch supported.
    except RuntimeError:
        # After a CUDA error every call fails; the job's own error is the one to see.
        logging.getLogger(__name__).warning(
            "Pinned memory is left to the driver, which frees it slowly.",
            exc_info=True,
        )
        return
    held = torch.cuda.host_memory_stats()
    logging.getLogger(__name__).info(
        "Released pinned memory in %.1f s: %.1f GB at most, %.1f GB left.",
        time.perf_counter() - start,
        held["allocated_bytes.peak"] / 1e9,
        held["allocated_bytes.current"] / 1e9,
    )


def _log_hardware() -> None:
    """Log hardware banner: hostname, GPU/device, OS."""
    if torch.cuda.is_available():
        dev = torch.cuda.get_device_name()
    elif torch.backends.mps.is_available():
        dev = "mps"
    else:
        dev = "cpu"
    logging.getLogger(__name__).info(
        "hw: %s | %s | %s",
        socket.gethostname(),
        dev,
        platform.platform(),
    )
