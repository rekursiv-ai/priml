"""Tests for TMax evaluation commands."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Never, cast

import hashlib
import json
import subprocess
import time

from treekle import json_loads

import pytest

from priml.baselines.tmax.scripts import (
    eval as eval_module,
    upstream,
)
from priml.baselines.tmax.scripts.eval import (
    AGENT_IMPORT_PATH,
    DATASET,
    DAYTONA_VERSION,
    ENVIRONMENT,
    MAX_FORMAT_ERRORS,
    N_ATTEMPTS,
    N_CONCURRENT,
    TOOL_CALL_PARSER,
    VLLM_VERSION,
    EvalConfig,
    build_harbor_command,
    build_stats_command,
    build_vllm_command,
    wait_for_server,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


def _fails(reason: str) -> Callable[..., Never]:
    """Return an injected callable that fails the test if anything calls it."""

    def called(*_args: object, **_kwargs: object) -> Never:
        pytest.fail(reason)

    return called


def _returns[T](value: T) -> Callable[..., T]:
    """Return an injected callable that answers every call with ``value``."""

    def called(*_args: object, **_kwargs: object) -> T:
        return value

    return called


def _ignore(*args: object, **kwargs: object) -> None:
    del args, kwargs


def _same_path(root: Path) -> Path:
    return root


def _config(tmp_path: Path) -> EvalConfig:
    checkpoint = tmp_path / "export"
    checkpoint.mkdir(exist_ok=True)
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    return EvalConfig(
        checkpoint=checkpoint,
        results_dir=tmp_path / "results",
        job_name="exp000-tb2",
        tmax_root=tmp_path,
        gpus=2,
    )


def test_vllm_command_pins_parser_and_version(tmp_path: Path) -> None:
    """The vLLM command sets the version and qwen3_xml parser."""
    assert build_vllm_command(_config(tmp_path)) == [
        "uvx",
        "--with",
        "fastapi<0.137",
        f"vllm=={VLLM_VERSION}",
        "serve",
        str(tmp_path / "export"),
        "--revision",
        "main",
        "--tokenizer-revision",
        "main",
        "--served-model-name",
        "export",
        "--enable-auto-tool-choice",
        "--enable-prefix-caching",
        "--tool-call-parser",
        TOOL_CALL_PARSER,
        "--port",
        "8008",
        "--gpu-memory-utilization",
        "0.85",
        "--tensor-parallel-size",
        "2",
        "--data-parallel-size",
        "1",
    ]


def test_harbor_command_uses_terminal_bench_and_vanillux(tmp_path: Path) -> None:
    """The Harbor command uses Terminal-Bench and the included Vanillux agent."""
    assert build_harbor_command(_config(tmp_path)) == [
        "uv",
        "run",
        "--frozen",
        "--no-sync",
        "--with",
        f"daytona=={DAYTONA_VERSION}",
        "harbor",
        "run",
        "--dataset",
        DATASET,
        "--model",
        "hosted_vllm/export",
        "--env",
        ENVIRONMENT,
        "--n-concurrent",
        str(N_CONCURRENT),
        "--agent-kwarg",
        "api_base=http://localhost:8008/v1",
        "--agent-kwarg",
        (
            'model_info={"max_input_tokens":40960,"max_output_tokens":8192,'
            '"input_cost_per_token":0.0,"output_cost_per_token":0.0}'
        ),
        "--agent-kwarg",
        f"max_format_errors={MAX_FORMAT_ERRORS}",
        "--job-name",
        "exp000-tb2",
        "--jobs-dir",
        str(tmp_path / "results" / "harbor"),
        "-k",
        str(N_ATTEMPTS),
        "--agent-import-path",
        AGENT_IMPORT_PATH,
    ]


def test_harbor_command_skips_daytona_for_other_environments(tmp_path: Path) -> None:
    """Do not load the Daytona SDK when Harbor uses another environment."""
    command = build_harbor_command(replace(_config(tmp_path), environment="docker"))

    assert command[:5] == ["uv", "run", "--frozen", "--no-sync", "harbor"]
    assert "--with" not in command


def test_stats_command_delegates_to_tmax_script(tmp_path: Path) -> None:
    """The stats command runs TMax's compute_stats.py."""
    results = tmp_path / "results"
    assert build_stats_command(_config(tmp_path)) == [
        "uv",
        "run",
        "python",
        "scripts/compute_stats.py",
        str(results / "harbor" / "exp000-tb2"),
        "--json-output",
        str(results / "exp000-tb2" / "metrics.partial.json"),
    ]


def test_eval_identity_is_pinned_to_terminal_bench_and_tmax(tmp_path: Path) -> None:
    """The defaults match TMax's Qwen3.5 evaluation."""
    config = _config(tmp_path)

    assert config.dataset == "terminal-bench@2.0"
    assert config.agent_import_path == "Vanillux2Agent:Vanillux2Agent"
    assert config.environment == "daytona"
    assert config.n_attempts == 5
    assert config.n_concurrent == 16
    assert config.max_format_errors == 64
    assert config.provenance_path.name == "eval_manifest.json"


def test_run_writes_provenance_and_copies_harbor_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Write evaluation metadata and copy the Harbor results."""
    config = _config(tmp_path)
    trial = config.job_dir / "trial-1" / "result.json"

    class _ExitedServer:
        def poll(self) -> int:
            return 0

    def fake_popen(*_args: object, **_kwargs: object) -> subprocess.Popen[bytes]:
        return cast(subprocess.Popen[bytes], _ExitedServer())

    def fake_run(
        command: Sequence[str],
        *,
        cwd: Path,
        check: bool,
        env: dict[str, str] | None = None,
        capture_output: bool = False,
    ) -> subprocess.CompletedProcess[bytes]:
        assert cwd == config.tmax_root
        assert check is False
        assert capture_output is ("-c" in command)
        if "-c" in command:
            assert command[command.index("--with") + 1] == (
                f"daytona=={DAYTONA_VERSION}"
            )
        if "harbor" in command:
            trial.parent.mkdir(parents=True)
            trial.write_text("{}")
            # Harbor copies this URL into each trial. Without it, LiteLLM sends
            # requests to OpenAI instead of the local vLLM server.
            assert env is not None
            assert env["OPENAI_API_KEY"] == "dummy"
            assert env["OPENAI_API_BASE"] == f"http://localhost:{config.port}/v1"
            assert env["OPENAI_BASE_URL"] == f"http://localhost:{config.port}/v1"
        if "scripts/compute_stats.py" in command:
            assert config.metrics_path.parent.is_dir()
            _metrics_output(command).write_text('{"pass@1": 1.0}\n')
        return subprocess.CompletedProcess(args=list(command), returncode=0)

    monkeypatch.setattr(eval_module, "wait_for_server", _ignore)
    # Remove any real API key so the test checks the dummy value.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("DAYTONA_API_KEY", "test-key")
    result = eval_module.run(
        config,
        popen=fake_popen,
        run_command=fake_run,
        sleep=_ignore,
    )

    assert result == config.metrics_path
    assert config.metrics_path.is_file()
    payload = json_loads(config.provenance_path.read_bytes(), dict[str, object])
    checkpoint_files = {"config.json": hashlib.sha256(b"{}").hexdigest()}
    identity = eval_module._checkpoint_identity(checkpoint_files)
    assert payload == {
        "schema": 1,
        "status": "completed",
        "tmax_commit": upstream.UPSTREAM_COMMIT,
        "dataset": "terminal-bench@2.0",
        "agent_import_path": "Vanillux2Agent:Vanillux2Agent",
        "environment": "daytona",
        "n_attempts": 5,
        "n_concurrent": 16,
        "n_tasks": None,
        "max_format_errors": 64,
        "vllm_version": VLLM_VERSION,
        "tool_call_parser": "qwen3_xml",
        "port": 8008,
        "gpus": 2,
        "tensor_parallel_size": 2,
        "data_parallel_size": 1,
        "max_model_len": None,
        "checkpoint": str(config.checkpoint),
        "checkpoint_files": checkpoint_files,
        "checkpoint_identity": identity,
        "served_model_name": f"export-{identity}",
        "revision": "main",
    }
    assert (config.results_dir / config.job_name / "trial-1" / "result.json").is_file()
    assert (config.results_dir / config.job_name / "vllm.log").is_file()


def test_a_finished_job_runs_again_under_the_same_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Harbor resumes the job; its earlier trials stay and the metrics are redone."""
    config = replace(_config(tmp_path), environment="docker")
    monkeypatch.setattr(eval_module, "wait_for_server", _ignore)
    for trial in ("trial-1", "trial-2"):
        metrics = eval_module.run(
            config,
            popen=_returns(cast(subprocess.Popen[bytes], _RunningServer())),
            run_command=partial(_run_trial, config=config, trial=trial),
        )
        assert metrics == config.metrics_path
        assert metrics.read_text() == trial
        manifest = json_loads(config.provenance_path.read_bytes(), dict[str, object])
        assert manifest["status"] == "completed"
    output = config.metrics_path.parent
    assert {path.name for path in output.glob("trial-*")} == {"trial-1", "trial-2"}


def _run_trial(
    command: Sequence[str],
    *,
    config: EvalConfig,
    trial: str,
    **_kwargs: object,
) -> subprocess.CompletedProcess[bytes]:
    """Have Harbor add ``trial`` to the job and the stats script name it."""
    if "harbor" in command:
        (config.job_dir / trial).mkdir(parents=True)
    else:
        _metrics_output(command).write_text(trial)
    return subprocess.CompletedProcess(args=list(command), returncode=0)


def _metrics_output(command: Sequence[str]) -> Path:
    """Return the path the stats command was told to write."""
    return Path(command[command.index("--json-output") + 1])


@pytest.mark.parametrize(
    ("written", "returncode", "error"),
    [
        (None, 0, "FileNotFoundError"),
        (None, 1, "CalledProcessError"),
        ("par", 1, "CalledProcessError"),
    ],
    ids=["nothing-written", "failed", "failed-midway"],
)
def test_a_stats_failure_keeps_the_earlier_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    written: str | None,
    returncode: int,
    error: str,
) -> None:
    config = _finished_job(tmp_path, monkeypatch)

    server = cast(subprocess.Popen[bytes], _RunningServer())
    with pytest.raises((FileNotFoundError, subprocess.CalledProcessError)):
        eval_module.run(
            config,
            popen=_returns(server),
            run_command=partial(_run_stats, written=written, returncode=returncode),
        )
    assert config.metrics_path.read_text() == "trial-1"
    manifest = json_loads(config.provenance_path.read_bytes(), dict[str, object])
    assert (manifest["status"], manifest["error"]) == ("failed", error)


def _run_stats(
    command: Sequence[str],
    *,
    written: str | None,
    returncode: int,
    **_kwargs: object,
) -> subprocess.CompletedProcess[bytes]:
    """Have Harbor succeed and the stats script write ``written``, then exit."""
    if "harbor" in command:
        return subprocess.CompletedProcess(args=list(command), returncode=0)
    if written is not None:
        _metrics_output(command).write_text(written)
    return subprocess.CompletedProcess(args=list(command), returncode=returncode)


def _finished_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> EvalConfig:
    """Run one job to completion; its metrics name ``trial-1``."""
    config = replace(_config(tmp_path), environment="docker")
    monkeypatch.setattr(eval_module, "wait_for_server", _ignore)
    eval_module.run(
        config,
        popen=_returns(cast(subprocess.Popen[bytes], _RunningServer())),
        run_command=partial(_run_trial, config=config, trial="trial-1"),
    )
    return config


def test_metrics_left_by_a_killed_run_are_not_taken_as_new(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _finished_job(tmp_path, monkeypatch)
    _metrics_output(build_stats_command(config)).write_text("killed")
    server = cast(subprocess.Popen[bytes], _RunningServer())
    with pytest.raises(FileNotFoundError, match="without writing"):
        eval_module.run(
            config,
            popen=_returns(server),
            run_command=partial(_run_stats, written=None, returncode=0),
        )
    assert config.metrics_path.read_text() == "trial-1"


def test_a_server_that_cannot_start_fails_the_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _finished_job(tmp_path, monkeypatch)

    def missing(*_args: object, **_kwargs: object) -> Never:
        raise FileNotFoundError("uvx")

    with pytest.raises(FileNotFoundError, match="uvx"):
        eval_module.run(config, popen=missing, run_command=_fails("must not run"))
    manifest = json_loads(config.provenance_path.read_bytes(), dict[str, object])
    assert manifest["status"] == "failed"
    assert manifest["error"] == "FileNotFoundError"
    assert config.metrics_path.read_text() == "trial-1"


def test_the_harbor_run_carries_upstreams_agent_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Harbor trials use the local vLLM server.

    Harbor copies ``OPENAI_BASE_URL`` into each trial. The dummy API key
    prevents requests from using a public OpenAI endpoint.
    """
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    environment = eval_module._harbor_environment(_config(tmp_path))
    assert environment["OPENAI_API_KEY"] == "dummy"
    assert environment["OPENAI_API_BASE"] == "http://localhost:8008/v1"
    assert environment["OPENAI_BASE_URL"] == "http://localhost:8008/v1"


def test_daytona_preflight_runs_before_vllm_starts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check Daytona's API key before starting vLLM."""
    monkeypatch.delenv("DAYTONA_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DAYTONA_API_KEY"):
        eval_module.run(_config(tmp_path), popen=_fails("must not start vLLM"))


def test_daytona_preflight_requires_the_optional_package(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Require the Daytona SDK overlay before starting vLLM."""
    monkeypatch.setenv("DAYTONA_API_KEY", "test-key")

    def missing_extra(
        *_args: object,
        **_kwargs: object,
    ) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(args=[], returncode=1)

    with pytest.raises(RuntimeError, match=f"daytona=={DAYTONA_VERSION}"):
        eval_module.run(
            _config(tmp_path),
            popen=_fails("must not start vLLM"),
            run_command=missing_extra,
        )


def test_existing_job_must_match_the_checkpoint_identity(tmp_path: Path) -> None:
    """A reused job name must use the checkpoint recorded in its manifest."""
    config = _config(tmp_path)
    checkpoint_files = eval_module._checkpoint_files(config.checkpoint)
    identity = eval_module._checkpoint_identity(checkpoint_files)
    bound = replace(config, served_model_name=f"{config.served_name}-{identity}")
    bound.provenance_path.parent.mkdir(parents=True)
    eval_module._write_provenance(
        bound,
        checkpoint_files=checkpoint_files,
        status="failed",
    )
    config.job_dir.mkdir(parents=True)
    (config.job_dir / "old-trial").mkdir()
    (config.checkpoint / "config.json").write_text('{"changed": true}')

    with pytest.raises(ValueError, match=r"different inputs .*checkpoint_identity"):
        eval_module.run(config, popen=_fails("must not start vLLM"))


def test_provenance_records_the_status_and_leaves_no_staging(tmp_path: Path) -> None:
    config = _config(tmp_path)
    files = eval_module._checkpoint_files(config.checkpoint)
    target = config.provenance_path
    target.parent.mkdir(parents=True)
    eval_module._write_provenance(
        config,
        checkpoint_files=files,
        status="failed",
        error="boom",
    )
    assert [p.name for p in target.parent.iterdir() if target.name in p.name] == [
        target.name,
    ]
    expected = eval_module._evaluation_identity(config, files)
    expected["status"] = "failed"
    expected["error"] = "boom"
    assert target.read_text() == json.dumps(expected, indent=2, sort_keys=True) + "\n"


def test_eval_config_rejects_invalid_parallelism(tmp_path: Path) -> None:
    """A zero-GPU evaluation cannot serve the model."""
    with pytest.raises(ValueError, match="gpus"):
        _config(tmp_path).__class__(
            checkpoint=tmp_path / "export",
            results_dir=tmp_path / "results",
            job_name="bad",
            tmax_root=tmp_path,
            gpus=0,
        )


def test_eval_config_resolves_cli_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolve relative CLI paths against the caller's directory."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "export").mkdir()
    (tmp_path / "upstream").mkdir()
    config = EvalConfig(
        checkpoint=Path("export"),
        results_dir=Path("results"),
        job_name="job",
        tmax_root=Path("upstream"),
    )
    assert config.checkpoint == (tmp_path / "export").resolve()
    assert config.results_dir == (tmp_path / "results").resolve()
    assert config.tmax_root == (tmp_path / "upstream").resolve()


def test_eval_cli_resolves_paths_under_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolve CLI paths beneath the experiment run directory."""
    run_dir = tmp_path / "runs/tmax/exp000"
    checkpoint = run_dir / "export"
    upstream_root = tmp_path / "datasets/tmax/upstream/tmax"
    checkpoint.mkdir(parents=True)
    upstream_root.mkdir(parents=True)
    captured: list[EvalConfig] = []

    def run(config: EvalConfig) -> Path:
        captured.append(config)
        return config.metrics_path

    monkeypatch.setattr(eval_module, "run", run)
    monkeypatch.setattr(upstream, "verify_checkout", Path)
    monkeypatch.setattr(
        "sys.argv",
        [
            "eval",
            "--base-dir",
            str(tmp_path),
            "/export",
            "--results-dir",
            "/eval",
            "--job-name",
            "exp000-tb2",
        ],
    )

    assert eval_module.main() == 0
    assert len(captured) == 1
    config = captured[0]
    assert config.checkpoint == checkpoint
    assert config.results_dir == run_dir / "eval"
    assert config.tmax_root == upstream_root
    assert config.job_dir == run_dir / "eval/harbor/exp000-tb2"


class _ModelsResponse:
    def __init__(self, model: str) -> None:
        self.model = model
        self.closed = False

    def read(self) -> bytes:
        return json.dumps({"data": [{"id": self.model}]}).encode()

    def close(self) -> None:
        self.closed = True


def test_server_readiness_requires_the_requested_model() -> None:
    """Readiness requires the server to list the requested model."""
    times = iter((0.0, 0.0, 2.0))
    response = _ModelsResponse("other-model")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(time, "monotonic", lambda: next(times))
        with pytest.raises(TimeoutError, match="requested-model"):
            wait_for_server(
                8008,
                "requested-model",
                timeout=1.0,
                sleep=lambda _: None,
                urlopen=_returns(response),
            )
    assert response.closed


def test_server_readiness_returns_once_the_model_is_listed() -> None:
    """Return as soon as the server lists the requested model."""
    response = _ModelsResponse("requested-model")
    wait_for_server(
        8008,
        "requested-model",
        timeout=1.0,
        sleep=lambda _: pytest.fail("must not wait once ready"),
        urlopen=_returns(response),
    )
    assert response.closed


@pytest.mark.parametrize(("interval", "request_timeout"), [(0.5, 0.5), (20.0, 10.0)])
def test_server_readiness_probes_the_local_models_endpoint_with_a_deadline(
    monkeypatch: pytest.MonkeyPatch,
    interval: float,
    request_timeout: float,
) -> None:
    response = _ModelsResponse("requested-model")
    requests: list[tuple[str, float]] = []
    times = iter((0.0, 0.0))
    monkeypatch.setattr(time, "monotonic", lambda: next(times))

    def urlopen(url: str, *, timeout: float) -> _ModelsResponse:
        requests.append((url, timeout))
        return response

    wait_for_server(
        8123,
        "requested-model",
        interval=interval,
        sleep=_fails("must not sleep after readiness"),
        urlopen=urlopen,
    )
    assert requests == [("http://localhost:8123/v1/models", request_timeout)]
    assert response.closed


@pytest.mark.parametrize("body", [b"{}", b"[]", b'{"data":null}'])
def test_server_readiness_retries_missing_models_and_closes_each_response(
    monkeypatch: pytest.MonkeyPatch,
    body: bytes,
) -> None:
    pending = BytesIO(body)
    ready = _ModelsResponse("requested-model")
    responses = iter((pending, ready))
    times = iter((0.0, 0.0, 0.0))
    monkeypatch.setattr(time, "monotonic", lambda: next(times))
    sleeps: list[float] = []

    def urlopen(*_args: object, **_kwargs: object) -> BytesIO | _ModelsResponse:
        return next(responses)

    wait_for_server(
        8123,
        "requested-model",
        interval=0.5,
        sleep=sleeps.append,
        urlopen=urlopen,
    )
    assert sleeps == [0.5]
    assert pending.closed
    assert ready.closed


def test_server_readiness_retries_after_a_refused_connection() -> None:
    """Keep polling while the port refuses connections."""
    attempts = iter((ConnectionRefusedError(), _ModelsResponse("requested-model")))

    def urlopen(*_args: object, **_kwargs: object) -> _ModelsResponse:
        attempt = next(attempts)
        if isinstance(attempt, OSError):
            raise attempt
        return attempt

    sleeps: list[float] = []
    wait_for_server(
        8008,
        "requested-model",
        timeout=60.0,
        interval=0.5,
        sleep=sleeps.append,
        urlopen=urlopen,
    )
    assert sleeps == [0.5]


def test_server_readiness_rejects_an_exited_process() -> None:
    """Treat an exited server as an error, not a slow start."""

    class _Exited:
        def poll(self) -> int:
            return 1

    server = cast(subprocess.Popen[bytes], cast(object, _Exited()))
    with pytest.raises(RuntimeError, match="exited"):
        wait_for_server(
            8008,
            "requested-model",
            server=server,
            urlopen=_fails("must not probe"),
        )


_INVALID_COUNTS: tuple[tuple[Callable[[EvalConfig], EvalConfig], str], ...] = (
    (lambda c: replace(c, data_parallel_size=0), "data_parallel_size and n_concurrent"),
    (lambda c: replace(c, n_attempts=0), "n_attempts must be positive"),
    (lambda c: replace(c, max_format_errors=0), "max_format_errors must be positive"),
    (lambda c: replace(c, n_tasks=0), "n_tasks must be positive"),
    (
        lambda c: replace(c, tensor_parallel_size=0),
        "tensor_parallel_size must be positive",
    ),
)


@pytest.mark.parametrize(("overrides", "match"), _INVALID_COUNTS)
def test_eval_config_rejects_invalid_counts(
    tmp_path: Path,
    overrides: Callable[[EvalConfig], EvalConfig],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        overrides(_config(tmp_path))


@pytest.mark.parametrize(("port", "n_concurrent"), [(0, 1), (1, 0)])
def test_eval_config_rejects_zero_port_or_concurrency(
    tmp_path: Path,
    port: int,
    n_concurrent: int,
) -> None:
    config = _config(tmp_path)
    with pytest.raises(ValueError, match="positive"):
        replace(config, port=port, n_concurrent=n_concurrent)


def test_minimum_positive_eval_settings_reach_the_commands(tmp_path: Path) -> None:
    config = replace(
        _config(tmp_path),
        port=1,
        gpus=1,
        data_parallel_size=1,
        tensor_parallel_size=1,
        n_concurrent=1,
        n_attempts=1,
        max_format_errors=1,
        n_tasks=1,
    )
    vllm = build_vllm_command(config)
    for option in ("--port", "--tensor-parallel-size", "--data-parallel-size"):
        assert vllm[vllm.index(option) + 1] == "1"
    harbor = build_harbor_command(config)
    for option in ("--n-concurrent", "-k", "--n-tasks"):
        assert harbor[harbor.index(option) + 1] == "1"
    assert "max_format_errors=1" in harbor
    assert "api_base=http://localhost:1/v1" in harbor


def test_eval_config_requires_the_checkout_and_checkpoint(tmp_path: Path) -> None:
    config = _config(tmp_path)
    with pytest.raises(FileNotFoundError, match="TMax checkout is missing"):
        replace(config, tmax_root=tmp_path / "absent")
    with pytest.raises(FileNotFoundError, match="Exported checkpoint is missing"):
        replace(config, checkpoint=tmp_path / "absent")


def test_optional_limits_reach_the_commands(tmp_path: Path) -> None:
    config = replace(_config(tmp_path), max_model_len=4_096, n_tasks=3)
    vllm = build_vllm_command(config)
    assert vllm[vllm.index("--max-model-len") + 1] == "4096"
    harbor = build_harbor_command(config)
    assert harbor[harbor.index("--n-tasks") + 1] == "3"
    [model_info] = [part for part in harbor if part.startswith("model_info=")]
    assert '"max_input_tokens":4096,' in model_info


class _RunningServer:
    """A vLLM process that is still up, then exits on terminate or kill."""

    def __init__(self, *, ignores_terminate: bool = False) -> None:
        self.events: list[str] = []
        self.ignores_terminate = ignores_terminate

    def poll(self) -> int | None:
        return None

    def terminate(self) -> None:
        self.events.append("terminate")

    def kill(self) -> None:
        self.events.append("kill")

    def wait(self, timeout: float) -> int:
        self.events.append(f"wait{timeout:.0f}")
        if self.ignores_terminate and self.events.count("kill") == 0:
            raise subprocess.TimeoutExpired("vllm", timeout)
        return 0


@pytest.mark.parametrize(
    ("ignores_terminate", "expected"),
    [
        (False, ["terminate", "wait30"]),
        (True, ["terminate", "wait30", "kill", "wait30"]),
    ],
)
def test_stopping_vllm_escalates_to_kill(
    *,
    ignores_terminate: bool,
    expected: list[str],
) -> None:
    server = _RunningServer(ignores_terminate=ignores_terminate)
    eval_module._stop_server(cast(subprocess.Popen[bytes], cast(object, server)))
    assert server.events == expected


def test_a_failed_harbor_run_records_the_failure_and_stops_vllm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = replace(_config(tmp_path), environment="docker")
    server = _RunningServer()

    def fail(
        command: Sequence[str],
        **_kwargs: object,
    ) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(args=list(command), returncode=2)

    monkeypatch.setattr(eval_module, "wait_for_server", _ignore)
    with pytest.raises(subprocess.CalledProcessError) as raised:
        eval_module.run(
            config,
            popen=_returns(cast(subprocess.Popen[bytes], cast(object, server))),
            run_command=fail,
        )
    assert raised.value.returncode == 2
    assert "harbor" in cast(list[str], raised.value.cmd)
    payload = json_loads(config.provenance_path.read_bytes(), dict[str, object])
    assert payload["status"] == "failed"
    assert payload["error"] == "CalledProcessError"
    assert server.events[0] == "terminate"


def test_stats_must_write_the_metrics_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="without writing"):
        eval_module._require_metrics(tmp_path / "metrics.json")


def test_an_empty_checkpoint_cannot_be_evaluated(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="contains no files"):
        eval_module._checkpoint_files(tmp_path)


def test_existing_outputs_without_a_manifest_are_refused(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.job_dir.mkdir(parents=True)
    (config.job_dir / "trial").mkdir()
    with pytest.raises(FileExistsError, match="no PriML manifest"):
        eval_module._require_existing_job_identity(config, {})


@pytest.mark.parametrize("manifest", ["not json", "[]"])
def test_an_unreadable_manifest_is_refused(tmp_path: Path, manifest: str) -> None:
    config = _config(tmp_path)
    config.provenance_path.parent.mkdir(parents=True)
    config.provenance_path.write_text(manifest, encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot read evaluation manifest"):
        eval_module._require_existing_job_identity(config, {})


def test_a_non_daytona_environment_needs_no_preflight(tmp_path: Path) -> None:
    eval_module._preflight_environment(
        replace(_config(tmp_path), environment="docker"),
        run_command=_fails("must not probe"),
    )


class _GarbageResponse:
    def __init__(self) -> None:
        self.closed = False

    def read(self) -> bytes:
        return b"not json"

    def close(self) -> None:
        self.closed = True


def test_server_readiness_keeps_polling_past_an_unparseable_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    times = iter((0.0, 0.0, 2.0))
    response = _GarbageResponse()
    monkeypatch.setattr(time, "monotonic", lambda: next(times))
    with pytest.raises(TimeoutError):
        wait_for_server(
            8008,
            "m",
            timeout=1.0,
            sleep=lambda _: None,
            urlopen=_returns(response),
        )
    assert response.closed


def test_main_runs_one_job_from_the_command_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = _main_config(tmp_path, monkeypatch)
    run_dir = tmp_path / "runs/tmax/exp000"
    assert config == EvalConfig(
        checkpoint=run_dir / "export",
        results_dir=run_dir / "eval",
        job_name="job",
        tmax_root=tmp_path / "datasets/tmax/upstream/tmax",
    )
    printed = capsys.readouterr().out.strip()
    assert printed == str(run_dir / "eval" / "job" / "metrics.json")


def _main_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *flags: str,
) -> EvalConfig:
    """Run the CLI with the evaluation stubbed; return the config it ran."""
    for staged in ("runs/tmax/exp000/export", "datasets/tmax/upstream/tmax"):
        (tmp_path / staged).mkdir(parents=True, exist_ok=True)
    captured: list[EvalConfig] = []

    def run(config: EvalConfig) -> Path:
        captured.append(config)
        return config.metrics_path

    monkeypatch.setattr(eval_module, "run", run)
    monkeypatch.setattr(upstream, "verify_checkout", _same_path)
    required = ("/export", "--results-dir=/eval", "--job-name=job")
    monkeypatch.setattr(
        "sys.argv",
        ["eval", *required, f"--base-dir={tmp_path}", *flags],
    )
    assert eval_module.main() == 0
    [config] = captured
    return config


def test_every_eval_setting_has_a_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _main_config(
        tmp_path,
        monkeypatch,
        "--dataset=other-bench",
        "--gpus=3",
        "--n-concurrent=4",
        "--n-attempts=6",
        "--n-tasks=7",
        "--environment=docker",
        "--tool-call-parser=hermes",
        "--max-format-errors=9",
        "--port=8123",
        "--tensor-parallel-size=11",
        "--data-parallel-size=12",
        "--max-model-len=4096",
    )
    assert config == replace(
        _main_config(tmp_path, monkeypatch),
        dataset="other-bench",
        gpus=3,
        n_concurrent=4,
        n_attempts=6,
        n_tasks=7,
        environment="docker",
        tool_call_parser="hermes",
        max_format_errors=9,
        port=8_123,
        tensor_parallel_size=11,
        data_parallel_size=12,
        max_model_len=4_096,
    )


def test_main_reads_beneath_scratch_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(upstream, "verify_checkout", _returns(tmp_path))
    monkeypatch.setattr(
        "sys.argv",
        ["eval", "/no-such-export", "--results-dir=/eval", "--job-name=job"],
    )
    with pytest.raises(
        FileNotFoundError,
        match="/opt/scratch/runs/tmax/exp000/no-such-export",
    ):
        eval_module.main()


@pytest.mark.parametrize("given", ["--results-dir=/eval", "--job-name=job"])
def test_main_requires_the_results_directory_and_job_name(
    monkeypatch: pytest.MonkeyPatch,
    given: str,
) -> None:
    monkeypatch.setattr("sys.argv", ["eval", "/export", given])
    with pytest.raises(SystemExit) as exited:
        eval_module.main()
    assert exited.value.code == 2


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
