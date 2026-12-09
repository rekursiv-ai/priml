"""The viewer's render check launches Chrome; a stand-in Chrome records its flags."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final

import sys

import nodejs_wheel
import pytest


if TYPE_CHECKING:
    from subprocess import CompletedProcess


_CWD: Final[Path] = Path(__file__).resolve().parent


@pytest.mark.cli_node
def test_render_check_launches_chrome_with_no_keychain_or_keyring_prompt(
    tmp_path: Path,
) -> None:
    # A fresh profile otherwise asks the macOS keychain, or a Linux desktop's
    # keyring, for its Safe Storage key: a dialog on the user's screen.
    chrome = tmp_path / "chrome"
    flags = tmp_path / "flags.txt"
    _stand_in(chrome, flags=flags)

    result = _check(tmp_path, "--chrome", str(chrome))

    # The stand-in exits at once, which the check reports as a failed launch.
    assert result.returncode != 0, result.stdout
    launched = set(flags.read_text().splitlines())
    assert {"--use-mock-keychain", "--password-store=basic"} - launched == set()


@pytest.mark.cli_node
def test_render_check_launches_the_default_chrome_when_given_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # ``chrome.mjs`` picks it (``chrome_test.py``): Chrome for Testing on macOS,
    # ``google-chrome`` on PATH elsewhere.
    testing = tmp_path / "ms-playwright" / "chromium-1217" / "chrome-mac-arm64"
    _stand_in(
        testing
        / "Google Chrome for Testing.app"
        / "Contents"
        / "MacOS"
        / "Google Chrome for Testing",
        flags=tmp_path / "testing.txt",
    )
    _stand_in(tmp_path / "bin" / "google-chrome", flags=tmp_path / "path.txt")
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path / "ms-playwright"))
    monkeypatch.setenv("PUPPETEER_CACHE_DIR", str(tmp_path / "puppeteer"))
    # Only the stand-ins: the host's own Chrome would come first by name.
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))

    result = _check(tmp_path)

    assert result.returncode != 0, result.stdout
    launched = "testing.txt" if sys.platform == "darwin" else "path.txt"
    assert [flags.name for flags in tmp_path.glob("*.txt")] == [launched]


def _stand_in(chrome: Path, *, flags: Path) -> None:
    """Write a Chrome at ``chrome`` that records its flags in ``flags`` and exits."""
    chrome.parent.mkdir(parents=True, exist_ok=True)
    _ = chrome.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{flags}"\n')
    chrome.chmod(0o755)


def _check(tmp_path: Path, *options: str) -> CompletedProcess[str | bytes]:
    """Run the render check on an empty site in ``tmp_path``."""
    site = tmp_path / "site"
    site.mkdir()
    # Read before the launch; its pages are served only after it.
    _ = (site / "manifest.json").write_text("{}")
    return nodejs_wheel.node(
        [str(_CWD / "render_check.mjs"), *options, str(tmp_path / "out"), str(site)],
        return_completed_process=True,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
