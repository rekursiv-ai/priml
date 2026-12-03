"""The render check's Chrome launch, against a stand-in Chrome that records its flags."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import nodejs_wheel


_CWD: Final[Path] = Path(__file__).resolve().parent


def test_render_check_launches_chrome_with_no_keychain_or_keyring_prompt(
    tmp_path: Path,
) -> None:
    # A fresh profile otherwise asks the macOS keychain, or a Linux desktop's
    # keyring, for its Safe Storage key: a dialog on the user's screen.
    chrome = tmp_path / "chrome"
    flags = tmp_path / "flags.txt"
    _ = chrome.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{flags}"\n')
    chrome.chmod(0o755)
    page = tmp_path / "page.html"
    _ = page.write_text("<html></html>")

    result = nodejs_wheel.node(
        [
            str(_CWD / "render_check.mjs"),
            "--chrome",
            str(chrome),
            str(tmp_path / "out"),
            str(page),
        ],
        return_completed_process=True,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )

    # The stand-in exits at once, which the check reports as a failed launch.
    assert result.returncode != 0, result.stdout
    launched = set(flags.read_text().splitlines())
    assert {"--use-mock-keychain", "--password-store=basic"} - launched == set()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
