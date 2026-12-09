"""Python and the viewer checks' node find the same Chrome for Testing.

One table drives both ``userdirs`` and ``chrome.mjs``: each mirrors the
vendors' rules, and a case only one of them gets right is a launch that captures
the user's link clicks on macOS.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypedDict

from treekle import json_dumps, json_loads

import nodejs_wheel
import pytest

from priml.lib.userdirs import browser_caches, chrome_for_testing


_CWD: Final[Path] = Path(__file__).resolve().parent
_TESTING: Final = "Google Chrome for Testing"
_MAC_CACHE: Final = "~/Library/Caches/ms-playwright"
_PUPPETEER: Final = "~/.cache/puppeteer"
_NODE_ARCH: Final = {"aarch64": "arm64", "arm64": "arm64", "x86_64": "x64"}


@dataclass(frozen=True, slots=True, kw_only=True)
class _Case:
    """A platform and its variables, the downloads present, and what both find.

    Paths start with ``~`` (the home) or ``@`` (the test's tmp folder). An install
    is ``(root, build, arch, app)``; an empty app makes the build's folder alone.
    """

    id: str
    platform: str
    env: dict[str, str]
    installs: tuple[tuple[str, str, str, str], ...]
    puppeteer: str
    playwright: str
    chrome: str
    machine: str = ""


class _Found(TypedDict):
    caches: dict[str, str]
    chrome: str | None


_ARM: Final = "chrome-mac-arm64"
_CASES: Final = (
    _Case(
        id="mac-default",
        platform="darwin",
        env={},
        installs=((_MAC_CACHE, "chromium-1217", _ARM, _TESTING),),
        puppeteer=_PUPPETEER,
        playwright=_MAC_CACHE,
        chrome=f"{_MAC_CACHE}/chromium-1217",
    ),
    # Playwright ignores XDG_CACHE_HOME on macOS.
    _Case(
        id="mac-xdg-cache-home",
        platform="darwin",
        env={"XDG_CACHE_HOME": "@xdg"},
        installs=((_MAC_CACHE, "chromium-1217", _ARM, _TESTING),),
        puppeteer=_PUPPETEER,
        playwright=_MAC_CACHE,
        chrome=f"{_MAC_CACHE}/chromium-1217",
    ),
    _Case(
        id="mac-playwright-browsers-path",
        platform="darwin",
        env={"PLAYWRIGHT_BROWSERS_PATH": "@p"},
        installs=(("@p", "chromium-1217", _ARM, _TESTING),),
        puppeteer=_PUPPETEER,
        playwright="@p",
        chrome="@p/chromium-1217",
    ),
    _Case(
        id="mac-puppeteer-cache-dir",
        platform="darwin",
        env={"PUPPETEER_CACHE_DIR": "@q"},
        installs=(("@q/chrome", "mac_arm-147.0.7727.57", _ARM, _TESTING),),
        puppeteer="@q",
        playwright=_MAC_CACHE,
        chrome="@q/chrome/mac_arm-147.0.7727.57",
    ),
    # Empty reads as unset; Puppeteer's ``??`` would keep it (deliberate).
    _Case(
        id="mac-empty-puppeteer-cache-dir",
        platform="darwin",
        env={"PUPPETEER_CACHE_DIR": ""},
        installs=((f"{_PUPPETEER}/chrome", "mac_arm-147.0.7727.57", _ARM, _TESTING),),
        puppeteer=_PUPPETEER,
        playwright=_MAC_CACHE,
        chrome=f"{_PUPPETEER}/chrome/mac_arm-147.0.7727.57",
    ),
    _Case(
        id="mac-puppeteer-first",
        platform="darwin",
        env={},
        installs=(
            (f"{_PUPPETEER}/chrome", "mac_arm-131.0.6778.85", _ARM, _TESTING),
            (_MAC_CACHE, "chromium-1217", _ARM, _TESTING),
        ),
        puppeteer=_PUPPETEER,
        playwright=_MAC_CACHE,
        chrome=f"{_PUPPETEER}/chrome/mac_arm-131.0.6778.85",
    ),
    # As text, 99 ranks above 100.
    _Case(
        id="mac-newest-by-number",
        platform="darwin",
        env={},
        installs=(
            (_MAC_CACHE, "chromium-99", _ARM, _TESTING),
            (_MAC_CACHE, "chromium-100", _ARM, _TESTING),
        ),
        puppeteer=_PUPPETEER,
        playwright=_MAC_CACHE,
        chrome=f"{_MAC_CACHE}/chromium-100",
    ),
    # Equal numbers: the longer version, then the later name.
    _Case(
        id="mac-longer-version",
        platform="darwin",
        env={},
        installs=(
            (f"{_PUPPETEER}/chrome", "mac_arm-147.0.7727", _ARM, _TESTING),
            (f"{_PUPPETEER}/chrome", "mac-147.0.7727.57", "chrome-mac-x64", _TESTING),
        ),
        puppeteer=_PUPPETEER,
        playwright=_MAC_CACHE,
        chrome=f"{_PUPPETEER}/chrome/mac-147.0.7727.57",
    ),
    _Case(
        id="mac-later-name",
        platform="darwin",
        env={},
        installs=(
            (_MAC_CACHE, "beta", _ARM, _TESTING),
            (_MAC_CACHE, "alpha", _ARM, _TESTING),
        ),
        puppeteer=_PUPPETEER,
        playwright=_MAC_CACHE,
        chrome=f"{_MAC_CACHE}/beta",
    ),
    _Case(
        id="mac-intel",
        platform="darwin",
        env={},
        installs=(
            (f"{_PUPPETEER}/chrome", "mac-147.0.7727.57", "chrome-mac-x64", _TESTING),
        ),
        puppeteer=_PUPPETEER,
        playwright=_MAC_CACHE,
        chrome=f"{_PUPPETEER}/chrome/mac-147.0.7727.57",
    ),
    _Case(
        id="mac-chromium-app",
        platform="darwin",
        env={},
        installs=((_MAC_CACHE, "chromium-1124", "chrome-mac-x64", "Chromium"),),
        puppeteer=_PUPPETEER,
        playwright=_MAC_CACHE,
        chrome=f"{_MAC_CACHE}/chromium-1124",
    ),
    _Case(
        id="mac-none",
        platform="darwin",
        env={},
        installs=((_MAC_CACHE, "ffmpeg-1011", "", ""),),
        puppeteer=_PUPPETEER,
        playwright=_MAC_CACHE,
        chrome="",
    ),
    # A Linux download: what a host with no installed Chrome (a snap only) runs.
    _Case(
        id="linux-playwright",
        platform="linux",
        env={},
        installs=(
            ("~/.cache/ms-playwright", "chromium-1217", "chrome-linux64", "chrome"),
        ),
        puppeteer=_PUPPETEER,
        playwright="~/.cache/ms-playwright",
        chrome="~/.cache/ms-playwright/chromium-1217",
    ),
    _Case(
        id="linux-puppeteer-arm64",
        platform="linux",
        env={},
        installs=(
            (
                f"{_PUPPETEER}/chrome",
                "linux_arm-147.0.7727.57",
                "chrome-linux-arm64",
                "chrome",
            ),
        ),
        puppeteer=_PUPPETEER,
        playwright="~/.cache/ms-playwright",
        chrome=f"{_PUPPETEER}/chrome/linux_arm-147.0.7727.57",
    ),
    # The host's architecture first.
    *(
        _Case(
            id=f"linux-{machine}-first",
            platform="linux",
            env={},
            installs=(
                ("~/.cache/ms-playwright", "chromium-1217", "chrome-linux64", "chrome"),
                (
                    "~/.cache/ms-playwright",
                    "chromium-1217",
                    "chrome-linux-arm64",
                    "chrome",
                ),
            ),
            puppeteer=_PUPPETEER,
            playwright="~/.cache/ms-playwright",
            chrome=f"~/.cache/ms-playwright/chromium-1217/{arch}",
            machine=machine,
        )
        for machine, arch in (
            ("aarch64", "chrome-linux-arm64"),
            ("x86_64", "chrome-linux64"),
        )
    ),
    # A macOS download is no Linux browser.
    _Case(
        id="linux-default",
        platform="linux",
        env={},
        installs=(("~/.cache/ms-playwright", "chromium-1217", _ARM, _TESTING),),
        puppeteer=_PUPPETEER,
        playwright="~/.cache/ms-playwright",
        chrome="",
    ),
    _Case(
        id="linux-xdg-cache-home",
        platform="linux",
        env={"XDG_CACHE_HOME": "@xdg"},
        installs=(),
        puppeteer=_PUPPETEER,
        playwright="@xdg/ms-playwright",
        chrome="",
    ),
    _Case(
        id="win32-default",
        platform="win32",
        env={},
        installs=(),
        puppeteer=_PUPPETEER,
        playwright="~/AppData/Local/ms-playwright",
        chrome="",
    ),
    _Case(
        id="win32-localappdata",
        platform="win32",
        env={"LOCALAPPDATA": "@l"},
        installs=(),
        puppeteer=_PUPPETEER,
        playwright="@l/ms-playwright",
        chrome="",
    ),
)


@pytest.mark.cli_node
@pytest.mark.parametrize("case", _CASES, ids=[case.id for case in _CASES])
def test_python_and_node_find_the_same_chrome_for_testing(
    case: _Case,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for root, build, arch, app in case.installs:
        _install(_place(root, tmp_path) / build, arch=arch, app=app)
    env = {
        name: _place(value, tmp_path) if value else ""
        for name, value in case.env.items()
    }
    for name in (
        "PUPPETEER_CACHE_DIR",
        "PLAYWRIGHT_BROWSERS_PATH",
        "XDG_CACHE_HOME",
        "LOCALAPPDATA",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name, value in env.items():
        monkeypatch.setenv(name, str(value))
    chrome = (
        str(_executable(case.installs, case.chrome, tmp_path)) if case.chrome else None
    )
    expected = _Found(
        caches={
            "PUPPETEER_CACHE_DIR": str(_place(case.puppeteer, tmp_path)),
            "PLAYWRIGHT_BROWSERS_PATH": str(_place(case.playwright, tmp_path)),
        },
        chrome=chrome,
    )

    found = chrome_for_testing(platform=case.platform, machine=case.machine)
    python = _Found(
        caches={
            name: str(root)
            for name, root in browser_caches(platform=case.platform).items()
        },
        chrome=str(found) if found else None,
    )
    assert python == expected
    assert (
        _node(
            case.platform,
            env={k: str(v) for k, v in env.items()},
            home=tmp_path / "home",
            machine=case.machine,
        )
        == expected
    )


@pytest.mark.cli_node
@pytest.mark.parametrize(
    ("platform", "installed", "chrome", "warned"),
    [
        ("darwin", True, "testing", False),
        (
            "darwin",
            False,
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            True,
        ),
        ("linux", True, "google-chrome", False),
    ],
    ids=["mac-testing", "mac-installed", "linux"],
)
def test_the_default_chrome_falls_back_to_the_installed_one(
    *,
    tmp_path: Path,
    platform: str,
    installed: bool,
    chrome: str,
    warned: bool,
) -> None:
    testing = tmp_path / "p" / "chromium-1217" / "chrome-mac-arm64"
    if installed:
        _install(
            tmp_path / "p" / "chromium-1217",
            arch="chrome-mac-arm64",
            app=_TESTING,
        )
    options = {
        "platform": platform,
        "env": {"PLAYWRIGHT_BROWSERS_PATH": str(tmp_path / "p")},
        "home": str(tmp_path),
    }
    script = (
        f"import {{ defaultChrome }} from {json_dumps((_CWD / 'chrome.mjs').as_uri())};"
        "process.stdout.write(defaultChrome(JSON.parse(process.argv.at(-1))));"
    )
    result = nodejs_wheel.node(
        ["--input-type=module", "-e", script, json_dumps(options)],
        return_completed_process=True,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )

    expected = (
        str(testing / f"{_TESTING}.app" / "Contents" / "MacOS" / _TESTING)
        if chrome == "testing"
        else chrome
    )
    assert result.stdout == expected
    # The warning names the Chrome it launches and the command that ends the capture.
    assert result.stderr == (
        f"No Chrome for Testing found: launching {chrome}, which takes the links"
        " you open while it runs. Install one: npx playwright install chromium\n"
        if warned
        else ""
    )


# Off macOS: the installed Chrome, else a download. Python's copy of these cases
# tests wesearch's ``capture.chrome_executable``; keep the two lists the same.
@pytest.mark.cli_node
@pytest.mark.parametrize(
    ("launchers", "download", "expected"),
    [
        ({"google-chrome": "plain"}, False, "google-chrome"),
        ({"google-chrome": "plain"}, True, "google-chrome"),
        ({}, True, "download"),
        ({"chromium": "snap"}, True, "download"),
        (
            {"chromium": "plain", "google-chrome-stable": "plain"},
            True,
            "google-chrome-stable",
        ),
        # Executable but unreadable: no snap it can tell, so a launcher.
        ({"chromium": "unreadable"}, True, "chromium"),
    ],
    ids=[
        "installed",
        "installed-first",
        "download",
        "snap-then-download",
        "name-order",
        "unreadable",
    ],
)
def test_the_default_chrome_off_macos(
    *,
    tmp_path: Path,
    launchers: dict[str, str],
    download: bool,
    expected: str,
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, kind in launchers.items():
        launcher = bin_dir / name
        launcher.write_text(
            "#!/bin/sh\n" + ('exec snap run chromium "$@"\n' if kind == "snap" else ""),
        )
        launcher.chmod(0o111 if kind == "unreadable" else 0o755)
    browsers = tmp_path / "ms-playwright"
    downloaded = browsers / "chromium-1217" / "chrome-linux64" / "chrome"
    if download:
        downloaded.parent.mkdir(parents=True)
        _ = downloaded.write_text("#!/bin/sh\n")
    chrome = str(downloaded) if expected == "download" else expected
    script = (
        f"import {{ defaultChrome }} from {json_dumps((_CWD / 'chrome.mjs').as_uri())};"
        "process.stdout.write(defaultChrome(JSON.parse(process.argv.at(-1))));"
    )
    options = {
        "platform": "linux",
        "arch": "x64",
        "env": {
            "PATH": str(bin_dir),
            "PLAYWRIGHT_BROWSERS_PATH": str(browsers),
            "PUPPETEER_CACHE_DIR": str(tmp_path / "puppeteer"),
        },
        "home": str(tmp_path),
    }
    result = nodejs_wheel.node(
        ["--input-type=module", "-e", script, json_dumps(options)],
        return_completed_process=True,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.stdout == chrome


def _place(text: str, tmp_path: Path) -> Path:
    """Resolve a case path: ``~`` is the home, ``@`` the tmp folder."""
    if text.startswith("~"):
        return tmp_path / "home" / text.removeprefix("~/")
    return tmp_path / text.removeprefix("@")


def _executable(
    installs: tuple[tuple[str, str, str, str], ...],
    chrome: str,
    tmp_path: Path,
) -> Path:
    """Return the executable of the install ``chrome`` names: root/build[/arch]."""
    [(root, build, arch, app)] = [
        install
        for install in installs
        if chrome in {f"{install[0]}/{install[1]}", "/".join(install[:3])}
    ]
    build_dir = _place(root, tmp_path) / build / arch
    if app == "chrome":
        return build_dir / app
    return build_dir / f"{app}.app" / "Contents" / "MacOS" / app


def _install(build: Path, *, arch: str, app: str) -> None:
    """Write a stub browser where a download puts a real one."""
    if not app:
        build.mkdir(parents=True)
        return
    # Linux keeps a bare ``chrome``; macOS an app bundle.
    folder = (
        build / arch
        if app == "chrome"
        else build / arch / f"{app}.app" / "Contents" / "MacOS"
    )
    folder.mkdir(parents=True, exist_ok=True)
    _ = (folder / app).write_text("#!/bin/sh\n")


def _node(platform: str, *, env: dict[str, str], home: Path, machine: str) -> _Found:
    """Return what ``chrome.mjs`` finds for ``platform``, ``env``, ``home``, ``machine``."""
    script = (
        f"import {{ browserCaches, chromeForTesting }} from {json_dumps((_CWD / 'chrome.mjs').as_uri())};"
        "const options = JSON.parse(process.argv.at(-1));"
        "process.stdout.write(JSON.stringify({"
        "caches: browserCaches(options), chrome: chromeForTesting(options)}));"
    )
    result = nodejs_wheel.node(
        [
            "--input-type=module",
            "-e",
            script,
            json_dumps(
                {
                    "platform": platform,
                    "env": env,
                    "home": str(home),
                    # Node names the CPU as process.arch does; empty is the host.
                    **({"arch": _NODE_ARCH[machine]} if machine else {}),
                },
            ),
        ],
        return_completed_process=True,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return json_loads(str(result.stdout), _Found)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
