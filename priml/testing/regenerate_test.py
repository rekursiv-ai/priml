"""Tests for the golden regeneration flags."""

from __future__ import annotations

import pytest

from priml.testing import regenerate


pytest_plugins = ("pytester",)


@pytest.mark.parametrize(
    ("argument", "golden", "b4b"),
    [("--regenerate-golden", True, False), ("--regenerate-b4b", False, True)],
)
def test_each_flag_reads_from_the_command_line(
    *,
    pytester: pytest.Pytester,
    argument: str,
    golden: bool,
    b4b: bool,
) -> None:
    pytester.makeconftest(
        "from priml.testing import regenerate\n\n\n"
        "def pytest_addoption(parser):\n"
        "    regenerate.add_options(parser)\n",
    )
    config = pytester.parseconfig(argument)
    assert config.getoption("--regenerate-golden") is golden
    assert config.getoption("--regenerate-b4b") is b4b


def test_options_register_once_per_parser() -> None:
    parser = pytest.Parser(_ispytest=True)
    regenerate.add_options(parser)
    regenerate.add_options(parser)
    options = parser.parse(["--regenerate-golden", "--regenerate-b4b"])
    assert vars(options) == {
        "regenerate_golden": True,
        "regenerate_b4b": True,
        "file_or_dir": [],
    }


def test_options_default_off_in_their_own_help_section() -> None:
    parser = pytest.Parser(_ispytest=True)
    regenerate.add_options(parser)
    assert vars(parser.parse([])) == {
        "regenerate_golden": False,
        "regenerate_b4b": False,
        "file_or_dir": [],
    }
    assert [option.names() for option in parser.getgroup("regenerate").options] == [
        ["--regenerate-golden"],
        ["--regenerate-b4b"],
    ]
    assert "\ngolden regeneration:\n" in parser.optparser.format_help()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
