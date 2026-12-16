"""Tests for attribute-passthrough mixins."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast, override

from torch import nn

import pytest
import torch

from priml.model.passthrough import (
    PassthroughAttribute,
    ReadPassthroughMixin,
    ReadWritePassthroughMixin,
    attribute_target,
)
from priml.testing.bfb import assert_bfb_against_golden
from priml.testing.golden import assert_text_golden


_CWD: Final[Path] = Path(__file__).resolve().parent


@dataclass(kw_only=True, slots=True)
class _Target:
    value: int = 1


class _ReadOnly(ReadPassthroughMixin, passthrough="inner"):
    own: int

    def __init__(self) -> None:
        self.inner = _Target()
        self.own = 0


class _DescribedReadOnly(ReadPassthroughMixin, passthrough="inner"):
    value: PassthroughAttribute[int] = PassthroughAttribute[int]()

    def __init__(self) -> None:
        self.inner = _Target(value=7)


class _InheritedPassthrough(_ReadOnly):
    pass


class _ParentTarget:
    def __getattr__(self, name: str) -> object:
        if name == "inner":
            return _Target(value=8)
        raise AttributeError(name)


class _ParentResolved(ReadPassthroughMixin, _ParentTarget, passthrough="inner"):
    pass


class _ReadWrite(ReadWritePassthroughMixin, passthrough="inner"):
    def __init__(self) -> None:
        self.inner = _Target()


class _TargetModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2))
        self.factor = 1.0

    @override
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return input * self.weight


class _ReadModule(ReadPassthroughMixin, nn.Module, passthrough="inner"):
    def __init__(self) -> None:
        super().__init__()
        self.inner = _TargetModule()

    @override
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return input * cast(torch.Tensor, self.weight)


class _ReadWriteModule(ReadWritePassthroughMixin, nn.Module, passthrough="inner"):
    def __init__(self) -> None:
        super().__init__()
        self.inner = _TargetModule()
        self.factor = 3.0

    @override
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.inner(input) * self.factor


class _PassthroughModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.read = _ReadModule()
        self.read_write = _ReadWriteModule()

    @override
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return torch.cat((self.read(input), self.read_write(input)))


def test_passthrough_text(regenerate_golden: bool) -> None:
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="passthrough",
        rendered=str(_PassthroughModule()),
    )


def test_passthrough_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="passthrough",
        build_module=_PassthroughModule,
        build_input=lambda: torch.tensor([1.0, -2.0]),
        seed=0,
    )


def test_read_passthrough_delegates_missing_attributes() -> None:
    wrapper = _ReadOnly()

    assert wrapper.value == 1
    wrapper.own = 2
    assert wrapper.own == 2
    missing = "missing"
    with pytest.raises(AttributeError) as error:
        getattr(wrapper, missing)
    assert str(error.value) == "_ReadOnly has no attribute 'missing'."


def test_passthrough_descriptor_reads_target_and_keeps_class_access() -> None:
    descriptor = _DescribedReadOnly.value
    assert descriptor.name == "value"
    assert _DescribedReadOnly().value == 7


def test_passthrough_descriptor_stores_the_assigned_name() -> None:
    descriptor = PassthroughAttribute[int]()
    descriptor.__set_name__(object, "selected")
    assert descriptor.name == "selected"


def test_passthrough_setting_can_be_inherited() -> None:
    class ExplicitPassthrough(ReadPassthroughMixin, passthrough="inner"):
        pass

    assert ExplicitPassthrough._passthrough == "inner"
    assert _ReadOnly._passthrough == "inner"
    assert _InheritedPassthrough._passthrough == "inner"
    assert _InheritedPassthrough().value == 1


def test_passthrough_target_uses_parent_getattr() -> None:
    assert _ParentResolved().value == 8


def test_missing_passthrough_target_preserves_requested_attribute_error() -> None:
    wrapper = _ReadOnly()
    with pytest.raises(AttributeError, match="missing"):
        wrapper._passthrough_target("missing")


def test_read_write_passthrough_delegates_existing_attributes() -> None:
    wrapper = _ReadWrite()

    wrapper.value = 3

    assert wrapper.inner.value == 3
    with pytest.raises(AttributeError, match="typo"):
        wrapper.typo = 4


def test_read_write_passthrough_rejects_public_writes_before_target_exists() -> None:
    wrapper = _ReadWrite.__new__(_ReadWrite)

    with pytest.raises(AttributeError) as error:
        wrapper.value = 3

    assert str(error.value) == (
        "_ReadWrite passthrough targets have no attribute 'value'."
    )
    wrapper.inner = _Target()
    wrapper.value = 5
    assert wrapper.inner.value == 5


def test_attribute_target_keeps_private_and_read_only_attributes_local() -> None:
    writable = _ReadWrite()
    read_only = _ReadOnly()

    assert attribute_target(writable, "_passthrough") is writable
    assert attribute_target(read_only, "value") is read_only


def test_attribute_target_resolves_nested_writes_and_preserves_backing_fields() -> None:
    class NestedWrapper(ReadWritePassthroughMixin, passthrough="inner"):
        def __init__(self) -> None:
            self.inner = _ReadWrite()

    outer = NestedWrapper()

    assert attribute_target(outer, "value") is outer.inner.inner
    assert attribute_target(outer, "inner") is outer


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
