"""Rotary Position Embeddings.

Ported from ~/projects/sic/code/model.py (RoPE, RoPEMixed).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import KW_ONLY, field
from typing import (
    TYPE_CHECKING,
    Literal,
    Protocol,
    Self,
    cast,
    override,
    runtime_checkable,
)

import math

from configgle import Fig, Makeable, Makes
from torch import Tensor, nn
from treekle import from_plain

import torch

from priml.math.basic import broadcast_sequences
from priml.model.init import fill_truncated_normal


if TYPE_CHECKING:
    from collections.abc import Mapping


@runtime_checkable
class FrequencyTable(Protocol):
    """Build one axis's inverse frequencies, and the mscale they imply.

    A slot rather than a flag, so the formula is a config a caller supplies.
    ``hf_inv_freq`` enumerated two implementations the library happened to
    know; a third -- or a YaRN wrapper over either -- had nowhere to live.

    ``base`` is NOT a parameter here: it is the geometric family's own knob,
    and a table built from a learned vector or a lookup has none. It lives on
    the tables that use it, so the width -- which every table needs, since it
    sets how many frequencies to return -- is all this asks for.
    """

    def __call__(self, *, channels: int, device: torch.device) -> tuple[Tensor, float]:
        """Return ``(inv_freq, mscale)`` for one axis."""
        ...


class FrequencySequence(Protocol):
    """Mutable indexed sequence of per-axis inverse frequencies.

    ``RoPE`` uses a list and ``RoPEMixed`` a ``nn.ParameterList``. The latter
    supports this surface but is not a ``MutableSequence``.
    """

    def __iter__(self) -> Iterator[Tensor]:
        """Iterate over the items."""
        ...

    def __getitem__(self, index: int, /) -> Tensor:
        """Get item by index."""
        ...

    def __setitem__(self, index: int, value: Tensor, /) -> None:
        """Set item at index."""
        ...

    def __len__(self) -> int:
        """Return the length."""
        ...


@runtime_checkable
class GeometricallySpacedFrequencies(FrequencyTable, Protocol):
    """A :class:`FrequencyTable` whose spacing is a power of some ``base``.

    Both library tables are one, and YaRN needs the distinction: its ramp is
    measured in rotations per token, which is only defined against a base.
    """

    base: float


class GeometricFrequencies:
    """``base ** linspace(0, -1 + 2/c, c//2)``, evaluated in float64.

    The same frequencies as :class:`HuggingFaceFrequencies` -- only more
    accurately computed. Evaluating the exponent in float64 before the power
    keeps bits the float32 spelling rounds away; the two agree to about 1e-7,
    which is a numerical improvement and not a different embedding. Prefer
    this for a fresh model; the default is HF's for checkpoint parity.
    """

    class Config(Fig["GeometricFrequencies"]):
        base: float = 10_000.0
        """Controls the longest wavelength: period ``2*pi*base^((c-2)/c)``."""

    def __init__(self, config: Config) -> None:
        self.base = _validated_base(config.base)

    def __call__(self, *, channels: int, device: torch.device) -> tuple[Tensor, float]:
        """Build the table; mscale is 1 because nothing is rescaled."""
        return (
            torch.linspace(
                0,
                math.log(self.base) * (-1 + 2 / channels),
                channels // 2,
                dtype=torch.float64,
                device=device,
            )
            .exp()
            .float()
        ), 1.0


class HuggingFaceFrequencies:
    """``1 / base ** (arange(0, c, 2) / c)``, matching HF transformers.

    The default, because every published checkpoint this library loads was
    trained under it. The same frequencies :class:`GeometricFrequencies`
    computes, at lower precision -- the division lands in float32 before the
    power -- so for a fresh model that one is strictly better.
    """

    class Config(Fig["HuggingFaceFrequencies"]):
        base: float = 10_000.0
        """Controls the longest wavelength; HF spells this ``rope_theta``."""

    def __init__(self, config: Config) -> None:
        self.base = _validated_base(config.base)

    def __call__(self, *, channels: int, device: torch.device) -> tuple[Tensor, float]:
        """Build the table; mscale is 1 because nothing is rescaled."""
        index = torch.arange(0, channels, 2, device=device).float()
        return 1.0 / (self.base ** (index / channels)), 1.0


def _validated_base(base: float) -> float:
    """Reject a base that builds an all-NaN or degenerate table."""
    if not math.isfinite(base) or base <= 1:
        raise ValueError(f"base must be finite and greater than 1; got {base}.")
    return base


class HostBuiltFrequencies:
    """Another table built on the host, then moved to the requested device.

    A reference that builds its table on the CPU and copies it to the GPU, as
    Hugging Face's ``from_pretrained`` does without a ``device_map``, is not
    matched by one built there: ``base ** x`` lands 1 ulp away on 2 of 64
    frequencies on an RTX 5090 and on 4 of 64 on an H200, and attention follows.
    """

    class Config(Fig["HostBuiltFrequencies"]):
        inner: Makeable[FrequencyTable] = field(
            default_factory=HuggingFaceFrequencies.Config,
        )
        """The table built."""

        device: str = "cpu"
        """Where it is built."""

    def __init__(self, config: Config) -> None:
        self.inner = config.inner.make()
        self.device = torch.device(config.device)

    def __call__(self, *, channels: int, device: torch.device) -> tuple[Tensor, float]:
        """Build ``inner`` on the host; return it on ``device`` with its mscale."""
        inv_freq, mscale = self.inner(channels=channels, device=self.device)
        return inv_freq.to(device), mscale


class InterleavedFrequencies:
    """The channels of another table that one axis of an interleaved rotary owns.

    Qwen3-VL gives each channel of one rotary to a single axis, time, height or width,
    in turn: ``THWTHW...TT``. An axis's table is the whole one with every other axis's
    channels zeroed, so the axes add up under ``RoPE``'s ``reduction_mode="sum"``. A
    token with one position on all axes rotates to the very bits of the plain rotary.

    References:
      https://arxiv.org/abs/2511.21631
        Bai et al. 2025. Qwen3-VL Technical Report.

    """

    class Config(Fig["InterleavedFrequencies"]):
        inner: Makeable[FrequencyTable] = field(
            default_factory=HuggingFaceFrequencies.Config,
        )
        """The whole table."""

        axis: int = 0
        """Which of ``sections`` this table is for."""

        sections: tuple[int, ...] = (24, 20, 20)
        """Channel pairs of each axis. The first axis keeps what the turns leave over."""

    def __init__(self, config: Config) -> None:
        self.inner = config.inner.make()
        self.axis = config.axis
        self.sections = config.sections

    def __call__(self, *, channels: int, device: torch.device) -> tuple[Tensor, float]:
        """Build ``inner``, then zero the channels of every other axis."""
        inv_freq, mscale = self.inner(channels=channels, device=device)
        if sum(self.sections) != len(inv_freq):
            raise ValueError(
                f"sections={self.sections} sum to {sum(self.sections)}, but the table "
                f"has {len(inv_freq)} channels.",
            )
        axes = len(self.sections)
        owner = torch.zeros_like(inv_freq)
        for axis, count in enumerate(self.sections):
            owner[axis : axes * count : axes] = axis
        return inv_freq * (owner == self.axis), mscale


class YarnScaling:
    """YaRN (Yet another RoPE extensioN) frequency scaling.

    Wraps another :class:`FrequencyTable` rather than replacing it, because
    that is what YaRN is: a rescaling of a table someone else built. So
    ``YarnScaling.Config(inner=HuggingFaceFrequencies.Config())`` is
    expressible, where the old ``hf_inv_freq`` flag plus a ``yarn`` field
    were two unrelated settings that happened to interact.

    NTK-aware frequency interpolation + log-scaled attention correction.
    Reference: Peng et al., 2023 (https://arxiv.org/abs/2309.00071).
    Convention matches HuggingFace ``rope_scaling={"type": "yarn", ...}`` on
    DeepSeek-V3 / Kimi-K2::

        {"factor": 32.0, "original_max_position_embeddings": 4096,
         "beta_fast": 1.0, "beta_slow": 1.0,
         "mscale": 1.0, "mscale_all_dim": 1.0}

    Given base frequencies ``theta_i = base ** (2 i / d)``, rotations per
    token at frequency i are ``L_orig / (2 pi theta_i)``. YaRN ramps between
    pure NTK interpolation (low freq, ``r <= beta_slow``) and pure
    extrapolation (high freq, ``r >= beta_fast``), dividing the inverse
    frequency by the scale factor on the interpolated side.
    """

    class Config(Fig["YarnScaling"]):
        factor: float = 1.0
        """Context-length extension factor (new_max / original_max)."""

        original_max_position_embeddings: int = 4_096
        """Pretraining context length used to define "base" positions."""

        beta_fast: float = 32.0
        """High-frequency cutoff (rotations/token) -- no interpolation above."""

        beta_slow: float = 1.0
        """Low-frequency cutoff -- full interpolation below."""

        mscale: float = 1.0
        """Attention-scale correction factor.

        cos/sin are scaled by ``m``, which for a zero ``mscale_all_dim`` is
        ``0.1 * log(factor) * mscale + 1`` and otherwise the ratio of that
        expression evaluated at each. Baking it into the tables is equivalent
        to multiplying ``softmax_scale`` by ``m**2``.
        """

        mscale_all_dim: float = 0.0
        """Second factor combined with ``mscale``. Kimi-K2 / DSV3 set both to 1."""

        inner: Makeable[FrequencyTable] = field(
            default_factory=HuggingFaceFrequencies.Config,
        )
        """Frequency table this rescales; matches ``RoPE.Config.frequencies``' default."""

        def softmax_scale(self, channels_head: int) -> float | None:
            """Return the DeepSeek attention scale correction, if configured."""
            if self.mscale_all_dim == 0:
                return None
            mscale = _yarn_mscale(self.factor, self.mscale_all_dim)
            return float(cast(float, channels_head**-0.5)) * mscale * mscale

        @classmethod
        def from_hf(cls, config: Mapping[str, object]) -> Self | None:
            """Parse a Hugging Face ``config.json``'s rotary scaling.

            Transformers 5 names the settings ``rope_parameters``; earlier
            releases, and checkpoints written by them, ``rope_scaling``.

            Args:
              config: The whole parsed Hugging Face configuration.

            Returns:
              yarn: The YaRN settings, or None when the rotary is unscaled.
                ``inner`` keeps its default; the caller sets the base table.

            Raises:
              ValueError: The two aliases disagree, or the scaling is not YaRN.
              ReadError: A field has the wrong type, or scaling parameters
                name no type.

            """
            current, legacy = (
                from_plain(config.get(key), dict[str, object], default=None)
                for key in ("rope_parameters", "rope_scaling")
            )
            if current is not None and legacy is not None and current != legacy:
                raise ValueError("rope_parameters and rope_scaling disagree.")
            scaling = current if current is not None else legacy
            if scaling is None:
                return None
            kind = scaling.get("rope_type", scaling.get("type"))
            # Untyped settings are HF's default rotary, unless they carry a
            # scale factor: that names a scaling without saying which one.
            if kind is None and "factor" not in scaling:
                return None
            kind = from_plain(kind, str)
            if kind == "default":
                return None
            if kind != "yarn":
                raise ValueError(
                    f"Unsupported rope_scaling type={kind!r}; only yarn is implemented.",
                )
            yarn = cls()
            yarn.factor = from_plain(scaling.get("factor"), float)
            yarn.original_max_position_embeddings = from_plain(
                scaling.get("original_max_position_embeddings", 4_096),
                int,
            )
            yarn.beta_fast = from_plain(scaling.get("beta_fast", 32.0), float)
            yarn.beta_slow = from_plain(scaling.get("beta_slow", 1.0), float)
            yarn.mscale = from_plain(scaling.get("mscale", 1.0), float)
            yarn.mscale_all_dim = from_plain(scaling.get("mscale_all_dim", 0.0), float)
            return yarn

    def __init__(self, config: Config) -> None:
        # NaN is checked separately because it fails EVERY comparison, so
        # ``value <= 0`` waves it through: measured, ``factor=nan`` built an
        # all-NaN frequency table and surfaced only as a dead run.
        for name, value in (
            ("factor", config.factor),
            (
                "original_max_position_embeddings",
                config.original_max_position_embeddings,
            ),
            ("beta_fast", config.beta_fast),
            ("beta_slow", config.beta_slow),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive; got {value}.")
        for name, value in (
            ("mscale", config.mscale),
            ("mscale_all_dim", config.mscale_all_dim),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite; got {value}.")
        if _yarn_mscale(config.factor, config.mscale_all_dim) == 0:
            raise ValueError(
                "mscale_all_dim produces a zero attention-scale denominator.",
            )
        self.factor = config.factor
        self.original_max_position_embeddings = config.original_max_position_embeddings
        self.beta_fast = config.beta_fast
        self.beta_slow = config.beta_slow
        self.mscale = config.mscale
        self.mscale_all_dim = config.mscale_all_dim
        inner = config.inner.make()
        # The ramp is defined in units of rotations per token, which is
        # ``log(max_position / (2 pi r)) / log(base)`` -- so YaRN needs the
        # base its inner table used, and a table built from anything else has
        # no ramp to place. Checked here rather than at the call, where the
        # failure would name a missing attribute instead of the wrapping.
        if not isinstance(inner, GeometricallySpacedFrequencies):
            raise TypeError(
                f"YarnScaling needs a base to place its ramp, and "
                f"{type(inner).__name__} has none.",
            )
        _validated_base(inner.base)
        self.inner = inner

    def __call__(self, *, channels: int, device: torch.device) -> tuple[Tensor, float]:
        """Build the inner table, then rescale it; see ``FrequencyTable``."""
        inv_freq, _ = self.inner(channels=channels, device=device)
        return _yarn_apply(inv_freq, self.inner.base, channels, self)


class RoPE(nn.Module):
    """N-dimensional Rotary Position Embedding with fixed frequencies.

    Number of axes inferred from ``dim``: scalar for 1D, iterable for N-D.
    Per-axis channel counts can be unequal (e.g. ``dim=[44, 42, 42]``
    allocates 44 frequencies to the first axis and 42 each to the other
    two). Each nonzero count must be even and >= 2; use 0 to skip an
    axis (e.g. ``dim=[128, 0]`` encodes only the first axis).

    Returns half-dim cos/sin (shape ``[..., S, 1, dim//2]``). Pair
    with ``RoPE.rotate`` which splits q/k, applies the 2D rotation, and
    recombines -- no replication needed. The ``interleave`` flag on
    ``RoPE.rotate`` selects the dimension pairing convention:
    GPT-NeoX / HuggingFace half-split (LLaMA, Mistral, Gemma, Qwen)
    vs RoFormer / Meta LLaMA interleave. See ``RoPE.rotate`` docstring
    for details.

    ``smallest_recommended_base(dim, max_positions)`` reference::

                  len      c=16    c=32    c=64   c=128   c=256
            ----------------------------------------------------
                   16       3       3       2       2       2
                   32       6       5       5       5       5
                   64      14      12      11      10      10
                  128      31      25      22      21      21
                  256      69      52      46      43      42
                  512     152     109      94      87      84
                1,024     337     229     192     177     169
                2,048     745     479     393     357     341
                4,096   1,645   1,004     803     722     686
                8,192   3,632   2,103   1,643   1,461   1,379
               16,384   8,021   4,405   3,361   2,954   2,774
               32,768  17,713   9,227   6,873   5,974   5,579
               65,536  39,114  19,328  14,058  12,080  11,218
              131,072  86,372  40,484  28,751  24,428  22,560

    Args:
      channels_head: Channel count. A scalar beside a per-axis
          ``frequencies`` list auto-splits: cat mode splits evenly (e.g. 128
          across 3 axes -> [44, 42, 42]), sum mode replicates (e.g. 64 across
          2 axes -> [64, 64]). A sequence allocates explicitly. Each nonzero
          value must be even and >= 2. Use 0 to skip an axis.
      frequencies: Frequency-table template, or one per axis. Each carries its own
          ``base`` where it has one; ``smallest_recommended_base`` computes
          one from a max position count.
      reduction_mode: "cat" (axial; default) or "sum" (RoPE-Mixed).

    """

    class Config(Fig["RoPE"], kw_only=False):
        channels_head: int | Sequence[int] = 64
        """Channel count per axis (scalar auto-splits across axes).

        A ``Sequence``, not an ``Iterable``: it is paired against
        ``frequencies`` by length, and a generator has none -- it was wrapped
        as a single scalar and failed downstream at ``int(<generator>)``.
        """

        _: KW_ONLY

        reduction_mode: Literal["cat", "sum"] = "cat"
        """How to combine axes: "cat" (axial) or "sum" (RoPE-Mixed)."""

        frequencies: Makeable[FrequencyTable] | list[Makeable[FrequencyTable]] = field(
            default_factory=HuggingFaceFrequencies.Config,
        )
        """Frequency-table template (broadcast per axis) or an explicit list.

        HF's formula by default, because every published checkpoint this
        library loads was trained under it, so the default is the one that
        needs no restating at each call site. Swap in
        :class:`GeometricFrequencies` for a fresh model -- it computes the
        same frequencies more accurately.

        ``base`` lives on the TABLE, not here: it is the geometric family's
        own knob, and a table built from a learned vector or a lookup has
        none, so a top-level field would assert a parameter the slot cannot
        promise. Per-axis bases are therefore per-axis tables::

            cfg = RoPE.Config([44, 42])
            cfg.frequencies = [
                HuggingFaceFrequencies.Config(base=10_000.0),
                HuggingFaceFrequencies.Config(base=100.0),
            ]
        """

        dtype: torch.dtype = torch.float32
        """Initial cos/sin factor dtype.

        Module dtype casts also change the factor dtype.
        Factors are rounded before rotation; ``RoPE.rotate`` upcasts the input
        to float32 for products and rounds the result back to the input dtype.
        Matching a reference therefore requires matching its factor precision.
        """

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.reduction_mode = config.reduction_mode
        tables = config.frequencies
        channels = _axis_channels(
            config.channels_head,
            tables=tables,
            reduction_mode=config.reduction_mode,
        )
        if isinstance(tables, list):
            if len(channels) != len(tables):
                raise ValueError(
                    f"channels_head names {len(channels)} axes but frequencies "
                    f"names {len(tables)}.",
                )
            self._frequencies = [table.make() for table in tables]
        else:
            # One template serves every axis, so it is copied per axis rather
            # than shared: a table holds its own state once made.
            self._frequencies = [tables.copy_tree().make() for _ in channels]
        self.channels_head = tuple(channels)
        if config.reduction_mode == "sum" and len({c for c in channels if c}) > 1:
            raise ValueError(f"Sum mode requires uniform dims, got {channels}.")
        if not config.dtype.is_floating_point:
            # The cos/sin factors are rounded to this width, so an integer one
            # quantizes every rotation to {-1, 0, 1}.
            raise ValueError(f"dtype must be floating point; got {config.dtype}.")
        if not any(self.channels_head):
            raise ValueError(
                f"At least one dim must be nonzero, got {self.channels_head}.",
            )
        self._build_inv_freqs(torch.device("cpu"))
        self._dtype = nn.Buffer(
            torch.empty(0, dtype=config.dtype),
            persistent=False,  # pragma: no mutate[truthiness] -- Module.register_buffer reads only the truth value of persistent outside a ScriptModule.
        )

    @property
    def dtype(self) -> torch.dtype:
        """Dtype."""
        return self._dtype.dtype

    @property
    def device(self) -> torch.device:
        """Device."""
        return self._dtype.device

    @override
    def forward(self, positions: Tensor, **kwargs: object) -> tuple[Tensor, Tensor]:
        """Encode positions to half-dim (cos, sin) embeddings.

        Args:
          positions: [..., num_axes].
          **kwargs: Open message bus ignored by this terminal layer.

        Returns:
          cos: [..., H, dim // 2].
          sin: [..., H, dim // 2].

        """
        del kwargs
        if positions.ndim == 1:
            positions = positions.unsqueeze(-1)
        pos = positions.to(dtype=torch.float32).split(1, dim=-1)
        parts = [
            p.unsqueeze(-1) * f.to(dtype=torch.float32, device=p.device)
            for p, f in zip(pos, self._inv_freqs, strict=True)
            if f.numel()
        ]
        if self.reduction_mode == "cat":
            emb = torch.cat(parts, dim=-1)
        elif self.reduction_mode == "sum":
            emb = cast(Tensor, sum(parts))
        else:
            raise ValueError(f"Unknown {self.reduction_mode=}.")
        cos = emb.cos() * self._mscale
        sin = emb.sin() * self._mscale
        return (
            cos.to(dtype=self.dtype, device=self.device),
            sin.to(dtype=self.dtype, device=self.device),
        )

    @classmethod
    def rotate(
        cls,
        q: Tensor,
        k: Tensor,
        cos: Tensor,
        sin: Tensor,
        interleave: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Apply rotary position embedding to query and key tensors.

        cos/sin are half-dim (D//2). Splits q/k into pairs, applies a 2D
        rotation, and recombines. No replication needed -- half the memory
        vs full-dim cos/sin approaches.

        The ``interleave`` flag selects the dimension pairing convention:

        - ``False`` (default): GPT-NeoX / HuggingFace half-split. Pairs
          dim i with dim i+D/2. This is the convention in all HuggingFace
          Transformers models (LLaMA, Mistral, Gemma, Qwen, etc.). Default
          because most pretrained checkpoints use HF.
        - ``True``: RoFormer / Meta LLaMA interleave. Pairs dim 2i with
          dim 2i+1 (consecutive). This matches the original paper's math
          and Meta's official LLaMA code.

        Both conventions are mathematically equivalent up to a permutation
        of embedding dimensions. HuggingFace applies a weight permutation
        during checkpoint conversion (``convert_llama_weights_to_hf.py``)
        to reconcile the two. For bit-for-bit reproduction, match the
        convention used during training.

        When q/k have more sequence positions than cos/sin (e.g. from
        padding), cos/sin are right-padded with identity values (cos=1,
        sin=0) so extra positions are unrotated.

        When cos/sin cover fewer channels than q/k (i.e.
        ``cos.shape[-1] * 2 < D``), only the first ``cos.shape[-1] * 2``
        channels are rotated; the remaining channels pass through unchanged.

        Args:
          q: [..., S, H, D].
          k: [..., S, H, D].
          cos: [..., S', H, D_rot//2] where H=1 (fixed) or num_heads
              (learnable). S' <= S; right-padded to S if smaller.
              D_rot <= D; when D_rot < D only the first D_rot channels
              are rotated.
          sin: Same shape as cos.
          interleave: Pairing convention (see above).

        Returns:
          q_embed: Rotated queries, same shape as q.
          k_embed: Rotated keys, same shape as k.

        """
        seq_dim = -3
        seq_len = q.shape[seq_dim]
        rope_len = cos.shape[seq_dim]
        # Not truncated to match: a longer table means the caller paired the
        # wrong positions with these tokens. Silent at seq_len == 1, where the
        # axis broadcasts to rope_len instead of raising.
        if rope_len > seq_len:
            raise ValueError(
                f"cos/sin cover {rope_len} positions but q/k have {seq_len}; "
                "slice the tables to the sequence before rotating.",
            )
        if rope_len < seq_len:
            pad_shape = list(cos.shape)
            pad_shape[seq_dim] = seq_len - rope_len
            cos = torch.cat(
                [cos, torch.ones(pad_shape, dtype=cos.dtype, device=cos.device)],
                dim=seq_dim,
            )
            sin = torch.cat(
                [sin, torch.zeros(pad_shape, dtype=sin.dtype, device=sin.device)],
                dim=seq_dim,
            )
        rot_dim = cos.shape[-1] * 2
        D = q.shape[-1]
        if rot_dim > min(D, k.shape[-1]):
            raise ValueError("cos/sin cover more channels than q/k.")
        if rot_dim < D:
            q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
            k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]
            q_rot = cls._rotate(q_rot, cos, sin, interleave)
            k_rot = cls._rotate(k_rot, cos, sin, interleave)
            return (
                torch.cat([q_rot, q_pass], dim=-1),
                torch.cat([k_rot, k_pass], dim=-1),
            )
        return (
            cls._rotate(q, cos, sin, interleave),
            cls._rotate(k, cos, sin, interleave),
        )

    @classmethod
    def smallest_recommended_base(
        cls,
        dim: int | Sequence[int],
        max_positions: int | Sequence[int],
    ) -> float | tuple[float, ...]:
        """Return the smallest reasonable base for given position range(s).

        The lowest frequency has period 2pi*base^((c-2)/c). Setting this
        >= max_positions gives::

          base = ((max_pos - 1) / (2pi))^(c / (c - 2))

        Args:
          dim: Per-axis channel count(s) (same as __init__). A skipped axis
              (0) yields 0.0, matching the base ``__init__`` ignores for it.
          max_positions: Max position count per axis. Scalar or iterable.
              Broadcast against dim.

        Returns:
          base: Float (1D) or tuple of floats (N-D).

        Raises:
          ValueError: If a nonzero ``dim`` is below 4, where the exponent
              ``c / (c - 2)`` has no finite value.

        """
        dims, maxpos = broadcast_sequences(dim, max_positions)
        bases: list[float] = []
        for index, c in enumerate(dims):
            m = maxpos[index]
            if c == 0:
                bases.append(0.0)
                continue
            # ``(m - 1)`` is the span being covered: at 1 it is zero (giving a
            # base of 0.0, which builds no table) and below 1 it is negative,
            # so the fractional exponent returns a complex number.
            if m <= 1:
                raise ValueError(f"max_positions must exceed 1; got {m}.")
            cls._validate_c(c)
            # Rejected here rather than in _validate_c: a 2-channel axis is a
            # legal RoPE axis, it just has no base worth recommending.
            if c == 2:
                raise ValueError(
                    f"Dim {c} has no recommended base: the lowest frequency's "
                    "period is independent of it. Use at least 4 channels, "
                    "or choose the base directly.",
                )
            bases.append(cast(float, ((m - 1) / (2 * math.pi)) ** (c / (c - 2))))
        return bases[0] if len(bases) == 1 else tuple(bases)

    # Never write strided lanes into ``empty_like`` memory: under ``torch.compile``
    # with ``inference_mode`` on CUDA that wedges the kernel. Never ``reshape`` the
    # input or ``stack``: torchao fp8 axiswise scaling cannot trace either.
    # ``test_rotate_matches_stack_reference_*`` pins the bits to the stack form.
    @classmethod
    def _rotate(cls, x: Tensor, cos: Tensor, sin: Tensor, interleave: bool) -> Tensor:
        """Apply 2D rotation to a single tensor using half-dim cos/sin."""
        dtype = x.dtype
        x = x.float()
        if interleave:
            x0 = x[..., 0::2]
            x1 = x[..., 1::2]
            out = torch.zeros_like(x)
            out[..., 0::2] = x0 * cos - x1 * sin
            out[..., 1::2] = x1 * cos + x0 * sin
        else:
            half = x.shape[-1] // 2
            x0 = x[..., :half]
            x1 = x[..., half:]
            out = torch.cat([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-1)
        return out.to(dtype)

    @override
    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        super()._apply(fn, recurse)
        self._build_inv_freqs(self._dtype.device)
        return self

    # Rebuilt on a move rather than copied there: ``base ** x`` is a transcendental
    # whose last bit differs between CPU and CUDA (measured, 4 of 64 frequencies at
    # head_dim 128), so a reference that constructs its table on the accelerator cannot
    # be matched by moving a CPU-built one.
    def _build_inv_freqs(self, device: torch.device) -> None:
        """Build the inverse frequencies on ``device``."""
        self._inv_freqs: FrequencySequence = [
            torch.empty(0, device=device) for _ in self.channels_head
        ]
        mscales: set[float] = set()
        for i, c in enumerate(self.channels_head):
            if c == 0:
                continue
            self._validate_c(c)
            inv_freq, mscale = self._frequencies[i](channels=c, device=device)
            mscales.add(mscale)
            self._inv_freqs[i] = inv_freq.unsqueeze(-2)
        # ONE scalar multiplies the whole concatenated embedding, so it cannot
        # represent a per-axis correction. Assigning inside the loop let the
        # last axis win, which silently dropped a first-axis YaRN scaling and
        # trained at the wrong attention temperature with no error.
        if len(mscales) > 1:
            raise ValueError(
                f"frequency tables disagree on mscale ({sorted(mscales)}); one "
                "scalar scales every axis, so they must agree.",
            )
        self._mscale = next(iter(mscales))

    @classmethod
    def _validate_c(cls, c: int) -> None:
        """Validate a single per-axis channel count."""
        if c < 2:
            raise ValueError(f"Dim {c} must be at least 2.")
        if c % 2 == 1:
            raise ValueError(f"Dim {c} must be even.")


def _axis_channels(
    channels_head: int | Sequence[int],
    *,
    tables: Makeable[FrequencyTable] | list[Makeable[FrequencyTable]],
    reduction_mode: Literal["cat", "sum"],
) -> list[int]:
    """Resolve the per-axis channel widths a config describes."""
    c = channels_head
    channels = [int(v) for v in c] if isinstance(c, Sequence) else [c]  # pyrefly: ignore[unnecessary-type-conversion] -- The stub's type hides the runtime value (numpy/torch scalar or non-str key); the conversion is load-bearing.
    if isinstance(tables, list):
        if reduction_mode == "cat" and isinstance(c, int):
            channels = _split_dim(c, len(tables))
        if len(channels) == 1 and tables:
            channels = channels * len(tables)
    return channels


def _split_dim(total: int, naxes: int) -> list[int]:
    """Split total channels across axes, each even, front-loaded."""
    if total % 2:
        raise ValueError(f"Total dim={total} must be even.")
    if total < 2 * naxes:
        raise ValueError(
            f"Cannot split dim={total} across {naxes} axes (need at least {2 * naxes}).",
        )
    per = (total // (2 * naxes)) * 2
    remainder = total - per * naxes
    dims = [per] * naxes
    for i in range(remainder // 2):
        dims[i] += 2
    return dims


def rotate_activation_dtype(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
) -> tuple[Tensor, Tensor]:
    """Rotate q and k half-split, rounding every product in the activation dtype.

    The slot form of ``Attention.Config.rotate``. Unlike :meth:`RoPE.rotate`,
    which accumulates in float32 and rounds once, this evaluates
    ``x * cos + turn(x) * sin`` at the dtype the inputs arrive in, as a fused
    half-precision kernel does, so its last bits differ from the upcast form.

    Args:
      q: ``[..., S, num_heads, channels_head]`` queries.
      k: ``[..., S, num_heads_kv, channels_head]`` keys.
      cos: Half-width cosine factors ``[..., S, 1, rotated // 2]``, in the
        activation dtype.
      sin: Sine factors, same shape as ``cos``.

    Returns:
      q_embed: Queries with their first ``rotated`` channels rotated.
      k_embed: Keys, likewise.

    Raises:
      ValueError: The factors cover more channels than a head has.

    """
    return rotated_head_major(q, cos=cos, sin=sin), rotated_head_major(
        k,
        cos=cos,
        sin=sin,
    )


# Head-major layout preserves the upstream q/k norm weight-gradient reduction order.
def rotated_head_major(x: Tensor, *, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate one ``[..., S, heads, channels]`` tensor as :func:`rotate_activation_dtype` does.

    Args:
      x: Heads to rotate.
      cos: Half-width cosine factors ``[..., S, 1, rotated // 2]``, in ``x``'s dtype.
      sin: Sine factors, same shape as ``cos``.

    Returns:
      rotated: ``x`` with its first ``rotated`` channels turned, in its dtype.

    Raises:
      ValueError: The factors cover more channels than a head has.

    """
    x = x.movedim(-3, -2)
    cos, sin = cos.movedim(-3, -2), sin.movedim(-3, -2)
    cos, sin = torch.cat((cos, cos), dim=-1), torch.cat((sin, sin), dim=-1)
    width = cos.shape[-1]
    if width > x.shape[-1]:
        raise ValueError(
            f"Rotary width {width} exceeds attention head width {x.shape[-1]}.",
        )
    rotated, passthrough = x[..., :width], x[..., width:]
    first, second = rotated.chunk(2, dim=-1)
    rotated = rotated * cos + torch.cat((-second, first), dim=-1) * sin
    return torch.cat((rotated, passthrough), dim=-1).movedim(-3, -2)


def rotate_conjugate(x: Tensor, *, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate ``x``'s channel pairs by ``-theta``, at the input's own precision.

    Two deliberate differences from :meth:`RoPE.rotate`, both numerics rather
    than taste:

    * **Direction.** ``RoPE.rotate`` is HuggingFace's ``+theta``; this is its
      conjugate, with the sine entering the second half negated. The two are
      the same model under a channel permutation and DIFFERENT tensors, so a
      port has to pick the one its weights were trained under.
    * **Precision.** ``RoPE.rotate`` upcasts to float32, accumulates there, and
      rounds once. This accumulates at whatever width the factors and the input
      arrive in -- half, under autocast -- which is what a fused kernel does,
      and differs from the upcast form in the last bits.

    Args:
      x: ``[..., S, num_heads, channels_head]`` queries or keys.
      cos: Cosine factors, broadcastable over ``x``'s first half.
      sin: Sine factors, same shape as ``cos``.

    Returns:
      rotated: ``x`` with each ``(i, i + half)`` channel pair rotated.

    """
    half = x.shape[-1] // 2
    first, second = x[..., :half], x[..., half:]
    return torch.cat(
        [first * cos + second * sin, first * (-sin) + second * cos],
        dim=-1,
    )


class RoPEMixed(RoPE):
    """N-dimensional RoPE with per-head frequencies.

    Extends ``RoPE`` with per-head frequency scaling via random directions on
    the N-sphere.

    When ``reduction_mode="cat"`` (default), per-axis channels stay separate
    (learned axial RoPE). When ``reduction_mode="sum"``, all axes share
    channels (summed) -- this and ``learnable=True`` is RoPE-Mixed from [Heo et
    al., ECCV 2024](https://arxiv.org/abs/2403.13298).

    Returns half-dim cos/sin (shape ``[..., S, H, dim//2]``). Pair with
    ``RoPE.rotate``.

    Args:
      channels_head: Channel count per axis (same semantics as ``RoPE``).
      num_heads: Attention-head count.
      frequencies: Frequency-table template(s), as in ``RoPE``.
      reduction_mode: "cat" (axial; default) or "sum" (RoPE-Mixed).
      learnable: If True, frequencies are learnable. Default False.

    """

    class Config(Makes["RoPEMixed"], RoPE.Config):
        _: KW_ONLY

        num_heads: int = 1
        """Attention-head count for per-head frequency scaling."""

        learnable: bool = False
        """Whether per-head frequencies are learnable parameters."""

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        if config.num_heads < 1:
            # Zero skipped the per-head broadcast entirely, leaving a table of
            # the base shape -- a one-head model that claimed to have none.
            raise ValueError(f"num_heads must be positive; got {config.num_heads}.")
        self.num_heads = config.num_heads
        self.learnable = config.learnable
        # Capture the base (deterministic) per-axis frequencies; reset_parameters
        # is the sole source of the per-head scaling, so it can rebuild the
        # learnable _inv_freqs from these without re-deriving them. The empty
        # parameters take the shape and promoted dtype of that per-head scaling.
        self._base_names = tuple(
            f"_base_inv_freq_{i}" for i in range(len(self._inv_freqs))
        )
        # ``RoPE`` builds its table on the CPU whatever the default device; these
        # are this module's state, so they live on its device.
        for i, frequency in enumerate(self._inv_freqs):
            self.register_buffer(
                self._base_names[i],
                frequency.detach().to(self.device, copy=True),
                persistent=False,  # pragma: no mutate[truthiness] -- Module.register_buffer reads only the truth value of persistent outside a ScriptModule.
            )
        self._inv_freqs = nn.ParameterList(
            nn.Parameter(
                torch.empty(
                    self.num_heads,
                    f.shape[1],
                    dtype=torch.promote_types(f.dtype, torch.get_default_dtype()),
                ),
                requires_grad=self.learnable,
            )
            if f.numel()
            else nn.Parameter(requires_grad=False)
            for f in self._base_inv_freqs
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        # Sole source of the per-head frequency init: draw fresh random
        # directions on the N-sphere and scale the base frequencies by them.
        for i, channels in enumerate(self.channels_head):
            if channels:
                frequency, _ = self._frequencies[i](
                    channels=channels,
                    device=self.device,
                )
                self.get_buffer(self._base_names[i]).copy_(frequency.unsqueeze(-2))
        directions = None
        active_count = sum(1 for f in self._base_inv_freqs if f.numel())
        if self.num_heads > 1:
            directions = nn.functional.normalize(
                fill_truncated_normal(
                    torch.empty(active_count, self.num_heads, 1, device=self.device),
                ),
                dim=0,
            )
        with torch.no_grad():
            j = 0
            for i, base in enumerate(self._base_inv_freqs):
                if base.numel():
                    scaled = base * directions[j] if directions is not None else base
                    self._inv_freqs[i].copy_(scaled)
                    j += 1

    # Reaches past ``RoPE._apply`` to the grandparent deliberately. The parent rebuilds
    # ``_inv_freqs`` from the frequency tables, which is right when they are a
    # deterministic function of the config and wrong here, where they are per-head
    # PARAMETERS an optimizer may have trained. It does not merely overwrite them
    # either: the rebuild assigns a plain ``list`` where this class holds an
    # ``nn.ParameterList``, which torch rejects outright (measured: ``TypeError: cannot
    # assign 'list' as child module '_inv_freqs'``), so ``super()`` here breaks every
    # ``.to(device)``.
    @override
    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        """Move the module, carrying the LEARNED frequencies across."""
        # Fixed frequencies are the config's float32 table, as in ``RoPE``; a
        # module dtype cast must not round them. Learned ones follow the cast.
        fixed: list[Tensor] = (
            [] if self.learnable else [f.detach().clone() for f in self._inv_freqs]
        )
        super(RoPE, self)._apply(fn, recurse)
        for frequency, kept in zip(self._inv_freqs, fixed, strict=False):
            frequency.data = (
                torch.empty_like(kept, device=frequency.device)
                if kept.is_meta
                else kept.to(device=frequency.device)
            )
        return self

    @property
    def _base_inv_freqs(self) -> list[Tensor]:
        return [self.get_buffer(name) for name in self._base_names]


def _yarn_mscale(scale: float, mscale: float) -> float:
    """YaRN attention scale: m = 0.1 * ln(factor) * mscale + 1 (for factor > 1)."""
    return 0.1 * math.log(max(scale, 1.0)) * mscale + 1.0


def _yarn_correction_dim(
    num_rot: float,
    dim: int,
    base: float,
    max_position: int,
) -> float:
    """Channel index whose frequency completes ``num_rot`` rotations."""
    return dim * math.log(max_position / (num_rot * 2 * math.pi)) / (2 * math.log(base))


def _yarn_correction_range(
    low_rot: float,
    high_rot: float,
    dim: int,
    base: float,
    max_position: int,
) -> tuple[float, float]:
    """Return the per-channel indices marking the YaRN ramp region."""
    low = math.floor(_yarn_correction_dim(low_rot, dim, base, max_position))
    high = math.ceil(_yarn_correction_dim(high_rot, dim, base, max_position))
    return max(low, 0), min(high, dim - 1)


# Matches HF's DeepSeek-V3 convention. Low-rotation (low-frequency, high index) channels
# get linear interpolation (``inv_freq / factor``); high-rotation (high-frequency, low
# index) channels stay on their original base (extrapolation). A linear ramp on channel
# indices between ``low`` and ``high`` blends the two.
def _yarn_apply(
    inv_freq: Tensor,
    base: float,
    dim: int,
    yarn: YarnScaling,
) -> tuple[Tensor, float]:
    """Apply YaRN frequency scaling and return (scaled_inv_freq, mscale)."""
    low_idx, high_idx = _yarn_correction_range(
        yarn.beta_fast,
        yarn.beta_slow,
        dim,
        base,
        yarn.original_max_position_embeddings,
    )
    low_f = float(low_idx)
    high_f = float(high_idx)
    if high_f == low_f:
        # beta_fast == beta_slow collapses the ramp to a step function.
        high_f = low_f + 1e-3
    ramp = torch.arange(inv_freq.shape[0], dtype=torch.float32, device=inv_freq.device)
    ramp = ((ramp - low_f) / (high_f - low_f)).clamp(0.0, 1.0)
    inv_freq_mask = 1.0 - ramp
    inv_freq_interp = inv_freq / yarn.factor
    inv_freq_yarn = inv_freq * inv_freq_mask + inv_freq_interp * (1.0 - inv_freq_mask)
    if yarn.mscale_all_dim != 0:
        m = _yarn_mscale(yarn.factor, yarn.mscale) / _yarn_mscale(
            yarn.factor,
            yarn.mscale_all_dim,
        )
    else:
        m = _yarn_mscale(yarn.factor, yarn.mscale)
    return inv_freq_yarn, m
