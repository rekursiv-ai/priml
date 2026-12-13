"""Variable tracking (RULER's ``vt``): name every variable bound to one value.

A port of NVIDIA/RULER ``scripts/data/synthetic/variable_tracking.py`` at
commit db43f92ff634bbce1c33d1fb15858aec4bba509a (Apache-2.0,
https://github.com/NVIDIA/RULER), with the noise haystack its benchmark uses;
the essay haystack (``--type_haystack essay``) is not ported, as no RULER
task uses it. ``scripts/ruler_parity.py`` proves every sample equal to theirs.

A chain ``VAR A = 12345``, ``VAR B = VAR A``, ... is scattered through repeated
noise lines; the answer is every variable in the first chain. Each sample is
preceded by a one-shot example, generated first at 500 tokens with 3-letter
names and the value 12345, then re-drawn per sample (``randomize_icl``).

Randomness is theirs, draw for draw: one ``random.stream(seed)`` and one
``numpy.random.RandomState(seed)`` (their ``random.seed`` and
``np.random.seed``) serve the example and then every sample, in their order.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Final

import string

from configgle import Fig

import numpy as np

from priml.baselines.ruler.generation import (
    Sample,
    TokenCounter,
    first_fitting,
    largest_fitting,
    measured,
    split_answer_prefix,
    stream,
)
from priml.baselines.ruler.metrics import Metric, string_match_all


if TYPE_CHECKING:
    from collections.abc import Callable
    from random import Random


NOISE: Final = (
    "The grass is green. The sky is blue. The sun is yellow. Here we go. There "
    "and back again."
)
"""One noise line."""


class VariableTracking:
    """One variable-tracking task: chain count and hops."""

    class Config(Fig["VariableTracking"]):
        """Their ``variable_tracking.py`` arguments and ``TASKS['variable_tracking']``."""

        num_chains: int = 1
        """Chains hidden (``--num_chains``)."""

        num_hops: int = 4
        """Bindings after the first in each chain (``--num_hops``)."""

        template: str = (
            "Memorize and track the chain(s) of variable assignment hidden in "
            "the following text.\n\n{context}\nQuestion: Find all variables that "
            "are assigned the value {query} in the text above."
        )
        """Task prompt, inserted into the model's chat template (``template``)."""

        answer_prefix: str = (
            " Answer: According to the chain(s) of variable assignment in the "
            "text above, {num_v} variables are assigned the value {query}, they "
            "are: "
        )
        """Text after the prompt that starts the answer (``answer_prefix``)."""

        tokens_to_generate: int = 30
        """Tokens reserved for the answer (``tokens_to_generate``)."""

        metric: Metric = string_match_all
        """How predictions are scored (their eval ``metric_fn``)."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.metric = config.metric

    def generate(
        self,
        *,
        tokens: TokenCounter,
        model_template: str,
        max_seq_length: int,
        num_samples: int,
        seed: int,
    ) -> list[Sample]:
        """Generate the one-shot example, then the samples, as their ``main`` does.

        Args:
          tokens: The model's token counter.
          model_template: The chat template, with a ``{task_template}`` field.
          max_seq_length: Token budget of input plus generated answer.
          num_samples: Samples generated.
          seed: Seed of every random stream.

        Returns:
          samples: In order, indexed from 0.

        """
        c = self.config
        streams = _Streams(stream(seed), np.random.RandomState(seed))
        template = model_template.format(task_template=c.template) + c.answer_prefix
        example = self._example(tokens, streams)
        shot = example[0] + " " + " ".join(example[1]) + "\n"
        shot_tokens = tokens.count(shot)
        incremental = 5 if max_seq_length < 4096 else 10
        render = partial(self._input_output, streams=streams, template=template)
        tokens_per_noise = tokens.count(render(incremental)[0]) / incremental
        best = largest_fitting(
            lambda size: (
                tokens.count(render(size)[0]) + shot_tokens + c.tokens_to_generate
            ),
            lower=incremental,
            upper=max(int((max_seq_length / tokens_per_noise) * 3), incremental * 2),
            budget=max_seq_length,
        )
        samples: list[Sample] = []
        for index in range(num_samples):
            (text, answer), length = first_fitting(
                partial(self._with_shot, render, tokens, streams, shot),
                size=incremental if best is None else best,
                incremental=incremental,
                budget=max_seq_length,
            )
            prompt, prefix = split_answer_prefix(text, c.answer_prefix)
            samples.append(
                {
                    "index": index,
                    "input": prompt,
                    "outputs": answer,
                    "length": length,
                    "length_w_model_temp": length,
                    "answer_prefix": prefix,
                },
            )
        return samples

    def _example(
        self,
        tokens: TokenCounter,
        streams: _Streams,
    ) -> tuple[str, list[str]]:
        """Generate the one-shot example: 500 tokens, nothing reserved, no template."""
        c = self.config
        render = partial(
            self._input_output,
            streams=streams,
            template=c.template + c.answer_prefix,
            icl=True,
        )
        tokens_per_noise = tokens.count(render(5)[0]) / 5
        best = largest_fitting(
            lambda size: tokens.count(render(size)[0]),
            lower=5,
            upper=max(int((500 / tokens_per_noise) * 3), 10),
            budget=500,
        )
        return first_fitting(
            partial(measured, render, tokens, 0),
            size=5 if best is None else best,
            incremental=5,
            budget=500,
        )[0]

    def _with_shot(
        self,
        render: Callable[[int], tuple[str, list[str]]],
        tokens: TokenCounter,
        streams: _Streams,
        shot: str,
        size: int,
    ) -> tuple[tuple[str, list[str]], int]:
        """Render a sample with a re-drawn example before the task prompt."""
        text, answer = render(size)
        cutoff = text.index(self.config.template[:20])
        text = text[:cutoff] + self._randomized(shot, streams) + "\n" + text[cutoff:]
        return (text, answer), tokens.count(text) + self.config.tokens_to_generate

    def _randomized(self, shot: str, streams: _Streams) -> str:
        """Re-draw the example's names and value (``randomize_icl``)."""
        for item in shot.strip().split()[-self.config.num_hops - 1 :]:
            new = "".join(streams.rng.choices(string.ascii_uppercase, k=len(item)))
            shot = shot.replace(item, new)
        return shot.replace("12345", str(streams.nprng.randint(10_000, 99_999)))

    def _input_output(
        self,
        size: int,
        *,
        streams: _Streams,
        template: str,
        icl: bool = False,
    ) -> tuple[str, list[str]]:
        """Render one prompt and its answer (``generate_input_output``)."""
        c = self.config
        names, chains = self._chains(streams, icl=icl)
        value = chains[0][0].split("=")[-1].strip()
        lines = [NOISE] * size
        for chain in chains:
            positions = sorted(streams.rng.sample(range(len(lines)), len(chain)))
            for j, position in enumerate(positions):
                lines.insert(position + j, chain[j])
        text = template.format(
            context="\n".join(lines),
            query=value,
            num_v=c.num_hops + 1,
        )
        return text, names[0]

    def _chains(
        self,
        streams: _Streams,
        *,
        icl: bool,
    ) -> tuple[list[list[str]], list[list[str]]]:
        """Draw names and chains (``generate_chains``)."""
        c = self.config
        k = 3 if icl else 5
        hops = min(10, c.num_hops) if icl else c.num_hops
        wanted = (hops + 1) * c.num_chains
        names: list[str] = [
            "".join(streams.rng.choices(string.ascii_uppercase, k=k))
            for _ in range(wanted)
        ]
        while len(set(names)) < wanted:
            names.append("".join(streams.rng.choices(string.ascii_uppercase, k=k)))
        groups: list[list[str]] = []
        chains: list[list[str]] = []
        for i in range(0, len(names), hops + 1):
            group = names[i : i + hops + 1]
            groups.append(group)
            start = "12345" if icl else str(streams.nprng.randint(10_000, 99_999))
            chain = [f"VAR {group[0]} = {start}"]
            chain += [f"VAR {group[j + 1]} = VAR {group[j]} " for j in range(hops)]
            chains.append(chain)
        return groups, chains


class _Streams:
    """Their two global generators: Python's and NumPy's legacy one."""

    def __init__(self, rng: Random, nprng: np.random.RandomState) -> None:
        self.rng = rng
        self.nprng = nprng
