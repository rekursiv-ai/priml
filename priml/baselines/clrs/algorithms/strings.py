"""Naive and Knuth-Morris-Pratt string matching, probed.

A port of google-deepmind/clrs ``clrs/_src/algorithms/strings.py`` at commit
67148904783a33e10183ec84de908c706031524f (Apache-2.0,
https://github.com/google-deepmind/clrs): the same steps, the same snapshot
at each, in the same order. Nodes are the text's characters, then the
pattern's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np

from priml.baselines.clrs.probing import (
    Probes,
    array_cat,
    mask_one,
    strings_id,
    strings_pi,
    strings_pos,
    strings_pred,
)
from priml.baselines.clrs.specs import SPECS, Stage


if TYPE_CHECKING:
    from priml.baselines.clrs.probing import Floats, Ints


ALPHABET_SIZE: Final = 4
"""Characters a string is drawn from (``_ALPHABET_SIZE``)."""


def naive_string_matcher(text: Ints, pattern: Ints) -> Probes:
    """Naive string matching.

    Args:
      text: The haystack's characters.
      pattern: The needle's.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["naive_string_matcher"])
    t_pos = np.arange(text.shape[0])
    p_pos = np.arange(pattern.shape[0])
    nodes = text.shape[0] + pattern.shape[0]
    probes.push(Stage.INPUT, _string_inputs(text, pattern))
    s = 0
    while s <= text.shape[0] - pattern.shape[0]:
        i = s
        j = 0
        _naive_probe(probes, (t_pos, p_pos), (s, i, text.shape[0]), nodes)
        while True:
            if text[i] != pattern[j]:
                break
            if j == pattern.shape[0] - 1:
                probes.push(Stage.OUTPUT, {"match": mask_one(s, nodes)})
                probes.finalize()
                return probes
            i += 1
            j += 1
            _naive_probe(probes, (t_pos, p_pos), (s, i, text.shape[0] + j), nodes)
        s += 1
    # The reference returns these probes unfinalized: a no-match never reaches
    # ``split_stages``, which refuses them, because the sampler embeds the needle.
    probes.push(Stage.OUTPUT, {"match": mask_one(text.shape[0], nodes)})
    return probes


def kmp_matcher(text: Ints, pattern: Ints) -> Probes:
    """Knuth-Morris-Pratt string matching (Knuth et al., 1977).

    Args:
      text: The haystack's characters.
      pattern: The needle's.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["kmp_matcher"])
    t_len, p_len = text.shape[0], pattern.shape[0]
    poses = (np.arange(t_len), np.arange(p_len))
    probes.push(Stage.INPUT, _string_inputs(text, pattern))
    pi = np.arange(p_len)
    is_reset = np.zeros(p_len)
    k = 0
    k_reset = 1
    is_reset[0] = 1
    delta = 1 if p_len > 1 else 0
    state = _KmpState(poses, pi, is_reset)
    state.push(probes, (t_len, k_reset, t_len + delta, 1, 0, 0, 0))
    for q in range(1, p_len):
        while k_reset == 0 and pattern[k + 1] != pattern[q]:
            if is_reset[k] == 1:
                k_reset = 1
                k = 0
            else:
                k = pi.item(k)
            state.push(probes, (t_len + k, k_reset, t_len + q, 1, 0, 0, 0))
        if k_reset == 1:
            k_reset = 0
            k = -1
        if pattern[k + 1] == pattern[q]:
            k += 1
        if k == -1:
            k = 0
            k_reset = 1
            is_reset[q] = 1
        pi[q] = k
        state.push(probes, (t_len + k, k_reset, t_len + q, 1, 0, 0, 0))
    q = 0
    q_reset = 1
    s = 0
    for i in range(t_len):
        if i >= p_len:
            s += 1
        state.push(probes, (t_len + k, k_reset, t_len + q, q_reset, s, i, 1))
        while q_reset == 0 and pattern[q + 1] != text[i]:
            if is_reset[q] == 1:
                q = 0
                q_reset = 1
            else:
                q = pi.item(q)
            state.push(probes, (t_len + k, k_reset, t_len + q, q_reset, s, i, 1))
        if q_reset == 1:
            q = -1
            q_reset = 0
        if pattern[q + 1] == text[i]:
            if q == p_len - 2:
                probes.push(Stage.OUTPUT, {"match": mask_one(s, t_len + p_len)})
                probes.finalize()
                return probes
            q += 1
        if q == -1:
            q_reset = 1
            q = 0
    probes.push(Stage.OUTPUT, {"match": mask_one(t_len, t_len + p_len)})
    probes.finalize()
    return probes


class _KmpState:
    """The arrays a ``kmp_matcher`` snapshot copies: positions, ``pi``, ``is_reset``."""

    def __init__(self, poses: tuple[Ints, Ints], pi: Ints, is_reset: Floats) -> None:
        self.poses = poses
        self.pi = pi
        self.is_reset = is_reset

    def push(self, probes: Probes, at: tuple[int, ...]) -> None:
        """Push one snapshot.

        Args:
          probes: The run's probes.
          at: ``(k, k_reset, q, q_reset, s, i, phase)``.

        """
        t_pos, p_pos = self.poses
        k, k_reset, q, q_reset, s, i, phase = at
        nodes = t_pos.shape[0] + p_pos.shape[0]
        probes.push(
            Stage.HINT,
            {
                "pred_h": strings_pred(t_pos, p_pos),
                "pi": strings_pi(t_pos, p_pos, self.pi),
                "is_reset": np.concatenate(
                    [np.zeros(t_pos.shape[0]), np.copy(self.is_reset)],
                ),
                "k": mask_one(k, nodes),
                "k_reset": k_reset,
                "q": mask_one(q, nodes),
                "q_reset": q_reset,
                "s": mask_one(s, nodes),
                "i": mask_one(i, nodes),
                "phase": phase,
            },
        )


def _string_inputs(text: Ints, pattern: Ints) -> dict[str, Floats]:
    """Return a matcher's inputs: which string, position, and character one-hot."""
    t_pos = np.arange(text.shape[0])
    p_pos = np.arange(pattern.shape[0])
    return {
        "string": strings_id(t_pos, p_pos),
        "pos": strings_pos(t_pos, p_pos),
        "key": array_cat(
            np.concatenate([np.copy(text), np.copy(pattern)]),
            ALPHABET_SIZE,
        ),
    }


def _naive_probe(
    probes: Probes,
    poses: tuple[Ints, Ints],
    sij: tuple[int, int, int],
    nodes: int,
) -> None:
    """Push one ``naive_string_matcher`` snapshot of ``s``, ``i``, and ``j``."""
    s, i, j = sij
    probes.push(
        Stage.HINT,
        {
            "pred_h": strings_pred(*poses),
            "s": mask_one(s, nodes),
            "i": mask_one(i, nodes),
            "j": mask_one(j, nodes),
        },
    )
