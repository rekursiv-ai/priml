"""Tests for the page pool: who holds each page, and which full pages hold which tokens."""

from __future__ import annotations

from typing import TYPE_CHECKING

from priml.inference import page_pool
from priml.inference.page_pool import PagePool


if TYPE_CHECKING:
    import pytest


def test_page_0_is_never_handed_out_and_a_released_page_is_taken_last() -> None:
    """Page 0 takes padding rows' writes; the oldest free page goes first."""
    pool = PagePool(num_pages=4, page_size=2)
    assert pool.free == 3
    first = pool.take()
    second = pool.take()
    pool.release([first])
    assert [pool.take(), pool.take()] == [3, first]
    assert 0 not in (first, second)
    assert pool.free == 0


def test_a_readmitted_sequence_reuses_its_full_pages_and_computes_the_rest() -> None:
    pool = PagePool(num_pages=8, page_size=2)
    tokens = [5, 6, 7, 8, 9]
    admitted = pool.admit(tokens)
    assert admitted is not None
    pages, cached = admitted
    assert (len(pages), cached) == (3, 0)
    assert pool.seal(pages, tokens, sealed=0, computed=5) == 2
    pool.release(pages)
    again = pool.admit([*tokens, 4])
    assert again is not None
    reused, cached = again
    assert reused[:2] == pages[:2]
    assert (len(reused), cached) == (3, 4)


def test_a_whole_cached_prompt_still_computes_its_last_token() -> None:
    """The step returns the last token's hidden state, so that token is computed."""
    pool = PagePool(num_pages=8, page_size=2)
    tokens = [5, 6, 7, 8]
    admitted = pool.admit(tokens)
    assert admitted is not None
    pages, _ = admitted
    pool.seal(pages, tokens, sealed=0, computed=4)
    pool.release(pages)
    again = pool.admit(tokens)
    assert again is not None
    reused, cached = again
    assert reused[0] == pages[0]
    assert reused[1] != pages[1]
    assert cached == 2


def test_a_page_two_sequences_share_is_freed_by_the_last_to_release_it() -> None:
    pool = PagePool(num_pages=8, page_size=2)
    first_tokens = [5, 6, 7]
    first = pool.admit(first_tokens)
    assert first is not None
    pool.seal(first[0], first_tokens, sealed=0, computed=3)
    second = pool.admit([5, 6, 9])
    assert second is not None
    assert second == ([first[0][0], second[0][1]], 2)
    assert pool.free == 7 - 3
    pool.release(first[0])
    assert pool.free == 7 - 2
    pool.release(second[0])
    assert pool.free == 7


def test_a_page_taken_again_forgets_the_tokens_it_held() -> None:
    pool = PagePool(num_pages=3, page_size=2)
    tokens = [5, 6, 7]
    admitted = pool.admit(tokens)
    assert admitted is not None
    pool.seal(admitted[0], tokens, sealed=0, computed=3)
    pool.release(admitted[0])
    pool.release([pool.take(), pool.take()])
    assert pool.admit(tokens) == (admitted[0], 0)


def test_sealing_continues_the_hash_chain_from_the_pages_already_sealed() -> None:
    """A page's tokens alone do not identify it: the same two tokens after other ones
    hold other keys.
    """
    pool = PagePool(num_pages=8, page_size=2)
    tokens = [5, 6, 7, 8, 9]
    admitted = pool.admit(tokens)
    assert admitted is not None
    pages, _ = admitted
    assert pool.seal(pages, tokens, sealed=0, computed=3) == 1
    assert pool.seal(pages, tokens, sealed=1, computed=5) == 2
    pool.release(pages)
    other = pool.admit([1, 2, 7, 8, 9])
    assert other is not None
    assert other[1] == 0
    again = pool.admit([*tokens, 3])
    assert again is not None
    assert again[0][:2] == pages[:2]


def test_a_first_seal_ignores_the_tokens_its_pages_held_before() -> None:
    pool = PagePool(num_pages=4, page_size=2)
    admitted = pool.admit([5, 6, 7])
    assert admitted is not None
    pool.seal(admitted[0], [5, 6, 7], sealed=0, computed=3)
    pool.release(admitted[0])
    tokens = [1, 2, 3, 4, 8]
    taken = pool.admit(tokens)
    assert taken is not None
    assert taken[0][-1] == admitted[0][0]
    pool.seal(taken[0], tokens, sealed=0, computed=5)
    pool.release(taken[0])
    assert pool.admit(tokens) == (taken[0], 4)


def test_admission_counts_free_cached_pages() -> None:
    """Reusing a free page takes it from the free pages."""
    pool = PagePool(num_pages=4, page_size=2)
    tokens = [5, 6, 7, 8, 9]
    admitted = pool.admit(tokens)
    assert admitted is not None
    pool.seal(admitted[0], tokens, sealed=0, computed=5)
    pool.release(admitted[0])
    assert pool.admit([*tokens, 4, 3]) is None
    assert pool.free == 3
    assert pool.admit([*tokens, 4]) is not None
    assert pool.free == 0


def test_a_hash_shared_by_other_tokens_is_not_a_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(page_pool, "_page_hash", _one_name)
    pool = PagePool(num_pages=8, page_size=2)
    tokens = [5, 6, 7]
    admitted = pool.admit(tokens)
    assert admitted is not None
    pool.seal(admitted[0], tokens, sealed=0, computed=3)
    pool.release(admitted[0])
    other = pool.admit([1, 2, 3])
    assert other is not None
    assert other[1] == 0


def test_a_taken_page_leaves_no_name_and_a_same_named_page_keeps_its_own() -> None:
    """Two pages sealed with the same tokens share a name, which the later holds; taking
    the earlier leaves it, and taking every page forgets every name.
    """
    pool = PagePool(num_pages=5, page_size=2)
    tokens = [5, 6, 7]
    first = pool.admit(tokens)
    second = pool.admit([9, *tokens])
    assert first is not None
    assert second is not None
    pool.seal(first[0], tokens, sealed=0, computed=3)
    twin = [second[0][0]]
    pool.seal(twin, tokens, sealed=0, computed=3)
    pool.release(first[0])
    pool.release(second[0])
    pool.take()
    again = pool.admit(tokens)
    assert again is not None
    assert again[0][0] == twin[0]
    assert again[1] == 2
    pool.release(again[0])
    while pool.free:
        pool.take()
    assert not pool._by_hash


def _one_name(prefix: int | None, tokens: tuple[int, ...]) -> int:
    """Name every page alike, as a hash collision would."""
    del prefix, tokens
    return 1


def test_a_forgotten_page_is_not_found_again_while_its_holder_keeps_it() -> None:
    pool = PagePool(8, page_size=2)
    tokens = [3, 1, 4, 1, 5]
    pages, _ = pool.admit(tokens) or ([], 0)
    pool.seal(pages, tokens, sealed=0, computed=4)
    assert pool.admit(tokens) == ([pages[0], pages[1], 4], 4)
    pool.forget()
    held = pool.admit(tokens)
    assert held is not None
    assert held[1] == 0
    assert not set(held[0]) & set(pages)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
