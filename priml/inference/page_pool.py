"""Pages of a key-value pool: who holds each, and which full pages hold which tokens.

A sequence evicted for pages, or one sharing a prompt's start with another, finds
the full pages that already hold its keys and computes only the rest. Each full
page is known by a hash of its tokens chained over the pages before it, so a
page matches only after the same tokens in the same order. A freed page keeps
its keys until it is taken again, and the pool takes the oldest freed first, so
the pages an evicted sequence just gave up survive longest.

References:
  https://github.com/GeeeekExplorer/nano-vllm
    ``engine/block_manager.py``: the same hashes, counts and free order.
  https://docs.vllm.ai/en/latest/design/prefix_caching.html
    vLLM's automatic prefix caching, the design both follow.

"""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Sequence


class PagePool:
    """Hands out a pool's pages, page 0 never: padding rows write there.

    Attributes:
      page_size: Tokens a page holds.

    """

    def __init__(self, num_pages: int, *, page_size: int) -> None:
        self.page_size = page_size
        self._free = deque(range(1, num_pages))
        self._holders = [0] * num_pages
        self._names: list[tuple[int, tuple[int, ...]] | None] = [None] * num_pages
        self._by_hash: dict[int, int] = {}

    @property
    def free(self) -> int:
        """Pages no sequence holds."""
        return len(self._free)

    def take(self) -> int:
        """Take the page freed longest ago; no sequence finds its old keys again.

        Returns:
          page: The page, held once.

        """
        page = self._free.popleft()
        name = self._names[page]
        if name is not None and self._by_hash.get(name[0]) == page:
            del self._by_hash[name[0]]
        self._holders[page] = 1
        return page

    def admit(self, tokens: Sequence[int]) -> tuple[list[int], int] | None:
        """Hold pages for ``tokens``, reusing the ones that hold its leading full pages.

        The last token is always computed, so the step returns its hidden state.

        Args:
          tokens: The sequence's tokens.

        Returns:
          pages: The sequence's pages, in order, or None when the pages left
            exceed the free ones.
          cached: Leading tokens the reused pages already hold.

        """
        size = self.page_size
        hits: list[int] = []
        found: int | None = None
        for index in range((len(tokens) - 1) // size):
            chunk = tuple(tokens[index * size : (index + 1) * size])
            found = _page_hash(found, chunk)
            page = self._by_hash.get(found)
            if page is None or self._names[page] != (found, chunk):
                break
            hits.append(page)
        needed = -(-len(tokens) // size) - len(hits)
        reclaimed = sum(not self._holders[page] for page in hits)
        if needed + reclaimed > self.free:
            return None
        for page in hits:
            if not self._holders[page]:
                self._free.remove(page)
            self._holders[page] += 1
        return hits + [self.take() for _ in range(needed)], len(hits) * size

    def seal(
        self,
        pages: Sequence[int],
        tokens: Sequence[int],
        *,
        sealed: int,
        computed: int,
    ) -> int:
        """Name each page from ``sealed`` on that ``computed`` tokens fill, for reuse.

        Args:
          pages: The sequence's pages.
          tokens: Its tokens.
          sealed: Its leading pages already named.
          computed: Its leading tokens whose keys the pages hold.

        Returns:
          sealed: Its leading pages now named.

        """
        size = self.page_size
        full = computed // size
        name = self._names[pages[sealed - 1]] if sealed else None
        found = None if name is None else name[0]
        for index in range(sealed, full):
            chunk = tuple(tokens[index * size : (index + 1) * size])
            found = _page_hash(found, chunk)
            self._names[pages[index]] = (found, chunk)
            self._by_hash[found] = pages[index]
        return max(sealed, full)

    def forget(self) -> None:
        """Let no page named so far be found again: new weights made its keys stale.

        Pages held stay held; only lookups by tokens stop matching them.
        """
        self._by_hash.clear()

    def release(self, pages: Sequence[int]) -> None:
        """Let go of ``pages``; one no sequence holds becomes free, keeping its keys."""
        for page in reversed(pages):
            self._holders[page] -= 1
            if not self._holders[page]:
                self._free.append(page)


def _page_hash(prefix: int | None, tokens: tuple[int, ...]) -> int:
    """Name a full page by its tokens and the name of the page before it."""
    return hash((prefix, tokens))
