"""Provider-neutral contract for a future optional web-search integration.

This module intentionally contains no network implementation or credentials.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str
    content: str | None = None


class SearchProvider(Protocol):
    def search(self, query: str, max_results: int) -> list[SearchResult]:
        """Return structured web results for a query."""

