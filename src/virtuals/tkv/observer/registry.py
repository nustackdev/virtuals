"""Efficient subscription registry with hash-based indexing.

The registry provides O(key_length) lookup instead of O(n) iteration
over all subscriptions. It maintains separate indexes for different
filter types and uses hash-based lookups.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..filter import (
    WILDCARD,
    And,
    Filter,
    LengthFilter,
    Not,
    Or,
    PrefixFilter,
    SuffixFilter,
    WildcardFilter,
)


if TYPE_CHECKING:
    from ..types import Key
    from .subscription import Subscription


__all__ = [
    "SubscriptionRegistry",
]


@dataclass
class SubscriptionRegistry:
    """Thread-safe registry for efficient subscription matching.

    Maintains multiple indexes for O(1) hash-based lookups:
    - Prefix index: prefix tuple -> list of subscriptions
    - Suffix index: suffix tuple -> list of subscriptions
    - Length index: length -> list of subscriptions
    - Wildcard index: (length, fixed positions) -> fixed values -> subscriptions
    - All subscriptions set for cleanup

    When a key is modified, the registry efficiently finds matching
    subscriptions without iterating over all subscriptions.
    """

    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    # Index by prefix (for PrefixFilter)
    # Maps prefix tuple -> set of subscriptions
    _prefix_index: dict[Key, set[Subscription]] = field(
        default_factory=lambda: defaultdict(set), init=False
    )

    # Index by suffix (for SuffixFilter)
    # Maps suffix tuple -> set of subscriptions
    _suffix_index: dict[Key, set[Subscription]] = field(
        default_factory=lambda: defaultdict(set), init=False
    )

    # Index by length (for LengthFilter)
    # Maps length -> set of subscriptions
    _length_index: dict[int, set[Subscription]] = field(
        default_factory=lambda: defaultdict(set), init=False
    )

    # Index for wildcard patterns (for WildcardFilter)
    # Maps (length, fixed positions) -> {fixed values -> set of subscriptions},
    # plus length -> {fixed positions: refcount} so match does one dict
    # lookup per signature of the key's length.
    _wildcard_index: dict[tuple[int, tuple[int, ...]], dict[Key, set[Subscription]]] = field(
        default_factory=dict, init=False
    )
    _wildcard_sigs: dict[int, dict[tuple[int, ...], int]] = field(default_factory=dict, init=False)

    # Index for composite filters (subscriptions with multiple filters)
    # These are indexed by their "primary" filter and verified on match
    _composite_subscriptions: set[Subscription] = field(default_factory=set, init=False)

    # Subscriptions with custom/unknown filter types that cannot be indexed
    # These must be checked against every key
    _unindexed_subscriptions: set[Subscription] = field(default_factory=set, init=False)

    # All subscriptions for cleanup and iteration
    _all_subscriptions: set[Subscription] = field(default_factory=set, init=False)

    def add(self, subscription: Subscription) -> None:
        """Add a subscription to the registry.

        The subscription is indexed based on its filter type for
        efficient matching.

        Args:
            subscription: Subscription to add.
        """
        with self._lock:
            if subscription in self._all_subscriptions:
                return

            self._all_subscriptions.add(subscription)
            self._index_filter(subscription, subscription.filter)

    def _index_filter(self, subscription: Subscription, filt: Filter) -> None:
        """Index a subscription by its filter type.

        Args:
            subscription: Subscription to index.
            filt: Filter to index by.
        """
        if isinstance(filt, PrefixFilter):
            self._prefix_index[filt.prefix].add(subscription)

        elif isinstance(filt, SuffixFilter):
            self._suffix_index[filt.suffix].add(subscription)

        elif isinstance(filt, LengthFilter):
            self._length_index[filt.length].add(subscription)

        elif isinstance(filt, WildcardFilter):
            n = len(filt.pattern)
            positions, values = self._wildcard_signature(filt.pattern)
            by_values = self._wildcard_index.get((n, positions))
            if by_values is None:
                by_values = self._wildcard_index[(n, positions)] = {}
                sigs = self._wildcard_sigs.setdefault(n, {})
                sigs[positions] = sigs.get(positions, 0) + 1
            by_values.setdefault(values, set()).add(subscription)

        elif isinstance(filt, And):
            self._composite_subscriptions.add(subscription)
            # Index by one filter only (all must match, so one suffices for narrowing)
            if filt.filters:
                self._index_filter(subscription, _narrowing(filt))

        elif isinstance(filt, Or):
            self._composite_subscriptions.add(subscription)
            # Index by ALL filters (any could match, so we need all paths)
            for sub_filter in filt.filters:
                self._index_filter(subscription, sub_filter)

        else:
            # Custom/unknown filter types - must check on every match
            self._unindexed_subscriptions.add(subscription)

    def remove(self, subscription: Subscription) -> None:
        """Remove a subscription from the registry.

        Args:
            subscription: Subscription to remove.
        """
        with self._lock:
            if subscription not in self._all_subscriptions:
                return

            self._all_subscriptions.discard(subscription)
            self._unindex_filter(subscription, subscription.filter)

    def _unindex_filter(self, subscription: Subscription, filt: Filter) -> None:
        """Remove subscription from filter index.

        Args:
            subscription: Subscription to remove.
            filt: Filter to unindex from.
        """
        if isinstance(filt, PrefixFilter):
            self._prefix_index[filt.prefix].discard(subscription)
            if not self._prefix_index[filt.prefix]:
                del self._prefix_index[filt.prefix]

        elif isinstance(filt, SuffixFilter):
            self._suffix_index[filt.suffix].discard(subscription)
            if not self._suffix_index[filt.suffix]:
                del self._suffix_index[filt.suffix]

        elif isinstance(filt, LengthFilter):
            self._length_index[filt.length].discard(subscription)
            if not self._length_index[filt.length]:
                del self._length_index[filt.length]

        elif isinstance(filt, WildcardFilter):
            n = len(filt.pattern)
            positions, values = self._wildcard_signature(filt.pattern)
            by_values = self._wildcard_index.get((n, positions))
            if by_values is None:
                return
            subs = by_values.get(values)
            if subs is not None:
                subs.discard(subscription)
                if not subs:
                    del by_values[values]
            if not by_values:
                del self._wildcard_index[(n, positions)]
                sigs = self._wildcard_sigs[n]
                del sigs[positions]
                if not sigs:
                    del self._wildcard_sigs[n]

        elif isinstance(filt, And):
            self._composite_subscriptions.discard(subscription)
            if filt.filters:
                self._unindex_filter(subscription, _narrowing(filt))

        elif isinstance(filt, Or):
            self._composite_subscriptions.discard(subscription)
            for sub_filter in filt.filters:
                self._unindex_filter(subscription, sub_filter)

        else:
            # Custom/unknown filter types
            self._unindexed_subscriptions.discard(subscription)

    def match(self, key: Key) -> list[Subscription]:
        """Find all subscriptions matching a key.

        Uses hash-based lookups for efficient matching.

        Args:
            key: Key to match against subscriptions.

        Returns:
            List of matching subscriptions (no duplicates).
        """
        with self._lock:
            matches: set[Subscription] = set()

            # Match prefix filters: check all prefixes of the key (including empty)
            for i in range(len(key) + 1):
                prefix = key[:i]
                if prefix in self._prefix_index:
                    matches.update(self._prefix_index[prefix])

            # Match suffix filters: check all suffixes of the key (including empty)
            for i in range(len(key) + 1):
                suffix = key[i:]
                if suffix in self._suffix_index:
                    matches.update(self._suffix_index[suffix])

            # Match length filters
            if len(key) in self._length_index:
                matches.update(self._length_index[len(key)])

            # Match wildcard filters: one lookup per fixed-position signature
            # of this key length (candidates are verified below)
            key_len = len(key)
            sigs = self._wildcard_sigs.get(key_len)
            if sigs:
                for positions in sigs:
                    subs = self._wildcard_index[(key_len, positions)].get(
                        tuple(key[p] for p in positions)
                    )
                    if subs:
                        matches.update(subs)

            # Check unindexed subscriptions (custom filters) - must verify all
            for sub in self._unindexed_subscriptions:
                if sub.filter.matches(key):
                    matches.add(sub)

            # Verify all candidates with full filter (handles composites correctly)
            verified_matches: list[Subscription] = []
            for sub in matches:
                if sub.filter.matches(key):
                    verified_matches.append(sub)

            return verified_matches

    def clear(self) -> None:
        """Remove all subscriptions from the registry."""
        with self._lock:
            self._prefix_index.clear()
            self._suffix_index.clear()
            self._length_index.clear()
            self._wildcard_index.clear()
            self._wildcard_sigs.clear()
            self._composite_subscriptions.clear()
            self._unindexed_subscriptions.clear()
            self._all_subscriptions.clear()

    @staticmethod
    def _wildcard_signature(pattern: Key) -> tuple[tuple[int, ...], Key]:
        """Fixed positions and their values for a wildcard pattern.

        Args:
            pattern: Wildcard pattern.

        Returns:
            (positions, values) of the non-wildcard segments, in position order.
        """
        positions = tuple(i for i, seg in enumerate(pattern) if seg != WILDCARD)
        return positions, tuple(pattern[i] for i in positions)

    def subscriptions(self) -> tuple[Subscription, ...]:
        """Snapshot of every registered subscription."""
        with self._lock:
            return tuple(self._all_subscriptions)

    def __len__(self) -> int:
        """Return number of subscriptions in the registry."""
        with self._lock:
            return len(self._all_subscriptions)

    def __contains__(self, subscription: Subscription) -> bool:
        """Check if subscription is in the registry."""
        with self._lock:
            return subscription in self._all_subscriptions


def _narrowing(filt: And) -> Filter:
    """The child of an `And` to index it by: the first that is not a `Not`.

    A negation narrows nothing in the index (it would land with the custom
    filters, checked on every key), so `And(f, Not(g))` is indexed like `f`.
    """
    for f in filt.filters:
        if not isinstance(f, Not):
            return f
    return filt.filters[0]
