"""Subscription types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias


if TYPE_CHECKING:
    from collections.abc import Callable

    from ..filter import Filter
    from ..types import Key


__all__ = [
    "SubscriptionCallback",
    "SubscriptionOptions",
    "SubscriptionReceiver",
]

SubscriptionCallback: TypeAlias = "Callable[[Key], None]"
"""Callback function type for subscription notifications.

The argument is the changed key, logical (a ``NotifiedKey``: data-layer
segments dropped, the stored key on ``.raw``).
"""

SubscriptionReceiver: TypeAlias = "SubscriptionCallback"
"""Receiver function type for subscription notifications."""


@dataclass(frozen=True, slots=True)
class SubscriptionOptions:
    """Options for creating a subscription.

    Attributes:
        filter: Filter that determines which keys trigger notifications.

    Examples:
        >>> from virtuals.tkv.storage.filter import (
        ...     PrefixFilter,
        ...     LengthFilter,
        ...     WildcardFilter,
        ...     WILDCARD,
        ... )

        >>> # Subscribe to all keys under "users"
        >>> opts = SubscriptionOptions(filter=PrefixFilter(prefix=("users",)))

        >>> # Subscribe to keys matching a wildcard pattern
        >>> opts = SubscriptionOptions(
        ...     filter=WildcardFilter(pattern=("users", WILDCARD, "profile"))
        ... )

        >>> # Subscribe to keys with specific prefix AND length
        >>> opts = SubscriptionOptions(
        ...     filter=PrefixFilter(prefix=("users",)) & LengthFilter(length=3)
        ... )
    """

    filter: Filter
    """Filter that determines which keys trigger notifications.

    Matched against logical keys (data-layer segments dropped, see
    ``logical``), so it is written against logical keys too.
    """

    see_private: bool = False
    """Also deliver keys that hold a bookkeeping-layer segment (U+E002).

    Set only by a view's own watches over its bookkeeping (an ordered
    dict's order watch). Everyone else never sees bookkeeping keys.
    """

    def __hash__(self) -> int:
        """Return hash based on filter and the bookkeeping opt-in."""
        return hash((self.filter, self.see_private))

    def __eq__(self, other: object) -> bool:
        """Check equality."""
        if not isinstance(other, SubscriptionOptions):
            return False
        return self.filter == other.filter and self.see_private == other.see_private
