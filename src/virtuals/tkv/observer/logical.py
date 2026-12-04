"""Logical keys for change notifications.

A view is one logical thing. Some views store their children one level
down, under a layer of their own (an indexed dict keeps them under its data
layer), next to bookkeeping rows (order, key index, log). Both are physical
layout: a watcher names logical paths (``entries/p/children/c/name``) and
never needs to know where a view keeps its rows.

Views mark their own segments with two reserved signs, the next rows of the
Private Use Area table in ``virtuals.container.marker``:

- ``DATA_LAYER_SIGN`` (U+E001) marks a layer that holds the view's logical
  children. The observer drops it from every key before matching, and the
  callback gets that logical key.
- ``PRIVATE_LAYER_SIGN`` (U+E002) marks a bookkeeping layer (order, key
  index, log). It stays in the key, and a key holding one is delivered only
  to subscriptions that opted in (``SubscriptionOptions(see_private=True)``).
  Only a view's own watches opt in (an ordered dict's order watch), so ``*``
  never lands on an order row and a watch over a value never hears its
  key-index rewrites.

The dispatcher never inspects or rebuilds a filter. Every filter, of any
class, is matched against the logical key, so filters are written against
logical keys: views build theirs from ``Container.logical_site``, the site
with data-layer segments dropped.

Helpers:

- ``data_layer(name)`` and ``private_layer(name)`` are the one way to make
  a marked segment.
- ``logical_key(raw)`` drops data-layer segments from a stored key or site.
- ``has_private_layer(key)`` is the bookkeeping test.
- ``NotifiedKey`` is what a callback receives: the logical key, a plain
  tuple to compare against, with ``.raw`` holding the stored key for code
  that needs physical keys (sync, replication, debugging).

Nesting composes: each view marks only its own segments, so a view inside
another view's data layer needs no help from the outer one, and a watch
from an outer view and one from an inner view see the same paths.

User keys cannot carry either sign: views refuse a key that starts with
one (see ``is_reserved_key``), so no user key can vanish from a notified
key or pass for bookkeeping.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from ..types import Key


__all__ = [
    "DATA_LAYER_SIGN",
    "PRIVATE_LAYER_SIGN",
    "NotifiedKey",
    "data_layer",
    "has_private_layer",
    "is_data_layer",
    "is_private_layer",
    "is_reserved_key",
    "logical_key",
    "private_layer",
]


DATA_LAYER_SIGN = chr(0xE001)
"""First character of a segment that holds a view's logical children (U+E001)."""

PRIVATE_LAYER_SIGN = chr(0xE002)
"""First character of a segment that holds a view's bookkeeping rows (U+E002)."""

_RESERVED = (DATA_LAYER_SIGN, PRIVATE_LAYER_SIGN)


def data_layer(name: str) -> str:
    """The marked segment for a view's data layer called ``name``."""
    return DATA_LAYER_SIGN + name


def private_layer(name: str) -> str:
    """The marked segment for a view's bookkeeping layer called ``name``."""
    return PRIVATE_LAYER_SIGN + name


def is_data_layer(segment: object) -> bool:
    """True if ``segment`` is a data-layer segment."""
    return isinstance(segment, str) and segment.startswith(DATA_LAYER_SIGN)


def is_private_layer(segment: object) -> bool:
    """True if ``segment`` is a bookkeeping-layer segment."""
    return isinstance(segment, str) and segment.startswith(PRIVATE_LAYER_SIGN)


def is_reserved_key(segment: object) -> bool:
    """True if ``segment`` may not be a user key: it starts with a reserved sign."""
    return isinstance(segment, str) and segment.startswith(_RESERVED)


def logical_key(key: Key) -> Key:
    """``key`` without its data-layer segments. O(len(key)); ``key`` itself if none."""
    for seg in key:
        if isinstance(seg, str) and seg.startswith(DATA_LAYER_SIGN):
            return tuple(s for s in key if not is_data_layer(s))
    return key


def has_private_layer(key: Key) -> bool:
    """True if ``key`` holds a bookkeeping-layer segment. O(len(key))."""
    return any(isinstance(s, str) and s.startswith(PRIVATE_LAYER_SIGN) for s in key)


class NotifiedKey(tuple):  # type: ignore[type-arg]
    """A logical key handed to a subscription callback.

    Equal to, and hashed as, the plain logical tuple. ``raw`` is the key as
    stored, with every data-layer segment still in it.
    """

    raw: Key

    def __new__(cls, raw: Key) -> NotifiedKey:
        """Build the logical key of ``raw`` and keep ``raw`` on it."""
        self = super().__new__(cls, logical_key(raw))
        self.raw = raw
        return self

    def __reduce__(self) -> tuple[type, tuple[Key]]:
        """Pickle as the raw key; unpickling rebuilds the logical one."""
        return (NotifiedKey, (self.raw,))
