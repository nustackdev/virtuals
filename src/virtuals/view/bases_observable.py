"""View bases for composing custom observable behaviors.

This module provides reusable bases for common patterns:
- ChildObservableBase
- DescendantsObservableBase
- ObservableBase
"""

from __future__ import annotations

from logging import getLogger
from typing import TYPE_CHECKING, ClassVar, TypeVar

from virtuals.tkv.filter import Filter, Not, Or, PrefixFilter, WildcardFilter
from virtuals.tkv.observer import SubscriptionOptions

from .bases import AddressMappingBase


if TYPE_CHECKING:
    from virtuals.container import Container
    from virtuals.loc import site as site_


__all__ = [
    "ChildObservableBase",
    "DescendantsObservableBase",
    "ObservableBase",
    "entries_change",
    "item_change",
]

logger = getLogger(__name__)

A = TypeVar("A")


def entries_change(container: Container, items: frozenset[str]) -> SubscriptionOptions:
    """Subscription options for writes one level below a view, Items excluded.

    Views without Items get the bare wildcard; the others add one negated
    prefix per Item, which routes and indexes like the wildcard.
    """
    site = container.site
    children: Filter = WildcardFilter(pattern=(*site, "*"))
    if items:
        excluded = [PrefixFilter(prefix=(*site, name)) for name in sorted(items)]
        children = children & Not(
            filter=excluded[0] if len(excluded) == 1 else Or(filters=tuple(excluded))
        )
    return SubscriptionOptions(children)


def item_change(container: Container, name: str) -> SubscriptionOptions:
    """Subscription options for one Item of a view and its subtree.

    For views exposing a named watch on their own state (``on_len_change``,
    ``on_order_change``).
    """
    return SubscriptionOptions(PrefixFilter(prefix=(*container.site, name)))


class ObservableBase:
    """Base providing subscription-options for the whole view.

    Views expose the filter shape; callers pass the returned
    `SubscriptionOptions` to a process-scope observer's `subscribe`.

    Example:
        >>> class MyView(ObservableBase, View): ...
        >>> options = view.on_change()
        >>> sub = observer.subscribe(options)
        >>> sub.bind(my_callback)
        >>> # ... later
        >>> sub.close()
    """

    container: Container

    def on_change(self) -> SubscriptionOptions:
        """Build subscription options for all changes in this view.

        Returns:
            SubscriptionOptions describing the filter shape.

        Example:
            >>> options = view.on_change()
            >>> sub = observer.subscribe(options)
            >>> sub.bind(callback)
            >>> sub.close()
        """
        return SubscriptionOptions(PrefixFilter(prefix=(self.container.site)))


class ChildObservableBase(AddressMappingBase[A]):
    """Base providing subscription-options for a view's children.

    Views expose the filter shape; callers pass the returned
    `SubscriptionOptions` to a process-scope observer's `subscribe`.

    Type Parameters:
        A: The type of address for children

    Example:
        >>> class MyView(ChildObservableBase[int], View): ...
        >>> options = view.on_child_change(0)
        >>> sub = observer.subscribe(options)
        >>> sub.bind(my_callback)
        >>> # ... later
        >>> sub.close()
    """

    ITEMS: ClassVar[frozenset[str]]

    def on_child_change(self, address: A) -> SubscriptionOptions:
        """Build subscription options for a specific child and its subtree.

        A watch covers what it names: the whole value at the child's
        address. A primitive child fires on its own row; a compound child
        (a dict, list or shape stored as a subtree) fires on any write
        under it too, so a watch on an untyped address needs no knowledge
        of what is stored there.

        Args:
            address: Child address to watch

        Returns:
            SubscriptionOptions describing the filter shape.

        Example:
            >>> options = view.on_child_change("users")
            >>> sub = observer.subscribe(options)
            >>> sub.bind(callback)
            >>> sub.close()
        """
        normalized = self.normalize_address(address)
        child_full_site = (*self.container.site, normalized)
        return SubscriptionOptions(filter=PrefixFilter(prefix=child_full_site))

    def on_children_change(self) -> SubscriptionOptions:
        """Build subscription options for all direct children, not their subtrees.

        Matches writes one level below this view only: it names the set of
        children (membership and primitive values), not any one child's
        value, so unlike ``on_child_change`` it does not cover subtrees. A
        compound child changing deeper needs ``on_child_change(address)`` or
        ``on_descendants_change``.

        Fires for Entries only: the view's own Items (``ITEMS``, e.g. a
        list's ``__len__``) are excluded. ``on_change`` covers them.

        Returns:
            SubscriptionOptions describing the filter shape.

        Example:
            >>> options = view.on_children_change()
            >>> sub = observer.subscribe(options)
            >>> sub.bind(callback)
            >>> sub.close()
        """
        return entries_change(self.container, self.ITEMS)


class DescendantsObservableBase:
    """Base providing subscription-options for a view's descendants.

    Views expose the filter shape; callers pass the returned
    `SubscriptionOptions` to a process-scope observer's `subscribe`.

    Example:
        >>> class MyView(DescendantsObservableBase, View): ...
        >>> options = view.on_descendants_change("users", "*", "age")
        >>> sub = observer.subscribe(options)
        >>> sub.bind(my_callback)
        >>> # ... later
        >>> sub.close()
    """

    container: Container

    def on_descendants_change(
        self,
        address: site_.SiteSegment,
        *addresses: site_.SiteSegment,
    ) -> SubscriptionOptions:
        """Build subscription options for Sites matching a pattern below this view.

        Site level: the pattern is made of stored segments relative to the
        view's site, not Addresses. Nothing is translated or filtered, so a
        ``*`` matches Entries and Items alike, and segments below translating
        views must be given as stored (a list's ``-1`` is not resolved). The
        pattern matches keys of exactly its length.

        Args:
            address: First address segment in the pattern
            *addresses: Additional address segments (use "*" for wildcards)

        Returns:
            SubscriptionOptions describing the filter shape.

        Example:
            >>> options = view.on_descendants_change("users", "*", "age")
            >>> sub = observer.subscribe(options)
            >>> sub.bind(callback)
            >>> sub.close()
        """
        pattern = (address, *addresses)
        wildcard_site = (*self.container.site, *pattern)
        return SubscriptionOptions(WildcardFilter(pattern=wildcard_site))
