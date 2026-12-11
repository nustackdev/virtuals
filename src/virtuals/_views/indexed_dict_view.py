"""IndexedDictView — dict view with hierarchical internal layout.

Layout under the view's container::

    site/
    ├── __keys__/    # Item: FlatListView, ordered key index
    │   ├── 0: "alice"
    │   ├── 1: "bob"
    │   └── ...
    ├── alice: {...} # Entries, one step under the site (as in EagerDictView)
    └── bob: {...}

Length = len(__keys__). Entries sit directly at ``site/<key>``; the key
index is the view's one Item, so the key ``"__keys__"`` is refused.

Known cost: ``__delitem__`` rewrites the whole ``__keys__`` list, so a
delete is O(n) in the number of keys, and ``__len__`` reads the stored
length of that list. Both go against the cost rules in
``docs/storage/contract.md`` (point deletes, no stored length). New
ordered collections should use ``FractionalIndexedDictView``, whose every
op is O(1) in the number of keys. This view stays for existing data.

Provides three classes following the eager/lazy facet pattern:
- IndexedDictViewBase: shared mutations, keys, lifecycle
- EagerIndexedDictView: reads return extracted Python values
- LazyIndexedDictView: reads return child Views for containers, values for primitives
"""

from __future__ import annotations

from collections.abc import ItemsView, KeysView, ValuesView
from itertools import islice
from typing import TYPE_CHECKING, ClassVar, cast

from virtuals.collections import DictMethods, ReactiveMappingBase
from virtuals.container import Container, ContainerProtocol, ContainerStructure, NodeType
from virtuals.view import (
    ChildNavigationBase,
    ChildNestedGetBase,
    ChildNestedSetBase,
    ChildObservableBase,
    ChildPrimitiveSetBase,
    DescendantsObservableBase,
    Faceted,
    ItemNamesGuardBase,
    KeyNotFoundError,
    LazyChildReadBase,
    ObservableBase,
    PrimitiveOpsBase,
    UnsafePrimitiveOpsBase,
    ViewBase,
    is_view_key,
    item_change,
)

from ._keys_view import ReversibleKeysView
from .flat_list_view import FlatListView


if TYPE_CHECKING:
    from collections.abc import Generator
    from collections.abc import Mapping as PyMapping

    from virtuals.tkv.observer import SubscriptionOptions
    from virtuals.types import Empty


__all__ = [
    "EagerIndexedDictView",
    "IndexedDictViewBase",
    "LazyIndexedDictView",
]

_KEYS = "__keys__"
"""Item: the ordered key index (a FlatListView)."""
_ITEMS = frozenset({_KEYS})


# =============================================================================
# BASE — shared by eager and lazy facets
# =============================================================================


class IndexedDictViewBase(
    ObservableBase,
    ChildObservableBase[str | int],
    DescendantsObservableBase,
    ChildNavigationBase[str | int],
    ChildNestedGetBase,
    ChildNestedSetBase,
    ChildPrimitiveSetBase,
    LazyChildReadBase,
    PrimitiveOpsBase,
    UnsafePrimitiveOpsBase,
    Faceted,
    ItemNamesGuardBase,
    ViewBase,
    ReactiveMappingBase[str | int, object],
    DictMethods[str | int, object],
):
    """Dict view base with hierarchical internal layout for O(1) key access.

    Entries live directly under the view's site, the key index in the
    ``__keys__`` Item (a FlatListView). Shared by eager and lazy facets.

    Example::

        >>> dct = nav.root(ctx)
        >>> dct.store({"a": 1, "b": 2, "c": 3})
        >>> list(dct.keys())   # reads from __keys__/
        ['a', 'b', 'c']
    """

    STRUCTURE: ClassVar[ContainerStructure] = ContainerStructure(13)
    PROTOCOL: ClassVar[ContainerProtocol] = ContainerProtocol.MAPPING | ContainerProtocol.MUTABLE
    ITEMS: ClassVar[frozenset[str]] = _ITEMS

    def on_order_change(self) -> SubscriptionOptions:
        """Fires when the order changes: the ``__keys__`` Item (a key added or removed)."""
        return item_change(self.container, _KEYS)

    @classmethod
    def is_address_static(cls, address: object) -> bool:
        """Keys pass through: an Entry is one segment under the site, as on a dict."""
        return True

    def normalize_address(self, address: str | int) -> str | int:
        return address

    # -- Items -------------------------------------------------------------

    def _keys_view(self) -> FlatListView:
        """FlatListView over the ``__keys__`` Item.

        Opened without a parent: ``__keys__`` is internal layout owned by
        ``_ensure_internal_layout``, not an Entry of this dict.
        """
        container = Container(
            ctx=self.container.ctx,
            site=(*self.container.site, _KEYS),
        )
        return FlatListView(container, self.registry)

    def _ensure_internal_layout(self) -> None:
        """Materialize the ``__keys__`` Item, a FlatListView.

        Called from ``ensure_created`` (via the base hook) after this view's
        own marker is stamped. Idempotent.
        """
        self.container.create_child_container(
            _KEYS,
            structure=FlatListView.STRUCTURE,
            protocol=FlatListView.PROTOCOL,
            validate=False,
        )

    # -- Membership & keys (same for both facets) ---------------------------

    def __len__(self) -> int:
        """Key count from ``__keys__``. Raises on a never-written view (a KeyError)."""
        length = self._keys_view()._len()
        if length == 0:
            self.container.require_exists()
        return length

    def __contains__(self, obj: str | int) -> bool:
        """Check if key exists. A key the view cannot hold, or an Item name, is not in it."""
        return (
            is_view_key(obj)
            and obj not in _ITEMS
            and self.container.exists_child(obj, strict=True, owner=self.container.site)
        )

    def __iter__(self) -> Generator[str | int, None, None]:
        yield from self._iter_ordered_keys()

    def key_at(self, idx: int) -> str | int:
        """Get key at index — single O(1) read from the ``__keys__`` FlatListView."""
        return self._keys_view()[idx]

    def keys(
        self, *, after: str | int | None = None, limit: int | None = None
    ) -> KeysView[str | int] | Generator[str | int, None, None]:
        """Keys in insertion order.

        With no arguments: a set-like KeysView. With ``after`` or ``limit``:
        a generator, a page of the keys recorded after the key ``after``
        (from the first when None), at most ``limit`` of them.

        ``after`` is a key the view holds, KeyError otherwise, as on the log
        and fractional views. Cost: the key list has no reverse index, so
        finding ``after`` scans ``__keys__`` up to it, O(n); with no
        cursor a page reads O(limit) rows.
        """
        if after is None and limit is None:
            return ReversibleKeysView(self)
        return self._keys_page(cursor=after, limit=limit, reverse=False)

    def reversed_keys(
        self, *, before: str | int | None = None, limit: int | None = None
    ) -> Generator[str | int, None, None]:
        """Keys last first, recorded before the key ``before``, at most ``limit``.

        From the last when ``before`` is None. ``before`` is a key the view
        holds, KeyError otherwise; found by the same O(n) scan as
        ``keys(after=)``.
        """
        return self._keys_page(cursor=before, limit=limit, reverse=True)

    def _keys_page(
        self, *, cursor: str | int | None, limit: int | None, reverse: bool
    ) -> Generator[str | int, None, None]:
        """One page of keys. A bad or missing cursor raises at the call, not on the first read."""
        if cursor is not None:
            if not is_view_key(cursor):
                raise TypeError(f"view keys must be str or int, got {type(cursor).__name__}")
            if cursor not in self:
                raise KeyNotFoundError(cursor)
        return self._iter_page(cursor, limit=limit, reverse=reverse)

    def _iter_page(
        self, cursor: str | int | None, *, limit: int | None, reverse: bool
    ) -> Generator[str | int, None, None]:
        keys = self._iter_ordered_keys(reverse=reverse)
        if cursor is not None:
            for key in keys:
                if key == cursor:
                    break
        yield from islice(keys, limit)

    # -- Bookkeeping ---------------------------------------------------------

    def _on_child_created(self, address: str | int) -> None:
        """Record every new child's key in ``__keys__``, in creation order."""
        self._keys_view().append(address)

    def _rebuild_bookkeeping(self) -> None:
        """Rebuild ``__keys__`` from the Entries under the site (the Item skipped).

        Keeps the recorded order for keys that still hold data, drops stale
        and repeated entries, then appends keys the index never recorded in
        storage scan order.
        """
        self._ensure_internal_layout()
        data_keys = [
            key for key in self.container.iter_child_keys(validate=False) if key not in _ITEMS
        ]
        present = set(data_keys)
        kv = self._keys_view()
        keys: list[str | int] = []
        seen: set[str | int] = set()
        for key in kv:
            if key in present and key not in seen:
                keys.append(key)  # type: ignore[arg-type]
                seen.add(key)  # type: ignore[arg-type]
        keys.extend(key for key in data_keys if key not in seen)  # type: ignore[misc]
        kv.store(keys)

    # -- Mutations (same for both facets) -----------------------------------

    def __setitem__(self, address: str | int, value: object) -> None:
        """Set the Entry at ``site/<address>``. A new key is recorded via ``_on_child_created``."""
        self._set_child_value(address, value)

    def set_child_container_as(
        self,
        address: str | int,
        value: object,
        view_class: type,
    ) -> None:
        """Peer of ``__setitem__`` with an explicit child view class.

        Same shape as ``__setitem__`` -- write the Entry at ``site/<address>``
        and record the key -- but takes ``view_class`` explicitly instead of
        dispatching by Python value type. Used by Refs that carry
        ``view_type=view_class`` in their slot payload.

        A value holding EMPTY anywhere raises ``ValueError`` before the view,
        the key list or the child are written.
        """
        value = self._reject_empty_at(address, value)
        self.ensure_created()
        self._populate_child_container(address, value, view_class=view_class)

    def __delitem__(self, address: str | int) -> None:
        # No ensure_created here: deletes must not materialize the view as
        # a side effect. If the view doesn't exist yet, exists_child returns
        # False against raw storage and we raise KeyNotFoundError -- a
        # KeyError, matching Python dict semantics. An Item name is no key.
        container = self.container
        if not is_view_key(address) or address in _ITEMS or not container.exists_child(address):
            raise KeyNotFoundError(address)
        container.delete_child(address)
        # Rebuild key index
        kv = self._keys_view()
        remaining = [k for k in kv if k != address]
        kv.store(remaining)

    def clear(self) -> None:
        if not self.container.exists():
            return  # clear of nothing is not a write: the view stays absent
        self.ensure_created()
        # One raw scan of the site deletes every Entry, bypass writes
        # included; the Item is skipped by name (one lookup per child).
        container = self.container
        for key in container.iter_child_keys(validate=False):
            if key not in _ITEMS:
                container.delete_child(key)
        self._keys_view().clear()

    def update(self, other: object = (), /, **kwargs: object) -> None:
        """Update as ``dict.update``. The whole batch is checked for EMPTY before the first write."""
        items = self._update_items(other, kwargs)
        self._reject_empty_in(items)
        for key, value in items.items():
            self[key] = value

    def store(self, value: PyMapping[str | int, object], *, replace: bool = True) -> None:
        value = self._reject_empty_in(value)  # type: ignore[assignment]
        self.ensure_created()
        if replace and len(self) > 0:
            self.clear()

        # Each new key is recorded via _on_child_created, in insertion order
        for key, val in value.items():
            self._set_child_value(key, val)

    # -- Internal read helpers ---------------------------------------------

    def _read_child_from_data(self, address: str | int) -> tuple[object, bool]:
        """Read node info of the Entry at ``site/<address>``.

        Returns:
            (node_info, is_container) — the raw node info and whether it's a container
        """
        if not is_view_key(address) or address in _ITEMS:
            raise KeyNotFoundError(address)
        child_site = (*self.container.site, address)
        from virtuals.container import node_ops

        node_info = node_ops.get_node_info(child_site, self.container.ctx)
        if not node_info.exists or node_info.node_type == NodeType.NOT_FOUND:
            raise KeyNotFoundError(address)
        return node_info, node_info.node_type == NodeType.CONTAINER

    def _extract_data_child(self, address: str | int, node_info: object) -> object:
        """Extract a container Entry using the registry."""
        from virtuals.collections import Convertible

        child_site = (*self.container.site, address)
        child_container = Container(ctx=self.container.ctx, site=child_site)
        if node_info.structure is None:  # type: ignore[union-attr]
            raise ValueError(f"Child container '{address}' has no structure ID")
        view_class = self.registry.get_view_for_structure(node_info.structure)  # type: ignore[union-attr]
        child_view = view_class(container=child_container, registry=self.registry, parent=self)
        if not isinstance(child_view, Convertible):
            raise TypeError(f"Child view {view_class.__name__} does not support extraction")
        return child_view.extract()

    def _view_data_child(self, address: str | int, node_info: object) -> object:
        """Return the lazy View of a container Entry (no extraction)."""
        child_site = (*self.container.site, address)
        child_container = Container(ctx=self.container.ctx, site=child_site)
        if node_info.structure is None:  # type: ignore[union-attr]
            raise ValueError(f"Child container '{address}' has no structure ID")
        view_class = self.registry.get_view_for_structure(node_info.structure)  # type: ignore[union-attr]
        return view_class(container=child_container, registry=self.registry, parent=self).lazy

    # -- Ordered key iteration --------------------------------------------
    #
    # The site's natural iter_children order is codec-sorted on the data
    # keys, which does not match this view's insertion-order contract
    # (surfaced via `keys()` / `__iter__` / `key_at`). Iterating `__keys__`
    # yields the actual keys in insertion order, matching the DictView shape
    # of "one pass over storage" while preserving the invariant that
    # `values()` / `items()` line up with `keys()`.

    def _iter_ordered_keys(
        self,
        *,
        reverse: bool = False,
    ) -> Generator[str | int, None, None]:
        """Yield actual keys from `__keys__` in insertion order (or reversed).

        The key list's own ``__len__`` Item sorts after its int rows and is
        skipped by name.
        """
        kc = self._keys_view().container
        list_items = FlatListView.ITEMS
        for idx, node_info in kc.iter_children(
            validate=False, reverse=reverse, strict=True, owner=self.container.site
        ):
            if idx in list_items:
                continue
            yield cast("str | int", node_info.primitive_value)


# =============================================================================
# EAGER FACET — reads return extracted Python values
# =============================================================================


class EagerIndexedDictView(IndexedDictViewBase):
    """Eager indexed dict view — reads return extracted Python values.

    Cross-navigate to lazy facet via .lazy property.
    """

    CONTAINER_CLS: ClassVar[type] = dict

    def __getitem__(self, address: str | int) -> object | Empty:
        node_info, is_container = self._read_child_from_data(address)
        if not is_container:
            from virtuals.types import is_empty

            if is_empty(node_info.primitive_value):  # type: ignore[union-attr]
                raise KeyNotFoundError(address)
            return node_info.primitive_value  # type: ignore[union-attr]
        return self._extract_data_child(address, node_info)

    def values(self) -> ValuesView[object]:
        """Get all values as a collection view.

        Uses efficient single-pass iteration over ``__keys__`` for order,
        with per-key Entry reads for values.
        """
        return _EagerIndexedValuesView(self)

    def items(self) -> ItemsView[str | int, object]:
        """Get all items as a set-like view.

        Uses efficient single-pass iteration over ``__keys__`` for order,
        with per-key Entry reads for values.
        """
        return _EagerIndexedItemsView(self)

    def _iter_values(self) -> Generator[object, None, None]:
        """Efficient single-pass value iteration in insertion order."""
        for k in self._iter_ordered_keys():
            node_info, is_container = self._read_child_from_data(k)
            if not is_container:
                yield node_info.primitive_value  # type: ignore[union-attr]
            else:
                yield self._extract_data_child(k, node_info)

    def _iter_items(self) -> Generator[tuple[str | int, object], None, None]:
        """Efficient single-pass items iteration in insertion order."""
        for k in self._iter_ordered_keys():
            node_info, is_container = self._read_child_from_data(k)
            if not is_container:
                yield k, node_info.primitive_value  # type: ignore[union-attr]
            else:
                yield k, self._extract_data_child(k, node_info)

    def _iter_values_reverse(self) -> Generator[object, None, None]:
        """Efficient single-pass reverse value iteration."""
        for k in self._iter_ordered_keys(reverse=True):
            node_info, is_container = self._read_child_from_data(k)
            if not is_container:
                yield node_info.primitive_value  # type: ignore[union-attr]
            else:
                yield self._extract_data_child(k, node_info)

    def _iter_items_reverse(self) -> Generator[tuple[str | int, object], None, None]:
        """Efficient single-pass reverse items iteration."""
        for k in self._iter_ordered_keys(reverse=True):
            node_info, is_container = self._read_child_from_data(k)
            if not is_container:
                yield k, node_info.primitive_value  # type: ignore[union-attr]
            else:
                yield k, self._extract_data_child(k, node_info)

    def __reversed__(self) -> Generator[str | int, None, None]:
        """Iterate keys in reverse insertion order."""
        yield from self._iter_ordered_keys(reverse=True)

    def extract(self) -> dict[str | int, object]:
        return {k: self[k] for k in self}

    # -- Facet navigation --------------------------------------------------

    @property
    def lazy(self) -> LazyIndexedDictView:
        """Switch to lazy facet — reads return child Views."""
        return LazyIndexedDictView(
            container=self.container, registry=self.registry, parent=self.parent
        )

    @property
    def eager(self) -> EagerIndexedDictView:
        """Identity — already eager."""
        return self


# =============================================================================
# LAZY FACET — reads return child Views
# =============================================================================


class LazyIndexedDictView(IndexedDictViewBase):
    """Lazy indexed dict view — reads return child Views for containers.

    Cross-navigate to eager facet via .eager property.
    """

    def __getitem__(self, address: str | int) -> object:
        node_info, is_container = self._read_child_from_data(address)
        if not is_container:
            from virtuals.types import is_empty

            if is_empty(node_info.primitive_value):  # type: ignore[union-attr]
                raise KeyNotFoundError(address)
            return node_info.primitive_value  # type: ignore[union-attr]
        return self._view_data_child(address, node_info)

    def values(self) -> ValuesView[object]:
        """Get all values as a collection view.

        Returns Views for containers, values for primitives.
        """
        return _LazyIndexedValuesView(self)

    def items(self) -> ItemsView[str | int, object]:
        """Get all items as a set-like view.

        Returns (key, View|value) pairs.
        """
        return _LazyIndexedItemsView(self)

    def _iter_values(self) -> Generator[object, None, None]:
        """Efficient single-pass value iteration in insertion order."""
        for k in self._iter_ordered_keys():
            node_info, is_container = self._read_child_from_data(k)
            if not is_container:
                yield node_info.primitive_value  # type: ignore[union-attr]
            else:
                yield self._view_data_child(k, node_info)

    def _iter_items(self) -> Generator[tuple[str | int, object], None, None]:
        """Efficient single-pass items iteration in insertion order."""
        for k in self._iter_ordered_keys():
            node_info, is_container = self._read_child_from_data(k)
            if not is_container:
                yield k, node_info.primitive_value  # type: ignore[union-attr]
            else:
                yield k, self._view_data_child(k, node_info)

    def _iter_values_reverse(self) -> Generator[object, None, None]:
        """Efficient single-pass reverse value iteration."""
        for k in self._iter_ordered_keys(reverse=True):
            node_info, is_container = self._read_child_from_data(k)
            if not is_container:
                yield node_info.primitive_value  # type: ignore[union-attr]
            else:
                yield self._view_data_child(k, node_info)

    def _iter_items_reverse(self) -> Generator[tuple[str | int, object], None, None]:
        """Efficient single-pass reverse items iteration."""
        for k in self._iter_ordered_keys(reverse=True):
            node_info, is_container = self._read_child_from_data(k)
            if not is_container:
                yield k, node_info.primitive_value  # type: ignore[union-attr]
            else:
                yield k, self._view_data_child(k, node_info)

    def __reversed__(self) -> Generator[str | int, None, None]:
        """Iterate keys in reverse insertion order."""
        yield from self._iter_ordered_keys(reverse=True)

    # -- Facet navigation --------------------------------------------------

    def extract(self) -> dict[str | int, object]:
        """The whole subtree as plain Python values, read through the eager facet."""
        return self.eager.extract()

    @property
    def eager(self) -> EagerIndexedDictView:
        """Switch to eager facet — reads return extracted values."""
        return EagerIndexedDictView(
            container=self.container, registry=self.registry, parent=self.parent
        )

    @property
    def lazy(self) -> LazyIndexedDictView:
        """Identity — already lazy."""
        return self


# =============================================================================
# VIEW CLASSES — proper ValuesView / ItemsView with single-pass iteration
# =============================================================================


class _EagerIndexedValuesView(ValuesView):
    """Efficient ValuesView — single-pass iteration in insertion order."""

    _mapping: EagerIndexedDictView

    def __iter__(self) -> Generator[object, None, None]:  # type: ignore[override]
        yield from self._mapping._iter_values()

    def __reversed__(self) -> Generator[object, None, None]:
        return _EagerIndexedReversedValuesView(self._mapping).__iter__()


class _EagerIndexedItemsView(ItemsView):
    """Efficient ItemsView — single-pass iteration in insertion order."""

    _mapping: EagerIndexedDictView

    def __iter__(self) -> Generator[tuple[str | int, object], None, None]:  # type: ignore[override]
        yield from self._mapping._iter_items()

    def __reversed__(self) -> Generator[tuple[str | int, object], None, None]:
        return _EagerIndexedReversedItemsView(self._mapping).__iter__()


class _LazyIndexedValuesView(ValuesView):
    """Efficient ValuesView — single-pass iteration, lazy child access."""

    _mapping: LazyIndexedDictView

    def __iter__(self) -> Generator[object, None, None]:  # type: ignore[override]
        yield from self._mapping._iter_values()

    def __reversed__(self) -> Generator[object, None, None]:
        return _LazyIndexedReversedValuesView(self._mapping).__iter__()


class _LazyIndexedItemsView(ItemsView):
    """Efficient ItemsView — single-pass iteration, lazy child access."""

    _mapping: LazyIndexedDictView

    def __iter__(self) -> Generator[tuple[str | int, object], None, None]:  # type: ignore[override]
        yield from self._mapping._iter_items()

    def __reversed__(self) -> Generator[tuple[str | int, object], None, None]:
        return _LazyIndexedReversedItemsView(self._mapping).__iter__()


class _EagerIndexedReversedValuesView(ValuesView):
    """Reverse-order ValuesView — single-pass reverse iteration."""

    _mapping: EagerIndexedDictView

    def __iter__(self) -> Generator[object, None, None]:  # type: ignore[override]
        yield from self._mapping._iter_values_reverse()


class _EagerIndexedReversedItemsView(ItemsView):
    """Reverse-order ItemsView — single-pass reverse iteration."""

    _mapping: EagerIndexedDictView

    def __iter__(self) -> Generator[tuple[str | int, object], None, None]:  # type: ignore[override]
        yield from self._mapping._iter_items_reverse()


class _LazyIndexedReversedValuesView(ValuesView):
    """Reverse-order ValuesView — single-pass reverse iteration, lazy child access."""

    _mapping: LazyIndexedDictView

    def __iter__(self) -> Generator[object, None, None]:  # type: ignore[override]
        yield from self._mapping._iter_values_reverse()


class _LazyIndexedReversedItemsView(ItemsView):
    """Reverse-order ItemsView — single-pass reverse iteration, lazy child access."""

    _mapping: LazyIndexedDictView

    def __iter__(self) -> Generator[tuple[str | int, object], None, None]:  # type: ignore[override]
        yield from self._mapping._iter_items_reverse()
