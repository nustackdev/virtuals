"""View bases for composing custom view behaviors.

This module provides reusable bases that encapsulate common view patterns:
- Metadata-based children counting
- Live children counting
- Child navigation with address normalization
- Nested container extraction (get)
- Nested container population (set)
- Eager and lazy facets (Faceted)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from logging import getLogger
from typing import TYPE_CHECKING, ClassVar, Generic, TypeVar, cast

from virtuals.container import Container, NodeType, node_ops
from virtuals.types import Empty, is_empty

from .exceptions import KeyNotFoundError


if TYPE_CHECKING:
    from collections.abc import Generator

    from virtuals.container.types import NodeInfo
    from virtuals.loc import site as site_
    from virtuals.view import View, ViewRegistry


__all__ = [
    "ChildNavigationBase",
    "ChildNestedGetBase",
    "ChildNestedSetBase",
    "ChildPrimitiveSetBase",
    "Faceted",
    "ItemNamesGuardBase",
    "LazyChildReadBase",
    "LiveChildrenCountBase",
    "MetadataBasedChildrenCountBase",
    "PrimitiveOpsBase",
    "UnsafePrimitiveOpsBase",
]

logger = getLogger(__name__)

A = TypeVar("A")
ViewT = TypeVar("ViewT", bound="View")


_LEN = "__len__"
"""Item holding a counted view's stored length, directly under its site."""


class MetadataBasedChildrenCountBase:
    """Base for views that track their children count in a stored counter.

    Provides __len__ implementation and helper methods for maintaining the
    counter. The counter is an Item of the view: a primitive row named
    ``__len__`` directly under the view's site, beside its Entries. The
    views using it address Entries by int index, set member hash or kh57
    code, so no Entry can be named ``__len__``; their child scans skip the
    Item by name (``ITEMS``).

    Type Parameters:
        A: Address type for children
        V: Value type for children

    Example:
        >>> class MyView(MetadataBasedChildrenCountBase[str, int], View):
        ...     def add_item(self, address: str, value: int):
        ...         self.container.put_child_primitive(address, value)
        ...         self._increment_length()
    """

    container: Container
    ITEMS: ClassVar[frozenset[str]] = frozenset({_LEN})
    LEN_ITEM: ClassVar[str] = _LEN
    """The Item holding the stored length."""

    def __len__(self) -> int:
        """Get number of children.

        A stored counter proves the container exists, so only a missing
        counter costs a marker read: 0 on an existing container, and
        ``ContainerNotFoundError`` (a ``KeyError``) on one never written.

        Returns:
            Number of children tracked in the counter
        """
        length = self.container.get_child_primitive_unsafe(_LEN)
        if is_empty(length) or length is None:
            self.container.require_exists()
            return 0
        return int(cast("int", length))

    def _len(self) -> int:
        """Stored length, 0 when missing. No existence check.

        For writes and index math, where an absent container acts as an
        empty one (point reads raise ``IndexError``, writes create).
        """
        length = self.container.get_child_primitive_unsafe(_LEN)
        return 0 if is_empty(length) or length is None else int(cast("int", length))

    def _increment_length(self) -> None:
        """Increment children count by 1."""
        self._set_length(self._len() + 1)

    def _decrement_length(self) -> None:
        """Decrement children count by 1."""
        current_len = self._len()
        if current_len > 0:
            self._set_length(current_len - 1)

    def _set_length(self, n: int) -> None:
        """Set children count to specific value.

        Args:
            n: New length value
        """
        self.container.put_child_primitive(_LEN, n, validate=False, validate_parent=False)

    def _update_count(self) -> None:
        """Update the counter by counting direct children, the counter Item skipped.

        Useful for ensuring consistency or recovering from operations that
        bypass the increment/decrement helpers.
        """
        items = self.ITEMS
        count = sum(1 for key in self.container.iter_child_keys() if key not in items)
        self._set_length(count)

    def _rebuild_bookkeeping(self) -> None:
        """Rebuild the ``__len__`` counter from a live count of children."""
        self._update_count()


class KeyedChildrenCountBase(MetadataBasedChildrenCountBase):
    """Metadata count for keyed views: every new child counts once.

    A key comes into being when a child is created, by this view's own
    writes or by the system creating it through this view, so the count
    follows ``_on_child_created``. Positional views keep the plain base:
    their length is an index bound, set by their own append/insert/pop.

    Example:
        >>> class MyView(KeyedChildrenCountBase, View):
        ...     def add_item(self, address: str, value: int):
        ...         self._set_child_value(address, value)  # counted by the hook
    """

    def _on_child_created(self, address: site_.SiteSegment) -> None:
        """Count every new child, however it was created."""
        self._increment_length()


class ItemNamesGuardBase:
    """Guard for keyed views whose Entry addresses could equal one of their Item names.

    An indexed dict keeps its Items (``__keys__``, ``__order__``, ...)
    directly under its site, beside its Entries, and its Entry addresses are
    any str. So a write under an Item's name is refused here, before
    anything is written: one frozenset lookup per write (``ITEMS`` of the
    view, a handful of names). Read paths that could hand an Item back as an
    Entry check the same set in the view itself. Views whose addresses can
    never collide (int indices, member hashes) do not use this base.
    """

    ITEMS: ClassVar[frozenset[str]]

    def _reject_bad_key(self, address: object) -> None:
        """Also raise TypeError on an address that names one of this view's Items."""
        super()._reject_bad_key(address)  # type: ignore[misc]
        if address in self.ITEMS:
            raise TypeError(f"view key {address!r} names an item of {type(self).__name__}")

    def _reject_empty_in(self, value: object) -> object:
        """Also refuse a bulk write whose mapping names an Item, before the first write.

        One lookup per Item name for a mapping; a plain iterable of keys
        (``FractionalIndexedDictView.store``) is searched once per Item name.
        """
        value = super()._reject_empty_in(value)  # type: ignore[misc]
        if isinstance(value, Mapping | list | tuple):
            for name in self.ITEMS:
                if name in value:
                    raise TypeError(f"view key {name!r} names an item of {type(self).__name__}")
        return value

    def _ensure_child_view(self, child: View) -> bool:
        """Refuse to create or adopt a child at one of this view's Item names.

        Covers the doors that reach a child without a key check
        (``ensure_child``, a write through a navigated child view).
        """
        if child.container.site[-1] in self.ITEMS:
            name = child.container.site[-1]
            raise TypeError(f"view key {name!r} names an item of {type(self).__name__}")
        return super()._ensure_child_view(child)  # type: ignore[misc]


class LiveChildrenCountBase:
    """Base for views that count children on-the-fly.

    Provides __len__ implementation that counts children in real-time
    without relying on metadata. Always accurate, and keeps writes free
    of any shared counter key. Costs one child scan, O(children): the
    scan seeks over each child's subtree instead of walking it.

    Type Parameters:
        A: Address type for children
        V: Value type for children

    Example:
        >>> class MyView(LiveChildrenCountBase[str, int], View):
        ...     # No need to track length manually
        ...     def add_item(self, address: str, value: int):
        ...         self.container.put_child_primitive(address, value)
    """

    container: Container

    def __len__(self) -> int:
        """Get number of children by counting them.

        Raises ``ContainerNotFoundError`` (a ``KeyError``) on a container
        that was never written; the count scan sees its marker row, so
        this costs no extra read.

        Returns:
            Number of children (counted on each call)
        """
        return self.container.count_children(strict=True)

    def __bool__(self) -> bool:
        """True if any child exists. One row, so ``if view:`` never counts."""
        return self.container.has_children(strict=True)


class AddressMappingBase(Generic[A]):
    """Base for converting view-level addresses to container keys.

    Provides a single hook normalize_address() that defines how a view's
    address type A maps onto the underlying Container key space.

    Type Parameters:
        A: Address type for children at the view level
    """

    container: Container

    def normalize_address(self, address: A) -> site_.SiteSegment:
        """Normalize view address to a storage key.

        Overriding this means revisiting ``is_address_static``: navigation
        trusts it to build child sites without calling this method.
        """
        raise NotImplementedError


class ChildNavigationBase(AddressMappingBase[A]):
    """Base for typed child view access with address normalization.

    Provides open_child() method that creates a child view with proper
    address normalization. Subclasses implement normalize_address()
    to customize address handling (e.g., negative index support).

    Type Parameters:
        A: Address type for children
        V: Value type for children

    Example:
        >>> class MyListView(ChildNavigationBase[int, str], View):
        ...     def normalize_address(self, address: int) -> int:
        ...         # Support negative indices
        ...         if address < 0:
        ...             return len(self) + address
        ...         return address
    """

    container: Container
    registry: ViewRegistry

    def open_child(self, address: A, view: type[ViewT]) -> ViewT:
        """Open child view at address.

        Pure navigation — does not write to storage. Container markers
        are created lazily by write operations via ensure_created(), which
        routes through this view (the child's parent).

        Args:
            address: Child container address (will be normalized)
            view: View class for child

        Returns:
            View instance for child container

        Raises:
            IndexError, KeyError: If address invalid after normalization
        """
        child_container = Container(ctx=self.container.ctx, site=self.child_site(address))
        return view(child_container, self.registry, parent=self)  # type: ignore[call-arg]

    def child_site(self, address: A) -> site_.Site:
        """Full stored site of the child at ``address``: one segment under this view's site.

        The view's Translation of an Address to its SiteSegment: the address
        is normalized as every read and write normalizes it. The child need
        not exist.

        Args:
            address: Child address (will be normalized)

        Returns:
            Site the child at ``address`` is stored at

        Raises:
            IndexError, KeyError: If address invalid after normalization
        """
        return (*self.container.site, self.normalize_address(address))


class ChildNestedGetBase:
    """Base for getting child values with automatic container extraction.

    Provides methods to get child values that automatically extract nested
    containers using the registry. Primitives are returned directly.

    Type Parameters:
        A: Address type for children
        V: Value type for children

    Example:
        >>> class MyView(ChildNestedGetBase[str, dict], View):
        ...     def get_item(self, address: str) -> dict:
        ...         return self._get_child_value(address)
    """

    container: Container
    registry: ViewRegistry

    def _get_child_value(
        self,
        address: site_.SiteSegment,
        *,
        node_info: NodeInfo | None = None,
    ) -> object | Empty:
        """Get child value, auto-extracting containers.

        Helper for subclasses implementing dict-like or list-like access.
        Automatically extracts nested containers using registry.

        Args:
            address: Child address
            node_info: Pre-fetched node info to avoid redundant storage read

        Returns:
            Primitive value or extracted container contents

        Raises:
            KeyError: If child doesn't exist
        """
        # Use pre-fetched info or fetch it
        if node_info is None:
            child_site = (*self.container.site, address)
            node_info = node_ops.get_node_info(child_site, self.container.ctx)

        if not node_info.exists or node_info.node_type == NodeType.NOT_FOUND:
            raise KeyNotFoundError(address)

        if node_info.node_type == NodeType.PRIMITIVE:
            # Primitive value is already in node_info
            if is_empty(node_info.primitive_value):
                raise KeyNotFoundError(address)
            return node_info.primitive_value

        # Child is container - extract it (pass info to avoid re-read)
        return self._extract_child_container(address, node_info=node_info)

    def _extract_child_container(
        self,
        address: site_.SiteSegment,
        *,
        node_info: NodeInfo | None = None,
    ) -> object:
        """Extract child container contents using registry.

        Args:
            address: Child address
            node_info: Pre-fetched node info to avoid redundant storage read

        Returns:
            Extracted Python value

        Raises:
            ValueError: If child has no structure ID
            TypeError: If child view doesn't support extraction
        """
        from virtuals.collections import Convertible

        # Get child container
        child_site = (*self.container.site, address)
        child_container = Container(ctx=self.container.ctx, site=child_site)

        # Use pre-fetched info or get it
        if node_info is None:
            child_info = child_container.info()
        else:
            child_info = node_info

        if child_info.structure is None:
            logger.error(
                "Child container has no structure ID",
                extra={"parent_site": self.container.site, "child_address": address},
            )
            raise ValueError(f"Child container '{address}' has no structure ID")

        # Find appropriate view
        view_class = self.registry.get_view_for_structure(child_info.structure)
        child_view = view_class(container=child_container, registry=self.registry, parent=self)  # type: ignore[call-arg]

        # Extract if supported
        if not isinstance(child_view, Convertible):
            logger.error(
                "Child view does not support extraction",
                extra={
                    "parent_site": self.container.site,
                    "child_address": address,
                    "view_class": view_class.__name__,
                },
            )
            raise TypeError(f"Child view {view_class.__name__} does not support extraction")

        logger.debug(
            "Extracting child container",
            extra={
                "parent_site": self.container.site,
                "child_address": address,
                "view_class": view_class.__name__,
                "structure": child_info.structure,
            },
        )
        return child_view.extract()


class Faceted(ABC):
    """Base for views with two facets over one container: eager and lazy.

    The eager facet reads nested containers out as plain Python values, the
    lazy facet hands them out as child Views. Only views that have both
    inherit it, so ``issubclass(view_class, Faceted)`` tells a caller,
    from the class alone, whether ``eager`` and ``lazy`` are there to call.
    A view listed without it has neither attribute.
    """

    @property
    @abstractmethod
    def eager(self) -> View:
        """This view with reads that return extracted Python values."""

    @property
    @abstractmethod
    def lazy(self) -> View:
        """This view with reads that return child Views for containers."""

    def _plain_value(self, address: object) -> object:
        """The item at ``address`` read through the eager facet: data, never a child view.

        What ``pop``, ``popitem`` and ``reverse`` move or hand back, so a
        lazy facet returns the value rather than a view of a removed child.
        Overrides the collection bases' default (a plain read): a view
        lists ``Faceted`` before its collection base.
        """
        return self.eager[address]  # type: ignore[index]


class LazyChildReadBase:
    """Base for getting child values as Views (lazy) instead of extracting.

    Like ChildNestedGetBase but stops before extraction — returns the child
    View for containers, raw value for primitives. This is the lazy counterpart
    to ChildNestedGetBase's eager reads, and lazy all the way down: a child
    View is its lazy facet when its class is ``Faceted``, so its own children
    read as Views too.

    Used by lazy view facets (LazyDictView, LazyListView, etc.) and available
    for community views building custom lazy facets.
    """

    container: Container
    registry: ViewRegistry

    def _get_child_view_or_value(
        self,
        address: site_.SiteSegment,
        *,
        node_info: NodeInfo | None = None,
    ) -> object:
        """Get child as View (container) or raw value (primitive).

        Args:
            address: Child address
            node_info: Pre-fetched node info to avoid redundant storage read

        Returns:
            Child View (its lazy facet) for containers, primitive value for leaves

        Raises:
            KeyError: If child doesn't exist
        """
        # Use pre-fetched info or fetch it
        if node_info is None:
            child_site = (*self.container.site, address)
            node_info = node_ops.get_node_info(child_site, self.container.ctx)

        if not node_info.exists or node_info.node_type == NodeType.NOT_FOUND:
            raise KeyNotFoundError(address)

        if node_info.node_type == NodeType.PRIMITIVE:
            if is_empty(node_info.primitive_value):
                raise KeyNotFoundError(address)
            return node_info.primitive_value

        # Container — resolve view but do NOT extract
        child_site = (*self.container.site, address)
        child_container = Container(ctx=self.container.ctx, site=child_site)

        if node_info.structure is None:
            raise ValueError(f"Child container '{address}' has no structure ID")

        view_class = self.registry.get_view_for_structure(node_info.structure)
        child = view_class(container=child_container, registry=self.registry, parent=self)  # type: ignore[call-arg]
        return child.lazy if issubclass(view_class, Faceted) else child


class ChildNestedSetBase:
    """Base for setting child values with automatic container population.

    Provides methods to set child values that automatically populate nested
    containers using the registry. Primitives are stored directly.

    Type Parameters:
        A: Address type for children
        V: Value type for children

    Example:
        >>> class MyView(ChildNestedSetBase[str, dict], View):
        ...     def set_item(self, address: str, value: dict):
        ...         self._set_child_value(address, value)
    """

    container: Container
    registry: ViewRegistry

    def _set_child_value(self, address: site_.SiteSegment, value: object) -> None:
        """Set child value, auto-creating containers for complex types.

        Helper for subclasses implementing dict-like or list-like mutation.
        Automatically populates nested containers using registry.

        Calls ensure_created() to lazily materialize the container marker
        before any write operation. A new child, container or primitive,
        fires ``_on_child_created`` exactly once, so callers do no
        bookkeeping of their own.

        Args:
            address: Child address
            value: Value to store (primitive or container)

        Raises:
            ValueError: If ``value`` is EMPTY. Checked before the view is
                materialized, so a rejected write leaves nothing behind.
        """
        self._reject_empty(address, value)  # type: ignore[attr-defined]
        self.ensure_created()  # type: ignore[attr-defined]
        if self.registry.is_container_type(value):
            # Value is a container type - populate it
            self._populate_child_container(address, value)
        else:
            # Primitive value - store directly
            self._put_child_primitive(address, value)  # type: ignore[attr-defined]

    def _populate_child_container(
        self,
        address: site_.SiteSegment,
        value: object,
        view_class: type[View] | None = None,
    ) -> None:
        """Populate child container from Python value.

        The child is created through this view (``_ensure_child_view``), so a
        new child fires ``_on_child_created`` once. Caller must have ensured
        this view exists.

        Args:
            address: Child address
            value: Container value to store
            view_class: Explicit child view class. If ``None``, resolved from
                the registry by Python type (``dict → DictView`` etc.). Pass an
                explicit class when the caller already knows the intended
                layout (e.g. a Ref whose slot declares ``view_type=Kh57View``).

        Raises:
            TypeError: If child view doesn't support initialization
        """
        from virtuals.collections import Initializable

        # Resolve view class: caller-supplied, else registry lookup by type.
        # Use __class__ instead of type() to support transparent proxies
        # (e.g. invisibles netrefs where __class__ returns the remote type)
        if view_class is None:
            view_class = self.registry.get_view_for_type(value.__class__)
        structure_id = view_class.get_structure()

        logger.debug(
            "Populating child container",
            extra={
                "parent_site": self.container.site,
                "child_address": address,
                "value_type": value.__class__.__name__,
                "view_class": view_class.__name__,
                "structure": structure_id,
            },
        )

        # Create child container through this view
        child_container = Container(ctx=self.container.ctx, site=(*self.container.site, address))
        child_view = view_class(container=child_container, registry=self.registry, parent=self)  # type: ignore[call-arg]
        created = self._ensure_child_view(child_view)  # type: ignore[attr-defined]

        # Store if supported
        if not isinstance(child_view, Initializable):
            logger.error(
                "Child view does not support initialization",
                extra={
                    "parent_site": self.container.site,
                    "child_address": address,
                    "view_class": view_class.__name__,
                },
            )
            raise TypeError(f"Child view {view_class.__name__} does not support initialization")

        # A child created just now has nothing to clear: skip the child scan
        # a replacing store would do. An existing child is replaced.
        child_view.store(value, replace=not created)


class ChildPrimitiveSetBase:
    """Base for setting primitive child values with validation.

    Provides _set_primitive() which materializes the container chain
    and writes a primitive value with full validation.
    """

    container: Container

    def _set_primitive(self, address: site_.SiteSegment, value: object) -> None:
        """Set primitive child value with validation.

        Materializes the container chain via ensure_created(), then writes
        the primitive value. Parent validation is skipped (already ensured),
        but child type is still checked. A new key fires
        ``_on_child_created``.

        Args:
            address: Child address
            value: Primitive value to store
        """
        self._reject_empty(address, value)  # type: ignore[attr-defined]
        self.ensure_created()  # type: ignore[attr-defined]
        self._put_child_primitive(address, value)  # type: ignore[attr-defined]


class PrimitiveOpsBase:
    """Primitive storage operations for controlled granularity.

    Provides explicit methods for storing and reading compound values as
    single primitive blobs. This is the intended API for controlled
    granularity (primitive=True on Shape slots) where a compound value
    (list, dict, etc.) is deliberately stored as a single key.

    Unlike UnsafePrimitiveOpsBase (which is about bypassing validation for
    performance), PrimitiveOpsBase expresses deliberate storage strategy.

    Methods:
        _primitive_read(address)   - read a primitive blob at address
        _primitive_write(address, value) - write a primitive blob at address
    """

    container: Container

    def _primitive_read(self, address: site_.SiteSegment) -> object:
        """Read a value stored as a single primitive blob."""
        return self.container.ctx.get((*self.container.site, address))

    def _primitive_write(self, address: site_.SiteSegment, value: object) -> None:
        """Write a value as a single primitive blob.

        Ensures the container chain exists, then stores the value directly
        as a single key-value pair regardless of the value's structure.
        Goes through the view's child bookkeeping, so a new key is counted
        or indexed like any other child.
        """
        self._reject_empty(address, value)  # type: ignore[attr-defined]
        self.ensure_created()  # type: ignore[attr-defined]
        self._put_child_primitive(address, value)  # type: ignore[attr-defined]


class UnsafePrimitiveOpsBase:
    """Unsafe primitive operations — Layer 3 of the three-layer architecture.

    Provides raw storage access bypassing all validation. This is the
    "unsafe primitive" layer, complementing:
    - Layer 1 (General): handles any child type via get_node_info
    - Layer 2 (Primitive validated): validates parent + asserts primitive

    Read/write/delete go directly to ctx (single get/put/delete call),
    duplicating the logic from container_ops unsafe variants. This
    intentional duplication avoids function call overhead on hot paths.

    Scan/clear delegate to container methods which hold the scan filter
    logic (PrefixFilter + LengthFilter setup).

    The caller must guarantee:
    - The container chain exists (e.g. via InitCmd / ensure_created)
    - Children are primitives (no nested containers)

    No parent bookkeeping: these bypass ``_on_child_created`` and write at
    the view's own container site. A NEW key written this way is not
    counted or indexed by views that keep counts or indexes (``SetView``
    ``__len__``, indexed dicts' ``__keys__``), so ``len()`` and key
    iteration can miss it. Overwriting existing keys, or views that count
    live (``DictView``, ``FlatDictView``, ``LightDictView``), are
    unaffected. ``rebuild_bookkeeping`` repairs counts after the fact.

    Methods:
        _unsafe_primitive_read(address)                        — ctx.get()
        _unsafe_primitive_write(address, ensure_exists=False)  — ctx.put()
        _unsafe_primitive_delete(address)                      — ctx.delete()
        _unsafe_primitive_scan_values()                        — container.iter_child_primitive_values()
        _unsafe_primitive_clear()                              — container.clear_children_primitives_unsafe()
    """

    container: Container

    def _unsafe_primitive_read(self, address: site_.SiteSegment) -> object:
        """Read primitive child — single ctx.get() call."""
        child_site = (*self.container.site, address)
        return self.container.ctx.get(child_site)  # type: ignore

    def _unsafe_primitive_write(
        self, address: site_.SiteSegment, value: object, *, ensure_exists: bool = False
    ) -> None:
        """Write primitive child — single ctx.put() call.

        Does no parent bookkeeping: a new key is not counted or indexed by
        views that keep counts or indexes (see class docstring).

        Args:
            address: Child address
            value: Primitive value to store
            ensure_exists: If True, calls ensure_created() before writing
                to guarantee the container chain exists. Dangerous but less
                dangerous than the default (which skips even that).
        """
        if ensure_exists:
            self.ensure_created()  # type: ignore[attr-defined]
        child_site = (*self.container.site, address)
        self.container.ctx.put(child_site, value)  # type: ignore

    def _unsafe_primitive_delete(self, address: site_.SiteSegment) -> None:
        """Delete primitive child — single ctx.delete() call.

        Does no parent bookkeeping: views that keep counts or indexes still
        list the deleted key (see class docstring).
        """
        child_site = (*self.container.site, address)
        self.container.ctx.delete(child_site)  # type: ignore

    def _unsafe_primitive_scan_values(self) -> Generator[object, None, None]:
        """Scan all direct primitive child values — raw storage scan.

        The view's own Items (``ITEMS``, e.g. a list's ``__len__``) are not
        Entries and are skipped; a view without Items scans with no check.

        Yields:
            Raw primitive values
        """
        yield from self.container.iter_child_primitive_values(skip=self.ITEMS)  # type: ignore[attr-defined]

    def _unsafe_primitive_clear(self) -> None:
        """Delete all direct primitive children — scan + delete each. The view's Items are kept."""
        self.container.clear_children_primitives_unsafe(skip=self.ITEMS)  # type: ignore[attr-defined]
