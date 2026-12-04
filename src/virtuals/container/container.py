"""Container interface for container operations.

This module provides the Container class, a high-level interface for working
with container nodes. Container provides ergonomic access to container
operations while maintaining safety guarantees.

Design principles:
- Stateless: No cached data, always queries storage for accuracy
- Immutable: Pure data structure (NamedTuple) for thread safety
- Explicit context: Context passed at creation, operations use it
- Symmetric: Consistent interface for all child types
- Safe: All operations validate parent existence and type compatibility
- Silent: All mutations return None and are idempotent
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import attrs

from virtuals.loc import DATA_ROOT
from virtuals.tkv.observer import logical_key

from . import container_ops, meta_ops, node_ops, validation_ops
from .exceptions import ContainerInvalidSiteError, absent_container


if TYPE_CHECKING:
    from collections.abc import Generator

    from virtuals.loc import site as site_
    from virtuals.tkv.storage import StorageContextType
    from virtuals.types import Empty, Value

    from .types import ContainerProtocol, ContainerStructure, NodeInfo, NodeType, ParentChainInfo

__all__ = [
    "Container",
]


@attrs.frozen
class Container:
    """Container node interface for container operations.

    A Container represents a single container node and provides operations
    scoped to that container:
    - Self: introspection (info, type, existence)
    - Children: full CRUD operations on direct children
    - Descendants: read-only recursive operations

    This class is stateless - it stores only the site and context, querying
    storage for all data. This ensures operations always reflect current
    storage state, preventing stale data bugs.

    Attributes:
        ctx: Storage context (transaction, snapshot or write batch)
        site: Site of this container

    Safety guarantees:
        - All child operations validate parent existence
        - Type safety: can't replace containers with primitives
        - No stale data: always queries storage
        - Parent existence validation on creation

    All mutations are silent (return None) and idempotent.
    """

    ctx: StorageContextType
    """Storage context (transaction, snapshot, write batch)."""

    site: site_.Site
    """Site of this container."""

    @property
    def logical_site(self) -> site_.Site:
        """The site as watchers see it: data-layer segments (U+E001) dropped.

        Notified keys are logical, so subscription filters are built from
        this, never from ``site`` (see ``virtuals.tkv.observer.logical``).
        """
        return logical_key(self.site)

    # ========================================================================
    # FACTORY: CONTAINER LIFECYCLE
    # ========================================================================

    @classmethod
    def create(
        cls,
        site: site_.Site,
        ctx: StorageContextType,
        structure: ContainerStructure,
        protocol: ContainerProtocol,
        *,
        validate_parent: bool = True,
        node_info: NodeInfo | None = None,
    ) -> Container:
        """Create new container at site and return Container instance.

        Creates a container in storage and returns a Container instance
        pointing to it. Creates exactly one node: the parent must already
        exist as a container, missing parents are never auto-created.
        Views create their children through the parent view
        (``View.ensure_child``) so every level gets its own view type.

        Idempotent: silent if container already exists with compatible type.

        Args:
            site: Location for new container
            ctx: Storage context (must support writes)
            structure: Container structure ID (for View reconstruction)
            protocol: Container protocol flags (behavior hints)
            validate_parent: If True, validate the parent is a container
                (default True). Ignored for the data root.
            node_info: Prefetched node info for site (optional)

        Returns:
            Container instance pointing to the container

        Raises:
            ContainerExistsError: If container exists with incompatible type
            ContainerNotFoundError: If the parent is missing (when validate_parent=True)
            ContainerTypeError: If the parent is not a container
            StorageInterfaceError: If context doesn't support writes
        """
        if not site or site[0] != DATA_ROOT:
            raise ContainerInvalidSiteError(
                "Site is either empty or it doesn't start with ROOT segment"
            )

        container_ops.create_container(
            site,
            structure,
            protocol,
            ctx,
            validate_parent=validate_parent,
            node_info=node_info,
        )

        return cls(ctx=ctx, site=site)

    @classmethod
    def get(cls, site: site_.Site, ctx: StorageContextType) -> Container:
        """Get Container instance for existing container.

        Validates that a container exists at the given site and returns
        a Container instance for it. Does not create anything.

        Args:
            site: Container site
            ctx: Storage context

        Returns:
            Container instance

        Raises:
            ContainerNotFoundError: If container doesn't exist
            ContainerTypeError: If site exists but isn't a container
        """
        if not site or site[0] != DATA_ROOT:
            raise ContainerInvalidSiteError(
                "Site is either empty or it doesn't start with ROOT segment"
            )

        validation_ops.validate_is_container(site, ctx)
        return cls(ctx=ctx, site=site)

    # ========================================================================
    # SELF: INTROSPECTION (Read-only)
    # ========================================================================

    def info(self) -> NodeInfo:
        """Get complete node information.

        Fetches current node information from storage, including structure,
        protocol, and other metadata. Always reflects current storage state.

        Returns:
            NodeInfo with current container state

        Raises:
            ContainerNotFoundError: If container doesn't exist
            StorageInterfaceError: If context doesn't support reads
        """
        return node_ops.get_node_info(self.site, self.ctx)

    def exists(self) -> bool:
        """Check if container exists in storage.

        Queries storage to check current existence. Always accurate.

        Returns:
            True if container exists
        """
        return node_ops.node_exists(self.site, self.ctx)

    def require_exists(self, owner: site_.Site | None = None) -> None:
        """Raise ``ContainerNotFoundError`` (a ``KeyError``) if the container is absent.

        One marker read. Views call it only after their own read came back
        empty, since any data found already proves the container exists.

        Args:
            owner: Site to name in the error (default this container's)
        """
        if not node_ops.node_exists(self.site, self.ctx):
            raise absent_container(owner or self.site)

    def node_type(self) -> NodeType:
        """Get node type (should always be CONTAINER).

        Returns:
            NodeType.CONTAINER if container exists

        Raises:
            ContainerNotFoundError: If container doesn't exist
        """
        return node_ops.get_node_type(self.site, self.ctx)

    def parent_chain_info(self) -> ParentChainInfo:
        """Get parent chain health information.

        Gathers information about all parents from root to immediate parent,
        including existence and health status.

        Returns:
            ParentChainInfo with parent health status
        """
        return node_ops.gather_parent_info(self.site, self.ctx)

    # ========================================================================
    # CHILDREN: QUERY (Read operations)
    # ========================================================================

    def exists_child(
        self,
        key: site_.SiteSegment,
        *,
        strict: bool = False,
        owner: site_.Site | None = None,
    ) -> bool:
        """Check if direct child exists.

        Args:
            key: Child key to check
            strict: If True, raise ``ContainerNotFoundError`` when this
                container was never written (checked only on an empty result)
            owner: Site to name in that error (default this container's site)

        Returns:
            True if child exists

        Raises:
            ContainerNotFoundError: If this container doesn't exist
            StorageInterfaceError: If context doesn't support reads
        """
        return container_ops.exists_child(self.site, key, self.ctx, strict=strict, owner=owner)

    def get_child_type(self, key: site_.SiteSegment) -> NodeType:
        """Get child node type.

        Args:
            key: Child key

        Returns:
            NodeType (CONTAINER, PRIMITIVE, or NOT_FOUND)

        Raises:
            ContainerNotFoundError: If this container doesn't exist
            StorageInterfaceError: If context doesn't support reads
        """
        return container_ops.get_child_type(self.site, key, self.ctx)

    def iter_child_keys(
        self,
        *,
        validate: bool = False,
        reverse: bool = False,
        strict: bool = False,
        owner: site_.Site | None = None,
        cursor: site_.SiteSegment | None = None,
        limit: int | None = None,
    ) -> Generator[site_.SiteSegment, None, None]:
        """Iterate over direct child keys.

        Args:
            validate: If True, validate this is a container (default False)
            reverse: If True, yield in reverse key order (default False)
            strict: If True, raise ``ContainerNotFoundError`` when this
                container was never written (checked only on an empty result)
            owner: Site to name in that error (default this container's site)
            cursor: Start strictly past this key (above it forward, below
                it reverse). It does not have to exist.
            limit: Cap on the number of keys yielded.

        Yields:
            Child keys

        Raises:
            ContainerNotFoundError: If this container doesn't exist (when validate=True)
            ContainerTypeError: If site is not a container (when validate=True)
            StorageInterfaceError: If context doesn't support reads
        """
        yield from container_ops.iter_child_keys(
            self.site,
            self.ctx,
            validate=validate,
            reverse=reverse,
            strict=strict,
            owner=owner,
            cursor=cursor,
            limit=limit,
        )

    def iter_children(
        self,
        *,
        validate: bool = False,
        reverse: bool = False,
        strict: bool = False,
        owner: site_.Site | None = None,
        cursor: site_.SiteSegment | None = None,
        limit: int | None = None,
    ) -> Generator[tuple[site_.SiteSegment, NodeInfo], None, None]:
        """Iterate over direct children with their info.

        Args:
            validate: If True, validate this is a container (default False)
            reverse: If True, yield in reverse key order (default False)
            strict: If True, raise ``ContainerNotFoundError`` when this
                container was never written (checked only on an empty result)
            owner: Site to name in that error (default this container's site)
            cursor: Start strictly past this key (it does not have to exist)
            limit: Cap on the number of children yielded

        Yields:
            Tuples of (child_key, NodeInfo)

        Raises:
            ContainerNotFoundError: If this container doesn't exist (when validate=True)
            ContainerTypeError: If site is not a container (when validate=True)
            StorageInterfaceError: If context doesn't support reads
        """
        yield from container_ops.iter_children(
            self.site,
            self.ctx,
            validate=validate,
            reverse=reverse,
            strict=strict,
            owner=owner,
            cursor=cursor,
            limit=limit,
        )

    def count_children(
        self, *, validate: bool = False, strict: bool = False, owner: site_.Site | None = None
    ) -> int:
        """Count direct children.

        Args:
            validate: If True, validate this is a container (default False)
            strict: If True, raise ``ContainerNotFoundError`` when this
                container was never written (checked only on an empty result)
            owner: Site to name in that error (default this container's site)

        Returns:
            Number of direct children

        Raises:
            ContainerNotFoundError: If this container doesn't exist (when validate=True)
            ContainerTypeError: If site is not a container (when validate=True)
            StorageInterfaceError: If context doesn't support reads
        """
        return container_ops.count_children(
            self.site, self.ctx, validate=validate, strict=strict, owner=owner
        )

    def has_children(
        self, *, validate: bool = False, strict: bool = False, owner: site_.Site | None = None
    ) -> bool:
        """Whether at least one direct child exists. Costs one row, not a count.

        Args:
            validate: If True, validate this is a container (default False)
            strict: If True, raise ``ContainerNotFoundError`` when this
                container was never written (checked only on an empty result)
            owner: Site to name in that error (default this container's site)

        Raises:
            ContainerNotFoundError: If this container doesn't exist (when validate=True)
            ContainerTypeError: If site is not a container (when validate=True)
            StorageInterfaceError: If context doesn't support reads
        """
        return container_ops.has_children(
            self.site, self.ctx, validate=validate, strict=strict, owner=owner
        )

    # ========================================================================
    # CHILDREN: CREATE (Write operations)
    # ========================================================================

    def create_child_container(
        self,
        key: site_.SiteSegment,
        structure: ContainerStructure,
        protocol: ContainerProtocol,
        *,
        validate: bool = True,
    ) -> Container:
        """Create child container and return Container for it.

        Creates a new container child and returns a Container instance
        pointing to it.

        Idempotent: silent if child container already exists with compatible type.

        Args:
            key: Child key
            structure: Container structure ID
            protocol: Container protocol flags
            validate: If True, validate this is a container (default True)

        Returns:
            Container instance for the child

        Raises:
            ContainerExistsError: If child exists with incompatible type
            ContainerNotFoundError: If this container doesn't exist (when validate=True)
            ContainerTypeError: If this is not a container (when validate=True)
            StorageInterfaceError: If context doesn't support writes
        """
        container_ops.create_child_container(
            self.site,
            key,
            structure,
            protocol,
            self.ctx,
            validate=validate,
        )

        child_site = (*self.site, key)
        return Container(ctx=self.ctx, site=child_site)

    def put_child_primitive(
        self,
        key: site_.SiteSegment,
        value: Value,
        *,
        validate: bool = True,
        validate_parent: bool = True,
    ) -> None:
        """Put primitive child value.

        Creates or updates a primitive child. If child exists as a
        container, raises ContainerTypeError.

        Idempotent: overwrites if already exists.

        Args:
            key: Child key
            value: Primitive value to store
            validate: If True, check child isn't already a container
                (default True).
            validate_parent: If True, validate parent is a container
                (default True). Set to False when the caller has already
                ensured container existence (e.g. via ensure_created()).

        Raises:
            ContainerNotFoundError: If this container doesn't exist (when validate_parent=True)
            ContainerTypeError: If this is not a container (when validate_parent=True),
                or if child exists as a container (when validate=True)
            StorageInterfaceError: If context doesn't support writes
        """
        container_ops.put_child_primitive(
            self.site, key, value, self.ctx, validate=validate, validate_parent=validate_parent
        )

    def put_child_primitive_unsafe(
        self,
        key: site_.SiteSegment,
        value: Value,
    ) -> None:
        """Put primitive child value: raw ctx.put(), no storage validation.

        The caller must guarantee container chain exists and child is
        a primitive. EMPTY is still refused, as on every door.

        Args:
            key: Child key
            value: Primitive value to store

        Raises:
            ValueError: If ``value`` is EMPTY
        """
        container_ops.put_child_primitive_unsafe(self.site, key, value, self.ctx)

    def get_child_primitive(
        self,
        key: site_.SiteSegment,
    ) -> Value | Empty:
        """Get primitive child value with validation.

        Parses markers and asserts child is a primitive. No parent
        validation — reads don't affect container integrity.

        Args:
            key: Child key

        Returns:
            Primitive value or EMPTY if doesn't exist

        Raises:
            ContainerTypeError: If child is a container
            StorageInterfaceError: If context doesn't support reads
        """
        return container_ops.get_child_primitive(self.site, key, self.ctx)

    def get_child_primitive_unsafe(
        self,
        key: site_.SiteSegment,
    ) -> Value | Empty:
        """Get primitive child value — raw ctx.get(), no validation.

        No marker parsing, no type checks. The caller must know the
        child is a primitive.

        Args:
            key: Child key

        Returns:
            Raw value or EMPTY if doesn't exist
        """
        return container_ops.get_child_primitive_unsafe(self.site, key, self.ctx)

    # ========================================================================
    # CHILDREN: DELETE (Write operations)
    # ========================================================================

    def delete_child(
        self,
        key: site_.SiteSegment,
    ) -> None:
        """Delete direct child.

        Idempotent: silent if child doesn't exist.
        If child is a container, deletes all its descendants too.

        Args:
            key: Child key

        Raises:
            ContainerNotFoundError: If this container doesn't exist
            StorageInterfaceError: If context doesn't support writes
        """
        container_ops.delete_child(self.site, key, self.ctx)

    def delete_child_primitive_unsafe(
        self,
        key: site_.SiteSegment,
    ) -> None:
        """Delete primitive child value — raw ctx.delete(), no validation.

        Single ctx.delete() — no parent validation, no get_node_info,
        no descendant cleanup. The caller must know the child is a primitive.

        For validated deletes that handle both primitives and containers
        (including subtree cleanup), use delete_child() instead.

        Args:
            key: Child key
        """
        container_ops.delete_child_primitive_unsafe(self.site, key, self.ctx)

    def move_child_subtree(
        self,
        src_key: site_.SiteSegment,
        dst_key: site_.SiteSegment,
    ) -> None:
        """Move a direct child (with its whole subtree) from src_key to dst_key.

        Rewrites storage entries under src_key to dst_key and deletes the
        originals. Caller must ensure dst_key is empty. Works for both
        primitive and container children.

        Args:
            src_key: Current child key
            dst_key: Target child key
        """
        container_ops.move_child_subtree(self.site, src_key, dst_key, self.ctx)

    def clear_children(self, *, validate: bool = True) -> None:
        """Delete all direct children.

        Removes all children of this container. Container children are
        deleted recursively.

        Idempotent: silent if no children exist.

        Args:
            validate: If True, validate this is a container (default True)

        Raises:
            ContainerNotFoundError: If this container doesn't exist (when validate=True)
            ContainerTypeError: If this is not a container (when validate=True)
            StorageInterfaceError: If context doesn't support writes
        """
        container_ops.clear_children(self.site, self.ctx, validate=validate)

    def clear_children_primitives_unsafe(self) -> None:
        """Delete all direct primitive children.

        Raw scan + delete — no validation, no descendant cleanup.
        The caller must know all children are primitives.
        """
        container_ops.clear_children_primitives_unsafe(self.site, self.ctx)

    def iter_child_primitive_values(
        self,
    ) -> Generator[object, None, None]:
        """Iterate over direct primitive child values.

        Raw storage scan — no marker parsing, no type checks.
        The caller must know all children are primitives.

        Yields:
            Raw primitive values
        """
        yield from container_ops.iter_child_primitive_values(self.site, self.ctx)

    # ========================================================================
    # DESCENDANTS: RECURSIVE READ-ONLY OPERATIONS
    # ========================================================================

    def iter_descendants(
        self,
        *,
        depth: int = -1,
    ) -> Generator[site_.Site, None, None]:
        """Iterate over all descendants.

        Args:
            depth: Depth to traverse (-1=unlimited, 1=children, >1 exact depth match)

        Yields:
            Descendant sites

        Raises:
            ContainerNotFoundError: If this container doesn't exist
            ContainerTypeError: If this is not a container
            StorageInterfaceError: If context doesn't support reads
            ContainerInvalidDepthError: If depth argument is invalid
        """
        yield from container_ops.iter_descendants(self.site, self.ctx, depth=depth)

    def walk_descendants(self) -> Generator[tuple[site_.Site, NodeType], None, None]:
        """Walk over descendant structure.

        Yields:
            Tuples of (site, NodeType) for each descendant

        Raises:
            ContainerNotFoundError: If this container doesn't exist
            ContainerTypeError: If this is not a container
            StorageInterfaceError: If context doesn't support reads
        """
        return container_ops.walk_descendants(self.site, self.ctx)

    # ========================================================================
    # SELF: DESTRUCTIVE OPERATIONS
    # ========================================================================

    def delete(self) -> None:
        """Delete this container and all descendants.

        Idempotent: silent if container doesn't exist.

        Raises:
            ContainerTypeError: If site exists but is not a container
            StorageInterfaceError: If context doesn't support writes

        Warning:
            After deletion, this Container instance becomes invalid.
            Further operations will raise ContainerNotFoundError.
        """
        container_ops.delete_container(self.site, self.ctx)

    # ========================================================================
    # VALIDATION HELPERS
    # ========================================================================

    def validate_compatible(
        self,
        structure: ContainerStructure,
        protocol: ContainerProtocol,
    ) -> None:
        """Validate container matches expected type.

        Checks that this container has the expected structure and protocol.
        Useful when you need to ensure a container is of a specific type.

        Args:
            structure: Expected structure ID
            protocol: Expected protocol flags (bitwise match)

        Raises:
            ContainerNotFoundError: If container doesn't exist
            ContainerTypeError: If type mismatch or malformed data
        """
        validation_ops.validate_compatible(
            self.site,
            structure,
            protocol,
            self.ctx,
        )

    # ========================================================================
    # METADATA: FLAT KEY-VALUE STORAGE AT /m TREE
    # ========================================================================

    def put_metadata(self, key: site_.SiteSegment, value: Value) -> None:
        """Put metadata for this container.

        Metadata is stored in the /m tree parallel to the data tree.
        Metadata must be primitive values (no containers).

        Idempotent: overwrites if already exists.

        Args:
            key: Metadata key
            value: Primitive value to store

        Raises:
            ValueError: If ``value`` is EMPTY (never stored, delete instead)
            ContainerNotFoundError: If this container doesn't exist
            StorageInterfaceError: If context doesn't support writes
        """
        meta_ops.put_metadata(self.site, key, value, self.ctx)

    def get_metadata(self, key: site_.SiteSegment, default: Value | Empty = None) -> Value | Empty:
        """Get metadata value.

        Args:
            key: Metadata key
            default: Default value if not found (defaults to None)

        Returns:
            Metadata value or default if doesn't exist

        Raises:
            ContainerNotFoundError: If this container doesn't exist
            StorageInterfaceError: If context doesn't support reads
        """
        return meta_ops.get_metadata(self.site, key, self.ctx, default)

    def exists_metadata(self, key: site_.SiteSegment) -> bool:
        """Check if metadata key exists.

        Args:
            key: Metadata key to check

        Returns:
            True if metadata exists

        Raises:
            ContainerNotFoundError: If this container doesn't exist
            StorageInterfaceError: If context doesn't support reads
        """
        return meta_ops.exists_metadata(self.site, key, self.ctx)

    def delete_metadata(self, key: site_.SiteSegment) -> None:
        """Delete metadata key.

        Idempotent: silent if metadata doesn't exist.

        Args:
            key: Metadata key to delete

        Raises:
            ContainerNotFoundError: If this container doesn't exist
            StorageInterfaceError: If context doesn't support writes
        """
        meta_ops.delete_metadata(self.site, key, self.ctx)

    def iter_metadata_keys(self) -> Generator[site_.SiteSegment, None, None]:
        """Iterate over metadata keys for this container.

        Yields:
            Metadata keys

        Raises:
            ContainerNotFoundError: If this container doesn't exist
            StorageInterfaceError: If context doesn't support reads
        """
        yield from meta_ops.iter_metadata_keys(self.site, self.ctx)

    # ========================================================================
    # UTILITY METHODS
    # ========================================================================

    def get_child_container(self, key: site_.SiteSegment) -> Container:
        """Get Container instance for child container.

        Convenience method that combines validation and Container creation.

        Args:
            key: Child key

        Returns:
            Container instance for child

        Raises:
            ContainerNotFoundError: If this container or child doesn't exist
            ContainerTypeError: If child is not a container
        """
        child_site = (*self.site, key)
        validation_ops.validate_is_container(child_site, self.ctx)
        return Container(ctx=self.ctx, site=child_site)

    def __repr__(self) -> str:
        """String representation for debugging."""
        return f"<Container(site={self.site})>"

    def __str__(self) -> str:
        """Human-readable string."""
        return f"Container at {self.site}"
