"""Layer 3: Views - Data structure abstractions over containers.

Views provide familiar Python data structure interfaces (dict, list, set, etc.)
while delegating all storage operations to the Container API (Layer 2).

Core components:
- View: Base class for all views
- ViewRegistry: Type mapping between Python types and view classes
- Bases: Capability implementation bases for Views
"""

from __future__ import annotations

from .base import ViewBase, is_view_key
from .bases import (
    ChildNavigationBase,
    ChildNestedGetBase,
    ChildNestedSetBase,
    ChildPrimitiveSetBase,
    Faceted,
    ItemNamesGuardBase,
    KeyedChildrenCountBase,
    LazyChildReadBase,
    LiveChildrenCountBase,
    MetadataBasedChildrenCountBase,
    PrimitiveOpsBase,
    UnsafePrimitiveOpsBase,
)
from .bases_observable import (
    ChildObservableBase,
    DescendantsObservableBase,
    ObservableBase,
    entries_change,
    item_change,
)
from .exceptions import (
    AddressNotFoundError,
    IndexNotFoundError,
    KeyNotFoundError,
    ViewError,
    ViewOperationError,
    ViewRegistryError,
)
from .registry import ViewRegistry
from .view import View


__all__ = [  # noqa: RUF022
    "AddressNotFoundError",
    "IndexNotFoundError",
    "KeyNotFoundError",
    "ChildNavigationBase",
    "ChildNestedGetBase",
    "ChildNestedSetBase",
    "ChildPrimitiveSetBase",
    "Faceted",
    "LazyChildReadBase",
    "PrimitiveOpsBase",
    "UnsafePrimitiveOpsBase",
    "ChildObservableBase",
    "DescendantsObservableBase",
    "ItemNamesGuardBase",
    "KeyedChildrenCountBase",
    "LiveChildrenCountBase",
    "MetadataBasedChildrenCountBase",
    "ObservableBase",
    "ViewRegistryError",
    "View",
    "ViewBase",
    "ViewError",
    "ViewOperationError",
    "ViewRegistry",
    "is_view_key",
    "entries_change",
    "item_change",
]
