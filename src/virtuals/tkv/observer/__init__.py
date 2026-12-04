"""Observer module.

Provides subscription capabilities for storage changes with:
- Flexible filtering (import from storage.filter)
- Decoupled subscriptions from callbacks (subscribe once, bind/unbind)
- Efficient pattern matching via SubscriptionRegistry
- Logical keys: views' data layers dropped, bookkeeping hidden (see ``logical``)
"""

from __future__ import annotations

from ._deliver_local import deliver_local
from .exceptions import (
    ObserverConnectionError,
    ObserverError,
    ObserverSubscriptionError,
    ObserverValidationError,
)
from .logical import (
    DATA_LAYER_SIGN,
    PRIVATE_LAYER_SIGN,
    NotifiedKey,
    data_layer,
    has_private_layer,
    is_data_layer,
    is_private_layer,
    is_reserved_key,
    logical_key,
    private_layer,
)
from .observer import ObserverProtocol
from .registry import SubscriptionRegistry
from .subscription import (
    Subscription,
)
from .types import (
    SubscriptionCallback,
    SubscriptionOptions,
    SubscriptionReceiver,
)


__all__ = [
    "DATA_LAYER_SIGN",
    "PRIVATE_LAYER_SIGN",
    "NotifiedKey",
    "ObserverConnectionError",
    "ObserverError",
    "ObserverProtocol",
    "ObserverSubscriptionError",
    "ObserverValidationError",
    "Subscription",
    "SubscriptionCallback",
    "SubscriptionOptions",
    "SubscriptionReceiver",
    "SubscriptionRegistry",
    "data_layer",
    "deliver_local",
    "has_private_layer",
    "is_data_layer",
    "is_private_layer",
    "is_reserved_key",
    "logical_key",
    "private_layer",
]
