"""Logical keys: marking, dropping on match and delivery, raw kept, reserved signs."""

from __future__ import annotations

import pytest

from virtuals.observers.mem import InMemoryObserver
from virtuals.publishers.mem import InMemoryPublisher
from virtuals.tkv.filter import (
    PrefixFilter,
    WildcardFilter,
)
from virtuals.tkv.observer import (
    DATA_LAYER_SIGN,
    PRIVATE_LAYER_SIGN,
    NotifiedKey,
    SubscriptionOptions,
    SubscriptionRegistry,
    data_layer,
    has_private_layer,
    is_data_layer,
    is_private_layer,
    is_reserved_key,
    logical_key,
    private_layer,
)
from virtuals.tkv.transport import InMemoryTransport


D = data_layer("data")
ORDER = private_layer("order")


# -- marking ------------------------------------------------------------------


def test_signs_are_the_next_rows_of_the_reserved_table():
    assert DATA_LAYER_SIGN == chr(0xE001)
    assert PRIVATE_LAYER_SIGN == chr(0xE002)
    assert D == chr(0xE001) + "data"
    assert ORDER == chr(0xE002) + "order"
    assert is_data_layer(D) and not is_private_layer(D)
    assert is_private_layer(ORDER) and not is_data_layer(ORDER)


@pytest.mark.parametrize("seg", ["__data__", "data", "", "*", 1, chr(0xE000) + "x", "x" + D])
def test_ordinary_segments_are_not_marked(seg):
    assert not is_data_layer(seg)
    assert not is_private_layer(seg)
    assert not is_reserved_key(seg)


def test_reserved_keys():
    assert is_reserved_key(D)
    assert is_reserved_key(ORDER)
    assert is_reserved_key(chr(0xE001))


# -- logical keys -------------------------------------------------------------


def test_logical_key_drops_data_layers_only():
    raw = ("/", "entries", D, "p", "children", D, "c", ORDER, "name")
    assert logical_key(raw) == ("/", "entries", "p", "children", "c", ORDER, "name")


def test_logical_key_returns_unmarked_key_itself():
    raw = ("/", "a", 1)
    assert logical_key(raw) is raw


def test_notified_key_is_logical_and_keeps_raw():
    raw = ("/", D, "a", D, "b")
    key = NotifiedKey(raw)
    assert key == ("/", "a", "b")
    assert hash(key) == hash(("/", "a", "b"))
    assert key.raw == raw
    assert key[1:] == ("a", "b")
    assert repr(key) == repr(("/", "a", "b"))


# -- subscription options -----------------------------------------------------


def test_options_keep_the_filter_as_given():
    f = PrefixFilter(prefix=("/", "a"))
    opts = SubscriptionOptions(f)
    assert opts.filter is f
    assert opts.see_private is False


def test_bookkeeping_opt_in_is_part_of_the_options():
    f = PrefixFilter(prefix=("/",))
    assert SubscriptionOptions(f) != SubscriptionOptions(f, see_private=True)
    assert SubscriptionOptions(f, see_private=True) == SubscriptionOptions(f, see_private=True)


def test_has_private_layer():
    assert has_private_layer(("/", ORDER, "k"))
    assert not has_private_layer(("/", D, "k"))
    assert not has_private_layer(("/", "__order__", 1))


# -- registry -------------------------------------------------------------------


def test_registry_matches_logical_keys_and_gates_bookkeeping_by_opt_in():
    reg = SubscriptionRegistry()
    observer = InMemoryObserver(InMemoryTransport())
    from virtuals.tkv.observer import Subscription

    subs = {
        "names": Subscription(
            SubscriptionOptions(WildcardFilter(pattern=("/", "*", "name"))), observer
        ),
        "any": Subscription(SubscriptionOptions(WildcardFilter(pattern=("/", "*", "*"))), observer),
        "order": Subscription(
            SubscriptionOptions(WildcardFilter(pattern=("/", ORDER, "*")), see_private=True),
            observer,
        ),
        "broad_opt_in": Subscription(
            SubscriptionOptions(PrefixFilter(prefix=("/",)), see_private=True), observer
        ),
    }
    for s in subs.values():
        reg.add(s)

    def hit(raw: tuple) -> set[str]:
        key = NotifiedKey(raw)
        return {n for n, s in subs.items() if s in reg.match(key)}

    assert hit(("/", D, "c", "name")) == {"names", "any", "broad_opt_in"}
    assert hit(("/", ORDER, "okey")) == {"order", "broad_opt_in"}


# -- delivery through a real observer ----------------------------------------


def test_observer_delivers_logical_key_with_raw():
    transport = InMemoryTransport()
    publisher = InMemoryPublisher(transport)
    observer = InMemoryObserver(transport)
    publisher.connect()
    observer.connect()
    try:
        got: list = []
        sub = observer.subscribe(SubscriptionOptions(WildcardFilter(pattern=("/", "*", "name"))))
        sub.bind(got.append)
        hidden: list = []
        observer.subscribe(SubscriptionOptions(PrefixFilter(prefix=("/",)))).bind(hidden.append)
        publisher.notify([("/", D, "c", "name"), ("/", ORDER, "k")])
        publisher.flush(timeout=2.0)
        observer.flush(timeout=2.0)
        assert got == [("/", "c", "name")]
        assert got[0].raw == ("/", D, "c", "name")
        assert hidden == [("/", "c", "name")]
    finally:
        observer.disconnect()
        publisher.disconnect()
