"""Watches see logical paths through views that keep a data layer.

A plain dict ``entries`` holds plain dict rows ``p``; each row holds a
``children`` view that keeps its rows under a marked data layer (ordered,
log or indexed). A pattern written in logical terms from the outside,
``entries.on_descendants_change("*", "children", "*", "name")``, must hear
``entries/p/children/c/name`` and get exactly that key, with the stored key
on ``.raw``. Bookkeeping rows never reach a logical pattern; the view's own
order watch still hears them.
"""

from __future__ import annotations

import pickle

import pytest
from tests.support.observed import Hooks, observed_storage

from virtuals._views import (
    EagerDictView,
    EagerFractionalIndexedDictView,
    EagerIndexedDictView,
    EagerLogIndexedDictView,
)
from virtuals.tkv.filter import Filter
from virtuals.tkv.observer import (
    NotifiedKey,
    SubscriptionOptions,
    data_layer,
    is_data_layer,
    is_private_layer,
    private_layer,
)


DATA_VIEWS = [
    EagerFractionalIndexedDictView,
    EagerLogIndexedDictView,
    EagerIndexedDictView,
]
ALL_VIEWS = [*DATA_VIEWS, EagerDictView]


def _children(entries, p: str, view_cls: type):
    return entries.ensure_child(p, EagerDictView).ensure_child("children", view_cls)


def _setup(observed, view_cls: type) -> Hooks:
    h = Hooks(*observed, view_cls=EagerDictView, address="entries")

    def build(entries) -> None:
        for p in ("p1", "p2"):
            kids = _children(entries, p, view_cls)
            kids["c1"] = {"name": f"{p}-c1", "size": 1}
            kids["c2"] = {"name": f"{p}-c2", "size": 2}

    h.write(build)
    return h


@pytest.mark.parametrize("view_cls", ALL_VIEWS, ids=lambda c: c.__name__)
def test_outer_descendant_watch_hears_logical_path(view_cls):
    with observed_storage() as observed:
        h = _setup(observed, view_cls)
        h.watch_view(names=lambda v: v.on_descendants_change("*", "children", "*", "name"))

        def rename(entries) -> None:
            _children(entries, "p1", view_cls)["c2"] = {"name": "renamed", "size": 2}

        hits = h.run(rename)
        site = ("/", "entries")
        assert hits["names"] == [(*site, "p1", "children", "c2", "name")]
        key = hits["names"][0]
        assert isinstance(key, NotifiedKey)
        assert not any(is_data_layer(s) or is_private_layer(s) for s in key)
        if view_cls is EagerDictView:
            assert key.raw == tuple(key)
        else:
            assert key.raw == (*site, "p1", "children", data_layer("data"), "c2", "name")


@pytest.mark.parametrize("view_cls", DATA_VIEWS, ids=lambda c: c.__name__)
def test_inner_and_outer_watch_see_same_paths(view_cls):
    with observed_storage() as observed:
        h = _setup(observed, view_cls)
        with h.storage.snapshot() as snap:
            entries = h.view(snap)
            kids = entries.open_child("p1", EagerDictView).open_child("children", view_cls)
            h.watch("outer", entries.on_descendants_change("p1", "children", "*", "size"))
            h.watch("inner", kids.on_descendants_change("*", "size"))
            h.watch("child", kids.on_child_change("c1"))
            h.watch("outer_child", entries.on_child_change("p1"))

        def resize(entries) -> None:
            _children(entries, "p1", view_cls)["c1"] = {"name": "p1-c1", "size": 9}

        hits = h.run(resize)
        expected = [("/", "entries", "p1", "children", "c1", "size")]
        assert hits["outer"] == expected
        assert hits["inner"] == expected
        assert ("/", "entries", "p1", "children", "c1", "size") in hits["child"]
        assert hits["outer_child"]  # a write under p1 is a change of p1


def test_nested_data_layers_compose():
    """An ordered view inside another ordered view: each drops its own layer."""
    with observed_storage() as observed:
        h = Hooks(*observed, view_cls=EagerFractionalIndexedDictView, address="outer")

        def build(outer) -> None:
            inner = outer.ensure_child("a", EagerFractionalIndexedDictView)
            inner["x"] = {"name": "one"}

        h.write(build)
        h.watch_view(
            deep=lambda v: v.on_descendants_change("*", "*", "name"),
            outer_children=lambda v: v.on_children_change(),
        )
        with h.storage.snapshot() as snap:
            inner = h.view(snap).open_child("a", EagerFractionalIndexedDictView)
            h.watch("inner_children", inner.on_children_change())
            h.watch("inner_desc", inner.on_descendants_change("*", "name"))

        def rename(outer) -> None:
            outer.ensure_child("a", EagerFractionalIndexedDictView)["x"] = {"name": "two"}

        hits = h.run(rename)
        logical = ("/", "outer", "a", "x", "name")
        assert hits["deep"] == [logical]
        assert hits["inner_desc"] == [logical]
        d = data_layer("data")
        assert hits["deep"][0].raw == ("/", "outer", d, "a", d, "x", "name")
        assert hits["outer_children"] == []
        assert hits["inner_children"] == []

        def add(outer) -> None:
            outer.ensure_child("a", EagerFractionalIndexedDictView)["y"] = {"name": "new"}

        hits = h.run(add)
        assert hits["deep"] == [("/", "outer", "a", "y", "name")]
        assert len(hits["inner_children"]) == 1  # the inner order row, named by the inner view
        assert hits["inner_children"][0][:4] == ("/", "outer", "a", private_layer("order"))
        assert hits["outer_children"] == []  # the outer order did not change


def test_logical_pattern_never_hears_order_rows():
    """A move touches only order rows: a logical wildcard stays quiet."""
    view_cls = EagerFractionalIndexedDictView
    with observed_storage() as observed:
        h = _setup(observed, view_cls)
        h.watch_view(
            any_field=lambda v: v.on_descendants_change("*", "children", "*", "*"),
            any_child=lambda v: v.on_descendants_change("*", "children", "*"),
            row=lambda v: v.on_child_change("p1"),
        )
        with h.storage.snapshot() as snap:
            kids = h.view(snap).open_child("p1", EagerDictView).open_child("children", view_cls)
            h.watch("order", kids.on_children_change())
            h.watch("change", kids.on_change())

        hits = h.run(lambda entries: _children(entries, "p1", view_cls).move_first("c2"))
        assert hits["any_field"] == []
        assert hits["any_child"] == []
        assert hits["row"] == []  # order is heard through the view's own watches
        assert len(hits["order"]) == 2
        # the view's own on_change opts in to bookkeeping: order rows and the
        # position row, never a data row
        assert hits["change"]
        assert all(is_private_layer(k[4]) for k in hits["change"])


def test_user_key_named_like_bookkeeping_does_not_alias():
    """A user child called ``__order__`` is data, never the order layer."""
    view_cls = EagerFractionalIndexedDictView
    with observed_storage() as observed:
        h = Hooks(*observed, view_cls=view_cls, address="v")
        h.write(lambda v: v.store({"a": 1}))
        h.watch_view(
            fake=lambda v: v.on_child_change("__order__"),
            order=lambda v: v.on_children_change(),
        )
        hits = h.run(lambda v: v.move_first("a"))
        assert hits["fake"] == []

        hits = h.run(lambda v: v.__setitem__("__order__", 5))
        assert hits["fake"] == [("/", "v", "__order__")]


@pytest.mark.parametrize("view_cls", ALL_VIEWS, ids=lambda c: c.__name__)
@pytest.mark.parametrize("sign", [0xE001, 0xE002], ids=["data", "private"])
def test_user_keys_cannot_carry_a_reserved_sign(view_cls, sign):
    fake = chr(sign) + "data"
    with observed_storage() as observed:
        h = Hooks(*observed, view_cls=view_cls, address="v")
        with pytest.raises(TypeError, match="reserved"):
            h.write(lambda v: v.__setitem__(fake, 1))
        with pytest.raises(TypeError, match="reserved"):
            h.write(lambda v: v.__setitem__("ok", {"nested": {fake: 1}}))
        with pytest.raises(TypeError, match="reserved"):
            h.write(lambda v: v.update({fake: 1}))
        h.write(lambda v: v.__setitem__("ok", 1))
        with h.storage.snapshot() as snap:
            view = h.view(snap)
            assert fake not in view
            assert view.get(fake) is None
            assert list(view) == ["ok"]


def test_notified_key_pickles_with_raw():
    raw = ("/", data_layer("data"), "a")
    key = NotifiedKey(raw)
    back = pickle.loads(pickle.dumps(key))  # noqa: S301
    assert back == ("/", "a")
    assert back.raw == raw


class _UnderFilter(Filter):
    """A filter class the dispatcher has never seen: every key under ``root``.

    Defined only here, so nothing in the notification path can know its
    shape. It is written against logical keys, like every filter.
    """

    def __init__(self, root: tuple) -> None:
        self.root = root

    def matches(self, key) -> bool:
        return tuple(key[: len(self.root)]) == self.root

    def __hash__(self) -> int:
        return hash(("under", self.root))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _UnderFilter) and other.root == self.root


def test_custom_filter_class_sees_logical_keys_and_no_bookkeeping():
    """A new filter type works through nested marked views with no help."""
    with observed_storage() as observed:
        h = Hooks(*observed, view_cls=EagerFractionalIndexedDictView, address="outer")

        def build(outer) -> None:
            inner = outer.ensure_child("a", EagerFractionalIndexedDictView)
            inner["x"] = {"name": "one"}
            inner["y"] = {"name": "two"}

        h.write(build)
        with h.storage.snapshot() as snap:
            inner = h.view(snap).open_child("a", EagerFractionalIndexedDictView)
            root = inner.container.logical_site
        assert root == ("/", "outer", "a")
        h.watch("custom", SubscriptionOptions(_UnderFilter(root)))

        def inner_of(outer):
            return outer.ensure_child("a", EagerFractionalIndexedDictView)

        hits = h.run(lambda outer: inner_of(outer).__setitem__("x", {"name": "renamed"}))
        assert hits["custom"] == [("/", "outer", "a", "x", "name")]
        d = data_layer("data")
        assert hits["custom"][0].raw == ("/", "outer", d, "a", d, "x", "name")

        # A move writes only bookkeeping rows: the custom filter hears nothing.
        hits = h.run(lambda outer: inner_of(outer).move_first("y"))
        assert hits["custom"] == []

        # An insert writes data and bookkeeping: only the data reaches it.
        hits = h.run(lambda outer: inner_of(outer).__setitem__("z", 3))
        assert hits["custom"] == [("/", "outer", "a", "z")]
        assert all(not is_private_layer(s) for k in hits["custom"] for s in k.raw)
