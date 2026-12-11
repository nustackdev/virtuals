"""Entries one step under a view's site, Items beside them.

Every address of a view translates to one segment directly under the view's
own site. A view's own bookkeeping lives there too, as Items named
``__name__``: the indexed dicts' key index, log, order and position rows, a
counted view's ``__len__``, a ring's ``__next__``. So:

- an indexed dict refuses an Item's name as a key, on every write door, and
  never reads, finds or deletes an Item as an Entry;
- every scan over a view's children (iteration, reverse iteration, edges,
  clear, rebuild, the unsafe primitive scan) leaves the Items out;
- a ``*`` watch on an indexed dict's site sees Entry writes as stored;
- ``navigate_view`` steps directly only where the parent's Translation is
  the identity.
"""

from __future__ import annotations

import pytest
from kh57 import kh57

from virtuals._views import (
    ByteArrayView,
    EagerDictView,
    EagerFractionalIndexedDictView,
    EagerIndexedDictView,
    EagerKh57View,
    EagerListView,
    EagerLogIndexedDictView,
    FlatDictView,
    FlatListView,
    FrozenSetView,
    LazyIndexedDictView,
    LightDictView,
    RingView,
    SetView,
    TupleView,
)
from virtuals.loc.path_nav import navigate_view
from virtuals.tkv.filter import WildcardFilter
from virtuals.tkv.observer import SubscriptionOptions


INDEXED = [EagerIndexedDictView, EagerLogIndexedDictView, EagerFractionalIndexedDictView]
ITEM_NAMES = {
    EagerIndexedDictView: {"__keys__"},
    EagerLogIndexedDictView: {"__keys__", "__log__"},
    EagerFractionalIndexedDictView: {"__order__", "__pos__", "__end__"},
}


def _children(view) -> set:
    return set(view.container.iter_child_keys())


# ============================================================================
# LAYOUT
# ============================================================================


@pytest.mark.parametrize("view_cls", INDEXED, ids=lambda c: c.__name__)
def test_indexed_entries_are_one_step_under_the_site(root_view, view_cls):
    view = root_view.ensure_child("v", view_cls)
    view["a"] = 1
    view["b"] = {"n": 2}
    site = view.container.site
    assert view.container.ctx.get((*site, "a")) == 1
    assert view.container.ctx.get((*site, "b", "n")) == 2
    assert view.open_child("b", EagerDictView).container.site == (*site, "b")
    assert view.ITEMS == ITEM_NAMES[view_cls]


@pytest.mark.parametrize("view_cls", INDEXED, ids=lambda c: c.__name__)
def test_indexed_items_are_named_under_the_site(root_view, view_cls):
    view = root_view.ensure_child("v", view_cls)
    view["a"] = 1
    # __end__ is written only once the last row has left
    expected = ITEM_NAMES[view_cls] - {"__end__"}
    assert _children(view) == {"a", *expected}


def test_fractional_end_mark_is_an_item(root_view):
    view = root_view.ensure_child("v", EagerFractionalIndexedDictView)
    view["a"] = 1
    del view["a"]
    assert "__end__" in _children(view)
    assert list(view) == []
    assert len(view) == 0
    view["b"] = 2
    assert list(view) == ["b"]


def test_indexed_key_index_holds_the_keys(root_view):
    view = root_view.ensure_child("v", EagerIndexedDictView)
    view.store({"b": 1, "a": 2})
    site = view.container.site
    ctx = view.container.ctx
    assert [ctx.get((*site, "__keys__", i)) for i in range(2)] == ["b", "a"]
    assert ctx.get((*site, "__keys__", "__len__")) == 2
    assert list(view) == ["b", "a"]
    assert list(reversed(view)) == ["a", "b"]


@pytest.mark.parametrize(
    ("view_cls", "fill", "item"),
    [
        (EagerListView, lambda v: v.extend([1, [2], 3]), "__len__"),
        (FlatListView, lambda v: v.extend([1, 2, 3]), "__len__"),
        (TupleView, lambda v: v.store((1, 2, 3)), "__len__"),
        (ByteArrayView, lambda v: v.store(bytearray(b"abc")), "__len__"),
        (SetView, lambda v: v.store({1, 2, 3}), "__len__"),
        (FrozenSetView, lambda v: v.store({1, 2, 3}), "__len__"),
        (EagerKh57View, lambda v: v.store({1: "a", 2: "b", 3: "c"}), "__len__"),
    ],
    ids=lambda x: getattr(x, "__name__", None),
)
def test_counted_views_keep_len_as_an_item(root_view, view_cls, fill, item):
    view = root_view.ensure_child("v", view_cls)
    fill(view)
    assert view.container.ctx.get((*view.container.site, item)) == 3
    assert len(view) == 3
    assert item in _children(view)
    extracted = view.extract()
    assert len(extracted) == 3
    assert item not in list(view)


def test_lists_iterate_and_reverse_without_the_item(root_view):
    lst = root_view.ensure_child("l", EagerListView)
    lst.extend(["a", {"b": 1}, "c"])
    assert list(lst) == ["a", {"b": 1}, "c"]
    assert next(iter(lst.lazy)) == "a"
    assert list(reversed(lst)) == ["c", {"b": 1}, "a"]
    flat = root_view.ensure_child("f", FlatListView)
    flat.extend(["x", "y"])
    assert list(flat) == ["x", "y"]
    assert list(reversed(flat)) == ["y", "x"]


def test_unsafe_primitive_scan_and_clear_skip_items(root_view):
    flat = root_view.ensure_child("f", FlatListView)
    flat.extend(["x", "y"])
    assert sorted(flat._unsafe_primitive_scan_values()) == ["x", "y"]
    flat._unsafe_primitive_clear()
    assert list(flat.container.iter_child_keys()) == ["__len__"]


def test_ring_edges_skip_next_mark(root_view):
    ring = root_view.ensure_child("r", RingView.of(3))
    ring.extend(["a", "b"])
    ring.clear()
    site = ring.container.site
    assert ring.container.ctx.get((*site, "__next__")) == 2
    assert len(ring) == 0
    assert list(ring) == []
    assert list(reversed(ring)) == []
    ring.extend(["c", "d", "e", "f"])
    assert list(ring.container.iter_child_keys()) == [3, 4, 5, "__next__"]
    assert len(ring) == 3
    assert ring[-1] == "f"
    assert ring[0] == "d"
    assert list(reversed(ring)) == ["f", "e", "d"]
    assert ring[1:] == ["e", "f"]


# ============================================================================
# GUARDS
# ============================================================================


@pytest.mark.parametrize("view_cls", INDEXED, ids=lambda c: c.__name__)
def test_item_name_is_refused_as_a_key(root_view, view_cls):
    view = root_view.open_child("v", view_cls)
    for name in ITEM_NAMES[view_cls]:
        writes = [
            lambda n=name: view.__setitem__(n, 1),
            lambda n=name: view.__setitem__(n, {"x": 1}),
            lambda n=name: view.set_child_container_as(n, {"x": 1}, EagerDictView),
            lambda n=name: view.update({"ok": 1, n: 2}),
            lambda n=name: view.store({"ok": 1, n: 2}),
        ]
        for write in writes:
            with pytest.raises(TypeError, match="item"):
                write()
        # nothing written: the view is still absent
        assert not view.container.exists()


@pytest.mark.parametrize("view_cls", INDEXED, ids=lambda c: c.__name__)
def test_item_name_is_refused_through_child_doors(root_view, view_cls):
    view = root_view.ensure_child("v", view_cls)
    name = sorted(ITEM_NAMES[view_cls])[0]
    with pytest.raises(TypeError, match="item"):
        view.ensure_child(name, EagerDictView)
    navigated = navigate_view(root_view, (("v", view_cls), (name, EagerDictView)))
    with pytest.raises(TypeError, match="item"):
        navigated.ensure_created()


def test_fractional_insert_doors_refuse_item_names(root_view):
    view = root_view.ensure_child("v", EagerFractionalIndexedDictView)
    view["a"] = 1
    for write in (
        lambda: view.append("__pos__"),
        lambda: view.prepend("__order__"),
        lambda: view.insert_after("a", "__end__"),
        lambda: view.set_primitive("__pos__", [1]),
        lambda: view.store(["x", "__order__"]),
    ):
        with pytest.raises(TypeError, match="item"):
            write()
    assert list(view) == ["a"]


@pytest.mark.parametrize("view_cls", INDEXED, ids=lambda c: c.__name__)
def test_item_is_never_read_or_deleted_as_an_entry(root_view, view_cls):
    view = root_view.ensure_child("v", view_cls)
    view["a"] = 1
    view["z"] = 2
    del view["z"]  # leaves the fractional end mark behind
    for name in ITEM_NAMES[view_cls]:
        assert name not in view
        assert view.get(name) is None
        with pytest.raises(KeyError):
            view[name]
        with pytest.raises(KeyError):
            view.lazy[name]
        with pytest.raises(KeyError):
            del view[name]
    assert list(view) == ["a"]
    assert view.extract() == {"a": 1}


@pytest.mark.parametrize("view_cls", INDEXED, ids=lambda c: c.__name__)
def test_clear_and_rebuild_leave_items_alone(root_view, view_cls):
    view = root_view.ensure_child("v", view_cls)
    view.store({"a": 1, "b": {"n": 1}})
    view.clear()
    assert len(view) == 0
    assert _children(view) <= ITEM_NAMES[view_cls]
    view.store({"c": 1, "d": {"n": 2}})
    root_view.rebuild_bookkeeping()
    assert list(view) == ["c", "d"]
    assert len(view) == 2
    assert view.extract() == {"c": 1, "d": {"n": 2}}


def test_rebuild_finds_bypass_entries_but_not_items(root_view):
    view = root_view.ensure_child("v", EagerIndexedDictView)
    view["a"] = 1
    view.container.put_child_primitive("b", 2)  # a bypass write: not in the key index
    assert list(view) == ["a"]
    view.rebuild_bookkeeping()
    assert list(view) == ["a", "b"]


def test_lazy_indexed_reads_entries_one_step(root_view):
    view = root_view.ensure_child("v", EagerIndexedDictView)
    view["a"] = {"n": 1}
    lazy = root_view.open_child("v", LazyIndexedDictView)
    assert lazy["a"].container.site == (*view.container.site, "a")


# ============================================================================
# WATCH
# ============================================================================


@pytest.mark.parametrize("view_cls", INDEXED, ids=lambda c: c.__name__)
def test_child_wildcard_on_indexed_site_sees_raw_entry_keys(view_cls):
    from tests.support.observed import Hooks, observed_storage

    with observed_storage() as observed:
        h = Hooks(*observed, view_cls=view_cls)
        h.write(lambda v: v.store({"a": 1}))
        site = ("/", "v")
        h.watch("star", SubscriptionOptions(WildcardFilter(pattern=(*site, "*"))))

        hits = h.run(lambda v: v.__setitem__("b", 2))
        assert (*site, "b") in hits["star"]
        assert all(type(k) is tuple for k in hits["star"])

        hits = h.run(lambda v: v.__setitem__("a", 10))
        assert hits["star"] == [(*site, "a")]


@pytest.mark.parametrize(
    ("view_cls", "fill", "add", "entry"),
    [
        (EagerListView, ["a"], lambda v: v.append("b"), 1),
        (FlatListView, ["a"], lambda v: v.append("b"), 1),
        (SetView, {"a"}, lambda v: v.add("b"), None),
        (EagerKh57View, {1: "a"}, lambda v: v.__setitem__(2, "b"), kh57(2)),
        (ByteArrayView, b"a", lambda v: v.append(98), 1),
    ],
    ids=lambda p: getattr(p, "__name__", ""),
)
def test_children_watch_skips_len_and_len_watch_sees_it(view_cls, fill, add, entry):
    from tests.support.observed import Hooks, observed_storage

    with observed_storage() as observed:
        h = Hooks(*observed, view_cls=view_cls)
        h.write(lambda v: v.store(fill))
        h.watch_view(
            children=lambda v: v.on_children_change(),
            length=lambda v: v.on_len_change(),
            change=lambda v: v.on_change(),
        )
        hits = h.run(add)
        assert len(hits["children"]) == 1
        assert "__len__" not in {k[-1] for k in hits["children"]}
        if entry is not None:
            assert hits["children"][0][-1] == entry
        assert [k[-1] for k in hits["length"]] == ["__len__"]
        assert "__len__" in {k[-1] for k in hits["change"]}


@pytest.mark.parametrize("view_cls", INDEXED, ids=lambda c: c.__name__)
def test_indexed_children_watch_sees_entries_only_and_order_watch_the_order(view_cls):
    from tests.support.observed import Hooks, observed_storage

    with observed_storage() as observed:
        h = Hooks(*observed, view_cls=view_cls)
        h.write(lambda v: v.store({"a": 1}))
        site = ("/", "v")
        h.watch_view(
            children=lambda v: v.on_children_change(),
            order=lambda v: v.on_order_change(),
        )

        hits = h.run(lambda v: v.__setitem__("b", 2))
        assert hits["children"] == [(*site, "b")]
        assert hits["order"]
        assert all(k[len(site)] in ITEM_NAMES[view_cls] for k in hits["order"])

        hits = h.run(lambda v: v.__setitem__("a", 10))
        assert hits["children"] == [(*site, "a")]
        assert hits["order"] == []


def test_ring_children_watch_skips_next_mark():
    from tests.support.observed import Hooks, observed_storage

    with observed_storage() as observed:
        h = Hooks(*observed, view_cls=RingView.of(2))
        h.write(lambda v: v.append("a"))
        h.watch_view(children=lambda v: v.on_children_change())
        hits = h.run(lambda v: v.clear())
        assert "__next__" not in {k[-1] for k in hits["children"]}
        assert hits["children"]


def test_views_without_items_watch_children_with_a_bare_wildcard(root_view):
    view = root_view.open_child("d", EagerDictView)
    assert view.on_children_change().filter == WildcardFilter(pattern=(*view.container.site, "*"))


# ============================================================================
# NAVIGATION
# ============================================================================


def test_navigate_view_uses_parent_translation(root_view):
    """Regression: the fast path once checked the CHILD's type, not the parent's Translation."""
    lst = root_view.ensure_child("l", EagerListView)
    lst.extend([{"n": 0}, {"n": 1}])
    k = root_view.ensure_child("k", EagerKh57View)
    k[7] = {"n": 7}
    idx = root_view.ensure_child("i", EagerIndexedDictView)
    idx["a"] = {"n": 2}

    # A dict child is "static" for any key, but the list parent translates -1.
    last = navigate_view(lst, ((-1, EagerDictView),))
    assert last.container.site == (*lst.container.site, 1)
    assert last.extract() == {"n": 1}
    last = navigate_view(root_view, (("l", EagerListView), (-1, EagerDictView)))
    assert last.container.site == (*lst.container.site, 1)

    # The kh57 parent translates 7 to its code.
    seven = navigate_view(k, ((7, EagerDictView),))
    assert seven.container.site == (*k.container.site, kh57(7))
    assert seven.extract() == {"n": 7}
    seven = navigate_view(root_view, (("k", EagerKh57View), (7, EagerDictView)))
    assert seven.container.site == (*k.container.site, kh57(7))

    a = navigate_view(root_view, (("i", EagerIndexedDictView), ("a", EagerDictView)))
    assert a.container.site == (*idx.container.site, "a")
    assert a.extract() == {"n": 2}
    assert a.parent.parent is root_view


def test_navigate_view_matches_open_child_on_every_step(root_view):
    idx = root_view.ensure_child("i", EagerLogIndexedDictView)
    inner = idx.ensure_child("p", EagerListView)
    inner.append({"x": 1})
    path = (("i", EagerLogIndexedDictView), ("p", EagerListView), (-1, EagerDictView))
    view = navigate_view(root_view, path)
    opened = (
        root_view.open_child("i", EagerLogIndexedDictView)
        .open_child("p", EagerListView)
        .open_child(-1, EagerDictView)
    )
    assert view.container.site == opened.container.site
    assert view.extract() == {"x": 1}


NESTABLE = [
    (EagerDictView, ["a", 1, True]),
    (EagerListView, [0, 1, -1]),
    (TupleView, [0, 1, -1]),
    (EagerKh57View, [0, 7]),
    (EagerIndexedDictView, ["a", 1]),
    (EagerLogIndexedDictView, ["a", 1]),
    (EagerFractionalIndexedDictView, ["a", 1]),
]


def _fill(view_cls):
    if view_cls in (EagerListView, TupleView):
        return ["x", "y"]
    if view_cls is EagerKh57View:
        return {0: "x", 7: "y"}
    return {"a": 1, 1: 2}


@pytest.mark.parametrize(
    ("view_cls", "addresses"), NESTABLE, ids=lambda p: getattr(p, "__name__", "")
)
def test_navigate_view_fast_path_equals_child_site(root_view, view_cls, addresses):
    """For every nestable view, navigation lands where the parent's Translation says."""
    root_view["p"] = _fill(view_cls)
    parent = root_view.open_child("p", view_cls)
    for address in addresses:
        nav = navigate_view(root_view, (("p", view_cls), (address, EagerDictView)))
        assert nav.container.site == parent.child_site(address), (view_cls, address)


@pytest.mark.parametrize(
    "leaf_cls", [FlatDictView, LightDictView, FlatListView, ByteArrayView], ids=lambda c: c.__name__
)
def test_navigate_through_a_leaf_view_raises(root_view, leaf_cls):
    with pytest.raises(TypeError):
        navigate_view(root_view, (("z", leaf_cls), (0, EagerDictView)))
