"""``child_site`` gives the stored site of the child at an address: one step under the view.

Every view translates an address to exactly one segment directly under its
own site. Dicts and the indexed dicts (indexed, log indexed, fractional
indexed) use the address as it is; the others normalize it as reads and
writes do (a negative index, a kh57 key). The site must be where the child
is really stored.
"""

from __future__ import annotations

import pytest
from kh57 import kh57

from virtuals._views import (
    EagerDictView,
    EagerFractionalIndexedDictView,
    EagerIndexedDictView,
    EagerKh57View,
    EagerListView,
    EagerLogIndexedDictView,
    RingView,
    TupleView,
)
from virtuals.container import Container


INDEXED_VIEWS = [
    EagerIndexedDictView,
    EagerLogIndexedDictView,
    EagerFractionalIndexedDictView,
]
ALL_VIEWS = [EagerDictView, *INDEXED_VIEWS]


@pytest.mark.parametrize("view_cls", ALL_VIEWS, ids=lambda c: c.__name__)
def test_child_site_is_one_step_under_the_view(root_view, view_cls):
    rows = root_view.ensure_child("rows", view_cls)
    assert rows.child_site("k") == (*rows.container.site, "k")


@pytest.mark.parametrize("view_cls", ALL_VIEWS, ids=lambda c: c.__name__)
def test_child_site_is_where_child_is_stored(root_view, view_cls):
    rows = root_view.ensure_child("rows", view_cls)
    rows["k"] = {"name": "x"}
    child = Container(ctx=rows.container.ctx, site=rows.child_site("k"))
    assert child.exists()
    assert rows.open_child("k", EagerDictView).container.site == rows.child_site("k")


@pytest.mark.parametrize("view_cls", INDEXED_VIEWS, ids=lambda c: c.__name__)
def test_nested_child_site_is_one_step_per_level(root_view, view_cls):
    outer = root_view.ensure_child("outer", view_cls)
    inner = outer.ensure_child("p", view_cls)
    inner["c"] = "v"
    assert inner.child_site("c") == (*root_view.container.site, "outer", "p", "c")


def test_child_site_needs_no_child(root_view):
    rows = root_view.ensure_child("rows", EagerIndexedDictView)
    assert "missing" not in rows
    assert rows.child_site("missing") == (*rows.container.site, "missing")


@pytest.mark.parametrize("view_cls", ALL_VIEWS, ids=lambda c: c.__name__)
def test_primitive_is_stored_at_child_site(root_view, view_cls):
    rows = root_view.ensure_child("rows", view_cls)
    rows["k"] = "v"
    assert rows.container.ctx.get(rows.child_site("k")) == "v"


def test_list_child_site_normalizes_a_negative_index(root_view):
    rows = root_view.ensure_child("rows", EagerListView)
    rows.extend(["a", "b", "c"])
    assert rows.child_site(-1) == (*rows.container.site, 2)
    assert rows.container.ctx.get(rows.child_site(-1)) == "c"


def test_list_child_site_out_of_range_raises(root_view):
    rows = root_view.ensure_child("rows", EagerListView)
    rows.append("a")
    with pytest.raises(IndexError):
        rows.child_site(-2)


def test_tuple_child_site_normalizes_a_negative_index(root_view):
    rows = root_view.ensure_child("rows", TupleView)
    rows.store(("a", "b"))
    assert rows.child_site(-1) == (*rows.container.site, 1)
    assert rows.container.ctx.get(rows.child_site(-1)) == "b"


def test_kh57_child_site_encodes_the_key(root_view):
    rows = root_view.ensure_child("rows", EagerKh57View)
    rows[7] = "v"
    assert rows.child_site(7) == (*rows.container.site, kh57(7))
    assert rows.container.ctx.get(rows.child_site(7)) == "v"


@pytest.mark.parametrize(
    "view_cls", [EagerListView, EagerKh57View, *ALL_VIEWS], ids=lambda c: c.__name__
)
def test_open_child_opens_at_child_site(root_view, view_cls):
    rows = root_view.ensure_child("rows", view_cls)
    address = 0 if view_cls is EagerListView else 3 if view_cls is EagerKh57View else "k"
    if view_cls is EagerListView:
        rows.append({"name": "x"})
    else:
        rows[address] = {"name": "x"}
    child = rows.open_child(address, EagerDictView)
    assert child.container.site == rows.child_site(address)
    assert child.extract() == {"name": "x"}


def test_ring_has_no_child_site():
    assert not hasattr(RingView, "child_site")
