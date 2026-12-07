"""``child_site`` gives the stored site of the child at an address, data layer included.

A plain dict keeps children right under its own site. The composite views
(indexed, log indexed, fractional indexed) keep them under a marked data
layer, so the stored site carries that segment and ``logical_key`` of it is
the path a reader sees. The address is normalized as reads and writes
normalize it (a negative index, a kh57 key). The site must be where the
child is really stored.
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
from virtuals.tkv.observer import data_layer, logical_key


DATA_VIEWS = [
    EagerIndexedDictView,
    EagerLogIndexedDictView,
    EagerFractionalIndexedDictView,
]
ALL_VIEWS = [EagerDictView, *DATA_VIEWS]


@pytest.mark.parametrize("view_cls", ALL_VIEWS, ids=lambda c: c.__name__)
def test_logical_of_child_site_is_logical_path(root_view, view_cls):
    rows = root_view.ensure_child("rows", view_cls)
    rows["k"] = "v"
    site = rows.child_site("k")
    assert logical_key(site) == (*rows.container.site, "k")


@pytest.mark.parametrize("view_cls", DATA_VIEWS, ids=lambda c: c.__name__)
def test_child_site_holds_data_layer(root_view, view_cls):
    rows = root_view.ensure_child("rows", view_cls)
    assert rows.child_site("k") == (*rows.container.site, data_layer("data"), "k")


def test_plain_dict_child_site_has_no_data_layer(root_view):
    rows = root_view.ensure_child("rows", EagerDictView)
    assert rows.child_site("k") == (*rows.container.site, "k")


@pytest.mark.parametrize("view_cls", ALL_VIEWS, ids=lambda c: c.__name__)
def test_child_site_is_where_child_is_stored(root_view, view_cls):
    rows = root_view.ensure_child("rows", view_cls)
    rows["k"] = {"name": "x"}
    child = Container(ctx=rows.container.ctx, site=rows.child_site("k"))
    assert child.exists()
    assert rows.open_child("k", EagerDictView).container.site == rows.child_site("k")


@pytest.mark.parametrize("view_cls", DATA_VIEWS, ids=lambda c: c.__name__)
def test_nested_child_site_keeps_every_data_layer(root_view, view_cls):
    outer = root_view.ensure_child("outer", view_cls)
    inner = outer.ensure_child("p", view_cls)
    inner["c"] = "v"
    site = inner.child_site("c")
    assert site == (
        *outer.container.site,
        data_layer("data"),
        "p",
        data_layer("data"),
        "c",
    )
    assert logical_key(site) == (*root_view.container.site, "outer", "p", "c")


def test_child_site_needs_no_child(root_view):
    rows = root_view.ensure_child("rows", EagerIndexedDictView)
    assert "missing" not in rows
    assert logical_key(rows.child_site("missing")) == (*rows.container.site, "missing")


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
