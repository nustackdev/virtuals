"""Deleting a subtree drops its views' Items too, on every backend.

A view keeps its bookkeeping (a list's ``__len__``, a ring's ``__next__``,
an indexed dict's ``__keys__``) as Items under its own site, so a site
deleted through its parent (``del d[k]``, ``clear``, ``store``) takes them
with it: a view of another type opened later at the same site starts clean.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from virtuals._views import EagerDictView, EagerIndexedDictView, EagerListView, RingView, SetView
from virtuals.codecs import BinaryCodec
from virtuals.container import Container
from virtuals.navigator import Navigator


if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from virtuals.tkv.storage import StorageProtocol


@pytest.fixture(params=["mem", "sqlite", "lmdb", "rocksdb"])
def storage(request: pytest.FixtureRequest, tmp_path: Path) -> Generator[StorageProtocol]:
    if request.param == "mem":
        from virtuals.storages.mem import InMemoryStorage

        s = InMemoryStorage(codec=BinaryCodec())
    elif request.param == "sqlite":
        from virtuals.storages.sqlite import SQLiteStorage

        s = SQLiteStorage(path=tmp_path / "kv.sqlite", codec=BinaryCodec())
    elif request.param == "lmdb":
        from virtuals.storages.lmdb import LMDBStorage

        s = LMDBStorage(path=tmp_path / "l", codec=BinaryCodec(), map_size=2**26)
    else:
        from virtuals.storages.rocksdb import RocksDBStorage

        s = RocksDBStorage(path=tmp_path / "db", codec=BinaryCodec())
    s.open()
    try:
        yield s
    finally:
        s.close()


def test_delete_drops_counter_before_reuse_as_set(storage):
    """A list of 3 with a nested list, deleted, reopened as SetView: len is 1."""
    nav = Navigator(storage)
    with storage.transaction() as tx:
        d = nav.root(tx).open_child("d", EagerDictView)
        d["l"] = [1, 2, [3]]
        assert tx.get(("/", "d", "l", "__len__")) == 3
        assert tx.get(("/", "d", "l", 2, "__len__")) == 1

    with storage.transaction() as tx:
        del nav.root(tx).open_child("d", EagerDictView)["l"]

    with storage.transaction() as tx:
        s = nav.root(tx).open_child("d", EagerDictView).open_child("l", SetView)
        assert not s.container.exists()
        s.ensure_created()
        assert len(s) == 0
        s.add(5)
        assert len(s) == 1
        assert not Container(ctx=tx, site=(*s.container.site, 2)).exists()


def test_delete_drops_ring_mark(storage):
    """An emptied ring keeps ``__next__``; deleting the ring drops it, numbering restarts."""
    nav = Navigator(storage)
    ring_cls = RingView.of(3)
    with storage.transaction() as tx:
        ring = nav.root(tx).ensure_child("r", ring_cls)
        ring.extend(["a", "b"])
        ring.clear()
        assert tx.get(("/", "r", "__next__")) == 2

    with storage.transaction() as tx:
        del nav.root(tx)["r"]

    with storage.transaction() as tx:
        ring = nav.root(tx).ensure_child("r", ring_cls)
        ring.append("x")
        assert list(ring.container.iter_child_keys()) == [0]


def test_delete_leaves_sibling_items_alone(storage):
    nav = Navigator(storage)
    with storage.transaction() as tx:
        root = nav.root(tx)
        root["d"] = [1]
        root["dd"] = [1, 2]
        root.ensure_child("idx", EagerIndexedDictView)["a"] = 1

    with storage.transaction() as tx:
        del nav.root(tx)["d"]

    with storage.snapshot() as snap:
        root = nav.root(snap)
        assert snap.get(("/", "dd", "__len__")) == 2
        assert root.open_child("dd", EagerListView).extract() == [1, 2]
        assert list(root.open_child("idx", EagerIndexedDictView)) == ["a"]
        assert not root.open_child("d", EagerListView).container.exists()


def test_clear_and_store_drop_child_items(storage):
    nav = Navigator(storage)
    with storage.transaction() as tx:
        d = nav.root(tx).open_child("d", EagerDictView)
        d.store({"a": [1, 2, 3]})

    with storage.transaction() as tx:
        nav.root(tx).open_child("d", EagerDictView).store({"a": {"y": 2}})

    with storage.snapshot() as snap:
        a = nav.root(snap).open_child("d", EagerDictView).open_child("a", EagerDictView)
        assert a.extract() == {"y": 2}
        assert len(a) == 1
