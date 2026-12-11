# View Layer — Design Philosophy

The view layer adds **data structure semantics** to hierarchical containers.

It interprets containers as familiar Python collections (dict, list, set) while delegating all storage operations to the Container API.

## Core Design

### Thin Wrappers, No State

Views are stateless. They hold no data — only a reference to a Container and a Registry.

```python
@attrs.frozen
class ViewBase:
    container: Container  # Delegates storage ops
    registry: ViewRegistry  # Handles nested type mapping
```

Every read goes to storage. Every write goes to storage. Views are lenses, not caches.

### Protocol-Based Capabilities

Views define their own interfaces. No mandatory base protocol.

A view implements what makes sense for its semantics:

| View | Key Protocols |
| ------ | -------------- |
| `DictView` | `Subscriptable`, `Assignable`, `Containable`, `Convertible` |
| `ListView` | `Subscriptable`, `Appendable`, `Insertable`, `Poppable` |
| `SetView` | `Addable`, `Removable`, `Containable` |
| `QueueView` | `Appendable`, `Poppable` |

Capability protocols are runtime-checkable:

```python
if isinstance(view, Convertible):
    data = view.extract()

if isinstance(view, Nestable):
    child = view.open_child("users", DictView)
```

No inheritance hierarchy. Just composition.

### View Identity

Each view has two class-level attributes:

```python
class DictView(ViewBase):
    STRUCTURE = ContainerStructure(1)  # Storage marker
    PROTOCOL = ContainerProtocol.MAPPING | ContainerProtocol.MUTABLE
    CONTAINER_CLS = dict  # Python type association
```

**STRUCTURE** — unique ID stored with container data. Used to recreate the correct view when reading.

**PROTOCOL** — optional bitflags for debugging/visualization. Not enforced.

**CONTAINER_CLS** — Python type this view represents. Enables automatic nested handling.

## Registry: Type Resolution

Registry solves bidirectional mapping:

| Direction | Lookup | Purpose |
| ----------- | -------- | --------- |
| Writing | `dict` → `DictView` | Store Python value |
| Reading | `structure=1` → `DictView` | Extract stored data |

```python
registry = ViewRegistry()
registry.register(DictView)   # structure=1, type=dict
registry.register(ListView)   # structure=2, type=list

# Writing: Python type → View
view_class = registry.get_view_for_type(dict)

# Reading: Structure ID → View
view_class = registry.get_view_for_structure(1)
```

Registry enables recursive handling. A DictView storing a list automatically creates a ListView for the nested data.

## Address Normalization

Views translate user-facing addresses to storage keys.

```python
# ListView: negative indices → positive
tasks[-1]  # becomes tasks[len(tasks) - 1]

# DictView: passthrough
users["alice"]  # stays "alice"
```

The `normalize_address` hook centralizes this translation:

```python
class ListView(ViewBase):
    def normalize_address(self, address: int) -> int:
        if address < 0:
            return len(self) + address
        return address
```

Views own address semantics. Container sees only normalized keys.

## Population and Extraction

Views handle bidirectional conversion between Python values and storage.

**Population** (Python → Storage):

```python
users["alice"] = {
    "name": "Alice",
    "tags": ["python", "rust"]
}
# Registry: dict → DictView, list → ListView
# Creates nested containers automatically
```

**Extraction** (Storage → Python):

```python
data = users.extract()
# Returns: {"alice": {"name": "Alice", "tags": ["python", "rust"]}}
# Registry reconstructs correct types from structure IDs
```

Two capability protocols:

- `Initializable` — can store Python values (`store()`)
- `Convertible` — can extract to Python values (`extract()`)

## Length Tracking

Two strategies for `__len__`:

**Stored counter** — an Item named `__len__` directly under the view's site,
beside its Entries, O(1) access. Child scans of these views skip it by name:

```python
class MetadataBasedChildrenCountBase:
    def __len__(self) -> int:
        return self.container.get_child_primitive_unsafe("__len__")

    def _increment_length(self):
        # Called after add operations
```

**Live counting** — iterates children, always accurate:

```python
class LiveChildrenCountBase:
    def __len__(self) -> int:
        return sum(1 for _ in self.container.iter_child_keys())
```

Live counting costs one child scan, and the scan seeks over each child's
subtree (`StorageScanOptions.max_depth`), so it is O(children), not
O(descendants). Metadata counting makes every insert and delete read and
write one shared key, which serializes concurrent writers of the same
collection and can lose updates on backends that do not track reads.
Dicts (`DictView`, `FlatDictView`, `LightDictView`) count live for that
reason; positional views (lists, tuples) keep the counter since it is their
index bound; sets keep it for O(1) length.

## Navigation

Views support traversal:

```python
# Open root view
users = DictView.open_root(ctx)

# Navigate to child
alice = users.open_child("alice", DictView)

# Navigate to parent
parent = alice.open_parent()

# Open at path
view = DictView.open_at(
    (("users", DictView), ("alice", DictView)),
    "profile",
    ctx
)
```

Navigation preserves registry context. Child views use parent's registry.

Every child view also keeps a reference to the view it was opened from
(`view.parent`, `None` for a root). Opening children is pure navigation and
builds that chain in memory without touching storage.

## Child Creation

The container layer never creates parents. Children are created through
their parent view:

```python
rows = root.ensure_child("rows", DictView)   # open, create if missing
row = rows.ensure_child("r1", DictView)
```

- `ensure_child(address, view)` is idempotent: it opens an existing child,
  or creates a missing one one step under the parent's site (the parent's
  Translation of the address), runs its internal layout, then
  calls the parent's `_on_child_created(address)` once.
- `ensure_created()` on a missing child view asks its parent to create it,
  recursively up the chain. Only a root creates itself.
- `_on_child_created` is where a view keeps its own books: `SetView`,
  `FrozenSetView` and `Kh57View` bump `__len__`, `IndexedDictView` and
  `LogIndexedDictView` record the key. Positional views (lists, tuples,
  bytearrays) and live-counting views (`DictView`, `FlatDictView`,
  `LightDictView`) leave it alone. A new primitive child fires the same hook.
- Unsafe primitive writes skip the hook: a new key written that way is not
  counted or indexed. `view.rebuild_bookkeeping()` rebuilds counters and
  indexes from storage for a view and its whole subtree.

## Naming Conventions

### Nouns

| Term | Meaning |
| ------ | --------- |
| `view` | The lens through which container is accessed |
| `address` | User-facing location (may be `-1`, `"alice"`, etc.) |
| `path` | Sequence of typed navigation segments |
| `structure` | Storage marker identifying view type |

### Words to Avoid

- ~~key~~ → use `address` (key is storage/container layer)
- ~~site~~ → use `path` (site is container layer)
- ~~type~~ → use `structure` when referring to storage identity

## Context Handling

Views require explicit storage context:

```python
# Read-only snapshot
with storage.snapshot() as snap:
    users = DictView.open_root(snap)
    data = users.extract()

# Read-write transaction
with storage.transaction() as tx:
    users = DictView.open_root(tx)
    users["alice"] = {"name": "Alice"}
```

No implicit transactions. No global state.

## What View Does NOT Do

### No Storage Operations

View doesn't handle:

- KV storage access
- Encoding/decoding
- Transaction management
- Byte-level operations

These are Storage (Layer 1) responsibilities.

### No Hierarchy Enforcement

View doesn't handle:

- Parent validation
- Container creation rules
- Type consistency across tree

These are Container (Layer 2) responsibilities.

### No Application Logic

View doesn't handle:

- Domain validation
- Business rules
- Application constraints
- Schema enforcement

These are application-level responsibilities.

### No Caching

View doesn't:

- Cache reads
- Buffer writes
- Maintain dirty state
- Track changes internally

Every operation hits storage. Views are passthrough.

---

Familiar interface, explicit delegation, type-aware nesting.
