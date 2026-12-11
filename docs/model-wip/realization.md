# Realization

How virtuals implements the model, and where the code differs from it today. This is the only model document that names code.

## Keys and Values (Layer 1)

- `KeySegment = str | int`, `Key = tuple[KeySegment, ...]` (`tkv/types/key.py`). Bytes are Values, not KeySegments.
- Keys are ordered: every int below every str, ints numerically, strs by code point, Keys lexicographically with a proper prefix before its extensions. Under this order the Keys with a given prefix (a subtree, Lemma 2.5) are one interval starting at the prefix, so a subtree is read with one scan, and its Children (Lemma 2.6) with one depth-limited scan.
- Key codecs encode Keys to bytes and preserve that order. Binary codecs: type tag int `0x01` below str `0x02`, strings as UTF-8 with `\x00` escaped; UTF-8 byte order equals code point order. The string codec tags `[i]` and `[s]`; it breaks tuple order for characters below `.` (a known bug).
- Backends compare encoded Keys bytewise (sqlite `BLOB` keys, lmdb and rocksdb default comparators, the in-memory Store by bisect). Subtree and Child scans use the codec's `upper_bound_of_prefix` and depth-skipping seeks (`StorageScanOptions.max_depth`).

## Sites and Nodes (Layer 2)

- `Site` and `SiteSegment` are aliases of `Key` and `KeySegment` (`loc/site_def.py`): the same tuples, a different concept.
- site2key is the identity. Root Site and root Key: s₀ = k₀ = `("/",)` (`DATA_ROOT`). The codecs refuse the empty Key, and LMDB refuses zero-length keys, so the root needs a non-empty Key. A `Navigator` can be given another root Site, which puts another tree in the same Store.
- Markers (Def 2.3): a Container's Value is `(sentinel, Structure Id, protocol flags, sentinel)` with sentinel U+E000 U+F0000 (two characters) (`container/marker.py`). Disjointness from primitive Values rests on the sentinel being unlikely in real data; a write guard would make it exact. Protocol flags are hints and outside the model.
- Kinds (Def 2.3) are encoded as Structure Ids, ints assigned by View classes (`STRUCTURE`). Layer 2 only stores, reads and compares them: creating an existing Container with the same Structure Id is a no-op, with a different one a conflict (`validate_compatible`).

## Paths and Views (Layer 3)

- `Path`, `PathSegment = (PathAddress, PathSegmentType)` (`loc/path_def.py`).
- The root PathSegment p₀ is not part of a code Path: `Navigator(root_view=..., site=...)` supplies it, defaulting to `("/", EagerDictView)`, and code Paths are the PathSegments after it (`Navigator.open_at_path`).
- The Registry is `ViewRegistry`; `get_view_for_structure` is ν.
- Translation is `normalize_address` today. The name covers two things: Address to Address (a list's `-1` to `2`) and Address to SiteSegment (a set member to its hash). The model calls the second Translation.
- Items are named `__name__` (Def 3.6: R_V is the set of such names for every View Type that keeps Items). Consequences to accept or measure:
  - identity-translating Views must refuse Addresses of that form (Law 3.2);
  - `_` sorts between upper and lower case letters, so Items sit among Entries in a Child scan: listing Entries filters them out, and a Site `*` watch on a View sees Item writes;
  - benchmark Entry iteration on the main backends before and after.

## Where the code differs today

- The indexed dict Views (indexed, log indexed, fractional indexed) keep Entries under an extra segment, `U+E001 data`, breaking Def 3.4. Their order, key and log state sits under `U+E002` segments.
- A separate metadata tree under `"/m"` holds lengths and ring counters (`container/meta_ops.py`); in the model these are Items.
- Because of the extra segment, Layer 1's observer rewrites delivered Keys (`logical_key`, `NotifiedKey`) and hides `U+E002` Keys unless `see_private` is set; `Container.logical_site` serves Views building filters. These go once Def 3.4 holds everywhere.
- `navigate_view` builds Sites directly for a run of PathSegments and skips the parent's Translation, giving wrong Sites under indexed dicts, lists with negative Addresses and kh57 dicts.
- Reserved segments are refused only in Layer 3; Layer 2 accepts them.
