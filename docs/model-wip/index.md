# The virtuals model

Draft, Dec 10 2026.

## Abstract

Virtuals stores structured data in a flat Store of tuple Keys. It gives users two ways to locate data: a **Path**, which navigates through Views in their own terms (a dict key, a list index such as `-1`), and a **Site**, which is a Node's place in a tree. Paths are how users read and write. Sites are how anything that has to match or identify data works: subscriptions, delivered notifications, search. Users meet both, so the two must line up in a way that is simple enough to reason about by hand.

This document defines the three layers that produce these coordinate systems: Keys and Values, Sites and Nodes, Paths and Views. Each layer is built from the one below it and knows nothing of the ones above it. A single law, stated once per layer boundary, makes each layer's coordinates line up with the one below: a parent's coordinate plus one step maps to the parent's lower coordinate plus the parent's Translation of that step. Most properties users rely on (equal depth, subtrees that match, identity of Nodes, why Translation only goes from Path to Site) follow from that law as lemmas.

## Why two coordinate systems

A Path is a name. Several Paths can name the same Entry (list Addresses `2` and `-1` in a list of three), and some Views translate Addresses in ways that lose information (a set stores a hash of its member). So a Path cannot be recovered from where it leads.

A Site is a place. Every Node has exactly one Site. Two different Sites are two different Nodes.

Anything that compares, matches or identifies therefore works in Sites. Notifications are the clearest case: they are matched against stored Keys at the lowest layer, which knows nothing of Views, and a pattern such as `(*, users, *)` cannot be turned into a Path once a `*` has crossed Children of different View Types. Users who subscribe or listen read Sites. Users who navigate write Paths. The model's job is to make the passage from one to the other predictable.

## Layers

| Layer | Coordinate | One step | What is there | Document |
|---|---|---|---|---|
| 1 | Key | KeySegment | Values | [1-key.md](1-key.md) |
| 2 | Site | SiteSegment | Nodes: Containers and Primitives | [2-site.md](2-site.md) |
| 3 | Path | PathSegment (Address, type) | Views and their Entries | [3-path.md](3-path.md) |

Each layer is defined using only the layers before it. [4-consequences.md](4-consequences.md) collects results that span layers. [realization.md](realization.md) maps the model to the virtuals code; the model documents never refer to code.

## Notation

- Defined terms are capitalized (Key, Site, View, Entry). The same word in lowercase has its plain English meaning.
- X* is the set of finite sequences over X, with concatenation · and the empty sequence ε. |w| is the length of w.
- v ≤ w means v is a prefix of w. ↓w is the set of sequences with prefix w.
- f : X ⇀ Y is a partial function; dom f is where it is defined, im f its image.
- A ⊔ B is a disjoint union.
- Definitions, laws and lemmas are numbered per document (Def 2.3, Law 3.1, Lemma 4.2).

## Running example

One dict at the root holding `{"users": {"alice": {"tags": ["py", "rust"]}}}`, where `users` and `alice` are dicts and `tags` is a list.

| Path | Site | Key | Holds |
|---|---|---|---|
| `(/)` | `(/)` | `(/)` | Marker: dict |
| `(/, users)` | `(/, users)` | `(/, users)` | Marker: dict |
| `(/, users, alice)` | `(/, users, alice)` | `(/, users, alice)` | Marker: dict |
| `(/, users, alice, tags)` | `(/, users, alice, tags)` | `(/, users, alice, tags)` | Marker: list |
| `(/, users, alice, tags, 0)` | `(/, users, alice, tags, 0)` | `(/, users, alice, tags, 0)` | `"py"` |
| `(/, users, alice, tags, 1)` or `(/, users, alice, tags, -1)` | `(/, users, alice, tags, 1)` | `(/, users, alice, tags, 1)` | `"rust"` |

The root Site is `(/)` and the root PathSegment is `(/, dict)`; both are configuration (Def 2.1, Def 3.1). All three columns have the same structure and different meanings. A Site and its Key are the same tuple, read at different layers (Def 2.2 with k₀ = s₀). A Path is written by its Addresses only; each PathSegment also carries an expected type (Def 3.1), so the Path to `tags` is `((/, dict), (users, dict), (alice, dict), (tags, list))`. The last row shows two Paths reaching one Site.

## Not in the model

- How Keys are encoded to bytes, how backends order and scan them, transactions
- How notifications are transported and matched (the model only says what they are matched against)
- What Markers look like in storage, and how Items are named (realization)
- Layers above Views (refs, shapes)
