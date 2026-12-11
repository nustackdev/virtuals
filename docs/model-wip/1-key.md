# 1. Keys and Values

The lowest layer is a Store: each Key holds at most one Value. Nothing here is hierarchical. A Key is a sequence of KeySegments, so Keys have prefixes and lengths, but this layer has no notion of parent, Child or Container.

## Definitions

**Def 1.1 (KeySegment).** Seg is a set of KeySegments. KeySegments are only compared for equality.

**Def 1.2 (Key).** Key = Seg*. A Key is a finite sequence of KeySegments. The empty Key ε is the identity of concatenation; it is a Key to compute with (prefixes), but no Store holds a Value at it (Def 1.4).

**Def 1.3 (Value).** Val is a set of Values. This layer gives Values no meaning.

**Def 1.4 (Store).** A Store is a finite partial function σ : Key ⇀ Val with ε ∉ dom σ.

Each Key holds at most one Value; two Keys may hold the same Value. So σ is a function, not a one-to-one correspondence. A Value is content: it has no identity of its own. `42` at one Key and `42` at another are the same Value twice.

## Operations

A Store is read, written and deleted by Key, and lists the Keys with a given prefix. The layer never builds a Key from another one; joining Keys first appears in Layer 2.

## Remarks

**Remark 1.1.** What KeySegments and Values are made of, how they are encoded, and how a Store orders or scans its Keys are outside the model (see [realization.md](realization.md)).
