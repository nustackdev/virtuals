# 4. Consequences

Results that span layers. Each follows from the definitions and laws of documents 1 to 3; none adds a requirement.

## Sites identify, Paths name

**Lemma 4.1 (One way).** There is no map site2path inverse to path2site.
*Proof.* path2site is not injective (Lemma 3.8), and some Translations lose their Address (a set's hash, Remark 3.3), so a Site does not determine a Path, not even within one View.

Every Node has one Site and possibly many Paths. A Site identifies a Node (Lemma 2.4); a Path names one. So:

- Anything that compares, matches or identifies works in Sites: subscriptions and the Keys they deliver, search, deduplication.
- Anything that navigates, reads or writes through Views works in Paths.
- Passage goes from Path to Site only. A system that needs the Path later keeps it from where it started; it cannot recover it from a Site.

Virtuals gives Entries no identity beyond their Site. Identity of things over time belongs to the layers built on top.

## Subtrees

**Lemma 4.2 (Subtrees line up).** For a Path p reaching a View at s:

- every Node reached by an extension of p lies in ↓s (Lemma 3.2);
- assuming Law 3.3 and that every Container below s is a View, every Node in ↓s is reached by an extension of p or lies in an Item (Lemma 3.7).

So the Site subtree of a View is its Path subtree plus Items. Reading or watching the Site subtree sees the View's Entries and its Items, which is how a View observes its own state.

## Depth and patterns

**Lemma 4.3 (Equal depth).** A Path p₀ · q reaches a Site |q| SiteSegments below the root Site, and a Key |q| KeySegments below the root Key (Lemma 3.1, Lemma 2.1).

A **Site Pattern** is a sequence of SiteSegments and wildcards `*`, a `*` matching any one SiteSegment.

**Lemma 4.4 (Wildcards carry over).** A `*` in a Path, meaning any Entry Address, corresponds to a `*` in a Site Pattern, whatever View sits at that level, up to Items: the Site Pattern's `*` also matches Item segments.
*Proof.* Each Address is one SiteSegment (Def 3.4).

**Lemma 4.5 (Literals after a wildcard do not).** After a `*`, a literal Address has no single SiteSegment in general.
*Proof.* The Children matched by `*` may have different View Types, and each translates the Address its own way (Remark 3.3).

When every View on the way translates by identity (the dict family), a Path pattern is a Site Pattern. In general, patterns are written as Site Patterns, and users who subscribe need to know Sites and the Translations of the Views they cross.

## Notifications

Layer 1 delivers the Keys a write touched. A delivered Key is read as the Site whose Key it is; with site2key the identity, the tuple stays the same and only its meaning changes. A View builds a subscription from a Path by translating it forward once, when subscribing; since τ may depend on the Store, the subscription names the Sites the Path reached at that moment (a list's `-1` becomes a fixed index).

## Why one step

Suppose a View translated an Address to two SiteSegments, d · x, through a segment d of its own. Then a pattern `(*, users, *)` over Children of mixed View Types matches the Children whose View takes one step and misses the ones whose View takes two. No Site Pattern covers both, because the pattern cannot know which Children are which. Equal depth (Lemma 4.3), and with it Lemmas 4.4 and 4.2, would fail everywhere above such a View. So one step must hold for every View Type, not most.
