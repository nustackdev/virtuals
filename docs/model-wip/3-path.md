# 3. Paths and Views

Layer 3 is where users work. A View gives a Container the behaviour of a data structure (a dict, a list, a set) and its own way of naming what it holds: Addresses. A Path is a sequence of Addresses, each one interpreted by the View it arrives at. A View holds no data; everything it shows is read from the Store.

A View's Container has two kinds of Children. **Entries** are what the View holds for the user: reached by Addresses, extracted, iterated. **Items** are what the View keeps for itself (a length, an order, a log): stored next to the Entries, named by their SiteSegment, never reached by an Address.

This layer is built from Layer 2 but is not implied by it. The tree does not know which Containers are dicts; the View layer reads that from Structure Ids through its own Registry.

## Paths

**Def 3.1 (Address, PathSegment, Path).** Addr is the set of Addresses: any value some View accepts (a dict key, a list index such as `-1`, a set member). A PathSegment is a pair (a, T) of an Address and an expected type: a View Type or a primitive Value type. Fix a PathSegment p₀, the **root PathSegment**. Path = p₀ · PathSegment*: the root PathSegment followed by any PathSegments. The Child Path of p at (a, T) is p · (a, T).

This mirrors Def 2.1: a Site always starts with the root Site s₀, a Path always starts with the root PathSegment p₀. Which ones they are is configuration, not model.

## Views

**Def 3.2 (View Type, Registry).** 𝒱 is a set of View Types. The Registry is a partial map ν : Sid ⇀ 𝒱. It belongs to this layer.

**Def 3.3 (View).** A Container s whose Structure Id is registered is a View, of type V_s = ν(sid(s)). It is "the View at s". A View is identified by its Site (Lemma 2.4).

**Def 3.4 (Translation).** Each View Type V has an Address set A_V ⊆ Addr and a set R_V ⊆ Seg of Item segments. For every Store and every View at s of type V it gives a Translation

    τ_s : A_V ⇀ Seg

sending an Address to **one** SiteSegment. τ_s may depend on the Store (a list's negative Addresses depend on its length).

## The law

**Law 3.1 (Line-up of Paths with Sites).** The map path2site : Path ⇀ Site is defined by

    path2site(p₀) = s₀
    path2site(p · (a, T)) = path2site(p) · τ_{path2site(p)}(a)

where the second line is defined when path2site(p) is a View and a ∈ dom τ_{path2site(p)}.

No View translates the root PathSegment: no View sits above the root. Its Address reaches the root Site by definition, just as the root Site is fixed by definition in Layer 2.

This is Lemma 2.1 again, one layer up: a parent's coordinate plus one step maps to the parent's lower coordinate plus the parent's Translation of that step. In Layer 2 the Translation is the identity; here each View brings its own. The weight of the law is in Def 3.4: a Translation produces exactly one SiteSegment, so every step of a Path is one step of the tree.

## Entries and Items

Fix a View at s of type V.

**Def 3.5 (Entry).** An Address a ∈ dom τ_s whose Site s · τ_s(a) is a Node is an Entry Address, and that Node is an **Entry**. An Entry is a View if it is a registered Container, a Primitive otherwise. An Address in dom τ_s whose Site is not a Node is **vacant**: writing through it creates the Entry.

**Def 3.6 (Item).** The **Items** of the View are the Children s · x with x ∈ R_V, together with their Descendants. Items are named by SiteSegment, not by Address.

**Law 3.2 (Separation).** For every Store, im τ_s ∩ R_V = ∅.

No Address translates to an Item segment, vacant Addresses included, so no write through a Path can land on an Item.

**Law 3.3 (Cover).** **Open.** Every Child of a View's Site is an Entry or an Item: ch(s) ⊆ im τ_s ∪ R_V.

Without it a Child may exist that no Path reaches and that is not an Item either (a stray). Recommended: adopt it, so that every Child of a View's Site is accounted for, and Site users can tell what any Child is.

## Lemmas

**Lemma 3.1 (Depth).** |path2site(p₀ · q)| = |s₀| + |q|.
*Proof.* Induction on p with Def 3.4.

**Lemma 3.2 (Prefixes).** If p ≤ q then path2site(p) ≤ path2site(q).
*Proof.* Each step of Law 3.1 extends the Site.

**Lemma 3.3 (One step).** If path2site(p · (a, T)) is defined, it is a Child Site of path2site(p).
*Proof.* Law 3.1 and Def 3.4.

**Lemma 3.4 (Paths stop at Primitives).** A Path extends only through Views. A Path to a Primitive, or to a Container without a View, has no extension.
*Proof.* The second line of Law 3.1 requires path2site(p) to be a View.

**Lemma 3.5 (Vacant only at the end).** If path2site(p) is defined but is not a Node, then every proper prefix of p reaches a View, and p is vacant at its last Address only.
*Proof.* Lemma 3.4 and Lemma 2.3.

**Lemma 3.6 (Paths never reach Items).** For every Path p, path2site(p) is not inside an Item of any View it passes through.
*Proof.* Induction on p: each step adds τ(a), never in R by Law 3.2, and each later step stays below an Entry (Lemma 3.3).

**Lemma 3.7 (Reachability).** Assume Law 3.3 and that every Container below s₀ is a View. Every Node below s₀ is either path2site(p) for some Path p, or lies in an Item.
*Proof.* Induction on depth. A Child of a View is an Entry or an Item (Law 3.3); an Entry at s · τ_s(a) extends the Path reaching s by a.

**Lemma 3.8 (Aliases).** path2site need not be injective: several Paths may reach one Site.
*Proof.* Example: in a list of three, Addresses 2 and -1 translate to the same SiteSegment.

**Lemma 3.9 (Down to Keys).** Let path2key = site2key ∘ path2site. Then path2key(p · (a, T)) = path2key(p) · τ_{path2site(p)}(a).
*Proof.* Law 3.1 and Lemma 2.1.

## Remarks

**Remark 3.1.** The type in a PathSegment plays no part in path2site. It is an assertion about what the step reaches: the View Type of an Entry View, or the Value type of a Primitive.

**Remark 3.2 (Opaque Containers).** **Open.** ν is partial. A Container whose Structure Id has no View Type is still a Node with Descendants, but no Path enters it (Lemma 3.4). Recommended: allow it, since the Registry belongs to this layer and the Store cannot promise every reader knows every id; such a Container is opaque, not an error.

**Remark 3.3 (Kinds of Translation).**

| View | τ(a) | Notes |
|---|---|---|
| dict | a | identity |
| list, tuple | a if a ≥ 0, len + a if a < 0 | depends on the Store; a and a − len are aliases |
| set | a hash of a | loses a; equal members share one Entry |
| kh57 dict | kh57(a) | an encoding of ints |
| ring | a sequence number found from the oldest or newest Entry | depends on the Store; the sequence numbers are never Addresses |

**Remark 3.4.** Items are a View's own state. They live in the Store and are plain to Site users, who can read them like any Node; Paths cannot reach them. The View defines what they mean.

**Remark 3.5.** An Entry's subtree belongs to that Entry's View: its Children are that View's Entries and Items. So a View's Items sit among its own Children and below them, never inside an Entry.
