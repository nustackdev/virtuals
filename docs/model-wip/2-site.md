# 2. Sites and Nodes

Layer 2 is a tree. A Site is a place in it; the Node at a Site is a Container, which has a Kind and Children, or a Primitive, which has a Value. A Store holds the tree through site2key, one Key per Node. This layer introduces the first operation on coordinates, appending a step, and the first notion of identity.

## Sites

**Def 2.1 (SiteSegment, Site).** A SiteSegment is an element of Seg. Fix a non-empty s₀ ∈ Seg*, the **root Site**. Site = s₀ · Seg*. The Child Site of s at x is s · x.

Sites and Keys have the same structure but are different concepts: a Key is a coordinate in a flat Store, a Site is a place in a tree.

**Def 2.2 (site2key).** Fix a non-empty k₀ ∈ Key, the **root Key**. Every Site is s₀ · w for exactly one w ∈ Seg*, and

    site2key(s₀ · w) = k₀ · w

k₀ is non-empty because the root Key holds a Value (Def 2.7) and ε holds none (Def 1.4).

**Lemma 2.1 (Line-up of Sites with Keys).** site2key is a bijection Site → k₀ · Seg* that commutes with appending:

    site2key(s · x) = site2key(s) · x

It preserves prefixes, and |site2key(s₀ · w)| = |k₀| + |w|.
*Proof.* Def 2.2.

## Trees

**Def 2.3 (Kind, Marker).** Fix a set Kind, the **Kinds**, and an injective map mark : Kind → Val. Mark = im mark are the **Markers**, Prim = Val ∖ Mark the primitive Values. Extended by the identity on Prim, mark is a bijection

    mark : Kind ⊔ Prim → Val

This layer compares Kinds for equality and gives them no other meaning.

**Def 2.4 (Tree).** A Tree is a finite partial function T : Site ⇀ Kind ⊔ Prim such that, for every Site s and every x ∈ Seg,

    T(s₀) ∈ Kind,    s · x ∈ dom T ⇒ T(s) ∈ Kind

T(s) ∈ Kind implies s ∈ dom T.

**Def 2.5 (Node).** The **Nodes** of T are the Sites in dom T. A Node s is a **Container** of Kind T(s) when T(s) ∈ Kind, and a **Primitive** with Value T(s) when T(s) ∈ Prim.

**Def 2.6 (Children, Descendants).** For a Node s, ch(s) = {x ∈ Seg : s · x ∈ dom T}. The **Children** of s are the Nodes s · x, x ∈ ch(s); its **Descendants** are the Nodes in ↓s ∖ {s}.

So the root is a Container and only Containers have Children (Def 2.4). A Container may have none: an empty Container is a Node, distinct from a Primitive and from no Node at all.

A Value has no identity (Layer 1), and neither does a Kind. A Node's identity is its Site: the same Value at two Sites is two Nodes.

## Trees in a Store

**Def 2.7 (Holding).** The Key of a Node s is site2key(s). A Store σ **holds** a Tree T when

    σ ∘ site2key = mark ∘ T

as partial functions on Site: the Key of a Site holds a Value exactly when the Site is a Node, and then the Value is the Marker of its Kind or its primitive Value. A Store that holds a Tree is well formed.

**Lemma 2.2 (Tree of a Store).** A Store σ holds at most one Tree at the root Key k₀. It holds one exactly when, for every k ∈ k₀ · Seg* and every x ∈ Seg,

    σ(k₀) ∈ Mark,    k · x ∈ dom σ ⇒ σ(k) ∈ Mark

*Proof.* site2key and mark are bijections (Lemma 2.1, Def 2.3), so the only candidate is T = mark⁻¹ ∘ σ ∘ site2key. It is finite, and since site2key commutes with appending, the condition is that of Def 2.4.

From here on, σ is a Store holding the Tree T.

**Lemma 2.3 (Prefix closed).** Every Site that is a proper prefix of a Node is a Container.
*Proof.* Def 2.4, by induction on the difference of lengths.

**Lemma 2.4 (Identity).** Distinct Nodes have distinct Keys, whatever Kind or Value they have.
*Proof.* site2key is injective (Lemma 2.1).

**Lemma 2.5 (Subtree is a prefix).** The Keys of a Node s and its Descendants are exactly the Keys in dom σ with prefix site2key(s).
*Proof.* By Def 2.7, site2key maps dom T onto dom σ ∩ k₀ · Seg*; by Def 2.2, v ≤ w exactly when site2key(v) ≤ site2key(w).

**Lemma 2.6 (Children by depth).** The Keys of the Children of s are the Keys in dom σ with prefix site2key(s) and length |site2key(s)| + 1.
*Proof.* Lemma 2.5 and the lengths of Lemma 2.1.

## Remarks

**Remark 2.1 (Why Markers).** A Tree with an empty Container at s and a Tree with a Primitive at s can have the same Nodes; they differ only in T(s). The Stores holding them have the same Keys and differ only in the Value at site2key(s). So Kinds are written as Values, and no Marker is a primitive Value.

**Remark 2.2.** Keys outside k₀ · Seg* are the Key of no Node, and Def 2.7 puts no condition on them. With another root, the same Store can hold other Trees. The empty Store holds no Tree: the root is always a Node.

**Remark 2.3.** A Primitive's Value may be compound. The Tree stops at the Primitive; the inside of its Value is content, not Nodes.

**Remark 2.4 (Inductive form).** A Tree is the same thing as a Container defined inductively: a Kind together with a finite partial map from Seg to Containers and primitive Values. The Container at s has Kind T(s) and maps each x ∈ ch(s) to the Container or primitive Value at s · x. Def 2.4 is stated on Sites because a Node is then a Site from the start, and holding (Def 2.7) is a single equation.
