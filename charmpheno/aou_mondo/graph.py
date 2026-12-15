"""Plain DAG walks over `{parent: [children]}` / `{child: [parents]}` adjacencies.

Copied from spark-vi (`charmpheno:claude/dismech-ribbon:spark-vi/spark_vi/dag/ops.py`,
CHARMPheno commit f1eaa28) so this package depends on neither spark-vi nor networkx.
Semantics are unchanged. Pure Python; ids are kept as given.
"""
from __future__ import annotations


def descendants(child_adj: dict, root) -> set:
    """Proper descendants of `root` over a `{parent: [children]}` adjacency, as a set.

    Matches `networkx.descendants`, which Monarch's original mondo2omop used."""
    seen: set = set()
    stack = list(child_adj.get(root, ()))
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        stack.extend(child_adj.get(node, ()))
    return seen


def parent_adjacency(child_adj: dict) -> dict:
    """`{child: [parents]}` from `{parent: [children]}`. Parents are deduped and sorted
    so every downstream walk is deterministic."""
    out: dict = {}
    for parent, children in child_adj.items():
        for c in children:
            out.setdefault(c, []).append(parent)
    return {c: sorted(set(ps)) for c, ps in out.items()}


def ancestor_closure(term, parent_adj: dict) -> set:
    """The reflexive is-a closure of `term`: itself plus every transitive parent.
    Set-based, so a diamond is visited once and a malformed cycle terminates."""
    out = {term}
    stack = list(parent_adj.get(term, ()))
    while stack:
        p = stack.pop()
        if p in out:
            continue
        out.add(p)
        stack.extend(parent_adj.get(p, ()))
    return out


class AncestorMemo:
    """Memoized strict-ancestor sets over one `parent_adj`, shared across many queries
    (tie reduction and the guards ask about the same terms repeatedly)."""

    def __init__(self, parent_adj: dict):
        self._parent_adj = parent_adj
        self._memo: dict = {}

    def strict(self, term) -> set:
        if term not in self._memo:
            self._memo[term] = ancestor_closure(term, self._parent_adj) - {term}
        return self._memo[term]

    def is_ancestor(self, anc, term) -> bool:
        """True when `anc` is a strict is-a ancestor of `term`."""
        return anc in self.strict(term)

    def comparable(self, a, b) -> bool:
        """True when one of `a`, `b` is an ancestor of the other, or they are equal."""
        return a == b or self.is_ancestor(a, b) or self.is_ancestor(b, a)
