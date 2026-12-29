"""Count the umbrellas a genetic-test value-of-information evaluation could use, on a
fitted run. Pooled: counts of umbrellas and nodes only; the per-umbrella list goes to
a workspace-internal TSV in the run directory.

The evaluation (design in progress, 2026-12-29): an umbrella is a kept node with at
least two kept children (its members). Given that a patient is diagnosed somewhere in
the umbrella, the conditional heads give a belief over the members; genes are ranked
by expected information gain under that belief, and the patient's true carrier status
(whole-genome data) is revealed and scored. An umbrella qualifies when enough of its
members have genes to test:

- **gene-linked member**: Mondo links the member, or one of its Mondo descendants, to
  a gene by "has material basis in germline mutation in" (RO:0004003), and that gene
  is in the run's gene vocabulary (HGNC numbers; Mondo links given only as NCBI Gene
  ids cannot be joined and are counted);
- **carrier evidence**: the member's topic holds at least `--min-tokens` expected gene
  tokens on its linked genes (`lambda - eta` in `gated_pc_result.npz`). A model
  quantity, not a patient count: carrier tokens of the member's patients can also land
  in the background or in other topics, so it is a screen, not the power calculation.

Members of an umbrella are rarely balanced: one child often holds most of the
umbrella's patients. Each umbrella's majority share (the largest member's support
over the members' summed support; support counts training documents at the node or
below it) is reported, because a belief that always names the majority member is the
baseline every gain must beat.

Third block, gene-profile recovery (spec 2026-12-29-gene-profile-recovery-design):
nodes selected blind to the links (>= 20 expected gene tokens, any gene), the share of
their gene tokens on linked genes against a corpus-rate null and a swap null.

Second count (single-disease gene testing): every kept node with a linked gene, the
expected tokens its topic holds on those genes, whether its heaviest gene is one of
them, and whether it is rare-tagged.

    PYTHONPATH=charmpheno python3 analysis/cloud/gene_umbrellas.py <run>
        [--min-tokens 20] [--mondo-version V] [--mondo-cache DIR] [--out NAME]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

GERMLINE_GENE = "RO:0004003"
HGNC_PREFIX = "http://identifiers.org/hgnc/"


def direct_gene_links(edges_df) -> tuple[dict, int]:
    """({Mondo curie: set of HGNC numbers} from its own germline links, number of links
    given only as NCBI Gene ids)."""
    g = edges_df.loc[edges_df["relation"] == GERMLINE_GENE, ["subject", "object"]]
    direct: dict = {}
    n_ncbi = 0
    for s, o in zip(g["subject"].astype(str), g["object"].astype(str)):
        if o.startswith(HGNC_PREFIX):
            direct.setdefault(s, set()).add(int(o[len(HGNC_PREFIX):]))
        else:
            n_ncbi += 1
    return direct, n_ncbi


def mondo_gene_links(nodes_df, edges_df) -> tuple[dict, dict, int]:
    """({Mondo curie: set of HGNC numbers} over the node and its Mondo descendants,
    {curie: name}, number of germline links given only as NCBI Gene ids)."""
    direct, n_ncbi = direct_gene_links(edges_df)
    sub = edges_df.loc[edges_df["predicate"] == "biolink:subclass_of", ["subject", "object"]]
    kids: dict = {}
    for s, o in zip(sub["subject"].astype(str), sub["object"].astype(str)):
        kids.setdefault(o, set()).add(s)
    memo: dict = {}

    def genes(n, stack=()):
        if n in memo:
            return memo[n]
        out = set(direct.get(n, ()))
        for k in kids.get(n, ()):
            if k not in stack:
                out |= genes(k, stack + (n,))
        memo[n] = out
        return out
    names = dict(zip(nodes_df["id"].astype(str), nodes_df["name"].astype(str)))
    return {n: genes(n) for n in set(direct) | set(kids)}, names, n_ncbi


def single_nodes(kept, links: dict, direct: dict, tok: dict, vmap: dict, rare: set,
                 min_tokens: float) -> list[dict]:
    """One record per kept node with a linked gene in the vocabulary (single-disease
    gene testing: the node alone, no umbrella). `linked_tokens`: expected gene tokens
    of the node's topic on its linked genes; `share`: their share of the topic's gene
    tokens; `top_linked`: the topic's heaviest gene is a linked gene."""
    out = []
    for n in sorted(kept):
        gs = {g for g in links.get(n, ()) if g in vmap}
        if not gs or n not in tok:
            continue
        row = tok[n]
        lt = float(sum(row[vmap[g]] for g in gs))
        tot = float(row.sum())
        top = int(np.argmax(row))
        out.append({"node": n, "n_genes": len(gs),
                    "direct": bool({g for g in direct.get(n, ()) if g in vmap}),
                    "linked_tokens": lt, "share": lt / tot if tot > 0 else 0.0,
                    "top_linked": top in {vmap[g] for g in gs},
                    "evidenced": lt >= min_tokens, "rare": n in rare})
    return out


def single_lines(recs: list[dict], n_kept: int, min_tokens: float) -> list[str]:
    ev = [r for r in recs if r["evidenced"]]
    lines = [
        f"single nodes: {n_kept} kept; {len(recs)} with a linked gene in the vocabulary "
        f"({sum(r['direct'] for r in recs)} linked directly, the rest only through "
        f"Mondo descendants)",
        f"  topic holds >= {min_tokens:g} expected tokens on its linked genes: {len(ev)} "
        f"(rare-tagged {sum(r['rare'] for r in ev)}; directly linked "
        f"{sum(r['direct'] for r in ev)})",
        f"  >= 10 expected tokens: {sum(1 for r in recs if r['linked_tokens'] >= 10)} "
        f"(rare-tagged {sum(1 for r in recs if r['linked_tokens'] >= 10 and r['rare'])})",
    ]
    if ev:
        lines.append(f"  among the {len(ev)}: the topic's heaviest gene is a linked gene in "
                     f"{sum(r['top_linked'] for r in ev)}; median share of the topic's gene "
                     f"tokens on linked genes {np.median([r['share'] for r in ev]):.2f}; "
                     f"median linked genes {np.median([r['n_genes'] for r in ev]):.0f}")
    return lines


def umbrellas(node_set: dict) -> dict:
    """{kept node: [kept children]} for kept nodes with at least two kept children."""
    ch: dict = {}
    for n, ps in node_set["parents"]:
        for p in ps:
            ch.setdefault(str(p), []).append(str(n))
    return {p: sorted(c) for p, c in ch.items() if len(c) >= 2}


def topic_gene_tokens(run: Path, node_set: dict) -> tuple[dict, dict]:
    """({kept node: (V_gene,) expected gene tokens of its topic}, {HGNC number: gene
    vocab index}). Topic layout: n_bg background topics, then one per kept node in
    engine order (tpn 1)."""
    man = json.loads((run / "manifest.json").read_text())
    names = [str(x) for x in man["domain_names"]]
    m = next(i for i, x in enumerate(names) if "gene" in x.lower())
    n_bg, tpn = int(man["n_bg"]), int(man["tpn"])
    if tpn != 1:
        raise SystemExit(f"gene_umbrellas: needs tpn 1 (one topic per node); got {tpn}")
    lam = np.load(run / "gated_pc_result.npz", mmap_mode="r")[f"lambda_{m}"]
    nodes = [str(x) for x in node_set["nodes"]]
    if lam.shape[0] != n_bg + len(nodes):
        raise SystemExit(f"gene_umbrellas: lambda has {lam.shape[0]} topics, layout "
                         f"{n_bg} + {len(nodes)}")
    eta = float(lam.min())          # the prior floor: a word no token reached
    meta = json.loads((run / "bundle_meta.json").read_text())
    vmap = {int(c): int(i) for c, i in meta["vocab_maps"][m].items()}
    return {n: np.asarray(lam[n_bg + i]) - eta for i, n in enumerate(nodes)}, vmap


def gene_frequencies(run: Path) -> np.ndarray:
    """(V_gene,) each gene's share of all topics' expected gene tokens (background
    included): the corpus-rate null's gene frequencies."""
    man = json.loads((run / "manifest.json").read_text())
    m = next(i for i, x in enumerate(man["domain_names"]) if "gene" in str(x).lower())
    lam = np.asarray(np.load(run / "gated_pc_result.npz", mmap_mode="r")[f"lambda_{m}"])
    col = (lam - lam.min()).sum(axis=0)
    return col / col.sum()


def recovery(kept, links: dict, tok: dict, vmap: dict, freq: np.ndarray, rare: set,
             min_total: float = 20.0) -> list[dict]:
    """Gene-profile recovery (spec 2026-12-29), per selected node. Selection is blind
    to the links: the topic's total expected gene tokens >= `min_total`, and at least
    one linked gene in the vocabulary. `share`: the topic's gene tokens on linked
    genes; `top_linked`: its heaviest gene is linked; `best_rank`: 1 + the genes
    with strictly more tokens than its best linked gene; `null_share`: the
    corpus-rate null's share, `freq` summed over the linked genes."""
    out = []
    for n in sorted(kept):
        if n not in tok:
            continue
        idx = sorted({vmap[g] for g in links.get(n, ()) if g in vmap})
        row = tok[n]
        total = float(row.sum())
        if not idx or total < min_total:
            continue
        best = float(row[idx].max())
        out.append({"node": n, "total": total, "share": float(row[idx].sum()) / total,
                    "top_linked": int(np.argmax(row)) in set(idx),
                    "best_rank": int((row > best).sum()) + 1,
                    "null_share": float(freq[idx].sum()), "rare": n in rare,
                    "linked_idx": idx})
    return out


def add_swap_null(recs: list[dict], tok: dict) -> None:
    """Adds `swap_share` (the topic's share on another selected node's linked genes,
    averaged over every other selected node) and `swap_top` (the fraction of those
    gene sets holding the topic's heaviest gene). nan with one node."""
    for r in recs:
        row = tok[r["node"]]
        total, top = float(row.sum()), int(np.argmax(row))
        others = [o["linked_idx"] for o in recs if o is not r]
        if not others:
            r["swap_share"] = r["swap_top"] = float("nan")
            continue
        r["swap_share"] = float(np.mean([row[ix].sum() / total for ix in others]))
        r["swap_top"] = float(np.mean([top in set(ix) for ix in others]))


def recovery_lines(recs: list[dict]) -> list[str]:
    def block(rs, label):
        if not rs:
            return [f"{label}: 0 nodes"]
        sh = np.array([r["share"] for r in rs])
        nu = np.array([r["null_share"] for r in rs])
        sw = np.array([r.get("swap_share", float("nan")) for r in rs])
        top = sum(r["top_linked"] for r in rs)
        n = len(rs)
        return [
            f"{label}: {n} nodes · median share of gene tokens on linked genes "
            f"{np.median(sh):.2f} · corpus null {np.median(nu):.2f} · swap null "
            f"{np.nanmedian(sw) if np.isfinite(sw).any() else float('nan'):.2f}",
            f"  beats the corpus null in {int((sh > nu).sum())}/{n} · beats the swap null "
            f"in {int((sh > sw).sum())}/{n}",
            f"  heaviest gene linked in {top}/{n} · expected under the corpus null "
            f"{nu.sum():.1f} · under the swap null "
            f"{np.nansum([r.get('swap_top', float('nan')) for r in rs]):.1f} · median rank "
            f"of the best linked gene {np.median([r['best_rank'] for r in rs]):.0f}",
        ]
    rare = [r for r in recs if r["rare"]]
    return ([f"gene-profile recovery, selected: {len(recs)} nodes (rare-tagged {len(rare)}; "
             f"selection: >= 20 expected gene tokens, any gene, and a linked gene)"]
            + block(recs, "all selected") + block(rare, "rare-tagged"))


def qualify(umbs: dict, links: dict, support: dict, tok: dict, vmap: dict,
            min_tokens: float) -> list[dict]:
    """One record per umbrella: members, gene-linked members, members with carrier
    evidence, majority share, linked genes."""
    out = []
    for u, members in sorted(umbs.items()):
        linked, evidenced, genes = [], [], set()
        for c in members:
            gs = {g for g in links.get(c, ()) if g in vmap}
            if not gs:
                continue
            linked.append(c)
            genes |= gs
            if c in tok and sum(float(tok[c][vmap[g]]) for g in gs) >= min_tokens:
                evidenced.append(c)
        sup = [support.get(c, 0) for c in members]
        out.append({"umbrella": u, "n_members": len(members), "n_linked": len(linked),
                    "n_evidenced": len(evidenced), "n_genes": len(genes),
                    "majority_share": (max(sup) / sum(sup)) if sum(sup) else float("nan")})
    return out


def summary_lines(recs: list[dict], rare: set, n_ncbi: int, min_tokens: float) -> list[str]:
    def count(f):
        return sum(1 for r in recs if f(r))
    q2 = [r for r in recs if r["n_evidenced"] >= 2]
    lines = [
        f"umbrellas (kept nodes with >= 2 kept children): {len(recs)}",
        f"  with >= 2 gene-linked members: {count(lambda r: r['n_linked'] >= 2)}",
        f"  with >= 2 members whose topic holds >= {min_tokens:g} expected tokens on "
        f"their linked genes: {len(q2)}",
        f"    of those, the umbrella is rare-tagged: "
        f"{sum(1 for r in q2 if r['umbrella'] in rare)}",
        f"    members in them: {sum(r['n_members'] for r in q2)} "
        f"(evidenced {sum(r['n_evidenced'] for r in q2)}); distinct linked genes summed "
        f"over umbrellas: {sum(r['n_genes'] for r in q2)}",
    ]
    if q2:
        ms = np.array([r["majority_share"] for r in q2])
        lines.append(f"    majority share: median {np.median(ms):.2f} · > 0.5 in "
                     f"{int((ms > 0.5).sum())} · > 0.8 in {int((ms > 0.8).sum())} of {len(q2)}")
    lines.append(f"Mondo germline links given only as NCBI Gene ids (not joinable): {n_ncbi}")
    return lines


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run", type=Path)
    p.add_argument("--min-tokens", type=float, default=20.0)
    p.add_argument("--mondo-version", default="2026-06-02")
    p.add_argument("--mondo-cache", default="data/mondo")
    p.add_argument("--out", default="gene_umbrellas.tsv",
                   help="per-umbrella TSV written inside the run dir (workspace-internal)")
    a = p.parse_args(argv)
    from aou_mondo.ontology import load_mondo
    from aou_mondo.usage import rare_from_nodes
    m = load_mondo(a.mondo_version, a.mondo_cache)
    links, names, n_ncbi = mondo_gene_links(m.nodes_df, m.edges_df)
    rare = set(rare_from_nodes(m.nodes_df)[0])
    ns = json.loads((a.run / "label_dag.json").read_text())["node_set"]
    support = {str(n): int(s) for n, s in ns["support"]}
    tok, vmap = topic_gene_tokens(a.run, ns)
    recs = qualify(umbrellas(ns), links, support, tok, vmap, a.min_tokens)
    print(f"# Gene-test umbrellas: {a.run.name} (Mondo {a.mondo_version}; "
          f"gene vocabulary {len(vmap)}). Counts only.")
    print("\n".join(summary_lines(recs, rare, n_ncbi, a.min_tokens)))
    out = a.run / a.out
    with open(out, "w") as fh:
        fh.write("umbrella\tname\tn_members\tn_linked\tn_evidenced\tn_genes\tmajority_share\n")
        for r in recs:
            fh.write(f"{r['umbrella']}\t{names.get(r['umbrella'], '')}\t{r['n_members']}\t"
                     f"{r['n_linked']}\t{r['n_evidenced']}\t{r['n_genes']}\t"
                     f"{r['majority_share']:.3f}\n")
    print(f"per-umbrella list -> {out} (workspace-internal)")
    direct, _ = direct_gene_links(m.edges_df)
    kept = [str(n) for n in ns["nodes"]]
    srecs = single_nodes(kept, links, direct, tok, vmap, rare, a.min_tokens)
    print("\n".join(single_lines(srecs, len(kept), a.min_tokens)))
    sout = a.run / a.out.replace("umbrellas", "single_nodes")
    with open(sout, "w") as fh:
        fh.write("node\tname\tn_genes\tdirect\tlinked_tokens\tshare\ttop_linked\trare\n")
        for r in srecs:
            fh.write(f"{r['node']}\t{names.get(r['node'], '')}\t{r['n_genes']}\t"
                     f"{int(r['direct'])}\t{r['linked_tokens']:.1f}\t{r['share']:.3f}\t"
                     f"{int(r['top_linked'])}\t{int(r['rare'])}\n")
    print(f"per-node list -> {sout} (workspace-internal)")
    freq = gene_frequencies(a.run)
    rrecs = recovery(kept, links, tok, vmap, freq, rare, 20.0)
    add_swap_null(rrecs, tok)
    print("\n".join(recovery_lines(rrecs)))
    rout = a.run / a.out.replace("umbrellas", "recovery")
    with open(rout, "w") as fh:
        fh.write("node\tname\ttotal\tshare\tnull_share\tswap_share\ttop_linked\t"
                 "best_rank\trare\n")
        for r in rrecs:
            fh.write(f"{r['node']}\t{names.get(r['node'], '')}\t{r['total']:.1f}\t"
                     f"{r['share']:.3f}\t{r['null_share']:.3f}\t{r['swap_share']:.3f}\t"
                     f"{int(r['top_linked'])}\t{r['best_rank']}\t{int(r['rare'])}\n")
    print(f"per-node list -> {rout} (workspace-internal)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
