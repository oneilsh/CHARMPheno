"""The world and corpus of the realistic gate-schedule simulator.

What this builds
----------------
`build_world` makes one synthetic corpus whose answer is known per token, for comparing
variants of the DAG-gated LDA's leaves-first gate schedule (background timing x
open-time seed rule). The design, and the calls this module follows, are in
[the spec](../../docs/superpowers/specs/2026-12-26-realistic-gate-schedule-simulator-design.md)
("Decisions made", and "Calls made after the builder check", calls 1, 2, 6 and 7).
The structure comes from two public, disclosure-cleared sources, so it is measured, not
guessed:

- the AllOfUs-on-Mondo usage export (`mondo_usage.json`, pinned to one commit of the
  dashboard branch, `USAGE_REF`): the Mondo DAG, each node's count and each node's
  mapped OMOP standard concepts. The count, per the export's `meta.count_rule`, is of
  "distinct persons attributed to the most specific mapped Mondo term reachable:
  source-exact (same_as), else standard-exact (condition_concept_id), else nearest
  mapped SNOMED ancestor via concept_ancestor" (`meta.count_space` `source_climb`,
  `meta.min_cell` 20). Per the export's README at that commit (exp 0122), each
  (Mondo label, source code) cell is published at the midpoint of its 20-wide AllOfUs
  bin (1-20 as 10, 21-40 as 30, ...) and a label's count is the sum of its cells, so
  every count is a multiple of 10. The README calls these counts of diagnoses: a
  person with two of a label's source codes is in two of its cells, so a count is
  not strictly the "distinct persons" `count_rule` names;
- the Hugging Face LDA topics (`oneilsh/lda_pasc`, top 1,000 concepts of each of 300
  topics, with their usage shares): the common codes and their co-occurrence.

Nothing comes from a CHARMPheno fit or the dashboard demo topics (the spec's
anti-goal: circularity).

Each planted feature, and why it is there
-----------------------------------------
- **Whole top-level branches of the real DAG** (`DEFAULT_BRANCHES`), kept through the
  real node-set rules (`fit_node_set`: support threshold, transitive reduction,
  single-child splice). The first simulator's 19-node, height-3 tree never pruned,
  spliced or starved a block; a real sub-DAG has heights to about 8, about a fifth of
  its kept nodes with two or more parents, and many nodes near the threshold, which
  is where the gate schedule's late openers live. Nodes whose whole subtree has no
  persons are left out (no document can reach them); zero-count nodes with counted
  descendants stay as interior nodes with no labels of their own.
- **Labels drawn in proportion to the real counts.** Closure support is then a sum
  over the subtree, as in the real data, and the scale-down keeps the real skew (a
  few huge nodes, many near the threshold). Documents labelled only at interior
  nodes arise wherever the export attributes persons to an interior Mondo label: these are
  the documents the background-timing variants act on.
- **Half the documents unlabelled** (spec call 2): a whole-population background,
  so the background block is not hidden inside the top-level node blocks.
- **Comorbid documents** (`multilabel_rate`, swept in phase 3): a second label drawn in
  proportion to count x (floor + cosine similarity of the two nodes' Hugging Face
  topic profiles), never an ancestor or descendant of the first. Conditions whose codes
  load on the same topics co-occur, as in the topics themselves; the floor keeps
  unrelated pairs possible. A comorbid document's closure spans two lines of
  descent, so words of one line can only go to the other, or to the background,
  while one line's blocks are still closed.
- **A background that is a mixture of real topics.** Each document's background is
  Dirichlet(`BG_CONCENTRATION` x usage share) over the Hugging Face topics, so
  code-level comorbidity (the common codes a patient's other problems bring) is
  built in, at real rates. The background is what a node block most easily absorbs.
- **Node topics in three parts** (spec call 1): a node's planted distribution is
  - its *specific* concepts, 60% of its mass: what should stay with the node. These
    are its real mapped codes (spec call 6): its OMOP standard concepts, then the
    standard concepts of the source codes the export attributes to it, by persons,
    up to `MAX_SPECIFIC` for kept nodes (`UsageNode.codes`; the topics are over
    `condition_occurrence` concepts, and a node's patients carry more than the one
    concept Mondo maps). A kept node with fewer than `MIN_SPECIFIC` is padded from
    the concepts that co-load most with its family on the Hugging Face topics, so a
    node's recovery does not move in steps of one word. A dropped node has no block
    to score: it keeps only its `std_concepts` (leaving vocabulary room for the
    background), padded only if it maps no code at all;
  - its *shared layer* (interior nodes only), 30%: concepts from the topics its
    descendants' codes load on, drawn by every document in its subtree, so a family's
    common workup belongs to the family's parent: what the open-time seed rule has
    to win back for the parent;
  - the *partly shared* sets it belongs to, 10%: concepts given to a random strict
    subset of a parent's children: the in-between case, to be split softly.
  Absent parts' mass goes to specific: a leaf is 90 / 0 / 10 (in a partly shared set)
  or 100 / 0 / 0; an interior node in no set 70 / 30 / 0. Within a part the weights
  are Dirichlet(1) (moderately spiky).
- **Closure mixing** (spec call 1 as amended by an agent ruling, SDD ledger Ruling 4,
  2026-12-26, for the maintainer to check).
  Half of a label's disease tokens come from the label node's whole distribution;
  the other half from its ancestors' shared layers, weighted 2^-d by d, the
  shortest upward distance from the label (normalised over the ancestors that have
  a layer); a label with no ancestor gets all of them. A comorbid document splits
  its disease tokens equally across its labels. Why not an equal split over the
  closure: real Mondo closures are deep (median 5 nodes), so an equal split drowned
  the label's own signal (19% of disease tokens specific) and gave the top-level
  branch roots, present in every closure of their branch, a large share of all
  layer tokens. The geometric decay keeps a family's workup mostly with the near
  parent, as a real record's would be.
- **Overlap with the common codes** (spec call 1: about a third of node concepts in
  the top `COMMON_TOP` by Hugging Face mass, by construction where needed). Only
  10.7% of specific concepts are common (`meta["common_share_by_part"]["spec"]`, default
  world, seed 0), and most of the top 500 are themselves
  real codes (reserved as specific), so it is needed: `COMMON_SLOT_SHARE` of each
  shared layer and partly shared set is the common concepts its topic profile ranks
  highest (symptoms, hyperlipidemia, obesity...), the rest its profile's top
  concepts. These are words a node block and the background both claim: the
  contested words the background timing and the seed rule act on.
  `meta["common_share"]` reports the share over node sources' concept lists (0.335 on
  the default world at seed 0), by part, and over unique concepts.
- **No concept is shared inside one draw.** A document labelled at `v` draws the
  shared layers of `v`'s closure, `v`'s specific concepts and `v`'s partly shared
  sets; none of these share a concept (`_plant_topics`), so a token's source is
  never ambiguous within one label's draw. Real codes stay with every node the
  export maps them to; across lines of descent, shared layers may reuse concepts
  (sibling families share workup codes, as real ones do), so a comorbid document can
  hold one concept from two sources: real ambiguity, recorded exactly per token.
- **Token sources are recorded per document** (`Truth.source_counts`): a bag of words
  loses which source made a token, and the scores attribute tokens per source.

Document length is log-normal (median `DOC_LEN_MEDIAN`, floored at `DOC_LEN_MIN`;
mean about 78, the dashboard's corpus statistics are about 80 condition codes per
document and the real minimum length 10). A labelled document's disease share is
Beta(`DISEASE_SHARE_BETA`) per label (mean 0.25: a patient's condition of interest and
its family workup are a minority of their codes; the rest is general care), summed
over labels and capped at `DISEASE_SHARE_CAP`.

The support threshold (spec call 7) is the one whose kept count after the real prune
and splice is nearest the middle of `target_nodes` (18 documents, 299 nodes, on the
default world at seed 0); pass `threshold=` to fix it across seeds. The vocabulary
is every planted concept plus the Hugging Face concepts of highest mass, up to
`vocab_size`.

`meta["input_sha256"]` records the sha256 of each input file `load_sources` read, and
`world_fingerprint` hashes what a saved fit's columns and blocks depend on (the
vocabulary, the kept nodes and their engine parents, the document lengths), so a
record can be checked against the world it is reused or re-scored with.

Depends on numpy, pandas (parquet) and spark-vi's `spark_vi.dag` (node set, layout) and
`spark_vi.models.topic.types` (the document type). Nothing in a hashed module.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from spark_vi.dag.layout import DagLayout
from spark_vi.dag.nodeset import count_support, learn_node_set, parse_dag
from spark_vi.models.topic.types import GatedBOWDocument

REPO_ROOT = Path(__file__).resolve().parents[2]
# the usage export at commit 9f2ab1fa of claude/mondo-usage-dashboard (exp 0122's
# payload, cells at AllOfUs bin midpoints), not the branch head, so a rebuilt world
# cannot move with the branch
USAGE_COMMIT = "9f2ab1fab9b43b97c383b2a8ca22e7d3ba48eae3"
USAGE_REF = f"{USAGE_COMMIT}:mondo-usage-dashboard/mondo_usage.json"

# Cardiovascular, digestive, respiratory, endocrine and psychiatric disorders: five
# whole branches under "disease by body system" / "disease by developmental or
# physiological mechanism". Each has 88-95% of its counted nodes' mapped concepts on
# the Hugging Face topics; together they keep about 300 nodes at a threshold of 17-18
# (30,000 documents, half labelled), heights up to 8, about a fifth with two or more
# parents; and they are conditions that co-occur in real records (cardiometabolic,
# depression with cardiovascular disease), so comorbidity crosses branches.
DEFAULT_BRANCHES = ("MONDO:0004995", "MONDO:0004335", "MONDO:0005087",
                    "MONDO:0005151", "MONDO:0002025")

PARTIAL_SHARE = 0.10        # spec call 1
MIN_SPECIFIC = 3            # spec call 6: pad nodes with fewer mapped concepts
MAX_SPECIFIC = 8            # the most-used attributed codes a node keeps
SHARED_LAYER_SIZE = 6       # concepts per interior node's shared layer
PARTIAL_SET_SIZE = 4        # concepts per partly shared set
PARTIAL_MIN_CHILDREN = 3    # a strict subset of >= 2 children needs >= 3 children
PART_DIRICHLET = 1.0        # spec call 1: Dirichlet(1) within each part
BG_CONCENTRATION = 15.0     # total Dirichlet mass of a document's topic mixture
USAGE_FLOOR_PCT = 0.05      # usage_pct is rounded to 0.1; a 0.0 topic gets half a unit
DOC_LEN_MEDIAN, DOC_LEN_SIGMA, DOC_LEN_MIN = 65.0, 0.6, 10
DISEASE_SHARE_BETA = (2.0, 6.0)
DISEASE_SHARE_CAP = 0.9
COMORBID_FLOOR = 0.05
COMMON_TOP = 500            # spec call 1: "common" = top 500 by Hugging Face mass
COMMON_SLOT_SHARE = 0.5     # of each shared layer / partly shared set, from the common


# --------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------

@dataclass(frozen=True)
class UsageNode:
    """One Mondo node of the usage export. `count`: the export's count for this node
    as the most specific label (the sum of its published cells; module docstring;
    None in the export, for the root, becomes 0);
    `std_concepts`: its mapped OMOP standard concept ids; `codes`: every OMOP
    standard concept the export attributes to it (`std_concepts` first, then the
    standard concepts of its attributed source codes, by persons), defaulting to
    `std_concepts`. `codes` is what a patient attributed to the node actually
    carries in `condition_occurrence`, the space the Hugging Face topics live in:
    type 2 diabetes mellitus maps one SNOMED concept, but its patients also carry
    "type 2 diabetes mellitus without complication" and others."""
    id: str
    parents: tuple
    count: int
    depth: int
    std_concepts: tuple
    label: str = ""
    codes: tuple = None

    def __post_init__(self):
        if self.codes is None:
            object.__setattr__(self, "codes", tuple(self.std_concepts))


@dataclass(frozen=True)
class Sources:
    """The public inputs. `nodes`: `{id: UsageNode}` including the root; `hf_beta`:
    (K_hf, V_hf), each topic renormalised to sum to 1; `hf_concepts`: (V_hf,) concept
    ids of its columns; `hf_usage`: (K_hf,) topic usage shares, summing to 1;
    `files`: `{file name: sha256}` of the input files read (`load_sources`), copied
    into `World.meta["input_sha256"]`; None for hand-built sources."""
    nodes: dict
    root: str
    hf_beta: np.ndarray
    hf_concepts: np.ndarray
    hf_usage: np.ndarray
    files: dict = None


def fetch_inputs(cache_dir="data/cache") -> None:
    """Write `mondo_usage.json` into `cache_dir` from the pinned dashboard commit
    (`USAGE_REF`) if it is missing (idempotent). The Hugging Face parquets come from
    `scripts/fetch_lda_beta.py`; `load_sources` names it if they are missing."""
    cache = Path(cache_dir)
    out = cache / "mondo_usage.json"
    if out.exists():
        return
    cache.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(["git", "show", USAGE_REF], cwd=REPO_ROOT,
                         capture_output=True, check=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_bytes(res.stdout)
    tmp.replace(out)


def _attributed_codes(std, source_codes):
    """`std` then the standard concepts of `source_codes`, by persons (descending; ties
    by concept id). A source code's standard concept: itself for SNOMED; its `std`
    mapping (step 2); or the first concept of its climb `path` (step 4, the code's
    own standard concept, climbed to this node's). Source-exact codes with neither
    (step 1, non-SNOMED) are skipped."""
    persons = Counter()
    for sc in source_codes:
        if sc.get("vocab") == "SNOMED":
            c = sc["id"]
        elif sc.get("std") is not None:
            c = sc["std"]
        elif sc.get("path"):
            c = sc["path"][0]
        else:
            continue
        persons[int(c)] += int(sc.get("n") or 0)
    rest = sorted((c for c in persons if c not in std), key=lambda c: (-persons[c], c))
    return tuple(std) + tuple(rest)


def load_sources(cache_dir="data/cache") -> Sources:
    """Read the usage export and the Hugging Face β and usage shares from `cache_dir`.

    β is pivoted to a dense (topics x concepts) array over the union of the topics'
    top concepts and renormalised per topic (a topic's top-k weights need not sum to
    1). Usage shares are floored at `USAGE_FLOOR_PCT` (they are rounded to 0.1%, so
    a 0.0 is a small topic, not an absent one) and normalised. The sha256 of each
    file read is kept in `Sources.files`."""
    import pandas as pd

    cache = Path(cache_dir)
    for name in ("lda_beta_topk.parquet", "lda_topic_metadata.parquet"):
        if not (cache / name).exists():
            raise FileNotFoundError(
                f"{cache / name} is missing; run scripts/fetch_lda_beta.py")
    if not (cache / "mondo_usage.json").exists():
        raise FileNotFoundError(f"{cache / 'mondo_usage.json'} is missing; run "
                                f"analysis.sim.world.fetch_inputs({str(cache)!r})")
    with open(cache / "mondo_usage.json") as fh:
        usage = json.load(fh)
    nodes = {}
    for n in usage["nodes"]:
        std = tuple(int(c) for c in n["std_concepts"])
        nodes[n["id"]] = UsageNode(
            id=n["id"], parents=tuple(n["parents"]), count=int(n["count"] or 0),
            depth=int(n["depth"]), std_concepts=std, label=n.get("label", ""),
            codes=_attributed_codes(std, n.get("source_codes") or ()))
    roots = [u for u, n in nodes.items() if not n.parents]
    if len(roots) != 1:
        raise ValueError(f"the usage export must have one root; found {roots[:5]}")

    beta = pd.read_parquet(cache / "lda_beta_topk.parquet")
    topics = np.sort(beta["topic_id"].unique())
    concepts, col = np.unique(beta["concept_id"].to_numpy(np.int64), return_inverse=True)
    row = np.searchsorted(topics, beta["topic_id"].to_numpy())
    dense = np.zeros((topics.size, concepts.size))
    np.add.at(dense, (row, col), beta["weight"].to_numpy(np.float64))
    dense /= dense.sum(axis=1, keepdims=True)

    meta = pd.read_parquet(cache / "lda_topic_metadata.parquet")
    pct = dict(zip(meta["topic_id"], meta["usage_pct"]))
    use = np.array([max(float(pct.get(t, 0.0)), USAGE_FLOOR_PCT) for t in topics])
    files = {name: hashlib.sha256((cache / name).read_bytes()).hexdigest()
             for name in ("mondo_usage.json", "lda_beta_topk.parquet",
                          "lda_topic_metadata.parquet")}
    return Sources(nodes=nodes, root=roots[0], hf_beta=dense, hf_concepts=concepts,
                   hf_usage=use / use.sum(), files=files)


# --------------------------------------------------------------------------------
# The world
# --------------------------------------------------------------------------------

@dataclass
class NodeTopic:
    """A planted node's topic: `mix` maps source keys (`("spec", u)`, `("shared", u)`,
    `("partial", set_id)`) to their share of the node's mass; `planted` is the (V,)
    distribution `sum_key mix[key] * Truth.sources[key]`."""
    mix: dict
    planted: np.ndarray


@dataclass
class Truth:
    """What generated the corpus.

    - `nodes`: `{node: NodeTopic}` for every planted node (every node in some
      document's labels' closure; a superset of the kept nodes).
    - `sources`: `{source key: (vocab indices, probabilities)}` for every node source
      (`("spec", u)`, `("shared", u)`, `("partial", set_id)`).
    - `partial_sets`: `{set_id: (parent, members)}`.
    - `bg_topics`: (K_hf, V), the Hugging Face topics restricted to the vocabulary and
      renormalised; `bg_dist`: (V,), the corpus-average background distribution
      (usage shares x `bg_topics`).
    - `labels`: per document, a tuple of its true labels (user ids; () = unlabelled).
    - `source_counts`: `{doc index: {source key: (vocab indices, counts)}}`; the
      background is the one key `("bg",)`. Summed over keys it is the document's bag
      of words.
    - `dag`: the branch DAG given to the node set, `{node: tuple of parents | None}`;
      `ancestors`: `{node: frozenset of strict ancestors}` in it;
      `planted_children`: `{planted node: tuple of planted children}`.
    - `landing`: `{planted node: tuple of kept nodes}` whose blocks should carry its
      sources (`_landing`): itself if kept; a pruned node's nearest kept ancestors
      (`ns.pruned`); a spliced node's kept descendant at the end of its
      equal-support chain (its documents are exactly that node's).
    - `block_keys`: `{kept node: list of source keys}` expected in its block: every
      planted source sent to the landing of its node (a partly shared set to each
      member's landing).
    """
    nodes: dict
    sources: dict
    partial_sets: dict
    bg_topics: np.ndarray
    bg_dist: np.ndarray
    labels: list
    source_counts: dict
    dag: dict
    ancestors: dict
    planted_children: dict
    landing: dict
    block_keys: dict


@dataclass
class World:
    """A built world: `docs` (`GatedBOWDocument`s with node-set frontiers), `lay`
    (`DagLayout` over the kept nodes, `n_bg` background topics, one topic per node),
    `V`, `vocab` ((V,) concept ids), `truth`, `ns` (the `NodeSet`), `meta`."""
    docs: list
    lay: DagLayout
    V: int
    vocab: np.ndarray
    truth: Truth
    ns: object
    meta: dict


def _branch_dag(sources, branches):
    """The sub-DAG of the whole `branches` (their subtrees in the full DAG), minus nodes
    whose subtree has no persons. Parents outside it are dropped, so the branch roots
    become top-level nodes. Returns `(dag, ancestors, children, n_empty)`."""
    nodes = sources.nodes
    missing = [b for b in branches if b not in nodes]
    if missing:
        raise ValueError(f"branches not in the usage export: {missing}")
    kids = {}
    for u, n in nodes.items():
        for p in n.parents:
            kids.setdefault(p, []).append(u)
    desc = {}

    def subtree(u):
        if u not in desc:
            s = {u}
            for c in kids.get(u, ()):
                s |= subtree(c)
            desc[u] = frozenset(s)
        return desc[u]

    S = set().union(*(subtree(b) for b in branches))
    keep = {u for u in S if sum(nodes[x].count for x in subtree(u)) > 0}
    dag = {u: (tuple(sorted(p for p in nodes[u].parents if p in keep)) or None)
           for u in sorted(keep)}
    children = {u: [] for u in dag}
    for u, ps in dag.items():
        for p in ps or ():
            children[p].append(u)
    children = {u: tuple(sorted(cs)) for u, cs in children.items()}
    anc = {}

    def ancestors(u):
        if u not in anc:
            a = set()
            for p in dag[u] or ():
                a |= {p} | ancestors(p)
            anc[u] = frozenset(a)
        return anc[u]

    for u in dag:
        ancestors(u)
    return dag, anc, children, len(S) - len(keep)


class _HF:
    """Hugging Face lookups: `post` (K, V_hf) is p(topic | concept), proportional to
    usage x β, the topics that explain a concept; `mass` (V_hf,) is a concept's
    corpus-level probability, usage @ β."""

    def __init__(self, sources):
        self.beta = sources.hf_beta
        self.usage = sources.hf_usage
        self.concepts = sources.hf_concepts
        self.col = {int(c): i for i, c in enumerate(self.concepts)}
        joint = self.usage[:, None] * self.beta
        self.mass = joint.sum(axis=0)
        self.post = joint / np.where(self.mass > 0, self.mass, 1.0)

    def profile(self, weighted):
        """The topic profile of `[(concepts, weight), ...]`: the weighted mean over
        groups of each group's mean p(topic | concept), over concepts on the Hugging
        Face topics. None when no concept is on them."""
        acc, tot = np.zeros(self.beta.shape[0]), 0.0
        for concepts, w in weighted:
            cols = [self.col[c] for c in concepts if c in self.col]
            if cols and w > 0:
                acc += w * self.post[:, cols].mean(axis=1)
                tot += w
        return acc / tot if tot > 0 else None

    def top(self, profile, n, exclude, only=None):
        """The `n` concepts most probable under the topic mixture `profile` (the
        usage shares when None), skipping `exclude`, and among `only` when given
        (then fewer, or none, may come back)."""
        if n <= 0:
            return []
        p = self.usage if profile is None else profile
        score = p @ self.beta
        out = []
        for i in np.argsort(-score, kind="stable"):
            c = int(self.concepts[i])
            if score[i] <= 0 or len(out) == n:
                break
            if c not in exclude and (only is None or c in only):
                out.append(c)
        if not out and only is None:
            raise ValueError("the Hugging Face concept pool is exhausted")
        return out

    def common(self, n):
        """The `n` concepts of highest corpus mass: spec call 1's "common" codes."""
        order = np.argsort(-self.mass, kind="stable")[:n]
        return {int(c) for c in self.concepts[order]}

    def pick(self, profile, n, exclude, common, n_common):
        """`n` concepts for a shared layer or partly shared set: up to `n_common` of
        them the common concepts `profile` ranks highest, the rest the concepts it
        ranks highest overall."""
        out = self.top(profile, n_common, exclude, only=common)
        return out + self.top(profile, n - len(out), exclude | set(out))


def _landing(ns, dag, planted):
    """`{planted node: tuple of kept nodes}` (`Truth.landing`). A spliced node is not
    sent where `ns.land` sends its label (its nearest kept ancestors): the splice
    removed it because its support equals its one kept child's, so its documents,
    and the words its sources put in them, are exactly that child's. Its kept
    descendants with no kept node between are that child, one node."""
    kept = set(ns.engine_id)
    kids = {u: [] for u in dag}
    for u, ps in dag.items():
        for p in ps or ():
            kids[p].append(u)
    spliced = set(ns.spliced)
    out = {}
    for u in sorted(planted):
        if u in kept:
            out[u] = (u,)
        elif u in spliced:
            top, stack, seen = set(), list(kids[u]), set()
            while stack:                               # first kept node on each path
                x = stack.pop()
                if x in seen:
                    continue
                seen.add(x)
                if x in kept:
                    top.add(x)
                else:
                    stack.extend(kids[x])
            if len(top) != 1:
                raise AssertionError(f"spliced {u!r} has kept descendants {sorted(top)}, "
                                     f"not one")
            out[u] = tuple(top)
        else:
            out[u] = tuple(ns.pruned[u])
    return out


def _block_keys(landing, sources, partial_sets, kept):
    """`{kept node: [source keys]}` (`Truth.block_keys`)."""
    out = {u: [] for u in sorted(kept)}
    for key in sources:
        owners = (partial_sets[key[1]][1] if key[0] == "partial" else (key[1],))
        targets = sorted(set().union(*(landing[v] for v in owners)))
        for t in targets:
            out[t].append(key)
    return out


def _draw_labels(rng, dag, anc, sources, hf, n_docs, unlabelled_share,
                 multilabel_rate):
    """Per document, a tuple of labels: `round(n_docs x unlabelled_share)` unlabelled;
    of the rest, `round(n x multilabel_rate)` with a second label (module docstring);
    shuffled."""
    nodes = sources.nodes
    lab_nodes = [u for u in dag if nodes[u].count > 0]
    count = np.array([nodes[u].count for u in lab_nodes], dtype=np.float64)
    n_unl = int(round(n_docs * unlabelled_share))
    n_lab = n_docs - n_unl
    n_multi = int(round(n_lab * multilabel_rate))
    first = rng.choice(len(lab_nodes), size=n_lab, p=count / count.sum())
    multi = np.zeros(n_lab, bool)
    multi[rng.permutation(n_lab)[:n_multi]] = True

    # topic profiles for co-occurrence: its attributed concepts (`UsageNode.codes`),
    # else its subtree's, else the usage shares
    subtree_codes = {u: set(nodes[u].codes) for u in dag}
    for u in sorted(dag, key=lambda x: -len(anc[x])):      # deepest first
        for p in dag[u] or ():
            subtree_codes[p] |= subtree_codes[u]
    prof = np.empty((len(lab_nodes), hf.beta.shape[0]))
    for i, u in enumerate(lab_nodes):
        p = hf.profile([(nodes[u].codes, 1.0)])
        if p is None:
            p = hf.profile([(tuple(subtree_codes[u]), 1.0)])
        prof[i] = hf.usage if p is None else p
    prof /= np.linalg.norm(prof, axis=1, keepdims=True)
    pos = {u: i for i, u in enumerate(lab_nodes)}
    cache = {}

    def second_p(i):
        if i not in cache:
            u = lab_nodes[i]
            w = count * (COMORBID_FLOOR + prof @ prof[i])
            for v in anc[u]:
                if v in pos:
                    w[pos[v]] = 0.0
            for j, v in enumerate(lab_nodes):
                if u in anc[v] or v == u:
                    w[j] = 0.0
            cache[i] = w / w.sum() if w.sum() > 0 else None
        return cache[i]

    labels = []
    for i, m in zip(first, multi):
        lab = {lab_nodes[i]}
        if m:
            p = second_p(i)
            if p is not None:
                lab.add(lab_nodes[rng.choice(len(lab_nodes), p=p)])
        labels.append(tuple(sorted(lab)))
    labels += [()] * n_unl
    order = rng.permutation(n_docs)
    return [labels[i] for i in order]


def _choose_node_set(dag, labels, target_nodes, threshold):
    """The node set at `threshold`, or else at the threshold whose kept count is
    nearest the middle of `target_nodes` (ties to the larger threshold), among those
    inside it (spec call 7). The middle, not the largest count allowed: fewer
    near-threshold nodes with a handful of documents each, and a cheaper fit.
    Raises if no threshold lands inside the target."""
    pdag = parse_dag(dag)
    support, n = count_support(labels, pdag)
    if threshold is not None:
        return learn_node_set(pdag, support, n_docs=n, min_docs_per_node=threshold)
    lo, hi = target_nodes
    mid = (lo + hi) / 2
    best = None
    for t in range(1, n + 2):
        ns = learn_node_set(pdag, support, n_docs=n, min_docs_per_node=t)
        k = len(ns.engine_id)
        if lo <= k <= hi and (best is None or abs(k - mid) <= abs(len(best.engine_id)
                                                                 - mid)):
            best = ns
        if k < lo:
            break
    if best is None:
        raise ValueError(f"no threshold keeps between {lo} and {hi} nodes; widen the "
                         f"target or change the branches")
    return best


def _plant_topics(rng, sources, hf, dag, anc, planted, kept, children, depth,
                  shared_share):
    """Concept sets and weights of every node source, and each node's mix (module
    docstring, "Node topics in three parts"). Works in concept ids; the caller maps
    to vocabulary indices. Returns `(concepts, mixes, partial_sets)` with `concepts`
    `{source key: list of concept ids}`.

    Which concepts may be reused, and why: a document labelled at `v` draws from the
    shared layers of `v`'s closure, `v`'s specific concepts and `v`'s partly shared
    sets, so those must not share a concept, or a word's source would be ambiguous
    inside one draw. Specific concepts (real codes and padding) are reserved
    everywhere; a shared layer avoids the layers of every closure in its subtree
    (its ancestors, and on a multi-parent DAG its descendants' other ancestors); a
    partly shared set avoids the layers of its members' closures and every other set
    with a common member. Layers on different lines of descent may reuse concepts (sibling
    families share common workup codes, as real ones do), which also keeps the
    common codes in the node topics instead of pushing layers into the tail of the
    Hugging Face mass."""
    nodes = sources.nodes
    order = sorted(planted, key=lambda u: (depth[u], u))
    spec = {u: (list(dict.fromkeys(nodes[u].codes))[:max(MAX_SPECIFIC,
                                                        len(nodes[u].std_concepts))]
                if u in kept else list(dict.fromkeys(nodes[u].std_concepts)))
            for u in order}
    reserved = set().union(*spec.values()) if spec else set()
    weight = {u: float(max(nodes[u].count, 1)) for u in order}
    common = hf.common(COMMON_TOP)

    # padding: the concepts that co-load most with the node's family. Kept nodes
    # only, unless a node has no code at all: a dropped node has no block of its
    # own, its tokens land on an ancestor and are never scored as its own
    for u in order:
        if (u in kept or not spec[u]) and len(spec[u]) < MIN_SPECIFIC:
            fam = [u] + [p for p in dag[u] or () if p in planted] + list(children[u])
            prof = hf.profile([(tuple(spec[v]), weight[v]) for v in fam])
            pad = hf.top(prof, MIN_SPECIFIC - len(spec[u]), reserved)
            spec[u] += pad
            reserved |= set(pad)
    concepts = {("spec", u): spec[u] for u in order}

    # descendants within the planted DAG
    desc = {u: set() for u in order}
    for u in sorted(order, key=lambda x: -depth[x]):
        for c in children[u]:
            desc[u] |= {c} | desc[c]

    layer = {}
    for u in order:                                    # parents before children
        if not children[u]:
            continue
        prof = hf.profile([(tuple(spec[v]), weight[v]) for v in sorted(desc[u])])
        if prof is None:
            prof = hf.profile([(tuple(spec[u]), 1.0)])
        # every node whose layer shares a draw with u's: the closures of u's
        # subtree (on a multi-parent DAG this reaches beyond u's own ancestors)
        co = set().union(*(anc[v] | {v} for v in desc[u] | {u})) - {u}
        avoid = reserved.union(*(layer.get(a, ()) for a in co))
        layer[u] = hf.pick(prof, SHARED_LAYER_SIZE, avoid, common,
                           round(COMMON_SLOT_SHARE * SHARED_LAYER_SIZE))
        concepts[("shared", u)] = layer[u]

    partial_sets = {}
    for u in order:
        ch = children[u]
        if len(ch) < PARTIAL_MIN_CHILDREN:
            continue
        k = int(rng.integers(2, len(ch)))              # 2 .. n_children - 1
        members = tuple(sorted(rng.choice(list(ch), size=k, replace=False).tolist()))
        prof = hf.profile([(tuple(spec[v]), weight[v]) for v in members])
        line = set(members).union(*(anc[v] for v in members))
        avoid = reserved.union(*(layer.get(a, ()) for a in line))
        for sid, (_, other) in partial_sets.items():
            if set(other) & set(members):
                avoid |= set(concepts[("partial", sid)])
        cs = hf.pick(prof, PARTIAL_SET_SIZE, avoid, common,
                     round(COMMON_SLOT_SHARE * PARTIAL_SET_SIZE))
        sid = len(partial_sets)
        partial_sets[sid] = (u, members)
        concepts[("partial", sid)] = cs

    member_of = {u: [] for u in order}
    for sid, (_, members) in partial_sets.items():
        for v in members:
            member_of[v].append(sid)
    mixes = {}
    for u in order:
        sh = shared_share if children[u] else 0.0
        pa = PARTIAL_SHARE if member_of[u] else 0.0
        mix = {("spec", u): 1.0 - sh - pa}
        if sh:
            mix[("shared", u)] = sh
        for sid in member_of[u]:
            mix[("partial", sid)] = pa / len(member_of[u])
        mixes[u] = mix
    return concepts, mixes, partial_sets


def _closure_weights(u, dag, has_layer):
    """`[(node, share)]` of label `u`'s disease tokens (module docstring, "Closure
    mixing"): `u` 1/2 and its ancestors with a layer 1/2 x 2^-d / sum, d the
    shortest upward distance; `u` alone gets 1 when it has none."""
    dist, frontier, d = {}, [u], 0
    while frontier:                                    # BFS upward: shortest paths
        d += 1
        nxt = []
        for x in frontier:
            for p in dag[x] or ():
                if p not in dist:
                    dist[p] = d
                    nxt.append(p)
        frontier = nxt
    anc = sorted((a for a in dist if has_layer(a)), key=lambda a: (dist[a], a))
    if not anc:
        return [(u, 1.0)]
    w = np.array([2.0 ** -dist[a] for a in anc])
    return [(u, 0.5)] + list(zip(anc, 0.5 * w / w.sum()))


def _draw_tokens(rng, labels, label_parts, mixes, sources_vi, bg_topics, usage, V):
    """Every token of the corpus as `(doc, source id, word)` arrays; source id 0 is the
    background, `source_keys[i]` the key of id i. Module docstring for the rates."""
    n_docs = len(labels)
    L = np.maximum(DOC_LEN_MIN, np.round(
        rng.lognormal(np.log(DOC_LEN_MEDIAN), DOC_LEN_SIGMA, size=n_docs))).astype(int)
    source_keys = [("bg",)] + list(sources_vi)
    sid = {k: i for i, k in enumerate(source_keys)}
    req = []                                   # (doc, source id, tokens)
    n_bg = L.copy()
    a, b = DISEASE_SHARE_BETA
    for d, lab in enumerate(labels):
        if not lab:
            continue
        s = rng.beta(a, b, size=len(lab))
        n_dis = rng.binomial(L[d], min(s.sum(), DISEASE_SHARE_CAP))
        n_bg[d] = L[d] - n_dis
        for u, n_u in zip(lab, rng.multinomial(n_dis, np.full(len(lab),
                                                              1 / len(lab)))):
            parts = [v for v, _ in label_parts[u]]     # u, then its ancestors
            share = np.array([w for _, w in label_parts[u]])
            for v, k in zip(parts, rng.multinomial(n_u, share / share.sum())):
                if k == 0:
                    continue
                if v != u:                             # an ancestor: its layer
                    req.append((d, sid[("shared", v)], k))
                    continue
                keys = list(mixes[u])                  # the label: its whole topic
                w = np.array([mixes[u][key] for key in keys])
                for key, kk in zip(keys, rng.multinomial(k, w / w.sum())):
                    if kk:
                        req.append((d, sid[key], kk))

    # background: a Dirichlet topic mixture per document, then words per topic
    alpha = BG_CONCENTRATION * usage
    theta = rng.gamma(alpha, size=(n_docs, alpha.size))
    tot = theta.sum(axis=1, keepdims=True)
    theta = np.where(tot > 0, theta / np.where(tot > 0, tot, 1.0), usage)
    zc = rng.multinomial(n_bg, theta)                  # (n_docs, K_hf)
    dz, kz = np.nonzero(zc)
    nz = zc[dz, kz]
    bg_doc = np.repeat(dz, nz)
    bg_topic = np.repeat(kz, nz)
    bg_word = np.empty(bg_doc.size, dtype=np.int64)
    cdf = np.cumsum(bg_topics, axis=1)
    order = np.argsort(bg_topic, kind="stable")
    bounds = np.searchsorted(bg_topic[order], np.arange(alpha.size + 1))
    for k in range(alpha.size):
        sel = order[bounds[k]:bounds[k + 1]]
        if sel.size:
            u = rng.random(sel.size) * cdf[k, -1]
            bg_word[sel] = np.minimum(np.searchsorted(cdf[k], u, side="right"), V - 1)

    # node sources: one draw per source over all its requests
    req = np.asarray(req, dtype=np.int64).reshape(-1, 3)
    req_doc, req_src, req_n = req[:, 0], req[:, 1], req[:, 2]
    nd_doc = np.repeat(req_doc, req_n)
    nd_src = np.repeat(req_src, req_n)
    nd_word = np.empty(nd_doc.size, dtype=np.int64)
    order = np.argsort(nd_src, kind="stable")
    bounds = np.searchsorted(nd_src[order], np.arange(len(source_keys) + 1))
    for i in range(1, len(source_keys)):
        sel = order[bounds[i]:bounds[i + 1]]
        if sel.size:
            idx, p = sources_vi[source_keys[i]]
            nd_word[sel] = rng.choice(idx, size=sel.size, p=p)
    doc = np.concatenate([bg_doc, nd_doc])
    src = np.concatenate([np.zeros(bg_doc.size, np.int64), nd_src])
    word = np.concatenate([bg_word, nd_word])
    return doc, src, word, source_keys, L


def _aggregate(doc, src, word, n_docs, n_src, V):
    """Bag-of-words per document and per-document per-source counts from token
    arrays."""
    key, cnt = np.unique((doc * n_src + src) * V + word, return_counts=True)
    w = key % V
    ds = key // V
    d = ds // n_src
    s = ds % n_src
    bounds = np.searchsorted(d, np.arange(n_docs + 1))
    per_doc = []
    for i in range(n_docs):
        lo, hi = bounds[i], bounds[i + 1]
        ss, ww, cc = s[lo:hi], w[lo:hi], cnt[lo:hi]
        sb = np.flatnonzero(np.diff(ss)) + 1
        groups = {}
        for a, b in zip(np.r_[0, sb], np.r_[sb, ss.size]):
            groups[int(ss[a])] = (ww[a:b].astype(np.int32), cc[a:b].astype(np.float64))
        per_doc.append(groups)
    bkey, bcnt = np.unique(doc * V + word, return_counts=True)
    bd = bkey // V
    bb = np.searchsorted(bd, np.arange(n_docs + 1))
    bows = [((bkey[bb[i]:bb[i + 1]] % V).astype(np.int32),
             bcnt[bb[i]:bb[i + 1]].astype(np.float64)) for i in range(n_docs)]
    return bows, per_doc


def build_world(sources, *, seed, n_docs=30000, target_nodes=(200, 400),
                shared_share=0.30, multilabel_rate=0.15, unlabelled_share=0.5,
                branches=DEFAULT_BRANCHES, n_bg=30, vocab_size=5000,
                threshold=None) -> World:
    """One synthetic world (module docstring). `seed` sets everything: the labels,
    the topics' partly shared members and weights, and the words (three independent
    streams spawned from it). `threshold=None` chooses the support threshold per
    `target_nodes` (spec call 7); pass one to fix it across seeds. `vocab_size`: the
    vocabulary is every planted concept plus the top Hugging Face concepts by mass up
    to this size (more if the planted concepts alone exceed it)."""
    t0 = time.perf_counter()
    rng_lab, rng_top, rng_tok = (np.random.default_rng(s)
                                 for s in np.random.SeedSequence(seed).spawn(3))
    hf = _HF(sources)
    dag, anc, children_all, n_empty = _branch_dag(sources, branches)
    labels = _draw_labels(rng_lab, dag, anc, sources, hf, n_docs, unlabelled_share,
                          multilabel_rate)
    ns = _choose_node_set(dag, labels, target_nodes, threshold)

    # the planted DAG: every node some document's closure reaches
    planted = set()
    for lab in labels:
        for u in lab:
            planted |= {u} | anc[u]
    children = {u: tuple(c for c in children_all[u] if c in planted) for u in planted}
    depth_memo = {}

    def longest(u):
        if u not in depth_memo:
            depth_memo[u] = 1 + max((longest(p) for p in dag[u] or ()), default=0)
        return depth_memo[u]
    depth = {u: longest(u) for u in planted}
    concepts, mixes, partial_sets = _plant_topics(rng_top, sources, hf, dag, anc,
                                                  planted, set(ns.engine_id),
                                                  children, depth, shared_share)

    # the vocabulary: every planted concept, then the most massive Hugging Face ones
    planted_c = set().union(*concepts.values())
    vocab = set(planted_c)
    for i in np.argsort(-hf.mass, kind="stable"):
        if len(vocab) >= vocab_size:
            break
        vocab.add(int(hf.concepts[i]))
    vocab = np.array(sorted(vocab), dtype=np.int64)
    V = vocab.size
    vix = {int(c): i for i, c in enumerate(vocab)}
    sources_vi = {}
    for key, cs in concepts.items():
        idx = np.array([vix[c] for c in cs], dtype=np.int64)
        sources_vi[key] = (idx, rng_top.dirichlet(np.full(idx.size, PART_DIRICHLET)))
    node_topics = {}
    for u, mix in mixes.items():
        p = np.zeros(V)
        for key, w in mix.items():
            idx, q = sources_vi[key]
            np.add.at(p, idx, w * q)
        node_topics[u] = NodeTopic(mix=mix, planted=p)

    hf_cols = np.array([hf.col.get(int(c), -1) for c in vocab])
    in_hf = hf_cols >= 0
    bg_topics = np.zeros((hf.beta.shape[0], V))
    bg_topics[:, in_hf] = hf.beta[:, hf_cols[in_hf]]
    retained = bg_topics.sum(axis=1)
    if np.any(retained <= 0):
        raise ValueError(f"{int((retained <= 0).sum())} Hugging Face topic(s) have no "
                         f"mass in the vocabulary; raise vocab_size")
    bg_topics /= retained[:, None]
    bg_dist = hf.usage @ bg_topics

    label_parts = {u: _closure_weights(u, dag, lambda a: ("shared", a) in sources_vi)
                   for u in {v for lab in labels for v in lab}}
    doc, src, word, source_keys, L = _draw_tokens(
        rng_tok, labels, label_parts, mixes, sources_vi, bg_topics, hf.usage, V)
    bows, per_doc = _aggregate(doc, src, word, n_docs, len(source_keys), V)
    docs, source_counts = [], {}
    for i, ((idx, cnt), groups) in enumerate(zip(bows, per_doc)):
        docs.append(GatedBOWDocument(idx, cnt, int(cnt.sum()),
                                     frontier=ns.frontier(labels[i])))
        source_counts[i] = {source_keys[s]: v for s, v in groups.items()}

    lay = DagLayout(ns.engine_parents, n_bg=n_bg, tpn=1)
    landing = _landing(ns, dag, planted)
    truth = Truth(nodes=node_topics, sources=sources_vi, partial_sets=partial_sets,
                  bg_topics=bg_topics, bg_dist=bg_dist, labels=labels,
                  source_counts=source_counts, dag=dag, ancestors=anc,
                  planted_children=children, landing=landing,
                  block_keys=_block_keys(landing, sources_vi, partial_sets,
                                         set(ns.engine_id)))
    meta = _meta(sources, hf, branches, dag, anc, n_empty, labels, ns, lay, planted,
                 children, concepts, vocab, retained, src, L, seed, n_docs,
                 shared_share, n_bg)
    meta.update(_token_meta(truth, src, source_keys, hf, vocab, retained,
                            set(ns.engine_id), concepts))
    meta["input_sha256"] = dict(sources.files or {})
    meta["build_s"] = round(time.perf_counter() - t0, 2)
    return World(docs=docs, lay=lay, V=V, vocab=vocab, truth=truth, ns=ns, meta=meta)


def world_fingerprint(world) -> str:
    """sha256 over what a saved fit's λ is laid out by and was fitted on: the
    vocabulary (column order), the kept nodes (`ns.engine_id`, Mondo id -> engine id)
    and their engine parents (`ns.engine_parents`, sorted; the block layout), and each
    document's token total. Why these: a change to a world constant can reorder the
    vocabulary or move a block while V and the kept count stay the same, and a saved
    λ would then be scored against misaligned columns with no error. The document
    lengths catch a change to the token draws alone."""
    h = hashlib.sha256()
    h.update(b"vocab\0")
    h.update(np.asarray(world.vocab, dtype=np.int64).tobytes())
    ids = sorted((str(u), int(e)) for u, e in world.ns.engine_id.items())
    parents = sorted((int(c), sorted(int(p) for p in ps))
                     for c, ps in world.ns.engine_parents.items())
    h.update(b"\0nodes\0" + json.dumps([ids, parents]).encode())
    h.update(b"\0lengths\0")
    h.update(np.array([int(d.length) for d in world.docs], dtype=np.int64).tobytes())
    return h.hexdigest()


def _token_meta(truth, src, source_keys, hf, vocab, retained, kept, concepts):
    """Where the tokens and the background mass went (the review's checks)."""
    kind = np.array([k[0] for k in source_keys])
    toks = Counter(kind[src].tolist())
    n_tok = src.size
    spec_share = []
    for i, lab in enumerate(truth.labels):
        if not lab:
            continue
        dis = spe = 0.0
        for k, (_, c) in truth.source_counts[i].items():
            if k[0] != "bg":
                dis += c.sum()
                spe += c.sum() if k[0] == "spec" else 0.0
        if dis > 0:
            spec_share.append(spe / dis)
    common = hf.common(COMMON_TOP)
    cmask = np.array([int(c) in common for c in vocab])
    spec_idx = np.unique(np.concatenate(
        [truth.sources[k][0] for k in truth.sources if k[0] == "spec"]))
    return {
        "token_share_by_kind": {k: round(toks.get(k, 0) / n_tok, 3)
                                for k in ("bg", "spec", "shared", "partial")},
        "specific_share_of_disease_tokens": {
            "mean": round(float(np.mean(spec_share)), 3),
            "median": round(float(np.median(spec_share)), 3)},
        "common_mass_share_kept": round(float(np.mean(
            [truth.nodes[u].planted[cmask].sum() for u in kept])), 3),
        "bg_retention_per_topic": {
            "min": round(float(retained.min()), 3),
            "p10": round(float(np.percentile(retained, 10)), 3),
            "median": round(float(np.median(retained)), 3)},
        "bg_mass_on_planted_specific": round(float(truth.bg_dist[spec_idx].sum()), 3),
        "V_composition": {
            "specific": int(spec_idx.size),
            "planted_total": len(set().union(*concepts.values())),
            "hf_top_up": int(vocab.size - len(set().union(*concepts.values())))},
    }


def _meta(sources, hf, branches, dag, anc, n_empty, labels, ns, lay, planted,
          children, concepts, vocab, retained, src, L, seed, n_docs, shared_share,
          n_bg):
    """The world's summary: node set, heights, vocabulary, coverage, realised rates
    and every fixed setting."""
    nodes = sources.nodes
    kept = set(ns.engine_id)
    dropped = sorted(set(dag) - kept)
    heights = Counter(lay.height(e) for e in lay.nodes)
    lab = [x for x in labels if x]
    branch_of = {u: {b for b in branches if b == u or b in anc[u]} for u in dag}
    multi = [x for x in lab if len(x) >= 2]
    cross = sum(1 for x in multi if not (branch_of[x[0]] & branch_of[x[1]]))
    real = set().union(*(set(concepts[("spec", u)]) & set(nodes[u].codes)
                         for u in planted))
    node_c = set().union(*concepts.values())
    common = hf.common(COMMON_TOP)
    hfc = set(hf.col)

    def common_share(kinds):
        """Over (source, concept) memberships: each node source's concept list
        counted once per source, as a node's topic sees it."""
        mem = [c for k, cs in concepts.items() if k[0] in kinds for c in cs]
        return round(sum(c in common for c in mem) / max(1, len(mem)), 3)
    n_tok = src.size
    return {
        "seed": seed, "n_docs": n_docs,
        "branches": {b: nodes[b].label for b in branches},
        "threshold": ns.min_docs_per_node,
        "n_dag": len(dag), "n_empty_subtree_left_out": n_empty,
        "n_planted": len(planted), "n_kept": len(kept),
        "n_pruned": len(ns.pruned), "n_spliced": len(ns.spliced),
        "dropped": dropped, "pruned": sorted(ns.pruned), "spliced": sorted(ns.spliced),
        "height_hist": dict(sorted(heights.items())),
        "multi_parent_share_kept": round(
            sum(len(ps) > 1 for ps in ns.engine_parents.values()) / max(1, len(kept)), 3),
        "V": int(vocab.size), "n_planted_concepts": len(node_c),
        "coverage_share_real_codes": round(len(real & hfc) / max(1, len(real)), 3),
        "coverage_share_node_concepts": round(len(node_c & hfc) / max(1, len(node_c)), 3),
        "common_share": common_share(("spec", "shared", "partial")),
        "common_share_by_part": {k: common_share((k,))
                                 for k in ("spec", "shared", "partial")},
        "common_share_unique": round(len(node_c & common) / max(1, len(node_c)), 3),
        "n_padded": sum(1 for u in planted
                        if len(concepts[("spec", u)]) > len(nodes[u].codes)),
        "bg_mass_in_vocab": round(float(hf.usage @ retained), 3),
        "n_shared_layers": sum(1 for k in concepts if k[0] == "shared"),
        "n_partial_sets": sum(1 for k in concepts if k[0] == "partial"),
        "unlabelled_share": round(1 - len(lab) / len(labels), 4),
        "multilabel_rate": round(len(multi) / max(1, len(lab)), 4),
        "multilabel_cross_branch_share": round(cross / max(1, len(multi)), 3),
        "interior_only_label_share": round(
            sum(1 for x in lab if all(children.get(u) for u in x)) / max(1, len(lab)), 3),
        "doc_len_median": float(np.median(L)), "doc_len_mean": round(float(L.mean()), 1),
        "disease_token_share": round(float((src > 0).sum()) / n_tok, 3),
        "settings": {
            "n_bg": n_bg, "shared_share": shared_share, "partial_share": PARTIAL_SHARE,
            "part_dirichlet": PART_DIRICHLET, "bg_concentration": BG_CONCENTRATION,
            "doc_len": (DOC_LEN_MEDIAN, DOC_LEN_SIGMA, DOC_LEN_MIN),
            "disease_share_beta": DISEASE_SHARE_BETA,
            "disease_share_cap": DISEASE_SHARE_CAP, "comorbid_floor": COMORBID_FLOOR,
            "min_specific": MIN_SPECIFIC, "max_specific": MAX_SPECIFIC,
            "common_slot_share": COMMON_SLOT_SHARE,
            "shared_layer_size": SHARED_LAYER_SIZE,
            "partial_set_size": PARTIAL_SET_SIZE, "common_top": COMMON_TOP,
        },
    }

