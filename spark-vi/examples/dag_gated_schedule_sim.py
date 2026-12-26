"""Gate-schedule simulator: what the per-block step clock and the background timing
do to a DAG-gated LDA fit, on a planted DAG whose answer is known.

The leaves-first gate schedule (`DagGatedOnlineLDA.set_gate_schedule`) opens node
blocks one height level at a time. Two opt-in options change it:

- `clock`: "global" (the runner's one Robbins-Monro step for every row) or "block"
  (each block's step runs on its own clock, started when the block opens, so a late
  opener does not start on an already-decayed step);
- `background_open`: "start" (the background block is open from iteration 0, the
  always-available sink), "after_leaves" (it opens with height 1) or "last" (one
  round after the top node level).

This script fits the 2 x 3 variants on the same simulated corpus per seed (paired),
over several seeds, and prints mean +- sd of each metric and the paired difference
from the baseline (`global` / `start`), so a variant's effect is read against seed
noise. The family bump (a simulator-only option in the design) is not built.

The planted DAG and why each feature is there
---------------------------------------------
Nineteen nodes in four levels (depth 3: roots, two middle levels, leaves), each with
five signature words; thirty background words. A document draws words from the
background and from the signature words of every node in its labels' closure (a
document labelled at a node also says what any document labelled at the node's
ancestors says), as in `dag_gated_synthetic.py`.

- **Depth 3 (node height up to 3).** The schedule has four node rounds, so late
  openers open on steps that have decayed by several rounds: what `clock="block"`
  acts on.
- **One node with two parents** (`M`, under `A2y` and `B2x`). The gate's closure is a
  union over parents; a multi-parent node must open before both.
- **Background words at Zipf rates** (exponent 1.0), not uniform. A few frequent
  background words are what a node block most easily absorbs, so leakage is visible.
- **15% of documents labelled at two unrelated nodes** (one under each root). Their
  closure admits two disjoint branches; words of the branch that is still closed
  have only the open branch, or the background, to go to.
- **10% of documents unlabelled** (background only). Without them every document
  would admit a root block, and the background could hide in the roots.
- **Two nodes near the node-set threshold** (`B1x1`, `B1x2`: threshold + 2 and + 5
  documents). Small blocks are the first to be starved or die (`dead_blocks`).
- **30% of labelled documents labelled only at interior nodes**, spread over the two
  middle levels. Their frontier has no leaf, so none of their node blocks is open
  until their lowest attested level opens; meanwhile everything they say goes to the
  background, or (under a late background) they sit the round out. These are what
  the background-timing variants act on.
- **One interior node with many documents of its own and children with few**
  (`B1x`, about a third of the interior-only documents, over the two threshold
  children). The parent opens after its children and must hold its own words
  against the background and the children.
- **Interior nodes with and without documents of their own.** The roots and `A1` have
  none (their words come only from descendants' documents); every other interior
  node has some. `interior_recovery` is also reported split this way.

Document counts are allocated deterministically (shuffled afterwards), so the
supports, and so the node set, are exact for a given `n_docs`; the words, the
document lengths and the pairs are random per seed.

Fit settings
------------
Minibatch mode, as in the real fit: `mini_batch_fraction=0.1`, `tau0=64`,
`kappa=0.51` (full batch steps at rho = 1, so the clocks would do nothing). Warm 4:
the full gate starts at iteration 12 (`start`, `after_leaves`) or 16 (`last`), so the
default 120 iterations leave over 100 steps after the full gate. Three background
topics (`n_bg=3`), one topic per node (`tpn=1`), document concentration alpha = 0.5,
topic-word concentration eta = 1/V (a Perks prior). The seed sets both the corpus and
the fit (the model's initialisation and the minibatch draws). A late-background
variant changes two things at once: the timing, and a background seeded at its
opening from all documents' counts, while the baseline background starts from the
random initialisation; the table confounds the two.

Metrics (per fit)
-----------------
- `leaf_recovery`, `interior_recovery`: the mean over leaf (interior) nodes of
  |top-5 words of the node's block & its 5 planted words| / 5;
  `interior_recovery_own` / `interior_recovery_no_own` split interior nodes by
  whether they have labelled documents of their own.
- `background_leak`: the mean over node blocks of the share of the block's data mass
  (lambda - eta) on the background words; a block with zero data mass has no share
  and is left out (it is counted in `dead_blocks`).
- `dead_blocks`: node blocks whose data mass (lambda - eta summed over the row) is < 1.
- `wall_s`: the fit's wall time.
"""
import argparse
import time

import numpy as np

from spark_vi.core import LocalRunner, VIConfig
from spark_vi.dag.layout import DagLayout
from spark_vi.dag.nodeset import fit_node_set
from spark_vi.models.topic.dag_gated_lda import DagGatedOnlineLDA
from spark_vi.models.topic.gated_init import leaves_first_seeds
from spark_vi.models.topic.types import GatedBOWDocument

DAG = {
    "A": None, "B": None,                                        # roots
    "A1": "A", "A2": "A", "B1": "B", "B2": "B",                  # middle level 1
    "A1x": "A1", "A1y": "A1", "A2x": "A2", "A2y": "A2",          # middle level 2
    "B1x": "B1", "B1y": "B1", "B2x": "B2", "B2y": "B2",
    "A1x1": "A1x", "A1x2": "A1x", "B1x1": "B1x", "B1x2": "B1x",  # deepest leaves
    "M": ["A2y", "B2x"],                                         # two parents
}
NODES = list(DAG)
N_BG_WORDS, N_SIG = 30, 5
V = N_BG_WORDS + N_SIG * len(NODES)
ZIPF_EXPONENT = 1.0
THRESHOLD_NODES = {"B1x1": 2, "B1x2": 5}       # node -> documents above the threshold
BIG_PARENT = "B1x"                             # many own documents, small children
INTERIOR_OWN = ("A2", "B1", "B2", "A1x", "A2y", "B2x", BIG_PARENT)  # middle levels
SINGLE_LEAVES = ("A1y", "A2x", "B1y", "B2y", "A1x1", "A1x2", "M")
# Pair members: one from each root's subtree (disjoint closures: unrelated), from the
# leaves and the interior nodes that have documents of their own (not M, which is
# under both roots, nor the threshold nodes, whose supports stay exact).
PAIR_POOL = {
    "A": {"leaf": ("A1y", "A2x", "A1x1", "A1x2"), "interior": ("A2", "A1x", "A2y")},
    "B": {"leaf": ("B1y", "B2y"), "interior": ("B1", "B2", BIG_PARENT, "B2x")},
}
P_PAIR_INTERIOR = 0.3          # chance a pair member is an interior node
FRAC_UNLABELLED, FRAC_PAIR, FRAC_INTERIOR_ONLY = 0.10, 0.15, 0.30
BIG_PARENT_SHARE = 1 / 3       # of the single-label interior-only documents
MEAN_BG_TOKENS, MEAN_NODE_TOKENS = 20, 6

# Fit settings (module docstring).
N_BG_TOPICS, TPN, ALPHA, ETA = 3, 1, 0.5, 1.0 / V
WARM, TAU0, KAPPA, MB_FRACTION = 4, 64.0, 0.51, 0.1
CLOCKS = ("global", "block")
BACKGROUND_OPENS = ("start", "after_leaves", "last")
METRICS = ("leaf_recovery", "interior_recovery", "interior_recovery_own",
           "interior_recovery_no_own", "background_leak", "dead_blocks", "wall_s")


def _closure(u):
    ps = DAG[u] or []
    ps = [ps] if isinstance(ps, str) else ps
    return {u}.union(*(_closure(p) for p in ps))


def simulate(seed, *, n_docs=4000):
    """A planted corpus: `(docs, dag, truth)`.

    `docs` are `GatedBOWDocument`s whose frontier comes from the node set learned
    with `min_docs_per_node = truth["threshold"]`; `truth` holds the node set
    (`"ns"`), the planted words per node, the background words, the nodes with
    documents of their own, and the labels. Counts per label are deterministic for a
    given `n_docs`; the seed draws the pairs, the words and the order."""
    rng = np.random.default_rng(seed)
    planted = {u: list(range(N_BG_WORDS + N_SIG * i, N_BG_WORDS + N_SIG * (i + 1)))
               for i, u in enumerate(NODES)}
    threshold = max(3, n_docs // 200)

    n_unl = round(FRAC_UNLABELLED * n_docs)
    n_lab = n_docs - n_unl
    n_pair = round(FRAC_PAIR * n_docs)
    n_single = n_lab - n_pair

    def pick(root):
        kind = "interior" if rng.random() < P_PAIR_INTERIOR else "leaf"
        pool = PAIR_POOL[root][kind]
        return pool[rng.integers(len(pool))]

    pairs = [[pick("A"), pick("B")] for _ in range(n_pair)]
    interior = set(INTERIOR_OWN)
    n_pair_interior_only = sum(all(u in interior for u in p) for p in pairs)
    n_single_interior = round(FRAC_INTERIOR_ONLY * n_lab) - n_pair_interior_only
    n_big = round(BIG_PARENT_SHARE * n_single_interior)
    others = [u for u in INTERIOR_OWN if u != BIG_PARENT]
    singles = [[BIG_PARENT]] * n_big
    singles += [[others[i % len(others)]] for i in range(n_single_interior - n_big)]
    for u, extra in THRESHOLD_NODES.items():
        singles += [[u]] * (threshold + extra)
    n_leaf = n_single - len(singles)
    singles += [[SINGLE_LEAVES[i % len(SINGLE_LEAVES)]] for i in range(n_leaf)]

    labels = singles + pairs + [[] for _ in range(n_unl)]
    labels = [labels[i] for i in rng.permutation(len(labels))]

    bg_p = 1.0 / np.arange(1, N_BG_WORDS + 1) ** ZIPF_EXPONENT
    bg_p /= bg_p.sum()
    words = []
    for lab in labels:
        w = list(rng.choice(N_BG_WORDS, size=max(1, rng.poisson(MEAN_BG_TOKENS)),
                            p=bg_p))
        for v in sorted(set().union(*(_closure(u) for u in lab))):
            w += list(rng.choice(planted[v], size=rng.poisson(MEAN_NODE_TOKENS)))
        words.append(w)

    ns = fit_node_set(DAG, labels, min_docs_per_node=threshold)
    # Every metric's denominator and the own / no-own split assume the whole planted
    # DAG is kept: an n_docs that prunes or splices a node must fail, not quietly
    # score a different node set.
    assert not ns.pruned and not ns.spliced and len(ns.engine_id) == len(NODES), (
        f"n_docs={n_docs} does not keep every planted node (threshold {threshold}): "
        f"pruned {sorted(ns.pruned)}, spliced {list(ns.spliced)}, "
        f"kept {len(ns.engine_id)} of {len(NODES)}")
    docs = []
    for lab, w in zip(labels, words):
        idx, cnt = np.unique(w, return_counts=True)
        docs.append(GatedBOWDocument(idx.astype(np.int32), cnt.astype(np.float64),
                                     int(cnt.sum()), frontier=ns.frontier(lab)))
    own = set().union(*(set(lab) for lab in labels))
    truth = {"ns": ns, "planted": planted, "bg_words": list(range(N_BG_WORDS)),
             "own": own, "labels": labels, "threshold": threshold, "V": V}
    return docs, DAG, truth


def run_variant(docs, dag, truth, *, clock, background_open, seed, iters=120):
    """Fit one schedule variant and score it against the planted words (module
    docstring, Metrics). Returns a dict of the metrics."""
    ns = truth["ns"]
    lay = DagLayout(ns.engine_parents, n_bg=N_BG_TOPICS, tpn=TPN)
    open_seed, init_seed = leaves_first_seeds(
        docs, lay, truth["V"], mode="balanced", leaves=True,
        background=(background_open != "start"))
    model = DagGatedOnlineLDA(lay, truth["V"], alpha=ALPHA, eta=ETA, random_seed=seed)
    model.set_gate_schedule(WARM, open_seed=open_seed, init_seed=init_seed,
                            clock=clock, background_open=background_open,
                            tau0=TAU0, kappa=KAPPA)
    config = VIConfig(max_iterations=iters, mini_batch_fraction=MB_FRACTION,
                      learning_rate_tau0=TAU0, learning_rate_kappa=KAPPA,
                      random_seed=seed)
    t0 = time.perf_counter()
    result = LocalRunner(model, config, processes=1).fit(docs)
    wall = time.perf_counter() - t0

    lam = np.asarray(result.global_params["lambda"], dtype=np.float64)
    data = np.clip(lam - ETA, 0.0, None)            # the data mass, lambda - eta
    bg = truth["bg_words"]
    rec = {"leaf": [], "own": [], "no_own": []}
    leak, dead = [], 0
    for u in NODES:
        if u not in ns.engine_id:                   # pruned or spliced: no block
            continue
        e = ns.engine_id[u]
        for k in lay.block[e]:
            top = np.argsort(lam[k])[-N_SIG:]
            hit = len(set(int(w) for w in top) & set(truth["planted"][u])) / N_SIG
            kind = ("leaf" if lay.height(e) == 0 else
                    "own" if u in truth["own"] else "no_own")
            rec[kind].append(hit)
            mass = data[k].sum()
            # a zero-mass row has no share; it is left to dead_blocks, so it
            # cannot pull the average leak down
            leak.append(data[k, bg].sum() / mass if mass > 0 else np.nan)
            dead += int(mass < 1.0)

    def mean(xs):
        return float(np.mean(xs)) if xs else float("nan")

    return {"leaf_recovery": mean(rec["leaf"]),
            "interior_recovery": mean(rec["own"] + rec["no_own"]),
            "interior_recovery_own": mean(rec["own"]),
            "interior_recovery_no_own": mean(rec["no_own"]),
            "background_leak": (float(np.nanmean(leak))
                                if np.isfinite(leak).any() else float("nan")),
            "dead_blocks": dead,
            "wall_s": wall}


def _fmt(xs, digits):
    xs = np.asarray(xs, dtype=np.float64)
    sd = xs.std(ddof=1) if len(xs) > 1 else float("nan")
    return f"{xs.mean():.{digits}f}±{sd:.{digits}f}"


def main(seeds=(0, 1, 2), n_docs=4000, iters=120):
    t0 = time.perf_counter()
    variants = [(c, b) for c in CLOCKS for b in BACKGROUND_OPENS]
    res = {v: [] for v in variants}
    for s in seeds:
        docs, dag, truth = simulate(s, n_docs=n_docs)
        for c, b in variants:
            r = run_variant(docs, dag, truth, clock=c, background_open=b, seed=s,
                            iters=iters)
            res[(c, b)].append(r)
            print(f"seed {s} {c:>6}/{b:<12} "
                  + " ".join(f"{m}={r[m]:.3f}" for m in METRICS), flush=True)

    heads = ("leaf_rec", "int_rec", "int_own", "int_no_own", "bg_leak", "dead",
             "wall_s")
    digits = (3, 3, 3, 3, 3, 2, 1)
    width = 14

    def table(title, rows):
        print(f"\n{title}")
        print(f"{'variant':<20}" + "".join(f"{h:>{width}}" for h in heads))
        for name, cells in rows:
            print(f"{name:<20}" + "".join(f"{x:>{width}}" for x in cells))

    table(f"mean ± sd over {len(seeds)} seeds (n_docs={n_docs}, iters={iters})",
          [(f"{c}/{b}", [_fmt([r[m] for r in res[(c, b)]], d)
                         for m, d in zip(METRICS, digits)]) for c, b in variants])
    base = res[("global", "start")]
    table("paired difference from global/start (mean ± sd over seeds)",
          [(f"{c}/{b}", [_fmt([r[m] - q[m] for r, q in zip(res[(c, b)], base)], d)
                         for m, d in zip(METRICS, digits)])
           for c, b in variants if (c, b) != ("global", "start")])
    print("\nfamily bump: not built")
    print(f"main() wall time: {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=3, help="seeds per variant")
    ap.add_argument("--n-docs", type=int, default=4000)
    ap.add_argument("--iters", type=int, default=120)
    a = ap.parse_args()
    main(seeds=tuple(range(a.seeds)), n_docs=a.n_docs, iters=a.iters)
