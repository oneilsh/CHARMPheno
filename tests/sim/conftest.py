"""Tiny hand-built inputs for the realistic gate-schedule simulator's tests.

`tiny_sources()` stands in for the AllOfUs-on-Mondo usage export and the Hugging Face
LDA topics: eleven nodes in two top-level branches (`A`, `B`), one node with two
parents (`M`, under `A2` and `B1`), one node too small to survive the node-set
threshold (`A1c`), a parent with four children (`A1`, so it carries a partly shared
set whichever children are reached), and a 3-topic β over 50 concepts. Nothing here
is copied from the real inputs.

Tests marked `gate_options` need spark-vi PR #30's gate-schedule options
(`set_gate_schedule(background_open=)`, `leaves_first_seeds(background=)`); they are
skipped when the spark-vi on the path lacks them (the vendored copy before PR #30 is
merged and vendored).
"""
import numpy as np
import pytest

from analysis.sim.world import Sources, UsageNode

GATE_OPTIONS_REASON = "needs spark-vi PR #30 (gate-schedule options)"


def pytest_configure(config):
    config.addinivalue_line("markers", f"gate_options: {GATE_OPTIONS_REASON}")


def pytest_collection_modifyitems(config, items):
    from analysis.sim.fit import gate_options_available
    if gate_options_available():
        return
    skip = pytest.mark.skip(reason=GATE_OPTIONS_REASON)
    for item in items:
        if "gate_options" in item.keywords:
            item.add_marker(skip)

# id: (parents, count, std_concepts)
_NODES = {
    "A": ((), 0, (1,)),
    "A1": (("A",), 100, (2, 3)),
    "A1a": (("A1",), 300, (4, 5, 6)),
    "A1b": (("A1",), 200, (7, 8)),
    "A1c": (("A1",), 2, (9,)),
    "A1d": (("A1",), 60, (19, 20, 21)),
    "A2": (("A",), 50, (10,)),
    "M": (("A2", "B1"), 120, (11, 12)),
    "B": ((), 40, (13,)),
    "B1": (("B",), 150, (14, 15)),
    "B1x": (("B1",), 250, (16, 17, 18)),
}


def _depths():
    memo = {}

    def depth(u):
        if u not in memo:
            ps = _NODES[u][0]
            memo[u] = 1 if not ps else 1 + max(depth(p) for p in ps)
        return memo[u]
    return {u: depth(u) for u in _NODES}


def tiny_sources() -> Sources:
    depth = _depths()
    nodes = {"root": UsageNode(id="root", parents=(), count=0, depth=0,
                               std_concepts=(), label="root")}
    for u, (ps, count, concepts) in _NODES.items():
        nodes[u] = UsageNode(id=u, parents=ps or ("root",), count=count,
                             depth=depth[u], std_concepts=concepts, label=u)
    # 50 HF concepts: six of the node concepts plus 44 others. Topic 0 leans on the A
    # branch's concepts, topic 1 on the B branch's, topic 2 is general.
    hf_concepts = np.array([2, 4, 7, 11, 14, 16] + list(range(100, 144)), np.int64)
    rng = np.random.default_rng(123)
    beta = rng.gamma(0.3, size=(3, hf_concepts.size)) + 1e-3
    beta[0, [0, 1, 2]] += 2.0
    beta[0, 6:20] += 0.5
    beta[1, [3, 4, 5]] += 2.0
    beta[1, 20:34] += 0.5
    beta[2, 34:] += 0.5
    beta /= beta.sum(axis=1, keepdims=True)
    return Sources(nodes=nodes, root="root", hf_beta=beta, hf_concepts=hf_concepts,
                   hf_usage=np.array([0.5, 0.3, 0.2]))


TINY_KW = dict(branches=("A", "B"), target_nodes=(9, 10), n_bg=3, vocab_size=56)


@pytest.fixture(scope="module")
def tiny_world():
    from analysis.sim.world import build_world
    return build_world(tiny_sources(), seed=0, n_docs=2000, **TINY_KW)
