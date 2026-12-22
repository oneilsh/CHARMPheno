"""The public API: the names each public package exports in `__all__`.

Anything reachable only through a submodule not listed here (or through a name with
a leading underscore) is internal and may change between 0.x releases. The pinned
sets below make an addition or removal a deliberate, reviewed change (and a CHANGELOG
entry), not an accident of an import.
"""
import importlib
import re
from pathlib import Path

import pytest

PUBLIC = {
    "spark_vi": {"__version__"},
    "spark_vi.core": {"LocalRunner", "VIConfig", "VIModel", "VIResult", "VIRunner"},
    "spark_vi.models": {"CountingModel", "DagGatedOnlineLDA", "OnlineHDP", "OnlineLDA",
                        "OnlineSTM"},
    "spark_vi.models.topic": {
        "BOWDocument", "CountingModel", "DagGatedOnlineLDA", "GatedBOWDocument",
        "OnlineHDP", "OnlineLDA", "OnlineSTM", "TopicBlockPartition",
        "gate_open_seed_counts", "leaves_first_seeds"},
    "spark_vi.mllib": {
        "DagGatedFeaturizer", "DagGatedFeaturizerModel", "DagGatedLDAEstimator",
        "DagGatedLDAModel", "OnlineHDPEstimator", "OnlineHDPModel",
        "OnlineLDAEstimator", "OnlineLDAModel", "OnlineSTMEstimator", "OnlineSTMModel"},
    "spark_vi.dag": {
        "NodeSet", "ParsedDag", "count_support", "count_support_spark", "drop_nodes",
        "fit_node_set", "learn_node_set", "parse_dag", "DagLayout",
        "ancestor_closure", "children_and_min_depth", "closure_matrix", "descendants",
        "nearest_kept_ancestors", "nearest_kept_parents", "parent_adjacency",
        "parents_over_range", "transitive_reduction_parents"},
    "spark_vi.eval.topic": {
        "CoherenceReport", "compute_npmi_coherence", "credible_words",
        "doc_concentration", "heldout_split", "support_fraction", "support_fraction_by_domain",
        "top_k_used_topics"},
    "spark_vi.io": {"load_result", "save_result"},
    "spark_vi.diagnostics": {"assert_persisted"},
}


@pytest.mark.parametrize("module", sorted(PUBLIC))
def test_exports_are_pinned_and_import(module):
    mod = importlib.import_module(module)
    exported = set(mod.__all__)
    assert exported == PUBLIC[module]
    assert len(mod.__all__) == len(exported), "duplicate names in __all__"
    for name in exported:
        assert hasattr(mod, name), f"{module}.{name} is in __all__ but not defined"
        assert not name.startswith("_") or name == "__version__"


def test_version_matches_the_package_metadata():
    import spark_vi
    # a regex, not tomllib: tomllib is Python 3.11+ and the package supports 3.10
    text = (Path(__file__).parents[1] / "pyproject.toml").read_text()
    version = re.search(r'^version = "([^"]+)"', text, re.M).group(1)
    assert spark_vi.__version__ == version
