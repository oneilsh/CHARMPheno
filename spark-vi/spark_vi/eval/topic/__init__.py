"""Topic-model evaluation that applies to any of the models.

NPMI coherence of a model's topics on held-out documents (`compute_npmi_coherence`),
topic sharpness as the fraction of a topic's mass above its prior
(`support_fraction`, per vocabulary domain for multi-domain models), which words of a topic row the data backs (`credible_words`), per-document
concentration of the topic proportions, the held-out split STM's predictive scoring
uses, and the HDP's used-topic selection. The DAG-gated model's gated NPMI is in
`spark_vi.eval.topic.gated_npmi`, and the cross-vocabulary-domain NPMI of a
multi-domain model's topics beside it in `spark_vi.eval.topic.cross_npmi`.
"""
from spark_vi.eval.topic.coherence import compute_npmi_coherence
from spark_vi.eval.topic.credible import credible_words
from spark_vi.eval.topic.concentration import doc_concentration
from spark_vi.eval.topic.hdp_helpers import top_k_used_topics
from spark_vi.eval.topic.heldout import heldout_split
from spark_vi.eval.topic.sharpness import support_fraction, support_fraction_by_domain
from spark_vi.eval.topic.types import CoherenceReport

__all__ = ["CoherenceReport", "compute_npmi_coherence", "credible_words",
           "doc_concentration",
           "heldout_split", "support_fraction", "support_fraction_by_domain",
           "top_k_used_topics"]
