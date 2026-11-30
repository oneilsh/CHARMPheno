"""The 20 Newsgroups corpus as bag-of-words documents, for the LDA and HDP examples.

About 18,000 Usenet posts in 20 newsgroups (Lang, 1995), downloaded on first use by
scikit-learn (`pip install "spark-vi[examples]"`) into the examples' cache. Headers,
signatures and quoted replies are removed, so the topics come from the posts' own
text. The vocabulary keeps words in at least `min_df` documents and at most
`max_df` of them, English stopwords removed, the `vocab_size` most frequent.
"""
from __future__ import annotations

import numpy as np

from _data import cache_dir

SMALL_CATEGORIES = ["rec.sport.hockey", "sci.space", "comp.graphics", "talk.politics.guns"]


def load_newsgroups(subset="train", *, categories=None, max_docs=None, vocab_size=5000,
                    min_df=5, max_df=0.5, vocabulary=None, seed=0):
    """`(X, vocab, labels, label_names)`: a (documents x vocabulary) scipy sparse count
    matrix, the vocabulary, each document's newsgroup and the newsgroup names.

    Pass the training split's `vocabulary` when loading the test split, so both share
    one vocabulary. Empty documents (no vocabulary word) are dropped."""
    from sklearn.datasets import fetch_20newsgroups
    from sklearn.feature_extraction.text import CountVectorizer

    data = fetch_20newsgroups(subset=subset, categories=categories, shuffle=True,
                              random_state=seed, remove=("headers", "footers", "quotes"),
                              data_home=str(cache_dir("scikit-learn")))
    texts, labels = data.data, np.asarray(data.target)
    if max_docs is not None:
        texts, labels = texts[:max_docs], labels[:max_docs]
    if vocabulary is None:
        vec = CountVectorizer(stop_words="english", min_df=min_df, max_df=max_df,
                              max_features=vocab_size, token_pattern=r"(?u)\b[a-zA-Z]{3,}\b")
    else:
        vec = CountVectorizer(vocabulary=vocabulary, token_pattern=r"(?u)\b[a-zA-Z]{3,}\b")
    X = vec.fit_transform(texts).tocsr()
    X.sort_indices()                     # SparseVector needs increasing indices
    keep = np.asarray(X.sum(axis=1)).ravel() > 0
    return X[keep], list(vec.get_feature_names_out()), labels[keep], list(data.target_names)


def to_dataframe(spark, X, labels=None, *, num_partitions=None):
    """A Spark DataFrame with `doc_id`, `features` (SparseVector counts), and
    `label` when given: what the MLlib stages take."""
    from pyspark.ml.linalg import Vectors

    V = X.shape[1]
    rows = []
    for d in range(X.shape[0]):
        row = X.getrow(d)
        vec = Vectors.sparse(V, row.indices.tolist(), row.data.astype(float).tolist())
        rows.append((d, vec) if labels is None else (d, vec, int(labels[d])))
    cols = ["doc_id", "features"] + ([] if labels is None else ["label"])
    df = spark.createDataFrame(rows, cols)
    return df.repartition(num_partitions) if num_partitions else df
