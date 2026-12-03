"""spark-vi's STM vs R's `stm` on two real corpora, under the spectral init's anchor
rules (results.md, #8).

    python corpora.py make ng OUT/ng                  # 20 Newsgroups
    python corpora.py make poliblog OUT/pb            # poliblog5k, as compare.py
    Rscript fit_r_corpus.R OUT/ng 20 "~ group"
    Rscript fit_r_corpus.R OUT/pb 20 "~ rating + s(day)"
    python corpora.py fit OUT/ng 20 rinit mean df5 any ...

`make ng` writes the training split of examples/data_newsgroups.py (all 20 groups;
words in at least 5 documents and at most half of them, English stopwords removed,
the 5,000 most frequent), its test split on the same vocabulary (the NPMI reference),
the newsgroup as a categorical covariate, and the design (an intercept and 19
indicators, R's treatment coding). `make poliblog` writes poliblog5k with
`~ rating + s(day)` (compare.py's design; its NPMI reference is the corpus itself).

`fit` fits spark-vi full batch (LocalRunner, at most 40 iterations, relative ELBO
tolerance 1e-4, OnlineSTM's defaults otherwise) from the spectral initialization under
each anchor-candidate rule (`mean`: words at or above the mean marginal, spark-vi's
dense default; `df<n>`: words in at least n documents; `any`: every word, R's rule;
`rinit`: R's own initialization), and reports for each:

- the anchors: document frequencies, and how many are R's (R's anchors from
  stm:::fastAnchor, written by fit_r_corpus.R);
- agreement with R's fit: matched-topic JSD, and the covariate effects (OLS of each
  topic's proportions on the effect columns: the 19 group indicators, or
  ratingLiberal), corr and slope over matched topics;
- topic quality: NPMI coherence of the top 10 words (pairs in at least 3 reference
  documents), median over topics, on the reference documents; and held-out
  log-likelihood per token by document completion (spark_vi.eval.topic.heldout: 30%
  of each document's tokens held out, theta inferred from the rest by OnlineSTM's
  E-step with the topics read as their means, the held-out tokens scored under
  theta @ beta), on up to 2,000 reference documents (20 Newsgroups: the test split,
  with its newsgroup as the covariate; poliblog5k: the corpus itself).

R's own fit gets the same quality columns.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "examples"))
sys.path.insert(0, str(HERE))

from compare import entropy_bits, jsd_matrix                 # noqa: E402
from differences import _sigma_median, infer_theta          # noqa: E402

from spark_vi.core import LocalRunner, VIConfig              # noqa: E402
from spark_vi.eval.topic.coherence import (                  # noqa: E402
    _aggregate_topic_coherence, _top_n_terms_per_topic)
from spark_vi.eval.topic.heldout import _predictive_loglik, heldout_split  # noqa: E402
from spark_vi.models.topic._linalg import safe_inverse       # noqa: E402
from spark_vi.models.topic.stm import _softmax, _stm_doc_inference  # noqa: E402
from spark_vi.models.topic.spectral_init import (            # noqa: E402
    document_frequency, find_anchors, spectral_init_beta, word_cooccurrence)
from spark_vi.models.topic.stm import OnlineSTM              # noqa: E402
from spark_vi.models.topic.types import STMDocument          # noqa: E402


def _write_docs(path, rows):
    with open(path, "w") as f:
        for idx, cnt in rows:
            f.write(" ".join(f"{i + 1}:{int(c)}" for i, c in zip(idx, cnt)) + "\n")


def make(which: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if which == "ng":
        from data_newsgroups import load_newsgroups
        X, vocab, labels, names = load_newsgroups("train")
        Xt, _, _, _ = load_newsgroups("test", vocabulary=vocab)
        rows = [(X.getrow(d).indices, X.getrow(d).data) for d in range(X.shape[0])]
        _, _, labels_t, _ = load_newsgroups("test", vocabulary=vocab)
        _write_docs(out / "ref_docs.txt",
                    [(Xt.getrow(d).indices, Xt.getrow(d).data) for d in range(Xt.shape[0])])
        groups = [names[g] for g in labels]
        (out / "meta.csv").write_text("group\n" + "\n".join(groups) + "\n")
        levels = sorted(set(groups))                # R's factor levels: sorted
        G = np.array([levels.index(g) for g in groups])
        design = np.column_stack([np.ones(len(G))] + [(G == j).astype(float)
                                                      for j in range(1, len(levels))])
        effect_cols = list(range(1, len(levels)))
        Gt = np.array([levels.index(names[g]) for g in labels_t])
        np.savetxt(out / "ref_design.csv",
                   np.column_stack([np.ones(len(Gt))] + [(Gt == j).astype(float)
                                                         for j in range(1, len(levels))]),
                   delimiter=",")
    else:
        from data_poliblog import load_poliblog
        from stm_poliblog import prevalence_design
        c = load_poliblog()
        vocab, rows = c.vocab, c.docs
        c.meta[["rating", "day"]].to_csv(out / "meta.csv", index=False)
        design, names = prevalence_design(c.meta)
        effect_cols = [names.index("ratingLiberal")]
    _write_docs(out / "docs.txt", rows)
    (out / "vocab.txt").write_text("\n".join(vocab) + "\n")
    np.savetxt(out / "design.csv", design, delimiter=",")
    (out / "effect_cols.json").write_text(json.dumps(effect_cols))
    print(f"{len(rows)} documents, {len(vocab)} terms, "
          f"{int(sum(np.sum(c) for _, c in rows))} tokens")


def _read_docs(path):
    out = []
    for line in Path(path).read_text().splitlines():
        p = np.array([t.split(":") for t in line.split()], dtype=np.int64)
        out.append((p[:, 0] - 1, p[:, 1].astype(float)))
    return out


def npmi(beta, ref: sp.csr_matrix, top_n=10, min_pair_count=3) -> np.ndarray:
    """Per-topic NPMI of the top `top_n` words, on binary document co-occurrence in
    `ref` (spark_vi.eval.topic.coherence's aggregation, computed locally)."""
    top = _top_n_terms_per_topic(beta, top_n)
    terms = np.unique(top)
    B = (ref[:, terms] > 0).astype(np.float64)
    C = (B.T @ B).toarray()
    pos = {int(t): i for i, t in enumerate(terms)}
    doc_freqs = {int(t): int(C[i, i]) for t, i in pos.items()}
    pair_freqs = {(int(a), int(b)): int(C[pos[a], pos[b]])
                  for a in terms for b in terms if a < b}
    vals, _ = _aggregate_topic_coherence(top_n_indices=top, doc_freqs=doc_freqs,
                                         pair_freqs=pair_freqs, n_docs=ref.shape[0],
                                         min_pair_count=min_pair_count)
    return vals


def heldout(beta, Gamma, Sigma, ref, docs, n=2000) -> float:
    """Per-token held-out log-likelihood by document completion (see the module
    docstring); the same procedure for every fit, R's included."""
    from threadpoolctl import threadpool_limits
    K = beta.shape[0]
    allowed = np.arange(K)
    prec = safe_inverse(Sigma)
    eb = np.maximum(beta, 1e-300)
    ll, tok = 0.0, 0.0
    with threadpool_limits(1):
        for d, doc in enumerate(docs[:n]):
            sp_ = heldout_split(doc, holdout_frac=0.3, seed=d)
            if sp_ is None or sp_[2].size == 0:
                continue
            vis, hi, hc = sp_
            eta, _, _ = _stm_doc_inference(indices=vis.indices, counts=vis.counts,
                                           expElogbeta=eb, Gamma=Gamma,
                                           Sigma_inv_allowed=prec, x=vis.x,
                                           max_iter=500, tol=1e-4, allowed=allowed,
                                           reference=ref)
            ll += _predictive_loglik(_softmax(eta), beta, hi, hc)
            tok += float(hc.sum())
    return ll / tok


def fit(out: Path, K: int, runs: list[str]) -> None:
    X = np.loadtxt(out / "design.csv", delimiter=",")
    eff_cols = json.loads((out / "effect_cols.json").read_text())
    V = len((out / "vocab.txt").read_text().splitlines())
    rows = _read_docs(out / "docs.txt")
    docs = [STMDocument(indices=i, counts=c, length=int(c.sum()), x=X[d],
                        groups=frozenset()) for d, (i, c) in enumerate(rows)]
    if (out / "ref_docs.txt").exists():
        ref_rows = _read_docs(out / "ref_docs.txt")
        X_ref = np.loadtxt(out / "ref_design.csv", delimiter=",")
    else:
        ref_rows, X_ref = rows, X
    ho_docs = [STMDocument(indices=i, counts=c, length=int(c.sum()), x=X_ref[d],
                           groups=frozenset()) for d, (i, c) in enumerate(ref_rows)]
    ref = sp.csr_matrix((np.concatenate([c for _, c in ref_rows]),
                         (np.repeat(np.arange(len(ref_rows)), [len(i) for i, _ in ref_rows]),
                          np.concatenate([i for i, _ in ref_rows]))),
                        shape=(len(ref_rows), V))

    def effects(theta):
        coef, *_ = np.linalg.lstsq(X, theta, rcond=None)
        return coef[eff_cols]                        # (n_effects, K)

    r = out / "r"
    beta_r = np.loadtxt(r / "beta.csv", delimiter=",")
    theta_r = np.loadtxt(r / "theta.csv", delimiter=",")
    eff_r = effects(theta_r)
    anchors_r = [int(a) - 1 for a in (r / "anchors.txt").read_text().split()]
    init_r = np.loadtxt(r / "init_beta.csv", delimiter=",")
    tokens = float(sum(d.length for d in docs))
    df = document_frequency(docs, V)
    Q = word_cooccurrence(docs, V)
    part = OnlineSTM(K=K, vocab_size=V, P=X.shape[1])._effective_partition()
    info = json.loads((r / "r_fit.json").read_text())
    gamma_r = np.column_stack([np.loadtxt(r / "gamma.csv", delimiter=","),
                               np.zeros(X.shape[1])])          # topic K: R's reference
    sigma_r = np.zeros((K, K))
    sigma_r[:K - 1, :K - 1] = np.loadtxt(r / "sigma.csv", delimiter=",")
    sigma_r[K - 1, K - 1] = 1.0                                # inert reference row
    ho_r = heldout(beta_r, gamma_r, sigma_r, K - 1, ho_docs)
    print(f"\nR: {info['em_iterations']} EM iterations, {info['wall_seconds']:.0f} s; "
          f"anchors' document frequency min {df[anchors_r].min():.0f}, median "
          f"{np.median(df[anchors_r]):.0f} (vocabulary: min {df.min():.0f}, median "
          f"{np.median(df):.0f}); NPMI median {np.nanmedian(npmi(beta_r, ref)):.3f}, "
          f"held-out log-lik per token {ho_r:.4f}, "
          f"topic entropy {np.median(entropy_bits(beta_r)):.2f}, largest share "
          f"{np.median(theta_r.max(axis=1)):.2f}\n")
    print("| run | anchors: df min / median | R's anchors | init JSD to R's init | JSD to R "
          "(median) | pairs < 0.2 | effect corr | slope | NPMI (median) | held-out "
          "log-lik / token | topic entropy "
          "| largest share | Sigma diag median | iterations | fit s |")
    print("|---" * 15 + "|")
    for run in runs:
        t = run.split("+")
        rule = t[0]
        kw = dict(K=K, vocab_size=V, P=X.shape[1])
        if "unit" in t:
            kw["estimate_sigma_diagonal"] = False
        if rule == "rinit":
            beta0, anc = init_r, anchors_r
        else:
            mdf = None if rule == "mean" else (1 if rule == "any" else int(rule[2:]))
            beta0 = spectral_init_beta(docs, part, V, min_doc_freq=mdf)
            anc = find_anchors(Q, K, **({} if mdf is None else
                                        {"doc_freq": df, "min_doc_freq": mdf}))
        Ji = jsd_matrix(init_r, beta0)
        ri, ci = linear_sum_assignment(Ji)
        model = OnlineSTM(**kw)
        t0 = time.time()
        res = LocalRunner(model, VIConfig(max_iterations=40, convergence_tol=1e-4,
                                          mini_batch_fraction=None), processes=4).fit(
            docs, data_summary={"spectral_beta": beta0, "n_tokens": tokens})
        wall = time.time() - t0
        gp = res.global_params
        beta = gp["lambda"] / gp["lambda"].sum(axis=1, keepdims=True)
        theta = infer_theta(model, gp, docs)
        J = jsd_matrix(beta_r, beta)
        rr, cc = linear_sum_assignment(J)
        a, b = eff_r.ravel(), effects(theta)[:, cc].ravel()
        np.savez(out / f"sparkvi-{run}.npz", beta=beta, theta=theta, Gamma=gp["Gamma"],
                 Sigma=gp["Sigma"])
        ho = heldout(beta, gp["Gamma"], gp["Sigma"], model._reference_index(), ho_docs)
        print(f"| {run} | {df[anc].min():.0f} / {np.median(df[anc]):.0f} | "
              f"{len(set(anc) & set(anchors_r))} of {K} | {np.median(Ji[ri, ci]):.3f} | "
              f"{np.median(J[rr, cc]):.3f} | {(J[rr, cc] < 0.2).sum()} | "
              f"{np.corrcoef(a, b)[0, 1]:.2f} | {np.polyfit(a, b, 1)[0]:.2f} | "
              f"{np.nanmedian(npmi(beta, ref)):.3f} | {ho:.4f} | "
              f"{np.median(entropy_bits(beta)):.2f} | "
              f"{np.median(theta.max(axis=1)):.2f} | {_sigma_median(model, gp):.3g} | "
              f"{len(res.elbo_trace)} | {wall:.0f} |", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2], Path(sys.argv[3]))
    else:
        fit(Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])
