"""LocalRunner, the in-memory engine (docs/design/two-engines.md): fast, Spark-free checks.

Agreement with VIRunner on Spark is the one slow test in
test_local_runner_agreement.py; these pin the sampler, the shared-loop bookkeeping
(resume, checkpoint) and that model-held schedules advance.
"""
import numpy as np
import pytest

from spark_vi.core import LocalRunner, VIConfig
from spark_vi.core.local_runner import sample_rows
from spark_vi.models.topic.counting import CountingModel


@pytest.mark.parametrize("with_replacement", [True, False])
def test_sample_rows_matches_rdd_sample_rate(with_replacement):
    """Batch size has mean n * fraction under both of RDD.sample's samplers."""
    n, f = 2000, 0.1
    sizes = [sample_rows(n, f, with_replacement, s).size for s in range(200)]
    assert abs(np.mean(sizes) - n * f) < 5.0
    idx = sample_rows(n, f, with_replacement, 7)
    np.testing.assert_array_equal(idx, sample_rows(n, f, with_replacement, 7))
    assert idx.min() >= 0 and idx.max() < n
    if not with_replacement:
        assert np.unique(idx).size == idx.size


def test_with_replacement_draws_duplicates():
    idx = np.concatenate([sample_rows(500, 0.5, True, s) for s in range(5)])
    assert np.unique(idx).size < idx.size


class _DiagCounting(CountingModel):
    def iteration_diagnostics(self, global_params):
        return {"alpha": float(global_params["alpha"])}


def test_resume_matches_continuous_run(tmp_path):
    """Checkpoint + resume is the uninterrupted fit: the Robbins-Monro counter, the
    minibatch seed stream and the diagnostic traces all continue."""
    from spark_vi.io.export import save_result

    rows = [1] * 60 + [0] * 40
    cfg = dict(convergence_tol=1e-12, mini_batch_fraction=0.3, random_seed=3)
    continuous = LocalRunner(_DiagCounting(), VIConfig(max_iterations=6, **cfg)).fit(rows)
    first = LocalRunner(_DiagCounting(), VIConfig(max_iterations=3, **cfg)).fit(rows)
    save_result(first, tmp_path / "ckpt")
    resumed = LocalRunner(_DiagCounting(), VIConfig(max_iterations=3, **cfg)).fit(
        rows, resume_from=tmp_path / "ckpt")
    assert resumed.n_iterations == continuous.n_iterations == 6
    np.testing.assert_allclose(resumed.global_params["alpha"],
                               continuous.global_params["alpha"])
    np.testing.assert_allclose(resumed.elbo_trace, continuous.elbo_trace)
    assert resumed.diagnostic_traces["alpha"] == pytest.approx(
        continuous.diagnostic_traces["alpha"])
    assert len(resumed.diagnostic_traces["alpha"]) == 6
    # Full batch (no seeds) resumes exactly too.
    full = dict(convergence_tol=1e-12)
    cont = LocalRunner(CountingModel(), VIConfig(max_iterations=6, **full)).fit(rows)
    r3 = LocalRunner(CountingModel(), VIConfig(max_iterations=3, **full)).fit(rows)
    save_result(r3, tmp_path / "full")
    res = LocalRunner(CountingModel(), VIConfig(max_iterations=3, **full)).fit(
        rows, resume_from=tmp_path / "full")
    np.testing.assert_allclose(res.global_params["alpha"], cont.global_params["alpha"])


def test_an_empty_minibatch_counts_with_a_nan_elbo():
    """A tiny fraction of a tiny corpus draws empty batches: those iterations leave
    the parameters unchanged and record NaN, so every trace has n_iterations entries."""
    cfg = VIConfig(max_iterations=20, mini_batch_fraction=0.1, random_seed=0,
                   convergence_tol=1e-12)
    res = LocalRunner(_DiagCounting(), cfg).fit([1, 0] * 5)   # P(empty) = e^-1
    elbo = np.asarray(res.elbo_trace)
    assert res.n_iterations == len(elbo) == len(res.diagnostic_traces["alpha"]) == 20
    empty = np.isnan(elbo)
    assert empty.any() and not empty.all()
    a = np.asarray(res.diagnostic_traces["alpha"])
    for i in np.flatnonzero(empty):
        assert a[i] == (a[i - 1] if i > 0 else 1.0)       # unchanged (prior alpha 1)


def test_checkpoint_and_final_save(tmp_path):
    from spark_vi.io.export import load_result

    cfg = VIConfig(max_iterations=5, convergence_tol=1e-12, checkpoint_interval=2,
                   checkpoint_dir=tmp_path / "ck")
    res = LocalRunner(CountingModel(early_stop=False), cfg).fit([1, 0, 1])
    on_disk = load_result(tmp_path / "ck")
    assert on_disk.n_iterations == res.n_iterations == 5
    np.testing.assert_allclose(on_disk.global_params["alpha"], res.global_params["alpha"])


def test_chunking_does_not_change_the_fit():
    """Chunks are the local analogue of partitions: additive stats, same answer."""
    from spark_vi.models.topic import BOWDocument
    from spark_vi.models.topic.lda import OnlineLDA

    rng = np.random.default_rng(0)
    docs = []
    for _ in range(40):
        w = rng.integers(0, 20, size=15)
        idx, cnt = np.unique(w, return_counts=True)
        docs.append(BOWDocument(indices=idx.astype(np.int32),
                                counts=cnt.astype(np.float64), length=int(cnt.sum())))
    cfg = VIConfig(max_iterations=4, mini_batch_fraction=0.5, random_seed=1,
                   convergence_tol=1e-12)
    a = LocalRunner(OnlineLDA(K=3, vocab_size=20, random_seed=0), cfg).fit(docs)
    b = LocalRunner(OnlineLDA(K=3, vocab_size=20, random_seed=0), cfg,
                    chunk_size=7).fit(docs)
    np.testing.assert_allclose(a.global_params["lambda"], b.global_params["lambda"],
                               rtol=1e-10)


def test_gate_schedule_advances_through_global_params():
    """The leaves-first gate's counter rides global_params on this engine too."""
    from spark_vi.models.topic.dag_gated_lda import DagGatedOnlineLDA
    from spark_vi.dag.layout import DagLayout
    from spark_vi.models.topic.types import GatedBOWDocument

    lay = DagLayout({1: 0, 2: 0, 3: 1}, n_bg=1, tpn=1)
    m = DagGatedOnlineLDA(lay, 12, random_seed=0)
    m.set_gate_schedule(warm=1)
    rng = np.random.default_rng(0)
    docs = []
    for i in range(30):
        idx, cnt = np.unique(rng.integers(0, 12, size=10), return_counts=True)
        docs.append(GatedBOWDocument(idx.astype(np.int32), cnt.astype(np.float64),
                                     int(cnt.sum()), frontier=frozenset({[2, 3][i % 2]})))
    res = LocalRunner(m, VIConfig(max_iterations=3, convergence_tol=1e-12)).fit(docs)
    assert int(res.global_params["gate_iter"]) == 3
    assert (res.global_params["gate_open_at"] >= 0).all()


def test_rejects_empty_corpus_and_non_model():
    with pytest.raises(ValueError):
        LocalRunner(CountingModel()).fit([])
    with pytest.raises(TypeError):
        LocalRunner(object())


def test_broadcast_params_ship_expelogbeta_and_give_identical_stats():
    """The topic models ship exp(E[log beta]) instead of lambda; the E-step's
    statistics are identical either way."""
    from spark_vi.dag.layout import DagLayout
    from spark_vi.models.topic.dag_gated_lda import DagGatedOnlineLDA
    from spark_vi.models.topic.lda import OnlineLDA
    from spark_vi.models.topic.types import BOWDocument, GatedBOWDocument

    rng = np.random.default_rng(0)
    idx = [np.unique(rng.integers(0, 12, 6)).astype(np.int32) for _ in range(5)]
    docs = [BOWDocument(i, np.ones(len(i)), len(i)) for i in idx]
    lay = DagLayout({1: 0, 2: 0, 3: 1}, n_bg=1, tpn=1)
    gdocs = [GatedBOWDocument(d.indices, d.counts, d.length,
                              frontier=frozenset([3]) if i % 2 else frozenset())
             for i, d in enumerate(docs)]
    for model, rows in ((OnlineLDA(K=4, vocab_size=12, random_seed=1), docs),
                        (DagGatedOnlineLDA(lay, 12, random_seed=1), gdocs),
                        (DagGatedOnlineLDA(lay, 12, random_seed=1, domains=[7, 5]), gdocs)):
        gp = model.initialize_global(None)
        shipped = model.broadcast_params(gp)
        assert "lambda" not in shipped and "expElogbeta" in shipped
        a = model.local_update(iter(rows), gp)
        b = model.local_update(iter(rows), shipped)
        for k in a:
            np.testing.assert_allclose(a[k], b[k], rtol=0, atol=0)


def _gated_fixture(n=60, V=24):
    from spark_vi.dag.layout import DagLayout
    from spark_vi.models.topic.types import GatedBOWDocument
    lay = DagLayout({1: 0, 2: 0, 3: 1, 4: 1, 5: 2}, n_bg=2, tpn=1)
    rng = np.random.default_rng(3)
    docs = []
    for i in range(n):
        idx, cnt = np.unique(rng.integers(0, V, size=12), return_counts=True)
        fr = frozenset() if i % 5 == 0 else frozenset({[3, 4, 5, 2][i % 4]})
        docs.append(GatedBOWDocument(idx.astype(np.int32), cnt.astype(np.float64),
                                     int(cnt.sum()), frontier=fr))
    return lay, V, docs


@pytest.mark.parametrize("minibatch", [None, 0.5])
def test_processes_give_the_serial_fit_bit_for_bit(minibatch):
    """Forked workers run the same chunks; merged in chunk order, the multi-process
    fit equals the serial one exactly, through the leaves-first gate and the seeds."""
    from spark_vi.models.topic.dag_gated_lda import DagGatedOnlineLDA
    lay, V, docs = _gated_fixture()
    cfg = VIConfig(max_iterations=4, mini_batch_fraction=minibatch, random_seed=1,
                   convergence_tol=1e-12)

    def fit(processes):
        m = DagGatedOnlineLDA(lay, V, domains=[16, 8], random_seed=0)
        m.set_gate_schedule(warm=1)
        return LocalRunner(m, cfg, chunk_size=9, processes=processes).fit(docs)

    a, b = fit(1), fit(3)
    for m in a.global_params["lambda"]:
        np.testing.assert_array_equal(a.global_params["lambda"][m],
                                      b.global_params["lambda"][m])
    np.testing.assert_array_equal(a.elbo_trace, b.elbo_trace)


def test_processes_without_chunk_size_split_the_batch_evenly():
    """chunk_size=None with N processes = N contiguous chunks; the fit matches the
    serial fit to summation order."""
    from spark_vi.models.topic.dag_gated_lda import DagGatedOnlineLDA
    lay, V, docs = _gated_fixture()
    cfg = VIConfig(max_iterations=3, random_seed=1, convergence_tol=1e-12)
    r = LocalRunner(DagGatedOnlineLDA(lay, V, random_seed=0), cfg, processes=4)
    assert r._chunks(60) == [(0, 15), (15, 30), (30, 45), (45, 60)]
    a = LocalRunner(DagGatedOnlineLDA(lay, V, random_seed=0), cfg).fit(docs)
    b = r.fit(docs)
    np.testing.assert_allclose(a.global_params["lambda"], b.global_params["lambda"],
                               rtol=1e-12)


def test_forked_workers_do_not_share_the_global_rng():
    """A model without a content seed draws from np.random; each forked worker is
    reseeded, so two chunks of identical documents get different gamma inits."""
    from spark_vi.models.topic.dag_gated_lda import DagGatedOnlineLDA
    from spark_vi.core.local_runner import _forked_local_updates
    lay, V, docs = _gated_fixture(n=1)
    m = DagGatedOnlineLDA(lay, V, random_seed=None, cavi_max_iter=1)
    params = m.broadcast_params(m.initialize_global(None))
    rows = docs * 2
    s1, s2 = _forked_local_updates(m, params, rows, [(0, 1), (1, 2)], 2)
    assert not np.array_equal(np.asarray(s1["lambda_stats"]),
                              np.asarray(s2["lambda_stats"]))


def test_unseeded_model_with_processes_is_reproducible_given_the_global_rng():
    """Code review B2: with random_seed=None the workers' np.random seeds come from
    the parent's np.random (one per chunk), so two fits after np.random.seed(0) are
    identical; a different global seed gives a different fit."""
    from spark_vi.models.topic.dag_gated_lda import DagGatedOnlineLDA
    lay, V, docs = _gated_fixture()
    cfg = VIConfig(max_iterations=3, random_seed=1, convergence_tol=1e-12)

    def fit(seed):
        np.random.seed(seed)
        m = DagGatedOnlineLDA(lay, V, random_seed=None, cavi_max_iter=3)
        return LocalRunner(m, cfg, chunk_size=15, processes=2).fit(docs)

    a, b, c = fit(0), fit(0), fit(5)
    np.testing.assert_array_equal(a.global_params["lambda"], b.global_params["lambda"])
    np.testing.assert_array_equal(a.elbo_trace, b.elbo_trace)
    assert not np.array_equal(a.global_params["lambda"], c.global_params["lambda"])


def test_explicit_worker_seeds_fix_the_chunk_draws():
    from spark_vi.models.topic.dag_gated_lda import DagGatedOnlineLDA
    from spark_vi.core.local_runner import _forked_local_updates
    lay, V, docs = _gated_fixture(n=2)
    m = DagGatedOnlineLDA(lay, V, random_seed=None, cavi_max_iter=1)
    params = m.broadcast_params(m.initialize_global(None))
    a = _forked_local_updates(m, params, docs, [(0, 1), (1, 2)], 2, seeds=[7, 8])
    b = _forked_local_updates(m, params, docs, [(0, 1), (1, 2)], 2, seeds=[7, 8])
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x["lambda_stats"]),
                                      np.asarray(y["lambda_stats"]))


def test_forks_only_on_linux(monkeypatch):
    """Code review B3: macOS lists 'fork' but the E-step runs serially there."""
    import spark_vi.core.local_runner as lr
    from spark_vi.models.topic.dag_gated_lda import DagGatedOnlineLDA
    monkeypatch.setattr(lr.sys, "platform", "darwin")
    assert not lr._can_fork()
    called = []
    monkeypatch.setattr(lr, "_forked_local_updates",
                        lambda *a, **k: called.append(1) or [])
    lay, V, docs = _gated_fixture()
    r = LocalRunner(DagGatedOnlineLDA(lay, V, random_seed=0),
                    VIConfig(max_iterations=1, random_seed=1), processes=3)
    r.fit(docs)
    assert not called
    monkeypatch.setattr(lr.sys, "platform", "linux")
    assert lr._can_fork() == ("fork" in __import__("multiprocessing").get_all_start_methods())


def test_two_threads_forking_do_not_mix_their_state():
    """Code review B4: _FORK_STATE is set, forked and cleared under one lock, so two
    runners in two threads each get their own model's statistics."""
    import threading
    from spark_vi.models.topic.dag_gated_lda import DagGatedOnlineLDA
    lay, V, docs = _gated_fixture()
    cfg = VIConfig(max_iterations=2, random_seed=1, convergence_tol=1e-12)

    def fit(seed):
        return LocalRunner(DagGatedOnlineLDA(lay, V, random_seed=seed), cfg,
                           chunk_size=15, processes=2).fit(docs)

    want = {s: fit(s).global_params["lambda"] for s in (0, 1)}
    got = {}
    ts = [threading.Thread(target=lambda s=s: got.__setitem__(s, fit(s))) for s in (0, 1)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    for s in (0, 1):
        np.testing.assert_array_equal(got[s].global_params["lambda"], want[s])


def test_processes_zero_means_one_per_cpu_and_negative_is_refused():
    import os
    from spark_vi.models.topic.counting import CountingModel
    assert LocalRunner(CountingModel(), processes=0).processes == (os.cpu_count() or 1)
    with pytest.raises(ValueError):
        LocalRunner(CountingModel(), processes=-1)
