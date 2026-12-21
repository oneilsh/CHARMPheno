"""Write-through cache for the CaseFindingBundle (piece-3 driver).

assemble_case_finding_corpus re-extracts from BigQuery, refits CountVectorizer,
and rebuilds the label DAG on every call. This module caches the resulting
bundle under a content-hash key so repeat runs (same assembly inputs) reload
parquet + a small JSON instead of rebuilding. Mirrors analysis/cloud/
_corpus_cache.py, but the bundle is richer than (bow, vocab, names): it also
carries the label DAG, names + ledger, stored as a text-serialized meta.json.

The domain module (charmpheno.omop.case_finding_assembly) stays cache-free; the
driver layer owns caching, exactly as _corpus_load wraps to_bow_dataframe.

Both bundle shapes ride the same layout. A single-domain `CaseFindingBundle` has
one `vocab_map` and a `features` column; the multi-domain `MultiDomainBundle`
(charmpheno.omop.multi_domain — the shape the Mondo path assembles) has a LIST of
`vocab_maps` and `features_0..features_{N-1}` columns. The parquet writes persist
whatever columns the frames carry, so only the meta needed teaching: it stores
`vocab_maps` for the multi-domain bundle and `vocab_map` for the single-domain
one, and `try_load` reconstructs whichever dataclass the meta describes.

Cache layout under {cache_uri}/{key}/:
    train.parquet/   test.parquet/    the split DataFrames
    meta/            a one-column text file holding json.dumps(python fields)
"""
from __future__ import annotations

import hashlib
import inspect
import json
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from pyspark.sql import SparkSession
    from charmpheno.omop.case_finding_assembly import CaseFindingBundle


def _module_source_hash(module) -> str:
    try:
        return hashlib.sha256(inspect.getsource(module).encode()).hexdigest()[:16]
    except (OSError, TypeError):
        return "src-unavailable"


# The DOC-UNIT identity every assembler in the repo currently builds: both
# `case_finding_assembly.assemble_case_finding_corpus:640` and
# `multi_domain.assemble_multidomain_case_finding_corpus:408` construct
# `PatientCohortDocSpec(min_doc_length=doc_min_length)`, and the Mondo providers
# are handed a `PatientCohortDocSpec()` driver-side (dag_gated_fit). The token is
# the spec's `name` field — its class identity; the only other identity-bearing
# parameter, `min_doc_length`, is ALREADY folded as `doc_min_length`.
#
# Why a DEFAULT and a fold-when-it-differs rather than an unconditional payload
# field: the doc spec was absent from every key ever computed, so folding it
# unconditionally would move every key in the repo — including the four hashes
# pinned in tests/scripts/test_case_finding_cache_mondo.py — for a change that
# alters no corpus. Folding only a NON-default value leaves today's keys
# byte-identical while making tomorrow's doc-unit change visible, which is the
# whole point: the driver-side doc spec is hard-coded, so changing it alone would
# otherwise poison the cache under a byte-identical key (audit seam 4 / R5.3).
# This is the same "fold only when it is on" discipline `gate_attestation` and `mondo`
# follow.
DEFAULT_DOC_SPEC = "patient_cohort"


def compute_bundle_cache_key(*, source_table=None, person_mod, vocab_size, min_df,
                             min_patient_count, doc_min_length, prior_obs_days=None,
                             window_days=None, disease, holdout_frac,
                             split_salt=None,
                             cdr=None, strip_mode="test_only",
                             window_mode="forward", lookback_days=365,
                             label_window_days=365, multidomain=False,
                             extra_domains=(), index_mode="disease", mondo=False,
                             mondo_version="", mondo_branch="",
                             mondo_native=False,
                             mondo_native_version="",
                             doc_spec=DEFAULT_DOC_SPEC,
                             episode_sampling=None,
                             gate_frontier_mode=None,
                             gate_attestation=None,
                             mondo_ladder="native", aou_mondo="",
                             measurement_presence=True, gene_domain=None,
                             doc_floor_mode="per_domain") -> str:
    """Stable 16-hex hash of the inputs that determine the assembled bundle.

    Folds cohort_defs_version(), corpus_code_version() (the loaders, measurement
    tokens and bag-of-words prep) and content hashes of condition_dag and
    case_finding_assembly, so any assembly-logic edit auto-invalidates the cache
    (same discipline as _corpus_cache's cohort_defs). `v` is the manual shape
    version for layout changes unrelated to that source.

    What is NOT an input (spec 2026-10-30, v6): the node-set threshold
    (`min_n` / `min_positives`), the topic layout (`n_bg`, `tpn`) and the readout's
    `label_mask_mode` / `emit_labels`. The bundle carries the whole label DAG and
    each document's attested node ids; pruning, landing, the gate's layout and the
    dense targets are the estimator's and the readout's, so one bundle serves every
    fit of the corpus. `spark_vi.dag.layout` stopped shaping the bundle with them
    and is no longer folded.

    `split_salt` defaults to the assembly's own `_SPLIT_SALT` constant when not
    given, so the key stays consistent with the split the (unparameterized)
    driver actually produces — callers that don't vary the salt (the driver has
    no --split-salt) get a correct, stable key rather than a missing-arg error.

    `disease` is the corpus identity (it determines both the foreground cohort
    and the label-DAG anchors via cohorts.disease_anchors); the anchor concept-
    ids no longer appear in the key directly. cohort_defs_version() folds in the
    registry, so editing a disease's anchor set also invalidates the key.

    `multidomain=True` selects the MULTI-DOMAIN corpus identity (the
    `charmpheno.omop.multi_domain` assembler): the per-domain `extra_domains` and
    the `index_mode`, plus `mondo`/`mondo_version`/`mondo_branch`
    and `mondo_native` (+ `mondo_native_version` and the source hashes of
    `charmpheno.mondo` and `spark_vi.dag.ops`) for the native Mondo label space, the
    only Mondo flavour since ADR 0051 (`mondo` without `mondo_native` raises). The
    `multidomain` marker guarantees the (vocab_maps) meta format can never land under
    a key a single-domain (vocab_map) entry occupies.

    `source_table`/`prior_obs_days`/`window_days` are required for the
    single-domain key and IGNORED (pinned to null) for the multi-domain one: that
    assembler is lookback-only and reads none of the three, so leaving them in
    would let a knob nobody consulted split the cache.

    `doc_spec` is the DOC-UNIT identity (see `DEFAULT_DOC_SPEC`). It is folded ONLY
    when it differs from today's constant, so every existing key is byte-identical
    while a future doc-unit change (an `EpisodeDocSpec`, say) can no longer land a
    different corpus under the same key.

    `episode_sampling` (exp 0111 WP-D2) is the identity of a driver-built EXTERNAL
    index frame — the episode arm or its matched-random sibling. Folded ONLY when
    supplied (`index_mode="external"`), so every existing key is byte-identical;
    see the fold site below.

    `gate_frontier_mode` (exp 0111 WP-D3 / D13, removed in the 2026-10 cleanup) is
    still folded when given, so a spec asking for it can never alias onto a plain
    key (the drivers refuse such a spec before keying it).

    `gate_attestation` (label redesign R2, spec 2026-10-13) marks a bundle whose TRAIN
    split carries the all-ever attestation (`gate_labels`, `ever`). Folded ONLY when
    not the default label-year gate.

    `mondo_ladder="aou"` (plan 2026-12-15-aou-mondo-labels) marks labels built from the
    vendored aou-on-mondo ladder on `condition_occurrence`; `aou_mondo` is its identity
    (`charmpheno.mondo.aou_ladder.aou_key_identity`: package and guard version, vendored
    commit, HPO release, rungs, label table) and the sources of the two CHARMPheno
    modules that run it are folded too. Folded ONLY on that path.
    """
    from charmpheno.omop import condition_dag, case_finding_assembly
    from charmpheno.omop.cohorts import cohort_defs_version
    from charmpheno.omop.source_identity import corpus_code_version
    if not multidomain and (source_table is None or prior_obs_days is None
                            or window_days is None):
        raise TypeError(
            "compute_bundle_cache_key requires source_table, prior_obs_days and "
            "window_days for the single-domain (SNOMED) key; they are optional "
            "only on the multidomain=True path, which pins them out of the key.")
    if split_salt is None:
        split_salt = case_finding_assembly._SPLIT_SALT
    payload = {
        "source_table": source_table, "person_mod": int(person_mod),
        "vocab_size": vocab_size, "min_df": float(min_df),
        "min_patient_count": int(min_patient_count),
        "doc_min_length": int(doc_min_length),
        "prior_obs_days": None if prior_obs_days is None else int(prior_obs_days),
        "window_days": None if window_days is None else int(window_days),
        "disease": str(disease),
        "holdout_frac": float(holdout_frac), "split_salt": int(split_salt),
        "cdr": cdr, "strip_mode": strip_mode,
        "window_mode": window_mode, "lookback_days": int(lookback_days),
        "label_window_days": int(label_window_days),
        "cohort_defs": cohort_defs_version(),
        "corpus_code": corpus_code_version(),
        "dag_src": _module_source_hash(condition_dag),
        "assembly_src": _module_source_hash(case_finding_assembly),
        # v6 (spec 2026-10-30): the bundle carries the whole label DAG and the
        # attested node ids (`labels`, `gate_labels`) instead of a pruned engine
        # DAG, `frontier` and dense `label` / `labelMask`.
        "v": 6,
    }
    # The doc unit. Every corpus in the repo was assembled under
    # DEFAULT_DOC_SPEC, and none of their keys names it, so folding the default
    # would orphan all of them for no semantic change; folding anything ELSE is
    # what closes the silent-poisoning hole (audit seam 4). Same discipline as
    # `gate_attestation` below — a field appears in the payload only when it says
    # something the payload does not already say.
    if str(doc_spec) != DEFAULT_DOC_SPEC:
        payload["doc_spec"] = str(doc_spec)
    # exp 0111 WP-D2: the episode-anchored (or matched-random) sampling design.
    # A DIFFERENT index frame is a DIFFERENT corpus, but the index frame itself is
    # a driver-built DataFrame that never rides the assembler kwargs — so its
    # identity (the arm plus the gap/cap/salt/gate parameters that determine which
    # (person, index_date) rows exist) is folded here as an explicit dict. The two
    # arms (`episode` / `random`) share every parameter and differ only in `arm`,
    # so `arm` is what splits their two bundles. Folded ONLY when supplied (the
    # `index_mode="external"` path), for the fold-only-when-on reason: every
    # population/disease/mondo key ever computed passed no episode_sampling and
    # must stay byte-identical, and the tripwire suite pins that.
    if episode_sampling:
        payload["episode_sampling"] = {
            k: episode_sampling[k] for k in sorted(episode_sampling)}
    # exp 0111 WP-D3 (D13): the gate/label-separation identity. A gated bundle
    # reads a 90-day `frontier` while its `label`/`labelMask` stay the 365-day
    # frame — same labels, DIFFERENT gate — so it is a distinct cached artifact
    # from the un-gated (365-day-frontier) episode bundle. Folded ONLY when a gate
    # is actually requested (never for 'none'/absent), the `episode_sampling`
    # discipline, so every existing key is byte-identical and the tripwire pins it.
    if gate_frontier_mode and str(gate_frontier_mode) != "none":
        payload["gate_frontier_mode"] = str(gate_frontier_mode)
    if gate_attestation and str(gate_attestation) != "label":
        payload["gate_attestation"] = str(gate_attestation)
    # The measurement domain without its bare-presence tokens (plan
    # 2026-12-15-aou-mondo-labels, WP6). Folded ONLY when dropped, so every existing
    # key keeps its value.
    if not measurement_presence:
        payload["measurement_presence"] = False
    if gene_domain is not None:
        if not multidomain:
            raise ValueError("gene_domain requires multidomain=True")
        from charmpheno.omop import gene_tokens
        payload["gene_domain"] = {**gene_domain,
                                  "gene_tokens_src": _module_source_hash(gene_tokens)}
    # Document-eligibility mode (spec 2026-12-21): folded ONLY when not the default, so
    # a per_domain key is byte-identical to one computed before the knob existed.
    if doc_floor_mode not in ("per_domain", "total"):
        raise ValueError(
            f"doc_floor_mode must be 'per_domain' or 'total', got {doc_floor_mode!r}")
    if doc_floor_mode != "per_domain":
        if not multidomain:
            raise ValueError("doc_floor_mode requires multidomain=True")
        payload["doc_floor_mode"] = str(doc_floor_mode)
    # Same discipline for the multi-domain / Mondo identity: folded ONLY when that
    # path is in use, so a SNOMED key computed before this existed is unchanged.
    if multidomain:
        from charmpheno.omop import multi_domain
        # Order MATTERS: extra_domains[i] is domain i+1, i.e. it decides which
        # vocabulary features_{i+1} carries. Normalized to a list of str so a tuple
        # and a list of the same domains hash alike (the driver splits a CLI string
        # into a tuple; a manifest round-trips it as a JSON list).
        payload["multidomain"] = True
        payload["extra_domains"] = [str(d) for d in (extra_domains or ())]
        payload["index_mode"] = str(index_mode)
        payload["multi_domain_src"] = _module_source_hash(multi_domain)
        # The lookback-only assembler never reads the forward-window knobs; pin
        # them so a stray --source-table / --window-days cannot split the cache.
        payload["source_table"] = None
        payload["prior_obs_days"] = None
        payload["window_days"] = None
        payload["window_mode"] = "lookback"
        payload["mdv"] = 1            # multi-domain cache-format version
        if mondo:
            # The label subgraph and the code ladder are BUILT
            # (charmpheno.mondo.native_dag), not loaded from concept_ancestor, so their
            # identity is the build inputs plus the source of every module the build
            # runs: the native build, the Mondo->OMOP map, the release fetch and the
            # generic graph operations. The anchor flavour (mondo without
            # mondo_native) was removed with ADR 0051; the splice module `collapse`
            # and the `min_positives` threshold with spec 2026-10-30.
            if not mondo_native:
                raise ValueError(
                    "compute_bundle_cache_key: mondo=True requires mondo_native=True "
                    "(the anchor-Mondo label space was removed with ADR 0051)")
            from charmpheno.mondo import (bundle_assembly, native_dag, omop_mapping,
                                          ontology)
            from spark_vi.dag import ops as dag_ops
            payload["mondo"] = True
            payload["mondo_version"] = str(mondo_version)
            payload["mondo_branch"] = str(mondo_branch or "")
            payload["mondo_native"] = True
            payload["mondo_native_version"] = str(mondo_native_version)
            payload["mondo_native_src"] = _module_source_hash(native_dag)
            payload["mondo_omop_mapping_src"] = _module_source_hash(omop_mapping)
            payload["mondo_ontology_src"] = _module_source_hash(ontology)
            payload["dag_ops_src"] = _module_source_hash(dag_ops)
            # What the bundle adds after the assembler on a MISS: the all-ever gate
            # labels and the code ladder (review 2026-11-13 D4: they lived in the
            # fit driver, which no key folds).
            payload["mondo_bundle_src"] = _module_source_hash(bundle_assembly)
            if str(mondo_ladder or "native") != "native":
                from charmpheno.mondo import aou_ladder, aou_vocab
                payload["mondo_ladder"] = str(mondo_ladder)
                payload["aou_mondo"] = str(aou_mondo)
                payload["aou_ladder_src"] = _module_source_hash(aou_ladder)
                payload["aou_vocab_src"] = _module_source_hash(aou_vocab)
    s = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def _meta_dict(bundle) -> dict:
    """Serialize a bundle's python-side fields as JSON-ready values.

    The label DAG (`dag`) and the names (`name_by_id`) are written as LISTS OF
    PAIRS, not objects: JSON object keys are always strings, and node ids are
    concept-id ints on the SNOMED path and Mondo curie strings on the native one,
    so pairs are what keeps each id's type (`_restore_meta` reads them back as
    given). A multi-domain bundle carries `vocab_maps` (a LIST, one map per domain)
    where the single-domain one carries `vocab_map`; the key written here is the
    witness `try_load` reads back to decide which dataclass to reconstruct."""
    from charmpheno.omop.case_finding_assembly import dag_edges
    meta = {
        "dag": dag_edges(bundle.dag),
        "name_by_id": [[n, v] for n, v in sorted(bundle.name_by_id.items())],
        "ledger": bundle.ledger,
    }
    vocab_maps = getattr(bundle, "vocab_maps", None)
    if vocab_maps is None:
        meta["vocab_map"] = {str(c): i for c, i in bundle.vocab_map.items()}
    else:
        meta["vocab_maps"] = [{str(c): i for c, i in vm.items()} for vm in vocab_maps]
    # WP-C' (exp 0136): the native code ladder `(std_cid, Mondo term)`, same
    # attribute precedent, written only when the assembler attached one.
    code_map = getattr(bundle, "native_code_map", None)
    if code_map:
        meta["native_code_map"] = [[int(a), b] for a, b in code_map]
    if getattr(bundle, "gene_receipt", None) is not None:
        meta["gene_receipt"] = bundle.gene_receipt
    return meta


def _restore_meta(meta: dict) -> dict:
    from charmpheno.omop.case_finding_assembly import dag_from_edges
    out = {
        "dag": dag_from_edges(meta["dag"]),
        "name_by_id": {n: v for n, v in meta["name_by_id"]},
        "ledger": meta["ledger"],
    }
    if "vocab_maps" in meta:                 # multi-domain (one map per domain)
        out["vocab_maps"] = [{int(c): int(i) for c, i in vm.items()}
                             for vm in meta["vocab_maps"]]
    else:                                    # single-domain
        out["vocab_map"] = {int(c): int(i) for c, i in meta["vocab_map"].items()}
    if "native_code_map" in meta:
        out["native_code_map"] = [(int(a), b) for a, b in meta["native_code_map"]]
    if "gene_receipt" in meta:
        out["gene_receipt"] = meta["gene_receipt"]
    return out


def save(spark, bundle, cache_uri, key) -> None:
    """Persist a bundle under {cache_uri}/{key}/ (overwrite mode).

    Single- or multi-domain: the parquet writes take the frames as they are, so a
    multi-domain bundle's features_0..features_{N-1} columns persist with no extra
    handling; only `_meta_dict` distinguishes the two."""
    base = f"{cache_uri.rstrip('/')}/{key}"
    bundle.train_df.write.mode("overwrite").parquet(f"{base}/train.parquet")
    bundle.test_df.write.mode("overwrite").parquet(f"{base}/test.parquet")
    meta_json = json.dumps(_meta_dict(bundle))
    (spark.createDataFrame([(meta_json,)], "value STRING")
         .coalesce(1).write.mode("overwrite").text(f"{base}/meta"))


def try_load(spark, cache_uri, key) -> Optional["CaseFindingBundle"]:
    """Return the cached bundle on hit, None on any miss/read failure.

    The reconstructed TYPE follows the meta: a `vocab_maps` list restores a
    `MultiDomainBundle` (what the Mondo / extra-domain path assembles and what its
    consumers destructure — `bundle.vocab_maps`, per-domain features_i columns),
    anything else a `CaseFindingBundle`. Both carry the same dag/name_by_id/ledger
    fields and `labels` column, so everything downstream of the bundle is
    shape-agnostic. A meta written before the v6 layout (no `dag`) is a MISS: its
    key cannot be computed any more anyway."""
    base = f"{cache_uri.rstrip('/')}/{key}"
    try:
        train_df = spark.read.parquet(f"{base}/train.parquet")
        test_df = spark.read.parquet(f"{base}/test.parquet")
        meta_rows = spark.read.text(f"{base}/meta").collect()
    except Exception:
        return None
    raw = json.loads(meta_rows[0]["value"])
    if "dag" not in raw:
        return None
    meta = _restore_meta(raw)
    common = dict(train_df=train_df, test_df=test_df, dag=meta["dag"],
                  name_by_id=meta["name_by_id"], ledger=meta["ledger"])
    if "vocab_maps" in meta:
        from charmpheno.omop.multi_domain import MultiDomainBundle
        bundle = MultiDomainBundle(vocab_maps=meta["vocab_maps"], **common)
    else:
        from charmpheno.omop.case_finding_assembly import CaseFindingBundle
        bundle = CaseFindingBundle(vocab_map=meta["vocab_map"], **common)
    if "native_code_map" in meta:
        bundle.native_code_map = meta["native_code_map"]
    if "gene_receipt" in meta:
        bundle.gene_receipt = meta["gene_receipt"]
    return bundle


# Assembly kwargs that are ALSO cache-key inputs. `extra_domains` / `index_mode`
# are multi-domain-only assembler params; compute_bundle_cache_key ignores them
# unless multidomain=True is folded in (via `_key_extra`), so listing them here
# cannot touch a SNOMED key.
#
# `doc_spec` is deliberately NOT here. Every name in this tuple is forwarded to
# the assembler (`assemble(spark, **assembly_params)` below), and NEITHER
# assembler takes a `doc_spec` kwarg — both construct `PatientCohortDocSpec`
# themselves inside a source-hashed module this branch may not edit. It is a
# key-ONLY input and therefore rides `_key_extra`, the channel that exists for
# exactly that (`multidomain`, `mondo`, `mondo_native`, ... are all key-only too).
_KEY_PARAM_NAMES = (
    "source_table", "person_mod", "vocab_size", "min_df",
    "min_patient_count", "doc_min_length", "prior_obs_days", "window_days",
    "disease", "holdout_frac", "split_salt", "cdr",
    "strip_mode", "window_mode", "lookback_days", "label_window_days",
    "extra_domains", "index_mode",
)


def load_or_build_case_finding_bundle(spark, *, cache_uri=None, _assemble_fn=None,
                                      _key_extra=None,
                                      **assembly_params) -> "CaseFindingBundle":
    """Return the cached bundle on hit; otherwise assemble + write through.

    `assembly_params` are the assembler's kwargs (cdr, billing, disease,
    person_mod, vocab_size, ...). `_assemble_fn` is the assembler
    seam — a testing hook, and on the multi-domain paths the real dispatch: the
    Mondo driver binds a closure that builds the Mondo DAG + code-ladder provider
    and THEN assembles, so a cache HIT never pays for a hierarchy the cached bundle
    already encodes (see dag_gated_fit.mondo_assemble_fn).

    `_key_extra` are cache-key inputs that are NOT assembler kwargs — the
    multi-domain/Mondo identity markers (`multidomain`, `mondo`, `mondo_version`,
    `mondo_branch`, `mondo_native`) that name
    WHICH corpus this is without being something the assembler is called with.
    """
    from charmpheno.omop.case_finding_assembly import assemble_case_finding_corpus
    # LOCAL import (matches every other import in this module, and every other
    # importer of this module — see the grep in the term-colors report):
    # `_case_finding_cache` is never imported at module top level anywhere, so
    # this never becomes something an executor needs to resolve. Identity when
    # color is off or the line doesn't match ERROR/WARN/HIT/MISS/rebuild.
    from term_colors import highlight_line
    assemble = _assemble_fn or assemble_case_finding_corpus

    key = None
    if cache_uri:
        key_params = {k: assembly_params[k] for k in _KEY_PARAM_NAMES
                      if k in assembly_params}
        key_params.update(_key_extra or {})
        key = compute_bundle_cache_key(**key_params)
        cached = try_load(spark, cache_uri, key)
        if cached is not None:
            print(highlight_line("[driver]   case-finding-cache HIT"), flush=True)
            return cached
        print(highlight_line("[driver]   case-finding-cache MISS, building..."),
              flush=True)

    bundle = assemble(spark, **assembly_params)
    if cache_uri:
        # Write-through is a best-effort optimization, NOT a correctness step: the
        # freshly-built bundle is already valid in memory. A cache-write failure
        # (bad/unwritable cache_uri, missing GCS bucket, transient I/O) must not
        # abort a run that has already paid the assembly cost — warn and proceed
        # with the in-memory bundle (next run just misses and rebuilds). A partial
        # write is harmless: try_load reads all three artifacts and returns None on
        # any read failure, so a truncated dir simply re-triggers a rebuild.
        try:
            save(spark, bundle, cache_uri, key)
        except Exception as exc:                                # noqa: BLE001
            print(highlight_line(
                f"[driver]   WARNING: case-finding-cache write to {cache_uri} "
                f"failed ({type(exc).__name__}: {exc}); proceeding with the "
                f"in-memory bundle (no cache reuse next run)."), flush=True)
    return bundle
