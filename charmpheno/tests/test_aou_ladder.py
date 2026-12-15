"""The aou-on-mondo label path (charmpheno.mondo.aou_ladder): the code maps, the
provider's precedence (checked against `aou_mondo.ladder.CodeLadder.resolve`), and the
build on a synthetic world (local Spark; slow tier)."""
import pandas as pd
import pytest

from aou_mondo.ladder import COUNT_SPACES, CodeLadder

ROOT, DIS, SUB, OTHER = "MONDO:0700096", "MONDO:0000001", "MONDO:0000002", "MONDO:0000003"


def _ladder():
    # source 900 is DIS's own ICD code; standard 10 is DIS's and SUB's exact concept;
    # standard 20 climbs to OTHER; standard 30 is HPO-claimed (no climb, no label).
    return CodeLadder(rungs=COUNT_SPACES["source_climb_hpo"],
                      source_exact={900: {DIS}},
                      standard_exact={10: {DIS, SUB}, 15: {OTHER}},
                      hpo_exact={30: {"HP:0000001"}},
                      climbed={20: [OTHER]})


def test_code_maps_split_by_key_kind():
    from charmpheno.mondo.aou_ladder import ladder_code_maps
    src, std = ladder_code_maps(_ladder())
    assert src == [(900, DIS)]
    assert std == [(10, DIS), (10, SUB), (15, OTHER), (20, OTHER)]
    # the era rungs have no source map
    era = CodeLadder(rungs=COUNT_SPACES["era"], source_exact={900: {DIS}},
                     standard_exact={10: {DIS}}, climbed={20: [OTHER]})
    assert ladder_code_maps(era)[0] == []


ROWS = [  # (person, source concept, standard concept)
    (1, 900, 10),      # source-exact wins: DIS only (not SUB through the standard path)
    (2, 901, 10),      # source not a key: standard path, DIS and SUB
    (3, None, 20),     # no source: climbs to OTHER
    (4, 900, 20),      # source key wins, its standard climb is not used
    (5, None, 30),     # HPO-claimed: nothing
    (6, 0, 15),        # source 0 is no key: standard exact OTHER
]


def _maps(spark):
    from charmpheno.mondo.aou_ladder import ladder_code_maps
    from charmpheno.mondo.native_dag import mondo_cid
    src, std = ladder_code_maps(_ladder())

    def sdf(rows, key):
        return spark.createDataFrame(pd.DataFrame(
            {key: [c for c, _ in rows], "node_id": [t for _, t in rows],
             "node_cid": [mondo_cid(t) for _, t in rows]}))
    return sdf(std, "std_cid"), sdf(src, "src_cid")


def test_provider_matches_the_ladder_resolution(spark):
    from charmpheno.mondo.aou_ladder import make_ladder_attested_provider
    from charmpheno.omop.doc_spec import PatientCohortDocSpec
    std_map, src_map = _maps(spark)
    ev = spark.createDataFrame(pd.DataFrame(
        {"person_id": [p for p, _s, _d in ROWS],
         "src_concept_id": pd.array([s for _p, s, _d in ROWS], dtype="Int64"),
         "concept_id": [d for _p, _s, d in ROWS],
         "source_cohort": ["population"] * len(ROWS)}))
    out = make_ladder_attested_provider(std_map, src_map,
                                        doc_spec=PatientCohortDocSpec())(ev)
    got = {r["person_id"]: list(r["labels"]) for r in out.collect()}
    lad = _ladder()
    for p, s, d in ROWS:
        r = lad.resolve(s, d)
        want = sorted(r.targets) if r is not None and r.axis == "mondo" else []
        assert got[p] == want, (p, got[p], want)
    assert got[1] == [DIS] and got[2] == [DIS, SUB] and got[5] == []


def test_provider_without_a_source_column_uses_the_standard_map(spark):
    from charmpheno.mondo.aou_ladder import make_ladder_attested_provider
    from charmpheno.omop.doc_spec import PatientCohortDocSpec
    std_map, src_map = _maps(spark)
    ev = spark.createDataFrame(pd.DataFrame(
        {"person_id": [1, 3], "concept_id": [10, 20],
         "source_cohort": ["population"] * 2}))
    out = make_ladder_attested_provider(std_map, src_map,
                                        doc_spec=PatientCohortDocSpec())(ev)
    got = {r["person_id"]: list(r["labels"]) for r in out.collect()}
    assert got == {1: [DIS, SUB], 3: [OTHER]}


def test_build_on_a_synthetic_world(spark):
    from aou_mondo.ontology import mondo_from_frames
    from aou_mondo.vocab import FrameVocab
    from charmpheno.mondo.aou_ladder import build_aou_label_inputs
    sno, icd = "http://identifiers.org/snomedct/", "http://purl.bioontology.org/ontology/ICD10CM/"
    nodes = pd.DataFrame(
        [(ROOT, "biolink:Disease", "human disease", None, None),
         (DIS, "biolink:Disease", "the disorder", f"{sno}s10|{icd}X1", None),
         (OTHER, "biolink:Disease", "unused", f"{sno}s99", None)],
        columns=["id", "category", "name", "same_as", "subsets"])
    edges = pd.DataFrame([(DIS, ROOT, "biolink:subclass_of"),
                          (OTHER, ROOT, "biolink:subclass_of")],
                         columns=["subject", "object", "predicate"])
    concept = pd.DataFrame(
        [(10, "disorder", "SNOMED", "Condition", "s10", "S"),
         (11, "sub", "SNOMED", "Condition", "s11", "S"),
         (99, "unused", "SNOMED", "Condition", "s99", "S"),
         (900, "icd", "ICD10CM", "Condition", "X1", None)],
        columns=["concept_id", "concept_name", "vocabulary_id", "domain_id",
                 "concept_code", "standard_concept"])
    cr = pd.DataFrame([(900, 10, "Maps to"), (10, 10, "Maps to"), (99, 99, "Maps to")],
                      columns=["concept_id_1", "concept_id_2", "relationship_id"])
    ca = pd.DataFrame([(10, 11, 1), (10, 10, 0), (11, 11, 0), (99, 99, 0)],
                      columns=["ancestor_concept_id", "descendant_concept_id",
                               "min_levels_of_separation"])
    co = pd.DataFrame({"person_id": [1, 2], "condition_concept_id": [10, 11],
                       "condition_source_concept_id": [900, 0]})
    vocab = FrameVocab(concept, cr, ca, vocabulary_version="v-test",
                       used_concepts={"condition_occurrence": {10, 11}})
    import charmpheno.mondo.ontology as onto
    real = onto.read_bq
    onto.read_bq = lambda spark_, cdr, billing, t: spark.createDataFrame(co)
    try:
        hpo = ("format-version: 1.2\ndata-version: hp/releases/2026-06-23\n\n[Term]\n"
               "id: HP:0000001\nname: a phenotype\nxref: SNOMEDCT_US:s77\n")
        inp = build_aou_label_inputs(spark, cdr="x", billing="y", _vocab=vocab,
                                     _mondo=mondo_from_frames(nodes, edges, "t"),
                                     _hpo_obo=hpo)
    finally:
        onto.read_bq = real
    src = {(r["src_cid"], r["node_id"]) for r in inp.source_map_sdf.collect()}
    std = {(r["std_cid"], r["node_id"]) for r in inp.code_map_sdf.collect()}
    assert src == {(900, DIS)}
    assert std == {(10, DIS), (11, DIS)}            # 11 climbs to the disorder
    assert set(inp.dag) == {DIS, ROOT} and OTHER not in inp.dag   # 99 is not carried
    assert inp.stats["identity"]["guard_version"] == "guards-v4"
    assert "subtype_capture" in inp.stats["identity"]["guards"]
