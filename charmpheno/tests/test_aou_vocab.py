"""`SparkVocab` (charmpheno.mondo.aou_vocab) answers every call `aou_mondo.build` makes
exactly as `aou_mondo.vocab.FrameVocab` does on the same frames, and a ladder built on
it equals the ladder built on the frames (local Spark; slow tier)."""
import pandas as pd
import pytest

from aou_mondo.vocab import FrameVocab

C, CR, CA = 1, 2, 3


def _frames():
    # Disease 100 > disorder 10 > {11, 12}; 12 > 13. ICD 900 maps to 10 and 11.
    concept = pd.DataFrame(
        [(100, "disease", "SNOMED", "Condition", "d", "S"),
         (10, "disorder", "SNOMED", "Condition", "s10", "S"),
         (11, "sub a", "SNOMED", "Condition", "s11", "S"),
         (12, "sub b", "SNOMED", "Condition", "s12", "S"),
         (13, "sub b child", "SNOMED", "Condition", "s13", "S"),
         (14, "a finding", "SNOMED", "Observation", "s14", "S"),
         (900, "icd", "ICD10CM", "Condition", "X1", None)],
        columns=["concept_id", "concept_name", "vocabulary_id", "domain_id",
                 "concept_code", "standard_concept"])
    cr = pd.DataFrame([(900, 10, "Maps to"), (900, 11, "Maps to"), (10, 10, "Maps to"),
                       (11, 10, "Is a")],
                      columns=["concept_id_1", "concept_id_2", "relationship_id"])
    ca = pd.DataFrame([(100, 10, 1), (100, 11, 2), (100, 12, 2), (100, 13, 3),
                       (10, 11, 1), (10, 12, 1), (10, 13, 2), (12, 13, 1),
                       (10, 10, 0), (11, 11, 0), (12, 12, 0), (13, 13, 0)],
                      columns=["ancestor_concept_id", "descendant_concept_id",
                               "min_levels_of_separation"])
    vocab = pd.DataFrame([("None", "v-test")], columns=["vocabulary_id",
                                                        "vocabulary_version"])
    co = pd.DataFrame({"person_id": [1, 2], "condition_concept_id": [13, 11]})
    return concept, cr, ca, vocab, co


@pytest.fixture()
def vocabs(spark):
    from charmpheno.mondo.aou_vocab import SparkVocab
    concept, cr, ca, vocab, co = _frames()
    tables = {"concept": concept, "concept_relationship": cr, "concept_ancestor": ca,
              "vocabulary": vocab, "condition_occurrence": co}
    sdfs = {k: spark.createDataFrame(v) for k, v in tables.items()}
    fv = FrameVocab(concept, cr, ca, vocabulary_version="v-test",
                    used_concepts={"condition_occurrence": set(co["condition_concept_id"])})
    return SparkVocab(spark, lambda t: sdfs[t]), fv


def _eq(a, b, cols):
    a = a[cols].astype("int64").sort_values(cols).reset_index(drop=True)
    b = b[cols].astype("int64").sort_values(cols).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_calls_match_framevocab(vocabs):
    sv, fv = vocabs
    s, f = sv.concepts(["SNOMED"]), fv.concepts(["SNOMED"])
    assert sorted(s["concept_id"]) == sorted(f["concept_id"])
    _eq(sv.maps_to([900]), fv.maps_to([900]), ["concept_id_1", "concept_id_2"])
    _eq(sv.ancestor_pairs([10, 100], [11, 13]), fv.ancestor_pairs([10, 100], [11, 13]),
        ["ancestor_concept_id", "descendant_concept_id"])
    for universe in (None, "condition_occurrence", [12, 13]):
        _eq(sv.nearest_mapped_ancestors([10, 100], [11], universe=universe),
            fv.nearest_mapped_ancestors([10, 100], [11], universe=universe),
            ["descendant_concept_id", "ancestor_concept_id", "levels"])
    assert sv.version() == fv.version() == "v-test"
    with pytest.raises(NotImplementedError):
        sv.climb_structure([])


def test_ladder_built_on_spark_equals_the_frame_ladder(vocabs):
    from aou_mondo.build import build_mapping
    from aou_mondo.ladder import COUNT_SPACES
    from aou_mondo.ontology import mondo_from_frames
    sno = "http://identifiers.org/snomedct/"
    icd = "http://purl.bioontology.org/ontology/ICD10CM/"
    nodes = pd.DataFrame(
        [("MONDO:0700096", "biolink:Disease", "human disease", None, None),
         ("MONDO:0000001", "biolink:Disease", "the disorder", f"{sno}s10|{icd}X1", None)],
        columns=["id", "category", "name", "same_as", "subsets"])
    edges = pd.DataFrame([("MONDO:0000001", "MONDO:0700096", "biolink:subclass_of")],
                         columns=["subject", "object", "predicate"])
    mondo = mondo_from_frames(nodes, edges, version="t")
    sv, fv = vocabs
    a = build_mapping(mondo, sv, rungs=COUNT_SPACES["source_climb"]).ladder
    b = build_mapping(mondo, fv, rungs=COUNT_SPACES["source_climb"]).ladder
    assert a.source_exact == b.source_exact and a.standard_exact == b.standard_exact
    assert a.climbed == b.climbed and a.climbed      # something climbs: 11, 12, 13
