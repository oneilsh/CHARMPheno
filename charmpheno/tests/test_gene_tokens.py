"""Tests for charmpheno.omop.gene_tokens (plan 2026-12-19-gene-domain, WP1).

A synthetic carrier extract in the 0186 layout is written under tmp_path:
variants.tsv.gz plus per-contig Parquet folders, each with its own _SUCCESS.
"""
import gzip
import os
import time

import pytest

from charmpheno.omop import gene_tokens as gt

COLS = ["vid", "gene_symbol", "hgnc_id", "lof", "plp", "con", "loeuf", "gvs_max_af"]

# vid, symbol, hgnc_id, lof, plp, con
VARIANTS = [
    ("1-100-A-T", "G1", "1100", True, False, True),        # constrained LoF
    ("1-200-A-T", "G1", "1100", True, False, True),        # second variant, same gene
    ("1-300-A-T", "G2", "HGNC:2200", True, False, False),  # unconstrained LoF
    ("2-100-A-T", "G3", "3300", False, True, True),        # ClinVar P/LP
    ("2-200-A-T", "G4", "", True, False, True),            # no HGNC id
] + [(f"2-{1000 + i}-A-T", f"C{i}", str(10 + i), True, False, False)
     for i in range(21)]                                   # genes for the cap

CAP_VIDS = [v[0] for v in VARIANTS[5:]]


def _carrier_rows():
    rows = [
        # p1: two variants in G1, both pass QC (FT null and PASS)
        ("1-100-A-T", 1, 30, None), ("1-200-A-T", 1, 40, "PASS"),
        # p2: everything fails QC (low GQ; FT set and not PASS)
        ("1-300-A-T", 2, 10, None), ("2-100-A-T", 2, 30, "LowGQ"),
        # p3: unconstrained LoF only
        ("1-300-A-T", 3, 30, None),
        # p4: ClinVar P/LP plus a variant with no HGNC id
        ("2-100-A-T", 4, 30, "PASS"), ("2-200-A-T", 4, 30, None),
        # p7: would carry G1, but is in the flagged list
        ("1-100-A-T", 7, 30, None),
    ]
    rows += [(v, 5, 30, None) for v in CAP_VIDS]          # p5: 21 genes, over the cap
    rows += [(v, 6, 30, None) for v in CAP_VIDS[:20]]     # p6: 20 genes, at the cap
    return rows


@pytest.fixture
def extract(spark, tmp_path):
    root = tmp_path / "merged_all"
    (root / "carriers").mkdir(parents=True)
    with gzip.open(root / "variants.tsv.gz", "wt") as fh:
        fh.write("\t".join(COLS) + "\n")
        for vid, sym, h, lof, plp, con in VARIANTS:
            fh.write("\t".join([vid, sym, h, str(lof), str(plp), str(con), "", "1e-05"])
                     + "\n")
    rows = _carrier_rows()
    for contig in ("1", "2"):
        part = [dict(vid=v, person_id=p, is_hom=False, GQ=gq, FT=ft)
                for v, p, gq, ft in rows if v.split("-")[0] == contig]
        df = spark.createDataFrame(
            part, "vid string, person_id long, is_hom boolean, GQ int, FT string")
        df.write.parquet(str(root / "carriers" / f"contig=chr{contig}"))
    flagged = tmp_path / "flagged_samples.tsv"
    flagged.write_text("s\tancestry_pred\n7\teur\n999\tafr\n")
    return str(root), str(flagged)


def _rows(frame):
    return sorted((r["person_id"], r["concept_id"]) for r in frame.collect())


def _cap_genes(person):
    return [(person, 10 + i) for i in range(20)]


def test_merged_all_applies_qc_flagged_list_cap_and_hgnc(spark, extract):
    uri, flagged = extract
    frame, receipt = gt.load_gene_tokens(spark, carriers_uri=uri, arm="merged_all",
                                         flagged_samples_uri=flagged)
    assert dict(frame.dtypes) == {"person_id": "bigint", "concept_id": "bigint"}
    # p1 once for G1; p2 nothing (QC); p3 G2 (HGNC: prefix parsed); p4 G3 only
    # (G4 has no HGNC id); p5 removed (21 genes); p6 kept (20 genes); p7 flagged.
    assert _rows(frame) == sorted([(1, 1100), (3, 2200), (4, 3300)]
                                  + _cap_genes(6))


def test_merged_con_keeps_only_con_variants(spark, extract):
    uri, flagged = extract
    frame, _ = gt.load_gene_tokens(spark, carriers_uri=uri, arm="merged_con",
                                   flagged_samples_uri=flagged)
    # the unconstrained LoF (p3, G2) and the cap genes (con False) drop out;
    # the ClinVar P/LP (p4, G3) and the constrained LoF (p1, G1) stay.
    assert _rows(frame) == [(1, 1100), (4, 3300)]


def test_cap_is_counted_on_merged_all_whatever_the_arm(spark, extract):
    # p5 has 21 genes in merged_all but none in merged_con; it is removed in both
    # arms, so who is removed does not depend on the arm. Visible in the receipt.
    uri, _ = extract
    _, r_all = gt.load_gene_tokens(spark, carriers_uri=uri, arm="merged_all")
    _, r_con = gt.load_gene_tokens(spark, carriers_uri=uri, arm="merged_con")
    assert r_all["participants_over_cap"] == r_con["participants_over_cap"] == "<20"


def test_without_flagged_list_or_cap(spark, extract):
    uri, _ = extract
    frame, receipt = gt.load_gene_tokens(spark, carriers_uri=uri, arm="merged_all",
                                         max_genes_per_person=None)
    got = _rows(frame)
    assert (7, 1100) in got                       # not flagged without the list
    assert sum(1 for p, _ in got if p == 5) == 21  # no cap
    assert receipt["participants_flagged"] == 0
    assert receipt["participants_over_cap"] == 0
    assert receipt["max_genes_per_person"] is None


def test_receipt_masks_small_counts_and_keeps_zero(spark, extract):
    uri, flagged = extract
    _, r = gt.load_gene_tokens(spark, carriers_uri=uri, arm="merged_all",
                               flagged_samples_uri=flagged)
    # 1 flagged carrier (999 carries nothing), 1 over the cap, none both.
    assert r["participants_flagged"] == "<20"
    assert r["participants_over_cap"] == "<20"
    assert r["participants_flagged_and_over_cap"] == 0
    assert r["variants_without_hgnc"] == "<20"
    assert r["genotypes_in"] == len(_carrier_rows())     # 49 >= 20: shown as is
    assert r["genotypes_after_qc"] == len(_carrier_rows()) - 2
    assert r["participants"] == "<20"
    assert r["genes"] == 23                               # 1100, 2200, 3300 + 20
    assert r["arm"] == "merged_all" and r["min_gq"] == 20
    assert gt._mask(19, 20) == "<20" and gt._mask(20, 20) == 20


def test_unknown_arm_is_refused(spark, extract):
    with pytest.raises(ValueError, match="arm must be one of"):
        gt.load_gene_tokens(spark, carriers_uri=extract[0], arm="merged")


def test_gene_symbols(spark, extract):
    syms = gt.gene_symbols(spark, carriers_uri=extract[0])
    assert syms[1100] == "G1" and syms[2200] == "G2" and syms[3300] == "G3"
    assert all(isinstance(k, int) for k in syms)
    assert "G4" not in syms.values()     # no HGNC id, no entry


def test_carriers_identity_moves_when_a_file_is_rewritten(spark, extract):
    uri, flagged = extract
    a = gt.carriers_identity(spark, carriers_uri=uri, flagged_samples_uri=flagged)
    assert set(a) == {"variants.tsv.gz", "carriers/contig=chr1/_SUCCESS",
                      "carriers/contig=chr2/_SUCCESS", "flagged_samples"}
    ok = os.path.join(uri, "carriers", "contig=chr2", "_SUCCESS")
    later = time.time() + 120
    os.utime(ok, (later, later))
    b = gt.carriers_identity(spark, carriers_uri=uri, flagged_samples_uri=flagged)
    assert a != b
    assert a["variants.tsv.gz"] == b["variants.tsv.gz"]
