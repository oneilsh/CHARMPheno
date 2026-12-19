"""Gene tokens: one `(person_id, gene)` row per participant who carries a rare
damaging variant in that gene. These rows are the static gene domain of the
case-finding corpus.

Spec: docs/superpowers/specs/2026-12-19-gene-domain-corpus.md (R3).
Plan: docs/superpowers/plans/2026-12-19-gene-domain-plan.md (WP1).

Input is the carrier extract of exp 0186, which is patient-level and stays in the
in-boundary staging bucket:

  <carriers_uri>/variants.tsv.gz        vid, gene_symbol, hgnc_id, lof, plp, con,
                                         loeuf, gvs_max_af (booleans as True/False)
  <carriers_uri>/carriers/contig=chrN/  Parquet: vid, person_id, is_hom, GQ, FT

Why the token is per gene and present/absent, not per variant or counted: almost
every token variant is private to a few carriers (AoU max subpopulation AF < 1e-3),
so a per-variant vocabulary would fall below the 20-participant floor almost
everywhere. Pooling variants by gene gives about 15k genes with >= 20 carriers
(0186). What clinicians reason about is "a damaging variant in BRCA1", not which
one. A second variant in the same gene adds little in an additive LDA, so it is
counted once.

Why a flagged participant, or one above the gene cap, loses their gene tokens but
stays in the corpus: their EHR documents are unaffected by a bad genome call. Only
the genotype-derived evidence is untrustworthy. 0186 found an implausible tail
(203 participants above 20 distinct genes, where the mean is 6.7), consistent with
contaminated or poorly called samples.

This module shapes the corpus, so it is SOURCE-HASHED: its source hash is folded
into the bundle key when a gene domain is requested (plan WP3). Everything here is
plain Spark SQL. Executors run no Python UDFs, so `--py-files` needs nothing new.
"""
from __future__ import annotations

from pyspark.sql import functions as F

ARMS = ("merged_all", "merged_con")
"""`merged_all`: every token variant. `merged_con`: the variants with `con` set,
which 0186 wrote as `plp or (lof and gnomAD LOEUF < 0.6)`. The arm rule therefore
lives in the extract, and is not coded twice."""

DEFAULT_MIN_GQ = 20
DEFAULT_MAX_GENES_PER_PERSON = 20


def _variants(spark, carriers_uri):
    return (spark.read.option("sep", "\t").option("header", True)
            .csv(f"{carriers_uri.rstrip('/')}/variants.tsv.gz"))


def _hgnc_number(col):
    """'14825' or 'HGNC:14825' -> 14825; empty or missing -> null."""
    digits = F.regexp_extract(F.coalesce(col, F.lit("")), r"(\d+)$", 1)
    return F.when(digits == "", F.lit(None)).otherwise(digits.cast("long"))


def _mask(n: int, floor: int) -> int | str:
    """A count for the receipt: 0 and counts >= floor as is; 1..floor-1 masked."""
    n = int(n)
    return n if n == 0 or n >= floor else f"<{floor}"


def load_gene_tokens(spark, *, carriers_uri, arm, min_gq=DEFAULT_MIN_GQ,
                     max_genes_per_person=DEFAULT_MAX_GENES_PER_PERSON,
                     flagged_samples_uri=None):
    """Return `(frame, receipt)`: `frame` has distinct `(person_id long,
    concept_id long)` rows, where `concept_id` is the gene's HGNC number;
    `receipt` holds pooled counts, with 1..19 masked.

    Steps, in order (spec R3):
      1. genotype QC: keep `GQ >= min_gq` and `FT` null or PASS;
      2. drop participants in the release's flagged-sample list (column `s`, the
         research id, which is `person_id`), if one is given;
      3. drop participants with more than `max_genes_per_person` distinct genes in
         `merged_all` after QC. This is counted on `merged_all` whatever the arm, so
         who is removed does not depend on the arm. `None` disables the cap;
      4. keep the arm's variants;
      5. map to the HGNC number. A variant without one is dropped and counted;
      6. distinct (person, gene).
    """
    from charmpheno.egress import EGRESS_FLOOR

    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    uri = carriers_uri.rstrip("/")

    variants = _variants(spark, uri).select(
        "vid", "gene_symbol",
        _hgnc_number(F.col("hgnc_id")).alias("hgnc"),
        (F.col("con") == "True").alias("con"))
    carriers = spark.read.parquet(f"{uri}/carriers").select(
        "vid", F.col("person_id").cast("long").alias("person_id"), "GQ", "FT")

    qc_ok = ((F.col("GQ") >= int(min_gq))
             & (F.col("FT").isNull() | (F.col("FT") == "PASS")))
    geno = carriers.where(qc_ok).join(variants, "vid")

    # Participants removed: flagged list and gene cap, measured side by side so the
    # receipt can say whether the cap still matters once the list is applied.
    per_person = geno.groupBy("person_id").agg(
        F.countDistinct("gene_symbol").alias("n_genes"))
    if max_genes_per_person is None:
        over_cap = per_person.where(F.lit(False)).select("person_id")
    else:
        over_cap = per_person.where(
            F.col("n_genes") > int(max_genes_per_person)).select("person_id")
    if flagged_samples_uri:
        flagged = (spark.read.option("sep", "\t").option("header", True)
                   .csv(flagged_samples_uri)
                   .select(F.col("s").cast("long").alias("person_id"))
                   .where(F.col("person_id").isNotNull()).distinct())
    else:
        flagged = over_cap.where(F.lit(False))
    carrier_ids = per_person.select("person_id")
    flagged_carriers = flagged.join(carrier_ids, "person_id")
    removed = over_cap.unionByName(flagged_carriers).distinct()

    kept = geno.join(removed, "person_id", "left_anti")
    if arm == "merged_con":
        kept = kept.where(F.col("con"))
    with_hgnc = kept.where(F.col("hgnc").isNotNull())
    frame = (with_hgnc.select("person_id", F.col("hgnc").alias("concept_id"))
             .distinct())

    floor = EGRESS_FLOOR
    receipt = {
        "arm": arm,
        "min_gq": int(min_gq),
        "max_genes_per_person": (None if max_genes_per_person is None
                                 else int(max_genes_per_person)),
        "flagged_samples_uri": flagged_samples_uri or None,
        "genotypes_in": _mask(carriers.count(), floor),
        "genotypes_after_qc": _mask(geno.count(), floor),
        "variants_without_hgnc": _mask(
            variants.where(F.col("hgnc").isNull()).count(), floor),
        "participants_flagged": _mask(flagged_carriers.count(), floor),
        "participants_over_cap": _mask(over_cap.count(), floor),
        "participants_flagged_and_over_cap": _mask(
            flagged_carriers.join(over_cap, "person_id").count(), floor),
        "participants": _mask(frame.select("person_id").distinct().count(), floor),
        "genes": _mask(frame.select("concept_id").distinct().count(), floor),
        "person_gene_rows": _mask(frame.count(), floor),
    }
    return frame, receipt


def gene_symbols(spark, *, carriers_uri) -> dict:
    """{HGNC number: gene symbol} for naming the gene domain's words. Symbols are
    public (not licensed text), and this read carries no participant data."""
    rows = (_variants(spark, carriers_uri)
            .select(_hgnc_number(F.col("hgnc_id")).alias("hgnc"), "gene_symbol")
            .where(F.col("hgnc").isNotNull()).distinct().collect())
    out: dict = {}
    for r in rows:
        out.setdefault(int(r["hgnc"]), r["gene_symbol"])
    return out


def _mtime(fs, path_str, jvm):
    p = jvm.org.apache.hadoop.fs.Path(path_str)
    return int(fs.getFileStatus(p).getModificationTime())


def carriers_identity(spark, *, carriers_uri, flagged_samples_uri=None) -> dict:
    """The extract's identity for the bundle key: the modification time (ms) of
    `variants.tsv.gz`, of each contig's `_SUCCESS`, and of the flagged-sample file.
    A re-extraction or a new list rewrites these, which moves the key. Read
    through the Hadoop FileSystem API, so it costs a listing, not a data read."""
    jvm = spark.sparkContext._jvm
    conf = spark.sparkContext._jsc.hadoopConfiguration()
    uri = carriers_uri.rstrip("/")
    root = jvm.org.apache.hadoop.fs.Path(uri)
    fs = root.getFileSystem(conf)
    ident = {"variants.tsv.gz": _mtime(fs, f"{uri}/variants.tsv.gz", jvm)}
    for st in fs.listStatus(jvm.org.apache.hadoop.fs.Path(f"{uri}/carriers")):
        name = st.getPath().getName()
        if st.isDirectory() and name.startswith("contig="):
            ok = f"{uri}/carriers/{name}/_SUCCESS"
            if fs.exists(jvm.org.apache.hadoop.fs.Path(ok)):
                ident[f"carriers/{name}/_SUCCESS"] = _mtime(fs, ok, jvm)
    if flagged_samples_uri:
        ffs = jvm.org.apache.hadoop.fs.Path(flagged_samples_uri).getFileSystem(conf)
        ident["flagged_samples"] = _mtime(ffs, flagged_samples_uri, jvm)
    return dict(sorted(ident.items()))
