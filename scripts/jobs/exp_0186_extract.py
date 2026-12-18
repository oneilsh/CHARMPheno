"""Exp 0186: extract gene-token carrier genotypes from the WGS exome split MatrixTable.

Variants: the 0184 merged rule without the LOEUF filter (merged_all; merged_con is a
subset flagged per variant), built from the 0182 VAT extract with one primary row per
variant (MANE, else canonical).

Output (PATIENT-LEVEL; in-boundary GCS only, never the repo or ~):
  <out>/variants.tsv.gz              vid, gene_symbol, hgnc_id, lof, plp, con, loeuf, gvs_max_af
  <out>/carriers/contig=<chrN>/      parquet: vid, person_id, is_hom, GQ, FT  (non-ref GT only)
One contig per write; a contig whose _SUCCESS exists is skipped, so a lost cluster
resumes where it stopped. The pooled summary (counts only, < 20 masked) goes to stdout.
"""
import argparse
import csv
import gzip
import os
import sys
import time

PLP = {"pathogenic", "likely pathogenic"}
CONTIGS = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]
FLOOR = 20


def fnum(x, d=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return d


def m(n):
    return "<20" if n < FLOOR else f"{n:,}"


def build_variants(extract, constraint):
    loeuf = {}
    with gzip.open(constraint, "rt", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            v = fnum(r["lof.oe_ci.upper"])
            if v is not None and (r["gene"] not in loeuf or v < loeuf[r["gene"]]):
                loeuf[r["gene"]] = v
    csv.field_size_limit(sys.maxsize)
    best = {}
    with gzip.open(extract, "rt", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            rank = 2 if r["mane_select_name"] else (1 if r["is_canonical_transcript"] == "true" else 0)
            if r["vid"] not in best or rank > best[r["vid"]][0]:
                best[r["vid"]] = (rank, r)
    out = []
    for vid, (_, r) in best.items():
        g = r["gene_symbol"]
        af = fnum(r["gvs_max_af"], 0.0)
        if not g or af >= 1e-3:
            continue
        comps = [c.strip() for c in r["clinvar_classification"].lower().split(",") if c.strip()]
        stars = [int(s) for s in r["clinvar_rcv_num_stars"].split(",") if s.strip().isdigit()]
        plp = bool(comps) and all(c in PLP for c in comps) and max(stars, default=0) >= 1
        lof = r["LoF"] == "HC" and not r["LoF_flags"]
        if not (lof or plp):
            continue
        lo = loeuf.get(g)
        con = plp or (lof and lo is not None and lo < 0.6)
        out.append(dict(vid=vid, gene_symbol=g, hgnc_id=r["hgnc_id"], lof=lof, plp=plp, con=con,
                        loeuf="" if lo is None else lo, gvs_max_af=af))
    return out


def contig_of(vid):
    c = vid.split("-", 1)[0]
    return c if c.startswith("chr") else "chr" + c


def extract(hl, mt_path, variants, out, contigs, log):
    import pyspark.sql  # noqa: F401  (Hail's Spark session)
    mt = hl.read_matrix_table(mt_path)
    by_contig = {}
    for v in variants:
        by_contig.setdefault(contig_of(v["vid"]), []).append(v["vid"])
    for c in contigs:
        vids = by_contig.get(c, [])
        dest = f"{out}/carriers/contig={c}"
        if not vids:
            print(f"- {c}: no token variants", file=log, flush=True)
            continue
        if hl.hadoop_exists(f"{dest}/_SUCCESS"):
            print(f"- {c}: already written, skipped", file=log, flush=True)
            continue
        t0 = time.time()
        parsed = [v.split("-", 3) for v in vids]
        ivs = [hl.Interval(hl.Locus(c, int(p), "GRCh38"), hl.Locus(c, int(p), "GRCh38"),
                           includes_end=True) for _, p, _, _ in parsed]
        keys = hl.literal({f"{c}:{p}:{r}:{a}" for _, p, r, a in parsed})
        sub = hl.filter_intervals(mt, ivs)
        sub = sub.filter_rows(keys.contains(hl.str(sub.locus) + ":" + sub.alleles[0] + ":" + sub.alleles[1]))
        sub = sub.filter_entries(hl.is_defined(sub.GT) & sub.GT.is_non_ref())
        ent = sub.entries()
        ent = ent.key_by()
        ent = ent.select(
            vid=hl.delimit([ent.locus.contig.replace("^chr", ""), hl.str(ent.locus.position),
                            ent.alleles[0], ent.alleles[1]], "-"),
            person_id=hl.int64(ent.s), is_hom=ent.GT.is_hom_var(), GQ=ent.GQ, FT=ent.FT)
        ent.to_spark().write.mode("overwrite").parquet(dest)
        print(f"- {c}: {len(vids):,} variants written in {time.time() - t0:.0f}s", file=log, flush=True)


def summarize(spark, out, variants, n_wgs):
    from pyspark.sql import functions as F
    car = spark.read.parquet(f"{out}/carriers")
    var = spark.createDataFrame([(v["vid"], v["gene_symbol"], bool(v["con"])) for v in variants],
                                ["vid", "gene", "con"])
    j = car.join(F.broadcast(var), "vid")
    tot = j.agg(F.count("*").alias("g"), F.sum(F.col("is_hom").cast("int")).alias("hom"),
                F.sum((F.col("GQ") < 20).cast("int")).alias("lowgq"),
                F.sum((F.col("FT").isNotNull() & (F.col("FT") != "PASS")).cast("int")).alias("ftfail"),
                F.countDistinct("vid").alias("nv")).first()
    print("# 0186 summary (pooled; counts < 20 shown as <20)\n")
    print(f"- token variants: {len(variants):,}; with at least one carrier: {m(tot.nv)}")
    print(f"- carrier genotypes: {m(tot.g)}; homozygous: {m(tot.hom)}; GQ < 20: {m(tot.lowgq)}; "
          f"FT set and not PASS: {m(tot.ftfail)}")
    for arm, cond in (("merged_all", F.lit(True)), ("merged_con", F.col("con"))):
        pg = j.where(cond).select("person_id", "gene").distinct()
        per = pg.groupBy("person_id").count()
        n_tok = per.count()
        hist = {r["b"]: r["n"] for r in per.select(
            F.when(F.col("count") == 1, "1").when(F.col("count") == 2, "2")
             .when(F.col("count") <= 5, "3-5").when(F.col("count") <= 10, "6-10")
             .when(F.col("count") <= 20, "11-20").otherwise(">20").alias("b"))
            .groupBy("b").agg(F.count("*").alias("n")).collect()}
        gc = pg.groupBy("gene").count()
        g20 = gc.where(F.col("count") >= 20).count()
        mean = pg.count() / n_wgs
        print(f"\n## {arm}: gene tokens per WGS participant (gene-level, distinct)\n")
        print(f"- mean {mean:.2f}; participants with 0 tokens: {m(n_wgs - n_tok)}")
        print("- " + "; ".join(f"{b}: {m(hist.get(b, 0))}" for b in ["1", "2", "3-5", "6-10", "11-20", ">20"]))
        print(f"- genes with a carrier: {m(gc.count())}; genes with >= 20 carriers: {m(g20)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("extract")
    ap.add_argument("constraint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mt", default=os.environ.get(
        "WGS_EXOME_SPLIT_HAIL_PATH",
        "gs://vwb-aou-datasets-controlled/v9/wgs/short_read/snpindel/exome/splitMT/hail.mt"))
    ap.add_argument("--contigs", default=",".join(CONTIGS))
    ap.add_argument("--n-wgs", type=int, default=535_662)
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    import hail as hl
    proj = os.environ.get("GOOGLE_PROJECT", "")
    try:
        hl.init(quiet=True, idempotent=True,
                **({"gcs_requester_pays_configuration": proj} if proj else {}))
    except Exception as e:
        print(f"- hl.init with requester pays failed ({type(e).__name__}); retrying plain", flush=True)
        hl.init(quiet=True, idempotent=True)
    log = open(a.log, "a") if a.log else sys.stdout
    variants = build_variants(a.extract, a.constraint)
    with hl.hadoop_open(f"{a.out}/variants.tsv.gz", "w") as fh:
        cols = ["vid", "gene_symbol", "hgnc_id", "lof", "plp", "con", "loeuf", "gvs_max_af"]
        fh.write("\t".join(cols) + "\n")
        for v in variants:
            fh.write("\t".join(str(v[c]) for c in cols) + "\n")
    print(f"- variants: {len(variants):,} (con: {sum(v['con'] for v in variants):,})", file=log, flush=True)
    extract(hl, a.mt, variants, a.out, [c for c in a.contigs.split(",") if c], log)
    from pyspark.sql import SparkSession
    summarize(SparkSession.builder.getOrCreate(), a.out, variants, a.n_wgs)


if __name__ == "__main__":
    main()
