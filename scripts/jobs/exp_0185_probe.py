"""Exp 0185: cost probe for genome-wide gene-carrier pairs (no data is extracted).

Builds the gene-token variant lists from the 0182 VAT extract (one primary row per
variant: MANE, else canonical):
  merged_all    (LOFTEE HC, unflagged) or (ClinVar P/LP all classes, >= 1 star); AF < 1e-3
  merged_con    the same, with the LoF part limited to genes with LOEUF < 0.6
Then:
  1. BigQuery DRY-RUNS of the carrier lookup on cb_variant_to_person in chunks (no query
     is executed): the estimate is what a real run would bill (clustering is reflected
     in the dry-run; exp 0184 billed exactly its dry-run).
  2. With --hail (on a Dataproc cluster): describe the exome split MatrixTable (rows,
     cols, partitions, fields) and its size on GCS -- the Hail alternative's input.
Pooled output only.
"""
import argparse
import csv
import gzip
import os
import subprocess
import sys

PLP = {"pathogenic", "likely pathogenic"}


def fnum(x, d=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return d


def variant_lists(extract, constraint):
    loeuf = {}
    with gzip.open(constraint, "rt", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            v = fnum(r["lof.oe_ci.upper"])
            s = r["gene"]
            if v is not None and (s not in loeuf or v < loeuf[s]):
                loeuf[s] = v
    csv.field_size_limit(sys.maxsize)
    best = {}
    with gzip.open(extract, "rt", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            rank = 2 if r["mane_select_name"] else (1 if r["is_canonical_transcript"] == "true" else 0)
            if r["vid"] not in best or rank > best[r["vid"]][0]:
                best[r["vid"]] = (rank, r)
    merged_all, merged_con, genes_all, genes_con = set(), set(), set(), set()
    for vid, (_, r) in best.items():
        g = r["gene_symbol"]
        if not g or fnum(r["gvs_max_af"], 0.0) >= 1e-3:
            continue
        comps = [c.strip() for c in r["clinvar_classification"].lower().split(",") if c.strip()]
        stars = [int(s) for s in r["clinvar_rcv_num_stars"].split(",") if s.strip().isdigit()]
        plp = bool(comps) and all(c in PLP for c in comps) and max(stars, default=0) >= 1
        lof = r["LoF"] == "HC" and not r["LoF_flags"]
        if lof or plp:
            merged_all.add(vid); genes_all.add(g)
        if plp or (lof and loeuf.get(g, 9.0) < 0.6):
            merged_con.add(vid); genes_con.add(g)
    return {"merged_all": (merged_all, genes_all), "merged_con": (merged_con, genes_con)}


def bq_dry(lists, chunk):
    from google.cloud import bigquery
    proj, cdr = os.environ["GOOGLE_PROJECT"], os.environ["WORKSPACE_CDR"]
    c = bigquery.Client(project=proj)
    sql = (f"SELECT vid, p.element AS person_id FROM `{cdr}.cb_variant_to_person`, "
           f"UNNEST(person_ids.list) p WHERE vid IN UNNEST(@vids)")
    for name, (vids, genes) in lists.items():
        vids = sorted(vids)
        tot = 0.0
        for i in range(0, len(vids), chunk):
            cfg = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False, query_parameters=[
                bigquery.ArrayQueryParameter("vids", "STRING", vids[i:i + chunk])])
            tot += c.query(sql, job_config=cfg).total_bytes_processed
        print(f"- {name}: {len(vids):,} variants in {len(genes):,} genes; "
              f"{-(-len(vids) // chunk)} chunks of {chunk:,}; dry-run total {tot / 1e9:,.1f} GB "
              f"(~${tot / 1e12 * 6.25:,.2f})", flush=True)
    sql1 = f"SELECT COUNT(*) FROM `{cdr}.cb_variant_to_person`, UNNEST(person_ids.list) p"
    full = c.query(sql1, job_config=bigquery.QueryJobConfig(dry_run=True)).total_bytes_processed
    print(f"- reference, a full scan of person_ids: {full / 1e9:,.1f} GB (~${full / 1e12 * 6.25:,.2f})")


def _hail_init():
    import hail as hl
    proj = os.environ.get("GOOGLE_PROJECT", "")
    try:
        hl.init(quiet=True, gcs_requester_pays_configuration=proj, idempotent=True)
    except Exception as e:
        print(f"- hl.init with requester pays failed ({type(e).__name__}); retrying plain", flush=True)
        hl.init(quiet=True, idempotent=True)
    return hl


def _exome_path():
    return os.environ.get("WGS_EXOME_SPLIT_HAIL_PATH",
                          "gs://vwb-aou-datasets-controlled/v9/wgs/short_read/snpindel/exome/splitMT/hail.mt")


def _executors(hl):
    """Executors registered right now (excludes the driver)."""
    try:
        return hl.spark_context()._jsc.sc().getExecutorMemoryStatus().size() - 1
    except Exception:
        return -1


def hail_filtered_probe(vids, fraction, seed=7):
    """Time an index-seeking read of a random `fraction` of the token variants and
    extrapolate by variant count. This is the extraction's real access pattern: only the
    token loci are decoded, not whole partitions."""
    import random
    import time
    hl = _hail_init()
    mt = hl.read_matrix_table(_exome_path())
    rnd = random.Random(seed)
    sample = sorted(v for v in vids if rnd.random() < fraction)
    parsed = []
    for v in sample:
        c, pos, ref, alt = v.split("-", 3)
        parsed.append((("chr" + c) if not c.startswith("chr") else c, int(pos), ref, alt))
    ivs = [hl.Interval(hl.Locus(c, p, "GRCh38"), hl.Locus(c, p, "GRCh38"), includes_end=True)
           for c, p, _, _ in parsed]
    keys = hl.literal({(f"{c}:{p}", r, a) for c, p, r, a in parsed})
    t0 = time.time()
    sub = hl.filter_intervals(mt, ivs)
    sub = sub.filter_rows(keys.contains((hl.str(sub.locus), sub.alleles[0], sub.alleles[1])))
    sub = sub.annotate_rows(n_car=hl.agg.count_where(sub.GT.is_non_ref()))
    rows = sub.rows()
    res = rows.aggregate(hl.struct(rows=hl.agg.count(), carriers=hl.agg.sum(rows.n_car)))
    dt = time.time() - t0
    ex = _executors(hl)
    est = dt * len(vids) / max(len(sample), 1)
    print(f"- filtered read: {len(sample):,} of {len(vids):,} variants sampled ({fraction:g}); "
          f"{res.rows:,} found in the exome MT ({100 * res.rows / max(len(sample), 1):.1f}%); "
          f"{res.carriers:,} carrier genotypes; {dt:.0f}s with {ex} executors at the end", flush=True)
    print(f"- extrapolated extraction of all {len(vids):,} variants: ~{est / 3600:.2f} h "
          f"(~${est / 3600 * 2.39:,.2f} at $2.39/h)", flush=True)


def hail_probe(sample_parts):
    import time
    hl = _hail_init()
    path = _exome_path()
    sc = hl.spark_context()
    cores = sc.defaultParallelism
    mt = hl.read_matrix_table(path)
    mt.describe()
    n_parts = mt.n_partitions()
    t0 = time.time(); n_rows = mt.rows().count(); t_rows = time.time() - t0
    n_cols = mt.cols().count()
    print(f"- exome split MT: partitions {n_parts:,}, rows {n_rows:,}, cols {n_cols:,}; "
          f"row count took {t_rows:.0f}s; cluster default parallelism {cores}", flush=True)
    # Timing: read every genotype in a spread sample of partitions (an upper bound for an
    # extraction that keeps only the token variants' rows).
    k = min(sample_parts, n_parts)
    idx = sorted({int(i * n_parts / k) for i in range(k)})
    sub = mt._filter_partitions(idx)
    t0 = time.time()
    agg = sub.aggregate_entries(hl.struct(n=hl.agg.count(),
                                          nonref=hl.agg.count_where(sub.GT.is_non_ref())))
    dt = time.time() - t0
    waves_sample = -(-len(idx) // cores)
    per_wave = dt / waves_sample
    est = per_wave * -(-n_parts // cores)
    print(f"- sample: {len(idx)} partitions, {agg.n:,} genotypes read in {dt:.0f}s "
          f"({waves_sample} wave(s) of {cores} tasks)", flush=True)
    print(f"- extrapolated full genotype pass on this cluster: ~{est / 3600:.1f} h "
          f"({-(-n_parts // cores):,} waves x {per_wave:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("extract")
    ap.add_argument("constraint")
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--no-bq", action="store_true")
    ap.add_argument("--hail", action="store_true")
    ap.add_argument("--sample-partitions", type=int, default=64)
    ap.add_argument("--filtered", type=float, default=0.0,
                    help="time an index-seeking read of this fraction of merged_all")
    a = ap.parse_args()
    print("# 0185 probe\n\n## BigQuery carrier lookup, dry-run only\n")
    lists = variant_lists(a.extract, a.constraint)
    if a.no_bq:
        for n, (v, g) in lists.items():
            print(f"- {n}: {len(v):,} variants in {len(g):,} genes")
    else:
        bq_dry(lists, a.chunk)
    if a.hail:
        print("\n## Hail exome MatrixTable\n")
        hail_probe(a.sample_partitions)
    if a.filtered:
        print("\n## Hail filtered read (the extraction's access pattern)\n")
        hail_filtered_probe(sorted(lists["merged_all"][0]), a.filtered)
