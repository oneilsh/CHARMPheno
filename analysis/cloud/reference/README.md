# Reference tables (public, versioned)

Small public reference tables that cluster and workbench jobs read from the repo,
so they do not depend on internet access from inside the AoU perimeter.

## gnomad_v4.1_constraint_lof.tsv.gz

gnomAD v4.1 gene constraint. LOEUF (`lof.oe_ci.upper`) is the upper bound of the
observed/expected ratio of high-confidence loss-of-function variants in gnomAD. A
low value means LoF variants are depleted in the gene, so losing one copy is
selected against. It is computed from population data, not from disease
annotations.

- **Source:** `gs://gcp-public-data--gnomad/release/4.1/constraint/gnomad.v4.1.constraint_metrics.tsv`,
  downloaded 2026-12-18, sha256
  `68d8abdb7fc48f570869b02dfaa74b9fecaece7fcc5f301ddca40ec1ce12da00`.
- **Reduced to:** one row per Ensembl gene (`gene_id` ENSG...), choosing the MANE Select
  transcript, or else the canonical one. That gives 18,623 genes, of which 18,131 have
  a LOEUF. 1,397 have LOEUF < 0.35 and 3,900 have LOEUF < 0.6.
- **Columns:**
  - `gene`, `gene_id`, `transcript`, `mane_select`, `canonical`;
  - `lof.obs`, `lof.exp`, `lof.oe`, `lof.oe_ci.upper` (LOEUF), `lof.oe_ci.upper_bin_decile`, `lof.pLI`;
  - `constraint_flags`, `chromosome`, `cds_length`.
- **Symbol collisions:** 512 gene symbols map to more than one Ensembl gene. A join on
  symbol has to resolve them, and the consumer says how.
- **Licence:** gnomAD data are released under ODbL / open access, per gnomAD's terms.
