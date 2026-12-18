# Exp 0182 row filter over the VAT (tab-separated, header first). Columns are looked up by
# name. Keeps a (variant, transcript) row when either:
#   - plp: some ClinVar RCV classification is "pathogenic" or "likely pathogenic"
#     (clinvar_classification is a comma list of RCV classes, e.g. "uncertain
#     significance,pathogenic"; the summary separates all-P/LP from mixed lists), or
#   - lof: LOFTEE LoF == "HC" and gvs_max_af < 0.05 (or missing).
# Common P/LP variants (e.g. HFE C282Y) are kept on purpose; the token rule decides later.
BEGIN { FS = OFS = "\t" }
NR == 1 {
  for (i = 1; i <= NF; i++) ix[$i] = i
  n = split("vid contig position gene_symbol hgnc_id gene_omim_id transcript is_canonical_transcript mane_select_name consequence LoF LoF_filter LoF_flags clinvar_classification clinvar_rcv_num_stars gvs_all_af gvs_max_af gvs_max_subpop gnomad_max_af revel", keep, " ")
  for (j = 1; j <= n; j++) {
    if (!(keep[j] in ix)) { print "missing VAT column: " keep[j] > "/dev/stderr"; exit 2 }
    printf "%s%s", keep[j], (j < n ? OFS : ORS)
  }
  next
}
{
  cv = tolower($(ix["clinvar_classification"]))
  plp = (cv ~ /(^|,)(likely )?pathogenic(,|$)/)
  af = $(ix["gvs_max_af"])
  lof = ($(ix["LoF"]) == "HC" && (af == "" || af + 0 < 0.05))
  if (!(plp || lof)) next
  for (j = 1; j <= n; j++) printf "%s%s", $(ix[keep[j]]), (j < n ? OFS : ORS)
}
