# Fit R's stm on a corpus written by `newsgroups.py make` (see that file).
#
#   Rscript fit_r_corpus.R <dir> <K> <prevalence formula>
#
# Reads <dir>/docs.txt (one document per line, "term:count", 1-based terms),
# <dir>/vocab.txt and <dir>/meta.csv; fits stm(prevalence = <formula>, init.type =
# "Spectral", max.em.its = 500) and writes to <dir>/r: beta.csv (K x V), theta.csv,
# sigma.csv, gamma.csv, init_beta.csv (the spectral initialization), anchors.txt (the anchor
# words R's spectral init picks, 1-based, in order: stm:::fastAnchor on stm:::gram, as
# STMinit.R computes them) and r_fit.json.
suppressPackageStartupMessages(library(stm))
a <- commandArgs(trailingOnly = TRUE)
dir <- a[1]; K <- as.integer(a[2]); prevalence <- as.formula(a[3])
docs <- lapply(readLines(file.path(dir, "docs.txt")), function(l) {
  matrix(as.integer(unlist(strsplit(strsplit(l, " ")[[1]], ":"))), nrow = 2)
})
vocab <- readLines(file.path(dir, "vocab.txt"))
meta <- read.csv(file.path(dir, "meta.csv"), stringsAsFactors = TRUE)
out <- file.path(dir, "r")
dir.create(out, showWarnings = FALSE)

# R's anchors, as STMinit.R finds them (every term has co-occurrence mass here)
ijv <- stm:::doc.to.ijv(docs)
mat <- Matrix::sparseMatrix(ijv$i, ijv$j, x = ijv$v, dims = c(length(docs), length(vocab)))
Q <- stm:::gram(mat)
Q <- Q / rowSums(Q)
anchors <- stm:::fastAnchor(Q, K = K, verbose = FALSE)
writeLines(as.character(anchors), file.path(out, "anchors.txt"))

t0 <- proc.time()[["elapsed"]]
fit <- stm(docs, vocab, K = K, prevalence = prevalence, data = meta,
           init.type = "Spectral", max.em.its = 500, verbose = FALSE)
wall <- proc.time()[["elapsed"]] - t0
init <- stm(docs, vocab, K = K, prevalence = prevalence, data = meta,
            init.type = "Spectral", max.em.its = 0, verbose = FALSE)
w <- function(x, f) write.table(x, file.path(out, f), sep = ",", row.names = FALSE,
                                col.names = FALSE)
w(exp(fit$beta$logbeta[[1]]), "beta.csv")
w(fit$theta, "theta.csv")
w(fit$sigma, "sigma.csv")
w(fit$mu$gamma, "gamma.csv")   # P x (K-1); topic K is R's reference
w(exp(init$beta$logbeta[[1]]), "init_beta.csv")
bound <- fit$convergence$bound
writeLines(jsonlite::toJSON(list(
  r_version = R.version.string, stm_version = as.character(packageVersion("stm")),
  K = K, prevalence = a[3], em_iterations = length(bound),
  converged = isTRUE(fit$convergence$converged), wall_seconds = wall),
  auto_unbox = TRUE, pretty = TRUE), file.path(out, "r_fit.json"))
cat(sprintf("stm: %d EM iterations (converged: %s), %.0f s\n", length(bound),
            fit$convergence$converged, wall))
