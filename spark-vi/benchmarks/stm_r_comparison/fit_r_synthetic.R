# Fit R's stm on a planted corpus written by `synthetic.py make` (see that file).
#
#   Rscript fit_r_synthetic.R <dir> <K>
#
# Reads <dir>/docs.txt (one document per line, "term:count" with 1-based terms) and
# <dir>/X.csv (columns 1, b, u); fits stm(prevalence = ~ b + u, init.type =
# "Spectral") and writes beta.csv (K x V, zero columns for unused terms), theta.csv,
# sigma.csv and wall.txt to <dir>/r.
suppressPackageStartupMessages(library(stm))
a <- commandArgs(trailingOnly = TRUE)
dir <- a[1]; K <- as.integer(a[2])
docs <- lapply(readLines(file.path(dir, "docs.txt")), function(l) {
  matrix(as.integer(unlist(strsplit(strsplit(l, " ")[[1]], ":"))), nrow = 2)
})
X <- read.csv(file.path(dir, "X.csv"), header = FALSE)
meta <- data.frame(b = X[, 2], u = X[, 3])
used <- sort(unique(unlist(lapply(docs, function(d) d[1, ]))))
V <- as.integer(readLines(file.path(dir, "V.txt")))
remap <- integer(V); remap[used] <- seq_along(used)
docs <- lapply(docs, function(d) { d[1, ] <- remap[d[1, ]]; d })
t0 <- proc.time()[["elapsed"]]
fit <- stm(docs, as.character(used), K = K, prevalence = ~ b + u, data = meta,
           init.type = "Spectral", max.em.its = 500, verbose = FALSE)
wall <- proc.time()[["elapsed"]] - t0
out <- file.path(dir, "r")
dir.create(out, showWarnings = FALSE)
beta <- matrix(0, K, V); beta[, used] <- exp(fit$beta$logbeta[[1]])
write.table(beta, file.path(out, "beta.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
write.table(fit$theta, file.path(out, "theta.csv"), sep = ",", row.names = FALSE,
            col.names = FALSE)
write.table(fit$sigma, file.path(out, "sigma.csv"), sep = ",", row.names = FALSE,
            col.names = FALSE)
writeLines(as.character(wall), file.path(out, "wall.txt"))
cat(sprintf("stm: %d EM iterations (converged: %s), %.0f s\n",
            length(fit$convergence$bound), fit$convergence$converged, wall))
