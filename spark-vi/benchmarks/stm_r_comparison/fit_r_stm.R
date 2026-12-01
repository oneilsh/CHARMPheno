# Fit R's stm on poliblog5k, the reference side of the comparison (see README.md).
#
#   Rscript fit_r_stm.R <out_dir> [K] [max_em_its] [init]
#
# init is "Spectral" (default, the comparison) or "LDA" (a collapsed-Gibbs start; a
# second R fit to calibrate how far two good fits of the same model can sit apart).
#
# Writes to <out_dir>: beta.csv (K x V topic-word probabilities), theta.csv (D x K
# document-topic proportions), gamma.csv (P x (K-1) prevalence coefficients; topic K
# is R's reference), design.csv (D x P, the model matrix of ~ rating + s(day), to
# check the Python side builds the same one), effect.csv (estimateEffect point
# estimates of the ratingLiberal coefficient, uncertainty = "None"), sigma.csv
# (the K-1 x K-1 topic covariance), init_beta.csv (the spectral initialization,
# Spectral only), and
# r_fit.json (versions, settings, iterations, wall time).

args <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args) >= 1) args[1] else "r_out"
K <- if (length(args) >= 2) as.integer(args[2]) else 20L
max_em_its <- if (length(args) >= 3) as.integer(args[3]) else 500L
init <- if (length(args) >= 4) args[4] else "Spectral"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

suppressPackageStartupMessages(library(stm))
data(poliblog5k)  # poliblog5k.docs, poliblog5k.voc, poliblog5k.meta

prevalence <- ~ rating + s(day)
seed <- 2138L  # the spectral init is deterministic; the seed matters for "LDA"

t0 <- proc.time()[["elapsed"]]
fit <- stm(documents = poliblog5k.docs, vocab = poliblog5k.voc, K = K,
           prevalence = prevalence, data = poliblog5k.meta,
           init.type = init, max.em.its = max_em_its, seed = seed,
           verbose = FALSE)
wall <- proc.time()[["elapsed"]] - t0

beta <- exp(fit$beta$logbeta[[1]])
write.table(beta, file.path(out_dir, "beta.csv"), sep = ",",
            row.names = FALSE, col.names = FALSE)
write.table(fit$theta, file.path(out_dir, "theta.csv"), sep = ",",
            row.names = FALSE, col.names = FALSE)
gamma <- fit$mu$gamma
write.csv(gamma, file.path(out_dir, "gamma.csv"))
X <- model.matrix(prevalence, data = poliblog5k.meta)
write.csv(X, file.path(out_dir, "design.csv"), row.names = FALSE)
write.table(fit$sigma, file.path(out_dir, "sigma.csv"), sep = ",",
            row.names = FALSE, col.names = FALSE)

# Point estimate of the rating effect on each topic's proportion: the OLS of theta_k
# on the design (estimateEffect without the method of composition).
eff <- estimateEffect(1:K ~ rating + s(day), fit, meta = poliblog5k.meta,
                      uncertainty = "None")
coef_lib <- sapply(1:K, function(k) {
  cf <- summary(eff, topics = k)$tables[[1]]
  cf["ratingLiberal", "Estimate"]
})
write.csv(data.frame(topic = 1:K, ratingLiberal = coef_lib),
          file.path(out_dir, "effect.csv"), row.names = FALSE)

if (init == "Spectral") {   # the initialization itself, for differences.py's rinit
  init_fit <- stm(documents = poliblog5k.docs, vocab = poliblog5k.voc, K = K,
                  prevalence = prevalence, data = poliblog5k.meta,
                  init.type = "Spectral", max.em.its = 0, verbose = FALSE)
  write.table(exp(init_fit$beta$logbeta[[1]]), file.path(out_dir, "init_beta.csv"),
              sep = ",", row.names = FALSE, col.names = FALSE)
}

bound <- fit$convergence$bound
info <- list(
  r_version = R.version.string,
  stm_version = as.character(packageVersion("stm")),
  K = K, init = init, prevalence = "~ rating + s(day)",
  max_em_its = max_em_its, em_iterations = length(bound),
  converged = isTRUE(fit$convergence$converged),
  final_bound = bound[length(bound)],
  wall_seconds = wall
)
writeLines(jsonlite::toJSON(info, auto_unbox = TRUE, pretty = TRUE, digits = NA),
           file.path(out_dir, "r_fit.json"))
cat(sprintf("stm %s: K=%d, %d EM iterations (converged: %s), %.0f s\n",
            info$stm_version, K, info$em_iterations, info$converged, wall))
