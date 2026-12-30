# export_model_summaries.R
#
# Runs on the server after fit_paper_models.R. Reads every fitted model in
# CACHE_DIR and writes small files to EXPORT_DIR, so only EXPORT_DIR has to be
# copied back (the fitted .rds files stay on the server, ~400 MB each).
# Run from the Analyses/ directory:
#
#   Rscript export_model_summaries.R
#
# Every computation copies the one in the v1 paper/prepare_results.R (removed
# after the rerun; see git history) that produced the published results, so
# the exported numbers mean the same thing:
#   brms_fixef.csv        fixef() table + % of posterior > 0       (brms_df)
#   surfaces/<m>.csv      fitted(re_formula = NA) on the 41 x 41 c_log_freq x
#                         c_log_predic grid, 0 added, 95% bands   (patch_surface_ci)
#   gam_smooths.csv       te() row of summary()$s.table: edf, F, p (gam_smooth_row)
#   gam_grids/<m>.csv     60-point predictor grid (1st-99th pct) x layer,
#                         s(verb_up) excluded, c_duration = 0     (*_grid_data)
#   gam_diffs/<m>.csv     10th vs 90th percentile per layer, SE and 80/95%
#                         bands as in the paper                   (*_diff_sa)
# Added because the model objects will not be available locally:
#   draws/<m>.csv.gz      all posterior draws of b_*, sd_*, sigma
#   brms_diagnostics.csv  max Rhat, min bulk/tail ESS, divergent transitions, N
#   gam_parametric.csv    parametric coefficients (e.g. c_duration)
#   gam_kcheck.csv        mgcv::k.check() basis-dimension check
#   probe_slices/         layer-0 and final-layer rows of each probe output
#   probe_meta/           every layer_metadata.json (incl. the standalone check)
#
# Environment variables (optional): DATA_ROOT (../Data/v2),
# CACHE_DIR (../model_cache/v2), EXPORT_DIR (../results_v2).
# Writes EXPORT_DIR/DONE when finished.

suppressPackageStartupMessages({
  library(tidyverse)
  library(brms)
  library(mgcv)
  library(posterior)
})

env_or <- function(name, default) { v <- Sys.getenv(name, ""); if (nzchar(v)) v else default }
DATA_ROOT  <- env_or("DATA_ROOT",  "../Data/v2")
CACHE_DIR  <- env_or("CACHE_DIR",  "../model_cache/v2")
EXPORT_DIR <- env_or("EXPORT_DIR", "../results_v2")
for (d in c("", "draws", "surfaces", "gam_grids", "gam_diffs", "probe_slices", "probe_meta"))
  dir.create(file.path(EXPORT_DIR, d), recursive = TRUE, showWarnings = FALSE)

files <- list.files(CACHE_DIR, pattern = "[.]rds$", full.names = TRUE)
if (!length(files)) stop("No fitted models in ", CACHE_DIR)
name_of <- function(f) sub("[.]rds$", "", basename(f))

# Model names are <model>_<cond>_<kind> (text) or whisper_<comp>_<cond>_<kind>.
parse_name <- function(n) {
  p <- strsplit(n, "_")[[1]]
  if (p[1] == "whisper") tibble(name = n, model = "whisper", component = p[2], cond = p[3],
                                kind = paste(p[-(1:3)], collapse = "_"))
  else tibble(name = n, model = p[1], component = NA_character_, cond = p[2],
              kind = paste(p[-(1:2)], collapse = "_"))
}

# ---- brms -------------------------------------------------------------------
brms_df <- function(model, n) {
  fe <- as.data.frame(fixef(model)); params <- rownames(fe); rownames(fe) <- NULL
  post <- as_draws_df(model)
  pgt0 <- sapply(params, function(p) {
    col <- paste0("b_", p)
    if (col %in% names(post)) round(mean(post[[col]] > 0) * 100, 1) else NA_real_
  })
  fe %>% mutate(name = n, Parameter = params, `% > 0` = pgt0) %>%
    select(name, Parameter, Estimate, Est.Error, Q2.5, Q97.5, `% > 0`)
}

brms_diag <- function(model, n) {
  dr   <- as_draws_df(model)
  vars <- grep("^(b_|sd_|sigma)", variables(dr), value = TRUE)
  summ <- summarise_draws(subset_draws(dr, variable = vars), "rhat", "ess_bulk", "ess_tail")
  np   <- nuts_params(model)
  tibble(name = n, nobs = nobs(model), n_draws = ndraws(model),
         max_rhat = max(summ$rhat, na.rm = TRUE),
         min_ess_bulk = min(summ$ess_bulk, na.rm = TRUE),
         min_ess_tail = min(summ$ess_tail, na.rm = TRUE),
         n_divergent = sum(np$Value[np$Parameter == "divergent__"]))
}

surface <- function(model, n, n_pts = 41L) {
  dat <- model$data
  if (!all(c("c_log_freq", "c_log_predic") %in% names(dat))) return(NULL)   # alone models
  freq_seq   <- seq(min(dat$c_log_freq), max(dat$c_log_freq), length.out = n_pts)
  predic_seq <- seq(min(dat$c_log_predic), max(dat$c_log_predic), length.out = n_pts)
  if (!any(abs(freq_seq)   < 1e-10)) freq_seq   <- sort(c(freq_seq,   0))
  if (!any(abs(predic_seq) < 1e-10)) predic_seq <- sort(c(predic_seq, 0))
  grid <- expand.grid(c_log_freq = freq_seq, c_log_predic = predic_seq)
  nd <- grid
  if ("c_duration" %in% rownames(fixef(model))) nd$c_duration <- 0
  nd$verb_up <- dat$verb_up[1]
  pr <- fitted(model, newdata = nd, re_formula = NA, summary = TRUE)
  # freq/predic mean and sd back-transform the scaled axes; the brms data frame
  # keeps only model variables, so they are recovered from the probe slice.
  sc <- scaling_constants(n)
  grid %>% mutate(name = n, fit = pr[, "Estimate"], q025 = pr[, "Q2.5"], q975 = pr[, "Q97.5"],
                  freq_mean = sc$freq_mean, freq_sd = sc$freq_sd,
                  predic_mean = sc$predic_mean, predic_sd = sc$predic_sd)
}

# Mean/sd of log_freq and log_predic in the final-layer rows the model was fit
# on, to put the scaled surface axes back on the log scale. (The v1 prepare_results.R
# read these from model$data, which holds only the scaled variables, so its
# Whisper surfaces were left at 0/1: Figure 5's axes were in standard units.)
# Same rows and transforms as fit_paper_models.R.
TEXT_DIRS <- c(olmo = "olmo-3-7b", blm125m = "babylm/opt-125m",
               blm350m = "babylm/opt-350m", blm13b = "babylm/opt-1.3b")
TEXT_CONDS    <- c(indep = "Data_up", sub = "Data_upsubword", subonly = "Data_upsubword_only")
WHISPER_CONDS <- c(indep = "whisper", sub = "whisper_subword", subonly = "whisper_subword_only")
FTP_LOOKUP    <- env_or("FTP_LOOKUP", "../Data/ftp_lookup.csv")
scaling_constants <- function(n) {
  p <- parse_name(n)
  if (p$model == "whisper") {
    ftp <- read_csv(FTP_LOOKUP, show_col_types = FALSE) %>% rename(predic = ftp)
    d <- read_csv(file.path(DATA_ROOT, WHISPER_CONDS[[p$cond]], p$component, "all_layers_results.csv"),
                  show_col_types = FALSE) %>%
      filter(layer == max(layer)) %>% select(-any_of("predic")) %>%
      mutate(verb_up = as.character(verb_up)) %>%
      left_join(ftp, by = "verb_up")
  } else {
    d <- read_csv(file.path(DATA_ROOT, TEXT_DIRS[[p$model]], TEXT_CONDS[[p$cond]], "all_layers_results.csv"),
                  show_col_types = FALSE) %>% filter(layer == max(layer))
  }
  d <- d %>% mutate(log_freq = log(frequency), log_predic = log(predic / (1 - predic))) %>%
    filter(!is.na(predic), is.finite(log_predic))
  list(freq_mean = mean(d$log_freq), freq_sd = sd(d$log_freq),
       predic_mean = mean(d$log_predic), predic_sd = sd(d$log_predic))
}

# ---- GAM --------------------------------------------------------------------
gam_newdata <- function(model, nd) {
  if ("c_duration" %in% names(model$model)) nd$c_duration <- 0
  nd$verb_up <- model$model$verb_up[1]
  nd
}
gam_grid <- function(model, n, pred, n_pts = 60L) {
  v  <- model$model[[pred]]
  ls <- sort(unique(model$model$layer))
  nd <- expand.grid(layer = ls, x = seq(quantile(v, 0.01, na.rm = TRUE),
                                        quantile(v, 0.99, na.rm = TRUE), length.out = n_pts))
  names(nd)[2] <- pred
  fit <- as.numeric(predict(model, newdata = gam_newdata(model, nd), exclude = "s(verb_up)"))
  as_tibble(nd) %>% mutate(name = n, fit = fit)
}
gam_diff <- function(model, n, pred) {
  v  <- model$model[[pred]]
  lo <- quantile(v, 0.1, na.rm = TRUE); hi <- quantile(v, 0.9, na.rm = TRUE)
  nd <- expand.grid(layer = sort(unique(model$model$layer)), level = c("low", "high"))
  nd[[pred]] <- ifelse(nd$level == "low", lo, hi)
  pr <- predict(model, newdata = gam_newdata(model, nd), se.fit = TRUE, exclude = "s(verb_up)")
  as_tibble(nd) %>%
    mutate(fit = as.vector(pr$fit), se = as.vector(pr$se.fit)) %>%
    select(layer, level, fit, se) %>%
    pivot_wider(names_from = level, values_from = c(fit, se)) %>%
    mutate(diff = fit_high - fit_low, se_diff = sqrt(se_high^2 + se_low^2),
           lo95 = diff - 1.96 * se_diff, hi95 = diff + 1.96 * se_diff,
           lo80 = diff - 1.28 * se_diff, hi80 = diff + 1.28 * se_diff,
           name = n, predictor = pred, x_low = lo, x_high = hi)
}
gam_smooth <- function(model, n) {
  st <- summary(model)$s.table
  te <- st[grep("^te\\(", rownames(st)), , drop = FALSE]
  tibble(name = n, term = rownames(te)[1], edf = te[1, "edf"], f_stat = te[1, "F"],
         p_value = te[1, "p-value"], n_obs = nrow(model$model))
}

# ---- Run over every model -----------------------------------------------------
fixef_rows <- diag_rows <- smooth_rows <- param_rows <- k_rows <- list()
for (f in files) {
  n <- name_of(f); message("Exporting ", n)
  m <- readRDS(f)
  if (inherits(m, "brmsfit")) {
    fixef_rows[[n]] <- brms_df(m, n)
    diag_rows[[n]]  <- brms_diag(m, n)
    as_draws_df(m) %>% as_tibble() %>%
      select(matches("^(b_|sd_|sigma)"), .chain, .iteration, .draw) %>%
      write_csv(file.path(EXPORT_DIR, "draws", paste0(n, ".csv.gz")))
    s <- surface(m, n)
    if (!is.null(s)) write_csv(s, file.path(EXPORT_DIR, "surfaces", paste0(n, ".csv")))
  } else if (inherits(m, "gam")) {
    pred <- if ("log_freq" %in% all.vars(formula(m)[[3]])) "log_freq" else "log_predic"
    smooth_rows[[n]] <- gam_smooth(m, n)
    pt <- summary(m)$p.table
    param_rows[[n]] <- tibble(name = n, term = rownames(pt), as_tibble(pt))
    write_csv(gam_grid(m, n, pred), file.path(EXPORT_DIR, "gam_grids", paste0(n, ".csv")))
    write_csv(gam_diff(m, n, pred), file.path(EXPORT_DIR, "gam_diffs", paste0(n, ".csv")))
    kc <- tryCatch(k.check(m), error = function(e) NULL)
    if (!is.null(kc)) k_rows[[n]] <- tibble(name = n, term = rownames(kc), as_tibble(kc))
  }
  rm(m); gc(verbose = FALSE)
}

index <- bind_rows(lapply(name_of(files), parse_name))
write_csv(index, file.path(EXPORT_DIR, "model_index.csv"))
write_csv(bind_rows(fixef_rows),  file.path(EXPORT_DIR, "brms_fixef.csv"))
write_csv(bind_rows(diag_rows),   file.path(EXPORT_DIR, "brms_diagnostics.csv"))
write_csv(bind_rows(smooth_rows), file.path(EXPORT_DIR, "gam_smooths.csv"))
write_csv(bind_rows(param_rows),  file.path(EXPORT_DIR, "gam_parametric.csv"))
write_csv(bind_rows(k_rows),      file.path(EXPORT_DIR, "gam_kcheck.csv"))

# ---- Probe outputs: layer-0 and final-layer slices + metadata -----------------
results <- list.files(DATA_ROOT, pattern = "^all_layers_results[.]csv$",
                      recursive = TRUE, full.names = TRUE)
for (r in results) {
  rel  <- sub(paste0("^", normalizePath(DATA_ROOT, winslash = "/"), "/?"), "",
              normalizePath(dirname(r), winslash = "/"))
  stem <- gsub("/", "__", rel)
  message("Slicing ", rel)
  d <- read_csv(r, show_col_types = FALSE)
  d %>% filter(layer %in% c(min(layer), max(layer))) %>%
    write_csv(file.path(EXPORT_DIR, "probe_slices", paste0(stem, ".csv.gz")))
  meta <- file.path(dirname(r), "layer_metadata.json")
  if (file.exists(meta)) file.copy(meta, file.path(EXPORT_DIR, "probe_meta", paste0(stem, ".json")),
                                   overwrite = TRUE)
}

writeLines(format(Sys.time()), file.path(EXPORT_DIR, "DONE"))
message("Export complete: ", EXPORT_DIR, " (copy this folder back)")
