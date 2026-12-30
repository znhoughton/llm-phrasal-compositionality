# fit_paper_models.R
#
# Fits every model the paper reports, for all three probe conditions, from the
# rerun's outputs. Run from the Analyses/ directory:
#
#   Rscript fit_paper_models.R
#
# Conditions (directory names as written by run_text_probes.py and
# run_whisper_classifier.py):
#   indep    Exp. 1      text: Data_up              Whisper: whisper/
#   sub      combined    text: Data_upsubword       Whisper: whisper_subword/
#   subonly  new Exp. 2  text: Data_upsubword_only  Whisper: whisper_subword_only/
#
# Models (formulas, priors, seeds and data filters copied from the v1 scripts
# run_models_parallel.R, fit_whisper_*duration*.R and
# whisper_alone_duration_models.R, which produced the published results and
# were removed after the rerun; see git history):
#   text, per model x condition:
#     <model>_<cond>_joint_final       brms  logit ~ c_log_freq * c_log_predic + (1 | verb_up), final layer
#     <model>_<cond>_gam_freq          bam   logit ~ te(log_freq, layer)   + s(verb_up, bs = "re")
#     <model>_<cond>_gam_predic        bam   logit ~ te(log_predic, layer) + s(verb_up, bs = "re")
#   Whisper, per component x condition:
#     whisper_<comp>_<cond>_joint_duration_final  brms  ... + c_duration, final layer
#     whisper_<comp>_<cond>_freq_alone_duration   brms  logit ~ log_freq   + c_duration + (1 | verb_up)
#     whisper_<comp>_<cond>_predic_alone_duration brms  logit ~ log_predic + c_duration + (1 | verb_up)
#     whisper_<comp>_<cond>_gam_freq_duration     bam   te(log_freq, layer)   + c_duration + s(verb_up, bs = "re")
#     whisper_<comp>_<cond>_gam_predic_duration   bam   te(log_predic, layer) + c_duration + s(verb_up, bs = "re")
#
# Environment variables (all optional):
#   DATA_ROOT     probe outputs          default ../Data/v2
#   CACHE_DIR     where .rds models go   default ../model_cache/v2
#   FTP_LOOKUP    Whisper predictability default ../Data/ftp_lookup.csv
#   BRMS_WORKERS  brms fits at once (each uses 4 chains = 4 cores)   default 4
#   GAM_WORKERS   GAM fits at once                                   default 4
#   BRMS_PLAN     future plan; multicore on Linux, multisession elsewhere
#   FIT_ONLY      regex; fit only models whose name matches (e.g. "subonly")
#   SMOKE         1 = quick pipeline check: brms at 400 iterations, cache in
#                 CACHE_DIR/smoke/. Never use smoke models for results.
#
# A model whose .rds already exists is skipped, so the script can be rerun
# after an interruption. It writes CACHE_DIR/DONE when every model exists.

suppressPackageStartupMessages({
  library(tidyverse)
  library(brms)
  library(mgcv)
  library(future)
  library(furrr)
})
if (!requireNamespace("cmdstanr", quietly = TRUE)) stop("cmdstanr is not installed.")
source("whisper_duration.R")

env_or <- function(name, default) { v <- Sys.getenv(name, ""); if (nzchar(v)) v else default }
DATA_ROOT    <- env_or("DATA_ROOT",  "../Data/v2")
CACHE_DIR    <- env_or("CACHE_DIR",  "../model_cache/v2")
FTP_LOOKUP   <- env_or("FTP_LOOKUP", "../Data/ftp_lookup.csv")
BRMS_WORKERS <- as.integer(env_or("BRMS_WORKERS", "4"))
GAM_WORKERS  <- as.integer(env_or("GAM_WORKERS",  "4"))
BRMS_PLAN    <- env_or("BRMS_PLAN", if (.Platform$OS.type == "unix") "multicore" else "multisession")
if (BRMS_PLAN == "multicore" && !future::supportsMulticore()) BRMS_PLAN <- "multisession"
FIT_ONLY     <- env_or("FIT_ONLY", "")
SMOKE        <- env_or("SMOKE", "0") == "1"
BRMS_ITER    <- if (SMOKE) 400L else 6000L
BRMS_WARMUP  <- BRMS_ITER %/% 2L
if (SMOKE) CACHE_DIR <- file.path(CACHE_DIR, "smoke")
dir.create(CACHE_DIR, recursive = TRUE, showWarnings = FALSE)

TEXT_CONDS    <- c(indep = "Data_up", sub = "Data_upsubword", subonly = "Data_upsubword_only")
WHISPER_CONDS <- c(indep = "whisper", sub = "whisper_subword", subonly = "whisper_subword_only")
TEXT_MODELS   <- c(olmo = "olmo-3-7b", blm125m = "babylm/opt-125m",
                   blm350m = "babylm/opt-350m", blm13b = "babylm/opt-1.3b")
WH_COMPONENTS <- c("encoder", "decoder")

JOINT_FORM           <- "logit ~ c_log_freq * c_log_predic + (1 | verb_up)"
JOINT_DURATION_FORM  <- "logit ~ c_log_freq * c_log_predic + c_duration + (1 | verb_up)"
FREQ_DURATION_FORM   <- "logit ~ log_freq + c_duration + (1 | verb_up)"
PREDIC_DURATION_FORM <- "logit ~ log_predic + c_duration + (1 | verb_up)"

cache_path <- function(name) file.path(CACHE_DIR, name)
is_cached  <- function(name) file.exists(paste0(cache_path(name), ".rds"))

# ---- Data -------------------------------------------------------------------
results_csv <- function(...) {
  p <- file.path(DATA_ROOT, ..., "all_layers_results.csv")
  if (!file.exists(p)) stop("Missing probe output: ", p)
  p
}

load_text <- function(model_dir, cond_dir) {
  read_csv(results_csv(model_dir, cond_dir), show_col_types = FALSE,
           col_select = c(layer, verb_up, frequency, predic, logit)) %>%
    mutate(log_freq = log(frequency), log_predic = log(predic / (1 - predic)),
           verb_up = factor(verb_up)) %>%
    filter(!is.na(predic), is.finite(log_predic))
}

ftp_lookup <- read_csv(FTP_LOOKUP, show_col_types = FALSE) %>% rename(predic = ftp)

load_whisper <- function(cond_dir, comp) {
  path <- results_csv(cond_dir, comp)
  read_csv(path, show_col_types = FALSE) %>%
    select(-any_of("predic")) %>%
    group_by(layer, verb_up) %>% mutate(.pos = row_number()) %>% ungroup() %>%
    mutate(component = comp, log_freq = log(frequency), verb_up_chr = as.character(verb_up)) %>%
    left_join(ftp_lookup, by = c("verb_up_chr" = "verb_up")) %>%
    filter(!is.na(predic)) %>%
    mutate(log_predic = log(predic / (1 - predic)), verb_up = factor(verb_up_chr)) %>%
    filter(is.finite(log_predic)) %>%
    select(-verb_up_chr) %>%
    attach_duration(paste(cond_dir, comp), whisper_test_csv(path)) %>%
    mutate(verb_up = factor(as.character(verb_up)))
}

# ---- Build every task (data prepared once, here) ----------------------------
tasks <- list()
wanted  <- function(name) !is_cached(name) && (!nzchar(FIT_ONLY) || grepl(FIT_ONLY, name))
add_brm <- function(name, formula, data) {
  if (wanted(name)) tasks[[name]] <<- list(kind = "brm", name = name, formula = formula, data = data)
}
add_bam <- function(name, formula, data) {
  if (wanted(name)) tasks[[name]] <<- list(kind = "bam", name = name, formula = formula, data = data)
}

for (m in names(TEXT_MODELS)) for (cnd in names(TEXT_CONDS)) {
  message(sprintf("Loading text %s / %s ...", m, cnd))
  d     <- load_text(TEXT_MODELS[[m]], TEXT_CONDS[[cnd]])
  final <- d %>% filter(layer == max(layer)) %>%
    mutate(c_log_freq = c(scale(log_freq)), c_log_predic = c(scale(log_predic)))
  stem  <- paste(m, cnd, sep = "_")
  add_brm(paste0(stem, "_joint_final"), JOINT_FORM, final)
  add_bam(paste0(stem, "_gam_freq"),   "logit ~ te(log_freq, layer) + s(verb_up, bs = 're')",   d)
  add_bam(paste0(stem, "_gam_predic"), "logit ~ te(log_predic, layer) + s(verb_up, bs = 're')", d)
}

for (cnd in names(WHISPER_CONDS)) {
  message(sprintf("Loading Whisper / %s ...", cnd))
  all_dur <- bind_rows(lapply(WH_COMPONENTS, function(comp) load_whisper(WHISPER_CONDS[[cnd]], comp))) %>%
    mutate(component = factor(component, levels = WH_COMPONENTS))
  # GAM data: duration scaled across both components, as in fit_whisper_*duration_gams.R
  gam_data <- all_dur %>% mutate(c_duration = c(scale(duration))) %>%
    filter(!is.na(log_predic), !is.na(duration))
  # final-layer data: everything scaled within component, as in the v1 run_models_parallel.R
  final <- all_dur %>%
    filter(layer == max(layer), !is.na(duration)) %>%
    group_by(component) %>%
    mutate(c_duration = c(scale(duration))) %>%
    ungroup()
  final_ftp <- final %>% filter(!is.na(log_predic)) %>%
    group_by(component) %>%
    mutate(c_log_freq = c(scale(log_freq)), c_log_predic = c(scale(log_predic))) %>%
    ungroup()
  for (comp in WH_COMPONENTS) {
    stem <- paste("whisper", comp, cnd, sep = "_")
    add_brm(paste0(stem, "_joint_duration_final"), JOINT_DURATION_FORM,
            final_ftp %>% filter(component == comp))
    add_brm(paste0(stem, "_freq_alone_duration"), FREQ_DURATION_FORM,
            final %>% filter(component == comp))
    add_brm(paste0(stem, "_predic_alone_duration"), PREDIC_DURATION_FORM,
            final_ftp %>% filter(component == comp))
    add_bam(paste0(stem, "_gam_freq_duration"),
            "logit ~ te(log_freq, layer) + c_duration + s(verb_up, bs = 're')",
            gam_data %>% filter(component == comp))
    add_bam(paste0(stem, "_gam_predic_duration"),
            "logit ~ te(log_predic, layer) + c_duration + s(verb_up, bs = 're')",
            gam_data %>% filter(component == comp))
  }
}

# ---- Fit ----------------------------------------------------------------------
fit_one <- function(t) {
  set.seed(964)
  if (t$kind == "brm") {
    brms::brm(formula = as.formula(t$formula), data = t$data,
              prior = brms::set_prior("normal(0, 1)", class = "b"),
              iter = BRMS_ITER, warmup = BRMS_WARMUP, chains = 4L, cores = 4L, seed = 964L,
              backend = "cmdstanr", silent = 2L, refresh = 0L, file = cache_path(t$name))
  } else {
    # discrete = FALSE for the Whisper duration GAMs (duration's outliers break
    # discrete = TRUE's binning); TRUE elsewhere, as in the published fits.
    m <- mgcv::bam(as.formula(t$formula), data = t$data, method = "fREML",
                   discrete = !grepl("c_duration", t$formula))
    saveRDS(m, paste0(cache_path(t$name), ".rds"))
  }
  t$name
}

run_pool <- function(kind, workers) {
  todo <- Filter(function(t) t$kind == kind, tasks)
  if (!length(todo)) { message(sprintf("No %s models left to fit.", kind)); return(invisible()) }
  message(sprintf("Fitting %d %s models with %d workers (%s).", length(todo), kind, workers, BRMS_PLAN))
  strategy <- get(BRMS_PLAN, envir = asNamespace("future"))
  plan(strategy, workers = workers)
  on.exit(plan(sequential))
  future_map(unname(todo), fit_one, .progress = TRUE,
             .options = furrr_options(seed = TRUE, packages = c("brms", "mgcv")))
  invisible()
}

message(sprintf("%d models to fit (%d brms, %d GAM); the rest are cached in %s.",
                length(tasks), sum(sapply(tasks, `[[`, "kind") == "brm"),
                sum(sapply(tasks, `[[`, "kind") == "bam"), CACHE_DIR))
run_pool("bam", GAM_WORKERS)
run_pool("brm", BRMS_WORKERS)

missing <- names(tasks)[!vapply(names(tasks), is_cached, logical(1))]
if (length(missing)) stop("These models did not produce an .rds: ", paste(missing, collapse = ", "))
if (!nzchar(FIT_ONLY)) {
  writeLines(format(Sys.time()), file.path(CACHE_DIR, "DONE"))
  message("All models fitted; wrote ", file.path(CACHE_DIR, "DONE"))
} else {
  message("Fitted the models matching FIT_ONLY = '", FIT_ONLY, "' (no DONE marker for a partial run).")
}
