# prepare_results_v2.R
#
# Builds every CSV writeup.qmd reads, from the server rerun's export
# (results_v2/, made by Analyses/export_model_summaries.R) instead of the old
# model_cache/*.rds files. Needs only tidyverse + jsonlite: no brms or mgcv
# objects are loaded, because the export already holds the posterior
# summaries, GAM grids/differences, surfaces and per-layer probe metadata.
#
# Writes paper/results_v2/. File names follow paper/results/ where the
# content is the same kind of thing, with the revision's condition layout:
#
#   Exp. 1   (indep,   prepositional-up probe)          *_indep, tbl_exp1_*
#   Exp. 2   (subonly, up-within-word probe; NEW main)   *_subonly, tbl_exp2_*
#   Appendix (sub,     old combined probe)               *_combined, tbl_exp2_combined_*
#   Exp. 3   (Whisper indep)                             *_wh, tbl_exp3_*
#   Whisper subword appendix (subonly; combined kept)    *_wh_subonly, *_wh_combined
#
# New in v2: val_accuracy_by_layer.csv (every probe, every layer, including
# the held-out prepositional-up check for the subword-only probes),
# splits.csv, suppression.csv (recomputed for every condition), and
# tbl_exp3_*_alone.csv (single-predictor Whisper models).
#
# Run from the project root:  Rscript paper/prepare_results_v2.R

suppressPackageStartupMessages({ library(tidyverse); library(jsonlite) })

EXP <- "results_v2"
OUT <- "paper/results_v2"
if (!file.exists(file.path(EXP, "DONE"))) stop("Run from the project root; ", EXP, "/DONE not found")
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
w <- function(df, f) { write_csv(df, file.path(OUT, f)); invisible(df) }

TEXT <- tibble(
  key   = c("olmo", "blm125m", "blm350m", "blm13b"),
  label = c("OLMo-3 7B", "BabyLM 125M", "BabyLM 350M", "BabyLM 1.3B"),
  stem  = c("olmo-3-7b", "babylm__opt-125m", "babylm__opt-350m", "babylm__opt-1.3b"))
WH <- tibble(comp = c("encoder", "decoder"), label = c("Encoder", "Decoder"))
TEXT_DIRS <- c(indep = "Data_up", sub = "Data_upsubword", subonly = "Data_upsubword_only")
WH_DIRS   <- c(indep = "whisper", sub = "whisper_subword", subonly = "whisper_subword_only")
SUFFIX    <- c(indep = "indep", sub = "combined", subonly = "subonly")

fixef <- read_csv(file.path(EXP, "brms_fixef.csv"), show_col_types = FALSE)
ftp   <- read_csv("Data/ftp_lookup.csv", show_col_types = FALSE) %>% rename(predic = ftp)
logodds <- function(p) log(p / (1 - p))

text_slice <- function(stem, cond)
  read_csv(file.path(EXP, "probe_slices", paste0(stem, "__", TEXT_DIRS[[cond]], ".csv.gz")),
           show_col_types = FALSE) %>%
  mutate(log_freq = log(frequency), log_predic = logodds(predic)) %>%
  filter(!is.na(predic), is.finite(log_predic))

wh_slice <- function(comp, cond, need_predic = TRUE) {
  d <- read_csv(file.path(EXP, "probe_slices", paste0(WH_DIRS[[cond]], "__", comp, ".csv.gz")),
                show_col_types = FALSE) %>%
    mutate(frequency = suppressWarnings(as.numeric(frequency)), log_freq = log(frequency)) %>%
    left_join(ftp, by = "verb_up") %>% mutate(log_predic = logodds(predic))
  if (need_predic) d <- d %>% filter(!is.na(predic), is.finite(log_predic))
  d
}

meta <- function(stem) fromJSON(file.path(EXP, "probe_meta", paste0(stem, ".json")))

# ── Items tables (layer 0, one row per V+up type) ─────────────────────────────
message("Items tables...")
items <- function(d) {
  it <- d %>% group_by(verb_up) %>%
    summarise(frequency = first(frequency), predic = first(predic),
              log_freq = first(log_freq), log_predic = first(log_predic), .groups = "drop")
  r <- cor(it$log_freq, it$log_predic)
  it %>% mutate(r = r, vif = 1 / (1 - r^2))
}
w(items(text_slice("olmo-3-7b", "indep") %>% filter(layer == 0)), "olmo_items.csv")
w(items(text_slice("babylm__opt-125m", "indep") %>% filter(layer == 0)), "blm_items.csv")
w(map_dfr(WH$comp, ~ items(wh_slice(.x, "indep") %>% filter(layer == 0)) %>% mutate(component = .x)) %>%
    relocate(component), "whisper_items_by_component.csv")

# ── Split sizes and per-layer validation accuracy for every probe ─────────────
message("Splits and validation accuracy...")
probe_index <- bind_rows(
  crossing(TEXT, cond = names(TEXT_DIRS)) %>%
    transmute(model = label, component = NA_character_, cond,
              file = paste0(stem, "__", TEXT_DIRS[cond])),
  crossing(WH, cond = names(WH_DIRS)) %>%
    transmute(model = "Whisper", component = label, cond,
              file = paste0(WH_DIRS[cond], "__", comp)))
val <- probe_index %>% rowwise() %>%
  mutate(layers = list(as_tibble(meta(file)$layers) %>% select(-any_of("component")))) %>% ungroup() %>%
  unnest(layers) %>% select(-file)
w(val, "val_accuracy_by_layer.csv")
w(val %>% filter(layer == 0) %>%
    select(model, component, cond, any_of(c("train_n_positive", "train_n_negative",
                                            "val_n_positive", "val_n_negative",
                                            "check_n_up", "check_n_other"))),
  "splits.csv")

wh_test_counts <- map_dfr(WH$comp, function(cp) wh_slice(cp, "indep") %>% filter(layer == 0) %>%
  summarise(component = cp, test_sentences = n(), test_types = n_distinct(verb_up),
            items_w_predic = n_distinct(verb_up)))
w(val %>% filter(model == "Whisper", cond == "indep", layer == 0) %>%
    mutate(comp = str_to_lower(component)) %>%
    left_join(wh_test_counts, by = c("comp" = "component")) %>%
    transmute(Component = component, `Train pos` = train_n_positive, `Train neg` = train_n_negative,
              `Val pos` = val_n_positive, `Val neg` = val_n_negative,
              `Test sentences` = test_sentences, `Test types` = test_types,
              `Items w/ predic.` = items_w_predic), "wh_splits.csv")

# ── brms tables ───────────────────────────────────────────────────────────────
message("brms tables...")
brms_tbl <- function(names_to_labels) {
  fixef %>% filter(name %in% names(names_to_labels)) %>%
    mutate(Model = names_to_labels[name], name = factor(name, levels = names(names_to_labels))) %>%
    arrange(name) %>%
    select(Model, Parameter, Estimate, Est.Error, Q2.5, Q97.5, `% > 0`)
}
for (cond in names(TEXT_DIRS)) {
  f <- c(indep = "tbl_exp1_joint_final.csv", subonly = "tbl_exp2_joint_final.csv",
         sub = "tbl_exp2_combined_joint_final.csv")[[cond]]
  w(brms_tbl(setNames(TEXT$label, paste0(TEXT$key, "_", cond, "_joint_final"))), f)
}
for (cond in names(WH_DIRS)) {
  tag <- c(indep = "exp3", subonly = "exp3_subonly", sub = "exp3_combined")[[cond]]
  w(brms_tbl(setNames(WH$label, paste0("whisper_", WH$comp, "_", cond, "_joint_duration_final"))),
    paste0("tbl_", tag, "_joint_final.csv"))
  w(bind_rows(
      brms_tbl(setNames(WH$label, paste0("whisper_", WH$comp, "_", cond, "_freq_alone_duration"))),
      brms_tbl(setNames(WH$label, paste0("whisper_", WH$comp, "_", cond, "_predic_alone_duration")))) %>%
      arrange(factor(Model, levels = WH$label)),
    paste0("tbl_", tag, "_alone.csv"))
}

# ── GAMs: smooth tables, heatmap grids, high-minus-low differences ────────────
message("GAM outputs...")
smooths <- read_csv(file.path(EXP, "gam_smooths.csv"), show_col_types = FALSE)
gam_names <- function(cond, kind) {
  text <- setNames(TEXT$label, paste0(TEXT$key, "_", cond, "_gam_", kind))
  wh   <- setNames(WH$label, paste0("whisper_", WH$comp, "_", cond, "_gam_", kind, "_duration"))
  list(text = text, wh = wh)
}
read_named <- function(dir, nm) map_dfr(names(nm), function(n)
  read_csv(file.path(EXP, dir, paste0(n, ".csv")), show_col_types = FALSE) %>%
    mutate(panel = nm[[n]]) %>% select(-any_of(c("name", "predictor", "x_low", "x_high"))))
smooth_rows <- function(nm, pred) smooths %>% filter(name %in% names(nm)) %>%
  mutate(Model = nm[name], name = factor(name, levels = names(nm))) %>% arrange(name) %>%
  transmute(Model, Predictor = pred, edf, f_stat, p_value)

for (cond in names(TEXT_DIRS)) {
  s <- SUFFIX[[cond]]; fq <- gam_names(cond, "freq"); pr <- gam_names(cond, "predic")
  w(read_named("gam_grids", fq$text), paste0("grid_freq_", s, ".csv"))
  w(read_named("gam_grids", pr$text), paste0("grid_predic_", s, ".csv"))
  w(read_named("gam_diffs", fq$text), paste0("ddata_freq_", s, ".csv"))
  w(read_named("gam_diffs", pr$text), paste0("ddata_predic_", s, ".csv"))
  w(bind_rows(smooth_rows(fq$text, "Frequency"), smooth_rows(pr$text, "Predictability")),
    paste0("gam_smooth_", s, ".csv"))
  ws <- if (cond == "indep") "wh" else paste0("wh_", s)
  w(read_named("gam_grids", fq$wh), paste0("grid_freq_", ws, ".csv"))
  w(read_named("gam_grids", pr$wh), paste0("grid_predic_", ws, ".csv"))
  w(read_named("gam_diffs", fq$wh), paste0("ddata_freq_", ws, ".csv"))
  w(read_named("gam_diffs", pr$wh), paste0("ddata_predic_", ws, ".csv"))
  w(bind_rows(smooth_rows(fq$wh, "Frequency"), smooth_rows(pr$wh, "Predictability")),
    paste0("gam_smooth_", ws, ".csv"))
}

# ── brms marginal surfaces (axes back-transformed in the writeup) ─────────────
message("Surfaces...")
surface <- function(nm) map_dfr(names(nm), function(n)
  read_csv(file.path(EXP, "surfaces", paste0(n, ".csv")), show_col_types = FALSE) %>%
    transmute(c_log_freq, c_log_predic, label = paste0(nm[[n]], " — final layer"),
              freq_mean, freq_sd, predic_mean, predic_sd, fit, q025, q975))
exp_tag <- c(indep = "exp1", subonly = "exp2", sub = "exp2_combined")
for (cond in names(TEXT_DIRS)) {
  e <- exp_tag[[cond]]
  w(surface(c(olmo_x = "OLMo") %>% setNames(paste0("olmo_", cond, "_joint_final"))),
    paste0("surface_", e, "_joint_olmo.csv"))
  w(surface(setNames(TEXT$label[-1], paste0(TEXT$key[-1], "_", cond, "_joint_final"))),
    paste0("surface_", e, "_joint_blm.csv"))
  wtag <- c(indep = "exp3", subonly = "exp3_subonly", sub = "exp3_combined")[[cond]]
  w(surface(setNames(WH$label, paste0("whisper_", WH$comp, "_", cond, "_joint_duration_final"))),
    paste0("surface_", wtag, "_joint_wh.csv"))
}

# ── Suppression diagnostic for every condition (final layer, joint-model rows)
message("Suppression table...")
supp_row <- function(d, label) {
  rf <- cor(d$logit, d$log_freq); rp <- cor(d$logit, d$log_predic); r12 <- cor(d$log_freq, d$log_predic)
  weak <- if (abs(rf) < abs(rp)) rf else rp; strong <- if (abs(rf) < abs(rp)) rp else rf
  tibble(Condition = label, r_freq = rf, r_predic = rp, r_12 = r12, threshold = weak / strong,
         result = if (r12 > weak / strong) "sign flip" else "stable")
}
supp <- bind_rows(
  map_dfr(names(TEXT_DIRS), function(cond) map_dfr(seq_len(nrow(TEXT)), function(i) {
    d <- text_slice(TEXT$stem[i], cond); supp_row(d %>% filter(layer == max(layer)),
                                                  paste(TEXT$label[i], SUFFIX[[cond]]))
  })),
  map_dfr(names(WH_DIRS), function(cond) map_dfr(seq_len(nrow(WH)), function(i) {
    d <- wh_slice(WH$comp[i], cond); supp_row(d %>% filter(layer == max(layer)),
                                              paste("Whisper", WH$comp[i], SUFFIX[[cond]]))
  })))
w(supp, "suppression.csv")

# ── Whisper single-predictor fitted lines (for the subword appendix figure) ───
# Population-level line (random intercepts excluded, duration at its mean of 0)
# with 95% intervals from the posterior draws, over the 1st-99th percentile of
# the predictor in each model's own final-layer data.
message("Whisper single-predictor lines...")
alone_lines <- function(cond) map_dfr(seq_len(nrow(WH)), function(i) {
  comp <- WH$comp[i]
  fin  <- wh_slice(comp, cond, need_predic = FALSE) %>% filter(layer == max(layer))
  map_dfr(c(freq = "log_freq", predic = "log_predic"), function(var) {
    pred <- if (var == "log_freq") "freq" else "predic"
    dr <- read_csv(file.path(EXP, "draws", sprintf("whisper_%s_%s_%s_alone_duration.csv.gz", comp, cond, pred)),
                   show_col_types = FALSE)
    xv <- fin[[var]][is.finite(fin[[var]])]
    xs <- seq(quantile(xv, 0.01), quantile(xv, 0.99), length.out = 60)
    fits <- outer(dr$b_Intercept, rep(1, length(xs))) + outer(dr[[paste0("b_", var)]], xs)
    tibble(panel = WH$label[i], predictor = if (pred == "freq") "Frequency" else "Predictability",
           x = xs, fit = colMeans(fits),
           q025 = apply(fits, 2, quantile, 0.025), q975 = apply(fits, 2, quantile, 0.975))
  })
})
w(alone_lines("subonly"), "alone_lines_wh_subonly.csv")
w(alone_lines("sub"),     "alone_lines_wh_combined.csv")

# ── Unchanged inputs ──────────────────────────────────────────────────────────
file.copy("paper/results/babylm_train_log.csv", file.path(OUT, "babylm_train_log.csv"), overwrite = TRUE)

message("Done: ", length(list.files(OUT)), " files in ", OUT, "/")
