# whisper_suppression_ladder.R
#
# Incremental check behind the Whisper suppression appendix: the frequency
# coefficient (standardized) as terms are added one at a time, from the
# zero-order fit to the full joint specification, for every Whisper condition
# (indep, combined, subonly) and component. Reads the final-layer probe
# slices from the server export (results_v2/); least-squares / lme4
# approximations of the brms fits, for diagnosing where a sign change enters.
#
# Run from the project root:  Rscript Analyses/whisper_suppression_ladder.R
suppressPackageStartupMessages({library(tidyverse); library(lme4)})
ftp <- read_csv("Data/ftp_lookup.csv", show_col_types=FALSE) %>% rename(predic=ftp)
z <- function(x) c(scale(x))
out <- list()
for (cond in c("whisper","whisper_subword","whisper_subword_only")) for (comp in c("encoder","decoder")) {
  d <- read_csv(sprintf("results_v2/probe_slices/%s__%s.csv.gz", cond, comp), show_col_types=FALSE) %>%
    filter(layer==max(layer)) %>% left_join(ftp, by="verb_up") %>%
    mutate(log_freq=log(frequency), log_predic=log(predic/(1-predic)), duration=up_end-up_start) %>%
    filter(!is.na(predic), is.finite(log_predic), !is.na(duration)) %>%
    mutate(y=z(logit), f=z(log_freq), p=z(log_predic), dur=z(duration))
  co <- function(m) { s <- summary(m)$coefficients; sprintf("%+.3f (t=%.1f)", s["f",1], s["f",3]) }
  out[[length(out)+1]] <- tibble(cond=sub("whisper_?","",cond), comp,
    `freq alone (lm)`        = co(lm(y ~ f, d)),
    `+ predic`               = co(lm(y ~ f + p, d)),
    `+ FxP`                  = co(lm(y ~ f * p, d)),
    `+ duration`             = co(lm(y ~ f * p + dur, d)),
    `+ (1|verb_up) = joint`  = co(lmer(y ~ f * p + dur + (1|verb_up), d, REML=FALSE)),
    `alone + dur + (1|v)`    = co(lmer(y ~ f + dur + (1|verb_up), d, REML=FALSE)))
}
print(bind_rows(out) %>% mutate(cond = case_when(cond == "" ~ "indep", cond == "subword" ~ "combined", TRUE ~ "subonly")) %>% as.data.frame(), right = FALSE)
