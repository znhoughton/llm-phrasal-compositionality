# whisper_duration.R
#
# One shared, correct way to attach the duration of the "up" segment
# (up_end - up_start) to Whisper probe results. source() it from the
# Analyses/ directory; it defines attach_duration().
#
# Why this file exists: the earlier scripts each rebuilt duration from the
# UNFILTERED V+up rows of Data/whisper/dataset.csv (first 20 rows per type) and
# matched them to the results by row position. run_whisper_classifier.py takes
# its first 20 rows per type AFTER its data-quality filters, so whenever a
# filtered row fell inside a type's first 20, every later position received a
# different clip's duration (62% of the rows that got a duration, in 640 of
# 944 types, in the July 2026 run).
#
# attach_duration(df, comp_name, test_csv)
#   df        results for one component, as read from all_layers_results.csv,
#             with .pos = row_number() computed within (layer, verb_up) on the
#             file's own row order (every load_whisper_component() does this).
#   comp_name label used in messages only.
#   test_csv  the test.csv that run wrote next to its encoder/ and decoder/
#             folders: the exact rows it scored, after filtering, in order.
#
# Results written by the current run_whisper_classifier.py carry utt_id,
# up_start and up_end on every row; duration is then read directly from the
# row and test_csv is not used. Older results lack those columns, so each
# row is matched to test_csv by (verb_up, position). That match is exact as
# long as no row of the type failed extraction; types where the saved count
# differs from test_csv's are excluded, since the dropped row is unknown.

suppressPackageStartupMessages(library(dplyr))

# The test.csv a run wrote, given one of its component result files, e.g.
# "../Data/whisper/encoder/all_layers_results.csv" -> "../Data/whisper/test.csv".
whisper_test_csv <- function(results_csv) {
  file.path(dirname(dirname(results_csv)), "test.csv")
}

# The exact V+up test rows a run scored, in order, with .pos within verb_up:
# the correct source for anything that must be matched back to results by
# position (duration, the dedup key). Never rebuild these from dataset.csv.
whisper_test_items <- function(test_csv) {
  readr::read_csv(test_csv, show_col_types = FALSE) %>%
    group_by(verb_up) %>%
    mutate(.pos = row_number()) %>%
    ungroup()
}

attach_duration <- function(df, comp_name = "", test_csv) {
  if (all(c("utt_id", "up_start", "up_end") %in% names(df))) {
    message(sprintf("  [%s] duration read from each row's own up_start/up_end (%d rows).",
                    comp_name, nrow(df)))
    return(df %>% mutate(duration = up_end - up_start))
  }

  if (missing(test_csv) || !file.exists(test_csv))
    stop("attach_duration(): these results have no utt_id/up_start/up_end, so the ",
         "run's own test.csv is needed; not found: ",
         if (missing(test_csv)) "<not given>" else test_csv)

  used <- whisper_test_items(test_csv) %>%
    mutate(verb_up = as.character(verb_up), duration = up_end - up_start) %>%
    select(verb_up, .pos, duration)

  ref_layer <- min(df$layer)
  counts <- inner_join(
    used %>% count(verb_up, name = "n_used"),
    df %>% filter(layer == ref_layer) %>% mutate(verb_up = as.character(verb_up)) %>%
      count(verb_up, name = "n_saved"),
    by = "verb_up"
  )
  good_types <- counts %>% filter(n_used == n_saved) %>% pull(verb_up)
  if (nrow(counts) > length(good_types))
    message(sprintf("  [%s] %d/%d types had rows dropped during extraction; excluded from the duration analysis.",
                    comp_name, nrow(counts) - length(good_types), nrow(counts)))

  out <- df %>%
    mutate(.verb_up_chr = as.character(verb_up)) %>%
    left_join(used %>% filter(verb_up %in% good_types),
              by = c(".verb_up_chr" = "verb_up", ".pos" = ".pos")) %>%
    select(-.verb_up_chr)

  n_ref <- sum(out$layer == ref_layer)
  n_got <- sum(out$layer == ref_layer & !is.na(out$duration))
  message(sprintf("  [%s] duration matched from %s for %d/%d rows (%d/%d types).",
                  comp_name, test_csv, n_got, n_ref, length(good_types), nrow(counts)))
  out
}
