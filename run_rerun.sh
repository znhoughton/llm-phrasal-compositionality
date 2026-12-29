#!/usr/bin/env bash
# run_rerun.sh -- full rerun of every probe and every reported model
# ==================================================================
# Run from the repository root on the server (the one that has the Whisper
# audio in Data/whisper/audio/):
#
#   bash run_rerun.sh                 # everything
#   bash run_rerun.sh --check-only    # just the preflight checks
#
# Stages (each skips work whose outputs already exist, so rerunning resumes):
#   0  preflight  Python + R packages, CUDA, CmdStan, disk, every input file
#   1  datasets   create_train_val_test.py for the 4 text models (CPU, parallel)
#   2  probes     run_text_probes.py x 4 and run_whisper_classifier.py x 3
#                 conditions, sharing the GPU (at most GPU_JOBS at once)
#   3  models     Analyses/fit_paper_models.R (brms + GAM pools)
#   4  export     Analyses/export_model_summaries.R -> results_v2/ (small CSVs:
#                 posterior draws, tables, diagnostics, GAM grids, probe slices)
#
# Outputs: Data/v2/ (probe results), model_cache/v2/ (fitted models, ~400 MB
#          each, stay on the server), results_v2/ (COPY THIS BACK; tens of MB),
#          logs/rerun/ (one log per job). Published results are not touched.
#
# Settings (override on the command line, e.g. GPU_JOBS=3 bash run_rerun.sh):
PY="${PY:-python}"
RSCRIPT="${RSCRIPT:-Rscript}"
GPU_JOBS="${GPU_JOBS:-4}"          # concurrent GPU jobs (H100 80 GB: 4 is safe)
BUILD_JOBS="${BUILD_JOBS:-4}"      # concurrent dataset builds (spaCy, CPU)
CV_JOBS="${CV_JOBS:-4}"            # CV workers per text probe job
BRMS_WORKERS="${BRMS_WORKERS:-4}"  # brms fits at once, 4 chains each (16 cores)
GAM_WORKERS="${GAM_WORKERS:-4}"
MIN_FREE_GB="${MIN_FREE_GB:-80}"   # model downloads + outputs

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
OUT="Data/v2"
LOGS="logs/rerun"
mkdir -p "$OUT" "$LOGS"

declare -A TEXT_MODELS=(
  [olmo-3-7b]="allenai/Olmo-3-1025-7B"
  [babylm/opt-125m]="znhoughton/opt-babylm-125m-20eps-seed964"
  [babylm/opt-350m]="znhoughton/opt-babylm-350m-20eps-seed964"
  [babylm/opt-1.3b]="znhoughton/opt-babylm-1.3b-20eps-seed964"
)
declare -A CORPUS_STATS=(
  [olmo-3-7b]="Data/olmo_corpus_stats.pkl"
  [babylm/opt-125m]="Data/babylm_corpus_stats.pkl"
  [babylm/opt-350m]="Data/babylm_corpus_stats.pkl"
  [babylm/opt-1.3b]="Data/babylm_corpus_stats.pkl"
)
# Run the big model first so it is not the last job holding the GPU.
TEXT_ORDER=(olmo-3-7b babylm/opt-1.3b babylm/opt-350m babylm/opt-125m)

say()  { printf '\n[%s] %s\n' "$(date '+%F %T')" "$*"; }
fail() { printf '\nPREFLIGHT FAILED: %s\n' "$*" >&2; exit 1; }
slug() { echo "${1//\//_}"; }

# ---------------------------------------------------------------------------
# 0. PREFLIGHT -- everything the run needs, checked before any job starts
# ---------------------------------------------------------------------------
preflight() {
  say "Preflight checks"
  command -v "$PY" >/dev/null      || fail "Python not found ($PY); set PY=/path/to/python"
  command -v "$RSCRIPT" >/dev/null || fail "Rscript not found ($RSCRIPT); set RSCRIPT=/path/to/Rscript"

  "$PY" - <<'EOF' || fail "Python environment incomplete (see above)"
import importlib.util, sys
need =["torch", "transformers", "tokenizers", "sklearn", "pandas", "numpy",
        "spacy", "soundfile", "tqdm", "accelerate"]
missing = [m for m in need if importlib.util.find_spec(m) is None]
if missing:
    sys.exit("  missing Python packages: " + ", ".join(missing) +
             "\n  install with: pip install " + " ".join(
                 {"sklearn": "scikit-learn"}.get(m, m) for m in missing))
import torch, spacy
if not torch.cuda.is_available():
    sys.exit("  torch cannot see a CUDA GPU (CPU-only torch build?)")
spacy.load("en_core_web_sm")   # raises if the model is not installed
free, total = torch.cuda.mem_get_info()
print(f"  OK  Python {sys.version.split()[0]} | torch {torch.__version__} | "
      f"{torch.cuda.get_device_name(0)} {total/1e9:.0f} GB ({free/1e9:.0f} GB free)")
if total < 40e9:
    sys.exit("  GPU has under 40 GB; OLMo-3 7B (fp16) plus other jobs will not fit")
import transformers
sys.path.insert(0, "Analyses")
from tokenizer_utils import load_model_tokenizer, PROBE_SENTENCES, _raw_tokenizer
# Each text model's tokenizer must match its own tokenizer.json (transformers
# v5 silently drops the BabyLM tokenizers' lowercasing otherwise).
for name in ["allenai/Olmo-3-1025-7B", "znhoughton/opt-babylm-125m-20eps-seed964",
             "znhoughton/opt-babylm-350m-20eps-seed964", "znhoughton/opt-babylm-1.3b-20eps-seed964"]:
    load_model_tokenizer(name, log=lambda m: print("  note", m))
from transformers import WhisperTokenizerFast
wt, wraw = WhisperTokenizerFast.from_pretrained("openai/whisper-small"), _raw_tokenizer("openai/whisper-small")
if any(wt(s, add_special_tokens=False)["input_ids"] != wraw.encode(s, add_special_tokens=False).ids
       for s in PROBE_SENTENCES):
    sys.exit("  Whisper tokenizer disagrees with its tokenizer.json")
print(f"  OK  spaCy en_core_web_sm | transformers {transformers.__version__}: "
      "all 5 tokenizers match their tokenizer.json")
EOF

  "$RSCRIPT" -e '
    need <- c("tidyverse", "brms", "mgcv", "future", "furrr", "cmdstanr", "posterior", "jsonlite")
    miss <- need[!vapply(need, requireNamespace, logical(1), quietly = TRUE)]
    if (length(miss)) { cat("  missing R packages:", paste(miss, collapse = ", "), "\n"); quit(status = 1) }
    v <- tryCatch(as.character(cmdstanr::cmdstan_version()), error = function(e) NA)
    if (is.na(v)) { cat("  CmdStan not installed: run cmdstanr::install_cmdstan()\n"); quit(status = 1) }
    cat(sprintf("  OK  R %s | brms %s | CmdStan %s\n", getRversion(), packageVersion("brms"), v))
  ' || fail "R environment incomplete (see above)"

  local f
  for f in Data/corpus_results.pkl Data/corpus_results_upwords.pkl \
           Data/babylm_corpus_stats.pkl Data/olmo_corpus_stats.pkl Data/ftp_lookup.csv \
           Data/whisper/dataset.csv Data/whisper/dataset_subword.csv \
           Analyses/create_train_val_test.py Analyses/run_text_probes.py \
           Analyses/whisper/run_whisper_classifier.py Analyses/fit_paper_models.R \
           Analyses/export_model_summaries.R Analyses/whisper_duration.R; do
    [[ -s "$f" ]] || fail "missing input: $f"
  done
  # Whisper audio: paths in the dataset CSVs are relative to Analyses/whisper/.
  (cd Analyses/whisper && "$PY" - <<'EOF') || fail "Whisper audio clips missing (see above)"
import os, sys, pandas as pd
for csv in ["../../Data/whisper/dataset.csv", "../../Data/whisper/dataset_subword.csv"]:
    paths = pd.read_csv(csv, usecols=["audio_path"]).audio_path.drop_duplicates()
    sample = paths.sample(min(500, len(paths)), random_state=964)
    gone = [p for p in sample if not os.path.exists(p)]
    if gone:
        sys.exit(f"  {len(gone)}/{len(sample)} sampled clips from {csv} not found, e.g. {gone[0]}")
    print(f"  OK  {csv}: {len(sample)} sampled audio clips present")
EOF
  local free_gb
  free_gb=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
  (( free_gb >= MIN_FREE_GB )) || fail "only ${free_gb} GB free here; need ${MIN_FREE_GB} GB"
  echo "  OK  ${free_gb} GB free disk | $(nproc) cores | $(free -g | awk '/Mem:/{print $2}') GB RAM"
  say "Preflight passed"
}

# ---------------------------------------------------------------------------
# Job runner: run "$@" with a log; record success/failure for the summary
# ---------------------------------------------------------------------------
STATUS_FILE="$LOGS/status.tsv"
: > "$STATUS_FILE.tmp"
run_job() {   # run_job <name> <workdir> <command...>
  local name="$1" dir="$2"; shift 2
  local log="$ROOT/$LOGS/$name.log" start=$SECONDS
  echo "  start  $name  (log: $LOGS/$name.log)"
  if (cd "$dir" && "$@") > "$log" 2>&1; then
    echo -e "ok\t$name\t$(( (SECONDS - start) / 60 )) min\t$LOGS/$name.log" >> "$ROOT/$STATUS_FILE.tmp"
    echo "  done   $name  ($(( (SECONDS - start) / 60 )) min)"
  else
    echo -e "FAILED\t$name\t$(( (SECONDS - start) / 60 )) min\t$LOGS/$name.log" >> "$ROOT/$STATUS_FILE.tmp"
    echo "  FAILED $name  -- last lines of $LOGS/$name.log:"; tail -5 "$log" | sed 's/^/         /'
  fi
}
throttle() { while (( $(jobs -rp | wc -l) >= $1 )); do wait -n; done; }

# ---------------------------------------------------------------------------
# 1. DATASETS (text): one build per model, fixed builder, into Data/v2/<model>/
# ---------------------------------------------------------------------------
stage_datasets() {
  say "Stage 1: building text datasets"
  local m dest
  for m in "${TEXT_ORDER[@]}"; do
    dest="$OUT/$m"
    if [[ -s "$dest/Data_upsubword_only/standalone_check.csv" ]]; then
      echo "  skip   build_$(slug "$m") (exists)"; continue
    fi
    throttle "$BUILD_JOBS"
    run_job "build_$(slug "$m")" Analyses "$PY" create_train_val_test.py \
      --model "${TEXT_MODELS[$m]}" \
      --data-dir-up "../$dest/Data_up" \
      --data-dir-upsubword "../$dest/Data_upsubword" \
      --data-dir-upsubword-only "../$dest/Data_upsubword_only" \
      --vup-pkl ../Data/corpus_results.pkl \
      --upword-pkl ../Data/corpus_results_upwords.pkl \
      --corpus-stats-pkl "../${CORPUS_STATS[$m]}" &
  done
  wait
}

# ---------------------------------------------------------------------------
# 2. PROBES: text (all three conditions per job) and Whisper (one job per
#    condition), sharing the GPU
# ---------------------------------------------------------------------------
whisper_job() {   # whisper_job <condition> <out-subdir> [extra args]
  local cond="$1" sub="$2"; shift 2
  if [[ -s "$OUT/$sub/decoder/all_layers_results.csv" ]]; then
    echo "  skip   whisper_$cond (exists)"; return
  fi
  throttle "$GPU_JOBS"
  run_job "whisper_$cond" Analyses/whisper "$PY" run_whisper_classifier.py \
    --data-dir ../../Data/whisper --model openai/whisper-small --device cuda \
    --corpus-stats-pkl ../../Data/olmo_corpus_stats.pkl \
    --out-dir "../../$OUT/$sub" "$@" &
}

stage_probes() {
  say "Stage 2: probes on the GPU (up to $GPU_JOBS at once)"
  local m
  for m in "${TEXT_ORDER[@]}"; do
    if [[ -f "$OUT/$m/Data_up/DONE" && -f "$OUT/$m/Data_upsubword/DONE" && -f "$OUT/$m/Data_upsubword_only/DONE" ]]; then
      echo "  skip   probes_$(slug "$m") (DONE)"; continue
    fi
    if [[ ! -s "$OUT/$m/Data_upsubword_only/standalone_check.csv" ]]; then
      echo "  SKIP   probes_$(slug "$m"): its dataset build did not finish"
      echo -e "FAILED\tprobes_$(slug "$m")\t0 min\tdataset missing" >> "$STATUS_FILE.tmp"; continue
    fi
    throttle "$GPU_JOBS"
    run_job "probes_$(slug "$m")" Analyses "$PY" run_text_probes.py \
      --model "${TEXT_MODELS[$m]}" --data-root "../$OUT/$m" --cv-jobs "$CV_JOBS" &
  done
  whisper_job indep   whisper
  whisper_job sub     whisper_subword      --subword-dataset ../../Data/whisper/dataset_subword.csv
  whisper_job subonly whisper_subword_only --subword-dataset ../../Data/whisper/dataset_subword.csv --subword-only
  wait
}

# ---------------------------------------------------------------------------
# 3. MODELS: every reported brms + GAM model, all three conditions
# ---------------------------------------------------------------------------
stage_models() {
  say "Stage 3: fitting models ($BRMS_WORKERS brms x 4 chains, $GAM_WORKERS GAM workers)"
  if [[ -f model_cache/v2/DONE ]]; then echo "  skip   models (DONE)"; return; fi
  if grep -q "^FAILED" "$STATUS_FILE.tmp"; then
    echo "  SKIP   models: an earlier job failed, so some inputs are missing"; return
  fi
  run_job models Analyses env DATA_ROOT="../$OUT" CACHE_DIR=../model_cache/v2 \
    BRMS_WORKERS="$BRMS_WORKERS" GAM_WORKERS="$GAM_WORKERS" "$RSCRIPT" fit_paper_models.R
}

# ---------------------------------------------------------------------------
# 4. EXPORT: small files to copy back (the .rds models stay here)
# ---------------------------------------------------------------------------
stage_export() {
  say "Stage 4: exporting model summaries to results_v2/"
  if [[ -f results_v2/DONE ]]; then echo "  skip   export (DONE)"; return; fi
  if [[ ! -f model_cache/v2/DONE ]]; then
    echo "  SKIP   export: model fitting did not finish"
    echo -e "FAILED\texport\t0 min\tmodels missing" >> "$STATUS_FILE.tmp"; return
  fi
  run_job export Analyses env DATA_ROOT="../$OUT" CACHE_DIR=../model_cache/v2 \
    EXPORT_DIR=../results_v2 "$RSCRIPT" export_model_summaries.R
}

# ---------------------------------------------------------------------------
preflight
[[ "${1:-}" == "--check-only" ]] && exit 0
T0=$SECONDS
stage_datasets
stage_probes
stage_models
stage_export
mv "$STATUS_FILE.tmp" "$STATUS_FILE"

say "Summary ($(( (SECONDS - T0) / 60 )) min total)"
if command -v column >/dev/null 2>&1; then
  column -t -s $'\t' "$STATUS_FILE"
else
  awk -F'\t' '{ printf "%-8s %-26s %-9s %s\n", $1, $2, $3, $4 }' "$STATUS_FILE"
fi
if grep -q "^FAILED" "$STATUS_FILE"; then
  echo; echo "Some jobs failed; fix them and rerun this script (finished work is skipped)."
  exit 1
fi
echo; echo "All done. Copy back: results_v2/ and logs/rerun/ (models stay in model_cache/v2/)."
