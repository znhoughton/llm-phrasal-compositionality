# llm-phrasal-compositionality

Code and data for *Phrasal Frequency and Predictability Shape the Representation of* Up *in Text and Speech Language Models*. Linear probes test whether language models show a hallmark of item-specific knowledge: the word *up* inside frequent, predictable V+*up* phrases (e.g. *pick up*, *set up*) is represented differently from *up* elsewhere.

> The paper's Quarto source, where every reported number is computed, is withheld while
> the work is under double-blind review. `paper/writeup.pdf` is the current version (anonymous build),
> revised for CoNLL 2027 and based on the December 2026 rerun described below.

A logistic regression probe is trained layer by layer on hidden states to recognize *up*, then applied to the *up* in V+*up* phrases. The probe's logit measures how similar that *up* is to the trained class: if frequent or predictable phrases carry item-specific knowledge, their *up* should look less like *up* elsewhere. We relate the logit to each phrase's corpus frequency and predictability across every layer of five models: OLMo-3 7B, three BabyLM OPT models, and Whisper-small.

Three probe conditions are trained for every model:

| Condition | Positive training class | Used in |
|---|---|---|
| `indep` (`Data_up`) | the preposition *up* | Experiment 1 (text), Experiment 3 (Whisper) |
| `subonly` (`Data_upsubword_only`) | *up* inside a larger word (*cup*, *update*), one instance per word type, types disjoint between train and validation | Experiment 2 (text), Whisper subword appendix |
| `sub` (`Data_upsubword`) | both of the above | computed by the pipeline, not reported |

The `subonly` probes are also scored on a held-out check set of prepositional *up*, which they never see in training.

---

## Repository layout

```
├── run_rerun.sh                      # the full pipeline: datasets -> probes -> models -> export
├── Analyses/
│   ├── create_dataset.py             # scan C4 -> candidate V+up and up-within-word sentences (pickles)
│   ├── get_olmo_corpus_stats.py      # Dolma v1.7 frequencies via infini-gram
│   ├── get_babylm_corpus_stats.py    # BabyLM corpus frequencies
│   ├── export_predic_lookup.py       # predictability lookup (Data/ftp_lookup.csv)
│   ├── create_train_val_test.py      # tokenizer-specific train/val/test CSVs for all three conditions
│   ├── tokenizer_utils.py            # loads tokenizers from tokenizer.json when transformers disagrees
│   ├── run_text_probes.py            # one extraction per model, probes for every condition and layer
│   ├── fit_paper_models.R            # every brms and GAM model the paper reports
│   ├── whisper_duration.R            # attaches the duration of the up segment to Whisper rows
│   ├── export_model_summaries.R      # fitted models -> small CSVs in results_v2/
│   ├── verify_verb_up.py             # reviewer check: three independent POS taggers on the test items
│   ├── tagger_check_v2/              # its output on the rerun's test sets + the 100-item hand-check
│   └── whisper/
│       ├── create_dataset.py                # scan GigaSpeech + Common Voice -> candidate metadata CSVs
│       ├── build_audio_dataset.py           # extract audio + WhisperX alignment (prepositional up, V+up)
│       ├── build_subword_audio_dataset.py   # same, for up inside a larger word
│       ├── validate_reconstruction.py       # QA: compare create_dataset.py's output to the real file
│       ├── run_whisper_classifier.py        # encoder + decoder probes, every layer
│       └── measure_up_recognition.py        # reviewer check: how often Whisper transcribes the up
├── Data/
│   ├── *.pkl, ftp_lookup.csv, up-audio-metadata*.csv   # corpus statistics and candidate metadata
│   ├── whisper/dataset*.csv          # aligned audio datasets (audio itself is gitignored)
│   ├── babylm_train_log.csv          # BabyLM training loss (appendix figure)
│   ├── v2/                           # probe outputs of the December 2026 rerun
│   └── olmo-3-7b/, babylm/, whisper*/   # probe outputs of the original (v1) run
├── results_v2/                       # model summaries exported by the rerun (posterior draws,
│                                     #   fixed effects, GAM grids, surfaces, per-layer probe metadata)
├── logs/rerun/                       # one log per rerun job
└── paper/
    ├── prepare_results_v2.R          # results_v2/ -> paper/results_v2/, the CSVs the paper reads
    ├── results_v2/                   # those CSVs
    ├── render-both.sh                # anonymous + camera-ready builds and the arXiv bundle
    ├── references.bib
    └── writeup.pdf
```

Everything else under `paper/` is generated (figures, the LaTeX Quarto emits) and is gitignored.

---

## Reproducing the results

### 1. One-time inputs

These are committed, so this step is only needed to rebuild them from scratch.

```bash
cd Analyses/
python create_dataset.py              # -> Data/corpus_results.pkl, Data/corpus_results_upwords.pkl
python get_olmo_corpus_stats.py       # -> Data/olmo_corpus_stats.pkl   (infini-gram API, needs internet)
python export_predic_lookup.py        # -> Data/ftp_lookup.csv
python get_babylm_corpus_stats.py     # -> Data/babylm_corpus_stats.pkl (downloads the BabyLM corpus)

cd whisper/
python create_dataset.py              # -> Data/up-audio-metadata.csv, Data/up-audio-metadata-subword.csv
python build_audio_dataset.py         # -> Data/whisper/dataset.csv + audio (ffmpeg, WhisperX)
python build_subword_audio_dataset.py --metadata ../../Data/up-audio-metadata-subword.csv
                                      # -> Data/whisper/dataset_subword.csv
```

`whisper/create_dataset.py` skips regenerating a metadata file that already exists (`--force-dataset1` / `--force-dataset2` to override). `build_subword_audio_dataset.py` uses character-level alignment to isolate the *up* portion of a larger word; see its docstring.

### 2. The rerun (GPU server)

```bash
bash run_rerun.sh --check-only   # preflight: packages, CUDA, CmdStan, disk, every input file
bash run_rerun.sh                # everything; each stage skips work whose outputs exist
```

Stages:

1. **Datasets.** `create_train_val_test.py` for the four text models.
2. **Probes.** `run_text_probes.py` for each text model, and `run_whisper_classifier.py` for each Whisper condition.
3. **Models.** `fit_paper_models.R` fits the brms and GAM models.
4. **Export.** `export_model_summaries.R` writes the small CSVs in `results_v2/`.

The fitted models (`model_cache/v2/`, about 400 MB each) stay on the server; only `results_v2/`, `Data/v2/` and `logs/rerun/` need copying back. The script's header lists its settings (concurrent GPU jobs, workers per stage). The run used one 80 GB H100 and 20 CPU cores.

### 3. The paper's tables and figures

```bash
Rscript paper/prepare_results_v2.R   # from the project root; needs only tidyverse + jsonlite
```

This turns `results_v2/` into `paper/results_v2/`, which is everything the Quarto source reads, so the tables and figures can be rebuilt without a GPU or the fitted models.

---

## Models

| Model | HuggingFace ID | Layers |
|---|---|---|
| OLMo-3 7B | `allenai/Olmo-3-1025-7B` | 32 |
| BabyLM OPT-125m | `znhoughton/opt-babylm-125m-20eps-seed964` | 12 |
| BabyLM OPT-350m | `znhoughton/opt-babylm-350m-20eps-seed964` | 24 |
| BabyLM OPT-1.3b | `znhoughton/opt-babylm-1.3b-20eps-seed964` | 24 |
| Whisper-small | `openai/whisper-small` | 12 enc + 12 dec |

---

## Predictors

Corpus statistics are matched to each model's training distribution:

| Model family | Frequency and predictability source |
|---|---|
| OLMo-3 7B | Dolma v1.7 (`olmo_corpus_stats.pkl`, `ftp_lookup.csv`) |
| BabyLM OPT-* | BabyLM corpus (`babylm_corpus_stats.pkl`) |
| Whisper-small | Dolma v1.7 (`olmo_corpus_stats.pkl`, `ftp_lookup.csv`) |

**Frequency** is log(count(V+up)). **Predictability** is the log-odds of *up* given the verb:

```
log-predictability = log( count(V+up) / (count(V) − count(V+up)) )
```

Only V+up types with a valid predictability value are analyzed, so both predictors use the same items.

---

## Dataset sizes (rerun)

**Text models.** Every probe has 1,000 positive and 1,000 negative examples in both training and validation. The `subonly` check set adds 1,000 prepositional *up* and 1,000 other tokens. Negatives are random alphabetic tokens from the same sentences that do not contain *up*.

| Model | Test sentences | V+up types | Types with valid predictability |
|---|---|---|---|
| OLMo-3 7B | 81,491 | 4,076 | 4,075 |
| BabyLM (all three) | 81,487 | 4,076 | 1,039 |

BabyLM has fewer types with a valid predictability value because its corpus (about 100M words) is much smaller than Dolma.

**Whisper.**

| | Encoder | Decoder |
|---|---|---|
| `indep` train / val positives | 1,000 / 1,000 | 1,000 / 1,000 |
| `subonly` train / val positives (up to 5 per word type) | 775 / 775 | 686 / 696 |
| `subonly` check set (prepositional *up* / other) | 1,000 / 1,000 | 1,000 / 1,000 |
| Test sentences | 21,370 | 21,369 |
| V+up test types | 1,460 | 1,460 |

`run_whisper_classifier.py` drops rows whose position cannot be resolved unambiguously:
- transcripts with more than one *up*;
- V+up rows where a word intervenes between the verb and *up*;
- rows whose sampled negative word occurs more than once.

See `drop_ambiguous_up_position_rows()`, `drop_nonadjacent_vup_rows()` and `drop_ambiguous_neg_word_rows()`.

---

## Test-item check

`Analyses/verify_verb_up.py` re-tags the word before *up* in every test item with three independent taggers (spaCy, NLTK, a BERT POS model). `Analyses/tagger_check_v2/` holds its output for the OLMo-3, BabyLM and Whisper test sets, plus `verification_sample_100_v2.csv`, a 100-item hand-check. The commands are in the script's docstring.

---

## Dependencies

```bash
pip install torch transformers tokenizers accelerate scikit-learn pandas numpy tqdm soundfile
pip install pyarrow datasets spacy
python -m spacy download en_core_web_sm
pip install whisperx            # audio dataset build only; ffmpeg must be on PATH
```

R: `tidyverse`, `brms` (with `cmdstanr` and CmdStan), `posterior`, `mgcv`, `jsonlite`, `future`, `furrr`. Building the paper also needs `patchwork` and `kableExtra`.
