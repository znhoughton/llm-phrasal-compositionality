"""
Build Datasets
==============
Run this once before either analysis script. Produces train.csv, val.csv,
and test.csv in two output directories:

  Data_upsubword/   -- full dataset:
                        label=1: standalone "up" tokens (1000)
                                 + one token per unique up-within-word type (1000)
                                   (e.g. exactly one occurrence of "setup",
                                    one of "update", etc.)
                        label=0: random purely alphabetic token (no numbers,
                                 punctuation, or special characters) from
                                 standalone "up" sentences (1000)
                                 + same from up-within-word sentences (1000);
                                 tokens containing "up" as a substring are
                                 excluded from negatives

  Data_up/          -- subset of Data_upsubword, dropping up_within_word rows:
                        label=1: standalone "up" tokens only (1000)
                        label=0: random purely alphabetic token from
                                 standalone "up" sentences (1000)

  Data_upsubword_only/ -- subset of Data_upsubword, dropping standalone rows:
                        label=1: up-within-word tokens only (1000 types)
                        label=0: random token from up-within-word sentences (1000)
                        plus standalone_check.csv: the held-out VALIDATION
                        standalone "up" rows and their negatives, which the
                        classifier never trains on. Scored per layer to show
                        the subword-only probe still recognizes prepositional
                        "up" as "up".

All directories share the same sentences and token_position values for all
overlapping examples, so results are directly comparable across the analysis
scripts.

Token positions are resolved from character offsets: each positive is placed
on the token that covers its own target ("up", or the "up" inside the target
up-word), never on another "up"-containing token elsewhere in the sentence.
Rows whose target has no token cleanly containing "up" (e.g. "sin|u|pl|asty",
or "up," fused into one token) are dropped, and further candidates are drawn
until N_TRAIN + N_VAL rows resolve.

Columns in train.csv and val.csv:
    word            -- decoded target token:
                        "up"         -> standalone particle (label=1)
                        e.g. "cup"   -> token containing "up" subword (label=1)
                        e.g. "the"   -> random other token (label=0)
    sentence        -- source sentence
    label           -- 1 = "up" subword, 0 = other token
    source          -- "standalone_up" | "up_within_word" |
                       "other_token_from_up" | "other_token_from_upword"
    token_position  -- BPE token index in the truncated sequence

Columns in test.csv (identical in both directories):
    verb_up         -- V+up type (e.g. "pick up")
    frequency       -- corpus frequency of that type
    word            -- always "up"
    sentence        -- source sentence
    token_position  -- BPE token index of the "up" token

Usage:
    python build_datasets.py

Expects:
    corpus_results.pkl         (from create_datasets.py)
    corpus_results_upwords.pkl (from create_datasets.py)
"""

import argparse
import os
import pickle
import logging
import random
import re
import sys

import numpy as np
import pandas as pd
import spacy
from transformers import AutoTokenizer

# ---------------------------------------------------------------------------
# CONFIG (defaults; all overridable via CLI — see --help)
# ---------------------------------------------------------------------------
BATCH_SIZE      = 350
RANDOM_SEED     = 964
MAX_SEQ_LEN     = 128
N_TRAIN         = 1000
N_VAL           = 1000
N_TEST_PER_TYPE = 20

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build train/val/test CSVs from corpus pickle files."
    )
    parser.add_argument(
        "--model",
        default="allenai/Olmo-3-1025-7B",
        help="HuggingFace model ID (used to load the tokenizer). "
             "Default: allenai/Olmo-3-1025-7B",
    )
    parser.add_argument(
        "--data-dir-up",
        default="../Data/olmo-3-7b/Data_up",
        help="Output directory for the standalone-up dataset. "
             "Default: ../Data/olmo-3-7b/Data_up",
    )
    parser.add_argument(
        "--data-dir-upsubword",
        default="../Data/olmo-3-7b/Data_upsubword",
        help="Output directory for the up-subword dataset. "
             "Default: ../Data/olmo-3-7b/Data_upsubword",
    )
    parser.add_argument(
        "--data-dir-upsubword-only",
        default="../Data/olmo-3-7b/Data_upsubword_only",
        help="Output directory for the subword-only dataset (up-within-word "
             "positives only, plus standalone_check.csv). "
             "Default: ../Data/olmo-3-7b/Data_upsubword_only",
    )
    parser.add_argument(
        "--vup-pkl",
        default="../Data/corpus_results.pkl",
        help="Path to corpus_results.pkl (produced by create_dataset.py). "
             "Default: ../Data/corpus_results.pkl",
    )
    parser.add_argument(
        "--upword-pkl",
        default="../Data/corpus_results_upwords.pkl",
        help="Path to corpus_results_upwords.pkl (produced by create_dataset.py). "
             "Default: ../Data/corpus_results_upwords.pkl",
    )
    parser.add_argument(
        "--corpus-stats-pkl",
        default=None,
        help="Path to corpus stats pkl produced by get_babylm_corpus_stats.py or "
             "get_olmo_corpus_stats.py. Contains (vup_freq, verb_freq, predic). "
             "If provided, a 'predic' column (P(up|V)) is added to test.csv. "
             "Default: None (predic column omitted)",
    )
    return parser.parse_args()


args = parse_args()
MODEL_NAME         = args.model
DATA_DIR_UP        = args.data_dir_up
DATA_DIR_UPSUBWORD = args.data_dir_upsubword
DATA_DIR_SUBONLY   = args.data_dir_upsubword_only
VUP_PKL_PATH       = args.vup_pkl
UPWORD_PKL_PATH    = args.upword_pkl
CORPUS_STATS_PKL   = args.corpus_stats_pkl

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

os.makedirs(DATA_DIR_UPSUBWORD, exist_ok=True)
os.makedirs(DATA_DIR_UP,        exist_ok=True)
os.makedirs(DATA_DIR_SUBONLY,   exist_ok=True)


# ---------------------------------------------------------------------------
# PARTICLE FILTER
# ---------------------------------------------------------------------------

def filter_particle_up_sentences(sentences):
    """Return only sentences where the last 'up' token is a preposition (dep_ == 'prep').

    Positive filter: keeps only unambiguous prepositional uses (e.g. 'up the
    stairs'), excluding particles (dep_ == 'prt'), adverbs, and ambiguous cases.
    """
    log.info("Loading spaCy dependency parser for particle filter ...")
    nlp = spacy.load("en_core_web_sm")
    keep = []
    docs = nlp.pipe((s[:500] for s in sentences), batch_size=256)
    for sent, doc in zip(sentences, docs):
        last_up = None
        for token in doc:
            if token.text.lower() == "up":
                last_up = token
        if last_up is not None and last_up.dep_ == "prep":
            keep.append(sent)
    log.info("Particle filter: kept %d / %d sentences", len(keep), len(sentences))
    return keep


# ---------------------------------------------------------------------------
# LOAD CORPUS
# ---------------------------------------------------------------------------

def load_corpus():
    log.info("Loading V+up corpus from %s ...", VUP_PKL_PATH)
    with open(VUP_PKL_PATH, "rb") as f:
        vup_sentences, vup_freq, up_sentences, up_freq = pickle.load(f)

    log.info("Loading up-word corpus from %s ...", UPWORD_PKL_PATH)
    with open(UPWORD_PKL_PATH, "rb") as f:
        upword_sentences, upword_freq, _, _ = pickle.load(f)

    log.info(
        "V+up types: %d | standalone 'up' sentences: %d | up-word types: %d",
        len(vup_sentences), len(up_sentences), len(upword_sentences),
    )
    up_sentences = filter_particle_up_sentences(up_sentences)
    if len(up_sentences) < N_TRAIN + N_VAL:
        log.error(
            "Not enough prepositional 'up' sentences after filtering: "
            "need %d (N_TRAIN=%d + N_VAL=%d), got %d. "
            "Consider lowering N_TRAIN/N_VAL or relaxing the filter.",
            N_TRAIN + N_VAL, N_TRAIN, N_VAL, len(up_sentences),
        )
        sys.exit(1)

    # One sentence per unique up-within-word type (e.g. at most one "setup").
    # Sentence is chosen deterministically; pairs are shuffled with a fixed seed.
    rng_dedup = random.Random(RANDOM_SEED)
    all_upword_pairs = [
        (word, rng_dedup.choice(sents))
        for word, sents in upword_sentences.items()
    ]
    rng_dedup.shuffle(all_upword_pairs)
    log.info(
        "Unique up-word types: %d (one sentence each)", len(all_upword_pairs)
    )
    assert len(all_upword_pairs) >= N_TRAIN + N_VAL, (
        f"Need at least {N_TRAIN + N_VAL} unique up-word types, "
        f"got {len(all_upword_pairs)}. Consider reducing N_TRAIN / N_VAL."
    )

    return vup_sentences, vup_freq, up_sentences, all_upword_pairs


# ---------------------------------------------------------------------------
# LOAD TOKENIZER
# ---------------------------------------------------------------------------

def load_tokenizer():
    log.info("Loading tokenizer: %s", MODEL_NAME)
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    except Exception:
        log.warning("Fast tokenizer failed, falling back to use_fast=False")
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME, use_fast=False, trust_remote_code=True
        )
    if not tokenizer.is_fast:
        sys.exit("A fast tokenizer is required (positions are resolved from "
                 "character offsets, which slow tokenizers do not provide).")
    # Token positions are indices into the unpadded sequence; right padding
    # keeps them valid when the classifier scripts batch with padding=True.
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


# ---------------------------------------------------------------------------
# TOKEN-POSITION RESOLUTION
# ---------------------------------------------------------------------------

def _decode(tokenizer, token_id):
    return tokenizer.decode([token_id]).strip().lower()


def _encode_with_offsets(tokenizer, sentence):
    """
    Tokenize one sentence exactly as the classifier scripts do (same special
    tokens, same truncation; padding is on the right, so batching there does
    not shift indices), returning token ids and per-token character offsets.
    """
    enc = tokenizer(
        sentence, truncation=True, max_length=MAX_SEQ_LEN,
        return_offsets_mapping=True,
    )
    return enc["input_ids"], enc["offset_mapping"]


def _token_covering(ids, offsets, start, end, tokenizer, must_equal=None):
    """
    Index of the first non-special token whose character span fully covers
    [start, end). If must_equal is given, the decoded token (stripped,
    lowercased) must equal it; otherwise it must contain "up". None if no
    token qualifies (e.g. "up" split across two tokens, or fused with
    punctuation into one token, or truncated away).
    """
    special = set(tokenizer.all_special_ids)
    for k, (a, b) in enumerate(offsets):
        if ids[k] in special or a == b:
            continue
        if a <= start and b >= end:
            piece = _decode(tokenizer, ids[k])
            if must_equal is not None:
                return k if piece == must_equal else None
            return k if "up" in piece else None
    return None


# A whole-word "up": no letter on either side. Matches the same occurrences as
# spaCy tokens whose text is "up" (spaCy splits "up," and "build-up" around it).
_WHOLE_UP_RE = re.compile(r"(?<![A-Za-z])up(?![A-Za-z])", re.IGNORECASE)


def resolve_up_standalone_positions(sentences, tokenizer, n_needed):
    """
    Position of the standalone "up" that filter_particle_up_sentences()
    judged to be a preposition: the LAST whole-word "up" in sent[:500] (the
    same text the spaCy filter parsed). The token covering it must decode to
    exactly "up". Sentences are consumed in order until n_needed resolve.
    """
    results, n_dropped = [], 0
    for sent in sentences:
        if len(results) >= n_needed:
            break
        matches = list(_WHOLE_UP_RE.finditer(sent[:500]))
        pos = None
        if matches:
            start, end = matches[-1].span()
            ids, offs = _encode_with_offsets(tokenizer, sent)
            pos = _token_covering(ids, offs, start, end, tokenizer, must_equal="up")
        if pos is None:
            n_dropped += 1
        else:
            results.append((sent, pos, "up"))
    log.info("  Standalone 'up' resolution: %d resolved, %d dropped "
             "(no token that is exactly 'up' at the parsed occurrence)",
             len(results), n_dropped)
    return results


def resolve_upword_positions(upword_pairs, tokenizer, n_needed):
    """
    Position of the "up"-containing token inside each pair's OWN target word
    (e.g. the "up" piece of "update"), located by character offsets. Searches
    the word's whole-word occurrences from last to first, and within each
    occurrence every "up" substring, taking the first that a single token
    fully covers. Pairs with none (e.g. "sin|u|pl|asty") are dropped. Pairs
    are consumed in order until n_needed resolve.
    """
    results, n_dropped = [], 0
    for word, sent in upword_pairs:
        if len(results) >= n_needed:
            break
        word_re = re.compile(
            r"(?<![A-Za-z])" + re.escape(str(word)) + r"(?![A-Za-z])", re.IGNORECASE
        )
        occurrences = [m.span() for m in word_re.finditer(sent)]
        pos = None
        if occurrences:
            ids, offs = _encode_with_offsets(tokenizer, sent)
            for w_start, w_end in reversed(occurrences):
                text_l = sent[w_start:w_end].lower()
                for m in re.finditer("up", text_l):
                    pos = _token_covering(
                        ids, offs, w_start + m.start(), w_start + m.end(), tokenizer
                    )
                    if pos is not None:
                        break
                if pos is not None:
                    break
        if pos is None:
            n_dropped += 1
        else:
            results.append((sent, pos, word))
    log.info("  Up-word resolution: %d resolved, %d dropped (no single token "
             "covering the target word's 'up')", len(results), n_dropped)
    return results


def resolve_other_token_positions(sentences, tokenizer, rng, exclude_subword_up=False):
    """
    For each sentence, randomly select a non-'up', non-special token position.
    Processed in BATCH_SIZE chunks.

    Negatives are restricted to tokens whose decoded string consists entirely
    of alphabetic characters (token.isalpha() is True), excluding punctuation,
    numbers, and mixed alphanumeric tokens. Note that this criterion does not
    distinguish whole-word tokens from subword continuations (e.g. "ing" from
    "housing" would pass); it ensures only that the token contains no
    non-alphabetic characters.

    If exclude_subword_up=True, also excludes any token containing 'up' as a
    substring -- used when drawing negatives from upword sentences so the
    target up-subword token (e.g. "cup") is not accidentally selected.
    """
    results = []
    for batch_start in range(0, len(sentences), BATCH_SIZE):
        batch   = sentences[batch_start : batch_start + BATCH_SIZE]
        encoded = tokenizer(
            batch, return_tensors="pt", padding=True,
            truncation=True, max_length=MAX_SEQ_LEN,
        )
        for i, (ids, mask) in enumerate(zip(encoded["input_ids"], encoded["attention_mask"])):
            actual_len     = mask.sum().item()
            ids_list       = ids[:actual_len].tolist()
            tokens_decoded = [_decode(tokenizer, tid) for tid in ids_list]

            # Find the last exact "up" position to exclude
            up_pos = None
            for k in range(len(tokens_decoded) - 1, -1, -1):
                if tokens_decoded[k] == "up":
                    up_pos = k
                    break

            non_up_positions = [
                j for j in range(actual_len)
                if tokens_decoded[j] not in ("", "up")
                and ids_list[j] not in tokenizer.all_special_ids
                and j != up_pos
                and tokens_decoded[j].isalpha()
                and (not exclude_subword_up or "up" not in tokens_decoded[j])
            ]
            if non_up_positions:
                chosen_pos  = rng.choice(non_up_positions)
                chosen_word = tokenizer.decode([ids_list[chosen_pos]]).strip()
                if chosen_word:
                    results.append((batch[i], chosen_pos, chosen_word))
    return results


def resolve_vup_positions(vup_sentences_filtered, tokenizer):
    """
    Find the BPE position of the 'up' token belonging to each V+up test
    sentence's OWN type (e.g. "set up"), not just the last "up" in the
    sentence. A sentence can contain more than one "up" -- e.g. a target
    "set up" occurrence plus a later, unrelated "setting up" or a
    prepositional "up" elsewhere -- in which case blindly taking the last
    one can silently extract the wrong occurrence's embedding. Instead, for
    each candidate "up" token, decode the sentence prefix up through that
    token and require it to literally end with "<verb> up" (case-insensitive)
    before accepting the position; this is robust to the verb splitting
    across multiple BPE pieces, since it matches on decoded text rather than
    single-token identity. Sentences with no such verified position are
    dropped rather than guessed at.
    """
    vup_positions = {}
    n_checked = 0
    n_dropped = 0
    n_short   = 0
    for vup_type, sents in vup_sentences_filtered.items():
        verb = vup_type.rsplit(" ", 1)[0].strip().lower()
        # "<verb> up" at the end of the decoded prefix, with no letter before
        # the verb (so "set up" does not accept "reset up").
        target_re = re.compile(r"(?<![a-z])" + re.escape(f"{verb} up") + r"$")
        type_results = []
        # Keep drawing sentences (in their stored order) until N_TEST_PER_TYPE
        # verify, so unverifiable sentences no longer shrink a type.
        for sent in sents:
            if len(type_results) >= N_TEST_PER_TYPE:
                break
            n_checked += 1
            ids_list = tokenizer(sent, truncation=True, max_length=MAX_SEQ_LEN)["input_ids"]
            pos = None
            for k in range(len(ids_list) - 1, -1, -1):
                if _decode(tokenizer, ids_list[k]) != "up":
                    continue
                prefix = tokenizer.decode(ids_list[:k + 1]).lower().rstrip()
                if target_re.search(prefix):
                    pos = k
                    break
            if pos is not None:
                type_results.append((sent, pos, "up"))
            else:
                n_dropped += 1
        if len(type_results) < N_TEST_PER_TYPE:
            n_short += 1
        if type_results:
            vup_positions[vup_type] = type_results
    log.info("  %d types have fewer than %d verified sentences", n_short, N_TEST_PER_TYPE)
    log.info(
        "  V+up position resolution: dropped %d/%d sentences with no "
        "verified <verb> up match", n_dropped, n_checked,
    )
    return vup_positions


# ---------------------------------------------------------------------------
# BUILD & SAVE
# ---------------------------------------------------------------------------

def build_and_save(vup_sentences, vup_freq, up_sentences, all_upword_pairs, tokenizer):
    log.info("=" * 60)
    log.info("RESOLVING TOKEN POSITIONS")
    log.info("=" * 60)

    # --- Positive A: standalone "up" ---
    # Candidates are consumed in order until N_TRAIN + N_VAL resolve, so drops
    # no longer come out of the validation set.
    log.info("  Standalone 'up' ...")
    up_resolved           = resolve_up_standalone_positions(up_sentences, tokenizer, N_TRAIN + N_VAL)
    up_train_resolved     = up_resolved[:N_TRAIN]
    up_val_resolved       = up_resolved[N_TRAIN : N_TRAIN + N_VAL]
    log.info("    Train: %d | Val: %d", len(up_train_resolved), len(up_val_resolved))

    # --- Positive B: up-within-word (one sentence per type, so train and val
    # never share a type) ---
    log.info("  Up-within-word ...")
    upword_resolved       = resolve_upword_positions(all_upword_pairs, tokenizer, N_TRAIN + N_VAL)
    upword_train_resolved = upword_resolved[:N_TRAIN]
    upword_val_resolved   = upword_resolved[N_TRAIN : N_TRAIN + N_VAL]
    log.info("    Train: %d | Val: %d", len(upword_train_resolved), len(upword_val_resolved))

    for name, resolved in [("standalone 'up'", up_resolved), ("up-within-word", upword_resolved)]:
        if len(resolved) < N_TRAIN + N_VAL:
            log.warning("  Only %d %s positives resolved (wanted %d); validation is short.",
                        len(resolved), name, N_TRAIN + N_VAL)

    # --- Negatives: one random other token from each POSITIVE's own sentence,
    # resolved separately for train and val so a validation negative never
    # comes from a training sentence. exclude_subword_up=True keeps every
    # "up"-containing token (e.g. "support", "cup") out of the negatives. ---
    rng = np.random.default_rng(RANDOM_SEED)
    sents_of = lambda resolved: [sent for sent, _, _ in resolved]
    log.info("  Other tokens (from standalone 'up' sentences) ...")
    neg_up_train_resolved = resolve_other_token_positions(
        sents_of(up_train_resolved), tokenizer, rng, exclude_subword_up=True)
    neg_up_val_resolved   = resolve_other_token_positions(
        sents_of(up_val_resolved), tokenizer, rng, exclude_subword_up=True)
    log.info("    Train: %d | Val: %d", len(neg_up_train_resolved), len(neg_up_val_resolved))

    log.info("  Other tokens (from up-within-word sentences) ...")
    neg_upword_train_resolved = resolve_other_token_positions(
        sents_of(upword_train_resolved), tokenizer, rng, exclude_subword_up=True)
    neg_upword_val_resolved   = resolve_other_token_positions(
        sents_of(upword_val_resolved), tokenizer, rng, exclude_subword_up=True)
    log.info("    Train: %d | Val: %d", len(neg_upword_train_resolved), len(neg_upword_val_resolved))

    log.info(
        "  Class balance -- Train pos: %d | Train neg: %d | Val pos: %d | Val neg: %d",
        len(up_train_resolved) + len(upword_train_resolved),
        len(neg_up_train_resolved) + len(neg_upword_train_resolved),
        len(up_val_resolved) + len(upword_val_resolved),
        len(neg_up_val_resolved) + len(neg_upword_val_resolved),
    )

    # --- Test set ---
    log.info("  V+up test set ...")
    excluded = [vt for vt, sents in vup_sentences.items() if len(sents) < N_TEST_PER_TYPE]
    vup_sentences_filtered = {
        vt: sents for vt, sents in vup_sentences.items() if len(sents) >= N_TEST_PER_TYPE
    }
    log.info(
        "    %d types included, %d excluded (< %d sentences)",
        len(vup_sentences_filtered), len(excluded), N_TEST_PER_TYPE,
    )
    vup_positions = resolve_vup_positions(vup_sentences_filtered, tokenizer)

    # --- Assemble DataFrames ---
    def make_rows(resolved, label, source):
        return [
            {"word": word, "sentence": sent, "label": label,
             "source": source, "token_position": pos}
            for sent, pos, word in resolved
        ]

    train_full = pd.DataFrame(
        make_rows(up_train_resolved,          label=1, source="standalone_up")           +
        make_rows(upword_train_resolved,      label=1, source="up_within_word")           +
        make_rows(neg_up_train_resolved,      label=0, source="other_token_from_up")      +
        make_rows(neg_upword_train_resolved,  label=0, source="other_token_from_upword")
    )
    val_full = pd.DataFrame(
        make_rows(up_val_resolved,            label=1, source="standalone_up")           +
        make_rows(upword_val_resolved,        label=1, source="up_within_word")           +
        make_rows(neg_up_val_resolved,        label=0, source="other_token_from_up")      +
        make_rows(neg_upword_val_resolved,    label=0, source="other_token_from_upword")
    )

    # Load predictability values if corpus stats pkl was provided
    predic = {}
    corpus_vup_freq = {}
    if CORPUS_STATS_PKL is not None:
        log.info("Loading corpus stats from %s ...", CORPUS_STATS_PKL)
        with open(CORPUS_STATS_PKL, "rb") as f:
            corpus_vup_freq, _, predic = pickle.load(f)
        log.info("  Corpus frequencies: %d types | Predictability: %d types",
                 len(corpus_vup_freq), len(predic))

    test_rows = []
    for vup_type, type_records in vup_positions.items():
        predic_val = predic.get(vup_type, float("nan")) if predic else float("nan")
        for sent, pos, word in type_records:
            row = {
                "verb_up":        vup_type,
                "frequency":      corpus_vup_freq.get(vup_type, vup_freq[vup_type]),
                "word":           word,
                "sentence":       sent,
                "token_position": pos,
            }
            if CORPUS_STATS_PKL is not None:
                row["predic"] = predic_val
            test_rows.append(row)
    test_df = pd.DataFrame(test_rows).sort_values(
        ["frequency", "verb_up"], ascending=[False, True]
    ).reset_index(drop=True)

    # --- Save Data_upsubword (full: standalone + upword + both negatives) ---
    log.info("=" * 60)
    log.info("SAVING Data_upsubword")
    log.info("=" * 60)
    train_full.to_csv(os.path.join(DATA_DIR_UPSUBWORD, "train.csv"), index=False)
    val_full.to_csv(  os.path.join(DATA_DIR_UPSUBWORD, "val.csv"),   index=False)
    test_df.to_csv(   os.path.join(DATA_DIR_UPSUBWORD, "test.csv"),  index=False)
    log.info("  train.csv: %d rows (label=1: %d, label=0: %d)",
             len(train_full), (train_full.label==1).sum(), (train_full.label==0).sum())
    log.info("  val.csv:   %d rows (label=1: %d, label=0: %d)",
             len(val_full), (val_full.label==1).sum(), (val_full.label==0).sum())
    log.info("  test.csv:  %d rows, %d V+up types", len(test_df), test_df["verb_up"].nunique())

    # --- Save Data_up (standalone + other_token_from_up only) ---
    log.info("=" * 60)
    log.info("SAVING Data_up")
    log.info("=" * 60)
    keep     = {"standalone_up", "other_token_from_up"}
    train_up = train_full[train_full["source"].isin(keep)].reset_index(drop=True)
    val_up   = val_full[val_full["source"].isin(keep)].reset_index(drop=True)
    train_up.to_csv(os.path.join(DATA_DIR_UP, "train.csv"), index=False)
    val_up.to_csv(  os.path.join(DATA_DIR_UP, "val.csv"),   index=False)
    test_df.to_csv( os.path.join(DATA_DIR_UP, "test.csv"),  index=False)
    log.info("  train.csv: %d rows (label=1: %d, label=0: %d)",
             len(train_up), (train_up.label==1).sum(), (train_up.label==0).sum())
    log.info("  val.csv:   %d rows (label=1: %d, label=0: %d)",
             len(val_up), (val_up.label==1).sum(), (val_up.label==0).sum())
    log.info("  test.csv:  %d rows, %d V+up types (copied)", len(test_df), test_df["verb_up"].nunique())

    # --- Save Data_upsubword_only (up-within-word + its negatives only) ---
    # standalone_check.csv holds the VALIDATION standalone rows and their
    # negatives, never trained on, for the per-layer recognition check.
    log.info("=" * 60)
    log.info("SAVING Data_upsubword_only")
    log.info("=" * 60)
    keep_sub   = {"up_within_word", "other_token_from_upword"}
    keep_check = {"standalone_up", "other_token_from_up"}
    train_sub  = train_full[train_full["source"].isin(keep_sub)].reset_index(drop=True)
    val_sub    = val_full[val_full["source"].isin(keep_sub)].reset_index(drop=True)
    check_df   = val_full[val_full["source"].isin(keep_check)].reset_index(drop=True)
    train_sub.to_csv(os.path.join(DATA_DIR_SUBONLY, "train.csv"), index=False)
    val_sub.to_csv(  os.path.join(DATA_DIR_SUBONLY, "val.csv"),   index=False)
    test_df.to_csv(  os.path.join(DATA_DIR_SUBONLY, "test.csv"),  index=False)
    check_df.to_csv( os.path.join(DATA_DIR_SUBONLY, "standalone_check.csv"), index=False)
    log.info("  train.csv: %d rows (label=1: %d, label=0: %d)",
             len(train_sub), (train_sub.label==1).sum(), (train_sub.label==0).sum())
    log.info("  val.csv:   %d rows (label=1: %d, label=0: %d)",
             len(val_sub), (val_sub.label==1).sum(), (val_sub.label==0).sum())
    log.info("  standalone_check.csv: %d rows (label=1: %d, label=0: %d)",
             len(check_df), (check_df.label==1).sum(), (check_df.label==0).sum())

    log.info("=" * 60)
    log.info("Done.")
    log.info("=" * 60)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    vup_sentences, vup_freq, up_sentences, all_upword_pairs = load_corpus()
    tokenizer = load_tokenizer()
    build_and_save(vup_sentences, vup_freq, up_sentences, all_upword_pairs, tokenizer)
    if CORPUS_STATS_PKL is None:
        log.warning(
            "No --corpus-stats-pkl provided. The 'predic' column will be absent from test.csv. "
            "Run get_olmo_corpus_stats.py or get_babylm_corpus_stats.py first, "
            "then re-run with --corpus-stats-pkl."
        )


if __name__ == "__main__":
    main()