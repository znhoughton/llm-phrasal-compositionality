"""
Load a model's tokenizer so that it tokenizes exactly as its tokenizer.json.

transformers v5 builds tokenizers from the class named in
tokenizer_config.json ("GPT2Tokenizer" for the BabyLM OPT models) and can
drop parts of the saved tokenizer.json pipeline. For the BabyLM models it
drops the Lowercase normalizer, and because their BPE vocabulary was
learned on lowercased text it then silently deletes every capital letter
("On Monday" -> "n", "onday"). The models never saw that input.

load_model_tokenizer() compares the class-based tokenizer with the raw
tokenizer.json on cased test sentences. If they disagree, it rebuilds the
tokenizer directly from tokenizer.json and checks again; if that still
disagrees, it exits rather than letting a run continue on wrong input.
"""
import sys

from transformers import AutoTokenizer, PreTrainedTokenizerFast

PROBE_SENTENCES = [
    "On Monday, the energy starts out slow and sluggish but then picks up rapidly.",
    "Snoopy picks up the batter and flies them to the first base.",
    "Please docker-compose down; docker-compose up -d to see the changes.",
    "THE CEO of IBM set up a meeting with Dr. O'Brien in New York.",
]


def _raw_tokenizer(name):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    try:
        path = hf_hub_download(name, "tokenizer.json")
    except Exception:
        return None
    return Tokenizer.from_file(path)


def _mismatches(tok, raw):
    return [s for s in PROBE_SENTENCES
            if tok(s)["input_ids"] != raw.encode(s).ids]


def load_model_tokenizer(name, log=print):
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    raw = _raw_tokenizer(name)
    if raw is None:
        log(f"{name}: no tokenizer.json on the Hub; using {type(tok).__name__} as loaded")
    elif _mismatches(tok, raw):
        log(f"{name}: {type(tok).__name__} disagrees with tokenizer.json "
            f"(normalizer {tok.backend_tokenizer.normalizer if tok.is_fast else 'n/a'} "
            f"vs {raw.normalizer}); rebuilding from tokenizer.json")
        tok = PreTrainedTokenizerFast(
            tokenizer_object=raw,
            bos_token=tok.bos_token, eos_token=tok.eos_token,
            unk_token=tok.unk_token, pad_token=tok.pad_token,
        )
        bad = _mismatches(tok, raw)
        if bad:
            sys.exit(f"{name}: tokenizer still disagrees with tokenizer.json on: {bad[0]!r}")
    if not tok.is_fast:
        sys.exit("A fast tokenizer is required (positions are resolved from "
                 "character offsets, which slow tokenizers do not provide).")
    # Token positions are indices into the unpadded sequence; right padding
    # keeps them valid when batching with padding=True.
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok
