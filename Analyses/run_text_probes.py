"""
V+up Layer-by-Layer Probes -- one extraction, all three conditions
==================================================================
Replaces running up_independently.py and subwords_containing_up.py (once per
data directory) with a single pass per model: every unique (sentence, token
position) needed by any condition is run through the model ONCE, its hidden
states at every layer are kept in RAM as float16 (lossless: the model itself
runs in float16), and each layer then trains one probe per condition.

Conditions (each a directory produced by create_train_val_test.py under
--data-root):
  Data_up              Exp. 1: standalone "up" vs. other tokens
  Data_upsubword       Exp. 2: standalone + up-within-word vs. other tokens
  Data_upsubword_only  Exp. 2 variant: up-within-word only; also scores the
                       held-out standalone_check.csv rows per layer

The probe, its training (StandardScaler + LogisticRegression(C=1), class
balance by truncation, 5-fold CV, seed 964), and every output file are the
same as in the two older scripts, written into each condition's directory:
    layer_XX.csv, all_layers_results.csv, layer_metadata.json
plus a DONE marker. If every condition already has DONE, the script exits
without doing anything (pass --force to recompute).

Usage:
    python run_text_probes.py --model MODEL --data-root ../Data/<run>/<model>
"""

import argparse
import json
import logging
import os
import random
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

RANDOM_SEED = 964
MAX_SEQ_LEN = 128
CONDITIONS  = ["Data_up", "Data_upsubword", "Data_upsubword_only"]
CHECK_FILE  = "standalone_check.csv"   # only Data_upsubword_only has one

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--model", required=True, help="HuggingFace model ID.")
    p.add_argument("--data-root", required=True,
                   help="Directory containing Data_up/, Data_upsubword/, Data_upsubword_only/.")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--cv-jobs", type=int, default=5,
                   help="Parallel jobs for the 5-fold CV of each probe. Default 5.")
    p.add_argument("--force", action="store_true",
                   help="Recompute even if every condition already has a DONE marker.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# DATA
# ---------------------------------------------------------------------------

def load_condition(cond_dir):
    """train/val (and the optional standalone check) for one condition."""
    out = {s: pd.read_csv(os.path.join(cond_dir, f"{s}.csv")) for s in ("train", "val")}
    check = os.path.join(cond_dir, CHECK_FILE)
    out["check"] = pd.read_csv(check) if os.path.exists(check) else None
    return out


def load_test(data_root):
    """The V+up test set, which must be identical across conditions."""
    tests = [pd.read_csv(os.path.join(data_root, c, "test.csv")) for c in CONDITIONS]
    key = ["verb_up", "sentence", "token_position"]
    for c, t in zip(CONDITIONS[1:], tests[1:]):
        if not tests[0][key].equals(t[key]):
            sys.exit(f"test.csv in {c} differs from Data_up/test.csv; rebuild the datasets.")
    return tests[0]


# ---------------------------------------------------------------------------
# MODEL + EXTRACTION
# ---------------------------------------------------------------------------

def load_model(name):
    log.info("Loading model: %s", name)
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    tok.padding_side = "right"   # stored positions index the unpadded sequence
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True,
    )
    model.eval()
    log.info("Layers: %d | hidden size: %d",
             model.config.num_hidden_layers, model.config.hidden_size)
    return tok, model


def extract(sentences, positions, tok, model, batch_size):
    """
    Hidden states at each (sentence, position), for every layer.
    Returns (H, valid): H is float16 of shape (n_layers, n, d); valid[i] is
    False where the position falls beyond the truncated sequence (those rows
    are dropped downstream, as the older scripts did).
    Sentences are batched in order of length (fewer pad tokens); right
    padding with an attention mask leaves each real position unaffected.
    """
    n_layers = model.config.num_hidden_layers
    d        = model.config.hidden_size
    n        = len(sentences)
    H        = np.zeros((n_layers, n, d), dtype=np.float16)
    valid    = np.zeros(n, dtype=bool)
    device   = next(model.parameters()).device
    order    = np.argsort([len(s) for s in sentences], kind="stable")

    for start in tqdm(range(0, n, batch_size), desc="Extract", unit="batch"):
        idx = order[start:start + batch_size]
        enc = tok([sentences[i] for i in idx], return_tensors="pt", padding=True,
                  truncation=True, max_length=MAX_SEQ_LEN)
        lens = enc["attention_mask"].sum(dim=1)
        pos  = torch.tensor([positions[i] for i in idx])
        ok   = pos < lens
        if not ok.any():
            continue
        rows = torch.nonzero(ok).squeeze(1)
        with torch.no_grad():
            out = model(input_ids=enc["input_ids"].to(device),
                        attention_mask=enc["attention_mask"].to(device),
                        output_hidden_states=True)
        rows_d, pos_d = rows.to(device), pos[ok].to(device)
        keep = idx[ok.numpy()]
        for li in range(n_layers):
            # one gather + one device-to-host copy per layer per batch
            hs = out.hidden_states[li + 1]
            H[li, keep] = hs[rows_d.to(hs.device), pos_d.to(hs.device)].to(torch.float16).cpu().numpy()
        valid[keep] = True
        del out
    return H, valid


# ---------------------------------------------------------------------------
# PROBE (identical to the older scripts)
# ---------------------------------------------------------------------------

def train_classifier(X_train, y_train, X_val, y_val, cv_jobs):
    pos_tr = np.where(y_train == 1)[0]; neg_tr = np.where(y_train == 0)[0]
    n_tr   = min(len(pos_tr), len(neg_tr))
    idx_tr = np.concatenate([pos_tr[:n_tr], neg_tr[:n_tr]])
    X_tr, y_tr = X_train[idx_tr], y_train[idx_tr]

    pos_va = np.where(y_val == 1)[0]; neg_va = np.where(y_val == 0)[0]
    n_va   = min(len(pos_va), len(neg_va))
    idx_va = np.concatenate([pos_va[:n_va], neg_va[:n_va]])
    X_va, y_va = X_val[idx_va], y_val[idx_va]

    scaler  = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_va_sc = scaler.transform(X_va)

    clf = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED, C=1.0)
    clf.fit(X_tr_sc, y_tr)
    cv = cross_val_score(clf, X_tr_sc, y_tr, cv=5, scoring="accuracy", n_jobs=cv_jobs)

    val_preds = clf.predict(X_va_sc)
    metrics = {
        "cv_mean": cv.mean(), "cv_std": cv.std(),
        "val_acc":   (val_preds == y_va).mean(),
        "up_acc":    (val_preds[y_va == 1] == 1).mean(),
        "other_acc": (val_preds[y_va == 0] == 0).mean(),
        "n_train_pos": int(n_tr), "n_train_neg": int(n_tr),
        "n_val_pos":   int(n_va), "n_val_neg":   int(n_va),
    }
    return clf, scaler, metrics


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    random.seed(RANDOM_SEED); np.random.seed(RANDOM_SEED)
    dirs = {c: os.path.join(args.data_root, c) for c in CONDITIONS}

    if not args.force and all(os.path.exists(os.path.join(d, "DONE")) for d in dirs.values()):
        log.info("All conditions already DONE under %s; nothing to do.", args.data_root)
        return

    conds = {c: load_condition(d) for c, d in dirs.items()}
    test  = load_test(args.data_root)

    # Every unique (sentence, position) any condition needs, extracted once.
    frames = [test[["sentence", "token_position"]]]
    for c in conds.values():
        frames += [c["train"], c["val"]] + ([c["check"]] if c["check"] is not None else [])
    uniq = (pd.concat([f[["sentence", "token_position"]] for f in frames])
            .drop_duplicates().reset_index(drop=True))
    index = {(s, int(p)): i for i, (s, p) in enumerate(zip(uniq.sentence, uniq.token_position))}
    rows_of = lambda df: np.array([index[(s, int(p))] for s, p in zip(df.sentence, df.token_position)])
    log.info("Unique positions to extract: %d (test %d)", len(uniq), len(test))

    tok, model = load_model(args.model)
    H, valid = extract(uniq.sentence.tolist(), uniq.token_position.astype(int).tolist(),
                       tok, model, args.batch_size)
    n_layers = H.shape[0]
    del model; torch.cuda.empty_cache()
    log.info("Extraction done: %d/%d positions valid | hidden states %.1f GB",
             valid.sum(), len(valid), H.nbytes / 1e9)

    test_rows  = rows_of(test)
    test_keep  = valid[test_rows]
    test_out   = test.loc[test_keep].reset_index(drop=True)
    test_rows  = test_rows[test_keep]
    if (~test_keep).any():
        log.warning("%d test rows dropped (position beyond truncation)", (~test_keep).sum())

    def split(df):
        r = rows_of(df); k = valid[r]
        return r[k], df["label"].to_numpy()[k]

    plan = {}
    for c, d in conds.items():
        tr_r, tr_y = split(d["train"]); va_r, va_y = split(d["val"])
        ck = split(d["check"]) if d["check"] is not None else None
        plan[c] = (tr_r, tr_y, va_r, va_y, ck)
        for f in ("all_layers_results.csv", "DONE"):
            path = os.path.join(dirs[c], f)
            if os.path.exists(path):
                os.remove(path)
    meta = {c: [] for c in CONDITIONS}

    for li in range(n_layers):
        X_test = H[li, test_rows].astype(np.float32)
        for c in CONDITIONS:
            tr_r, tr_y, va_r, va_y, ck = plan[c]
            clf, scaler, m = train_classifier(
                H[li, tr_r].astype(np.float32), tr_y,
                H[li, va_r].astype(np.float32), va_y, args.cv_jobs)
            entry = {
                "layer": li,
                "train_n_positive": m["n_train_pos"], "train_n_negative": m["n_train_neg"],
                "train_n_total": m["n_train_pos"] + m["n_train_neg"],
                "val_n_positive": m["n_val_pos"], "val_n_negative": m["n_val_neg"],
                "val_n_total": m["n_val_pos"] + m["n_val_neg"],
                "cv_mean": round(m["cv_mean"], 6), "cv_std": round(m["cv_std"], 6),
                "val_acc": round(m["val_acc"], 6), "val_up_acc": round(m["up_acc"], 6),
                "val_other_acc": round(m["other_acc"], 6),
            }
            if ck is not None:
                ck_r, ck_y = ck
                X_ck = scaler.transform(H[li, ck_r].astype(np.float32))
                ck_pred, ck_logit = clf.predict(X_ck), clf.decision_function(X_ck)
                entry.update({
                    "check_n_up": int((ck_y == 1).sum()), "check_n_other": int((ck_y == 0).sum()),
                    "check_up_acc": round(float((ck_pred[ck_y == 1] == 1).mean()), 6),
                    "check_other_acc": round(float((ck_pred[ck_y == 0] == 0).mean()), 6),
                    "check_up_mean_logit": round(float(ck_logit[ck_y == 1].mean()), 6),
                })
            meta[c].append(entry)

            X_sc = scaler.transform(X_test)
            out = pd.DataFrame({
                "layer": li,
                "verb_up": test_out["verb_up"],
                "frequency": test_out["frequency"],
                "predic": test_out["predic"] if "predic" in test_out else np.nan,
                "sentence": test_out["sentence"],
                "classifier_pred": clf.predict(X_sc).astype(int),
                "up_probability": np.round(clf.predict_proba(X_sc)[:, 1], 4),
                "logit": np.round(clf.decision_function(X_sc), 4),
            }).sort_values(["frequency", "verb_up"], ascending=[False, True], kind="stable")
            out.to_csv(os.path.join(dirs[c], f"layer_{li:02d}.csv"), index=False)
            all_path = os.path.join(dirs[c], "all_layers_results.csv")
            out.to_csv(all_path, mode="a", header=not os.path.exists(all_path), index=False)
            log.info("Layer %2d %-20s val %.3f (up %.3f, other %.3f)%s", li, c,
                     m["val_acc"], m["up_acc"], m["other_acc"],
                     f" | check up {entry['check_up_acc']:.3f}" if ck is not None else "")

    for c in CONDITIONS:
        with open(os.path.join(dirs[c], "layer_metadata.json"), "w") as f:
            json.dump({
                "model": args.model, "n_layers": n_layers, "random_seed": RANDOM_SEED,
                "n_test_rows": int(len(test_out)),
                "n_test_vup_types": int(test_out["verb_up"].nunique()),
                "classifier": "LogisticRegression(C=1.0, max_iter=1000)",
                "layers": meta[c],
            }, f, indent=2)
        open(os.path.join(dirs[c], "DONE"), "w").close()
    log.info("All conditions written under %s", args.data_root)


if __name__ == "__main__":
    main()
