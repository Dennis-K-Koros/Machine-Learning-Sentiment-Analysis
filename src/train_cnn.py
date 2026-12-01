"""
train_cnn.py  -  Re-train Member A's 1D CNN (TextCNN + GloVe-Twitter) from the command line
==========================================================================================

WHAT THIS SCRIPT IS
-------------------
A plain-Python copy of the training protocol in Member A's notebook
CNN_Pipeline.ipynb (cells 0 and 4-13). It exists so the CNN can be
re-trained on the SAME machine as BERTweet (e.g. an Apple-silicon Mac using
the "mps" GPU) and the training / inference times of the two models can be
compared fairly. The logic, defaults, seeds, run names and output files are
the notebook's; every block below says which notebook cell it comes from.

WHAT IT DOES (in the notebook's order)
--------------------------------------
1. Cell 0  - load the TweetEval sentiment splits (train 45,615 / val 2,000 /
             test 12,284) and print their class balance.
2. Cell 4  - tokenize with glove_tokenize, build the vocabulary from TRAIN
             (min_count=2), set MAX_LEN = 99th percentile of train token
             lengths (= 40), encode train/val tweets as padded id tensors.
3. Cell 5  - build the 200-d GloVe-Twitter embedding matrix for that vocab.
4. Cell 7  - train_cnn(): Adam + class-weighted cross-entropy, early stopping
             on a validation score, best epoch's weights reloaded.
5. Cell 8/9- (optional, OFF by default: --run_search) the 10-trial random
             hyper-parameter search on the validation split. It was already
             run by Member A; its winner is hard-coded below as TUNED_CFG.
6. Cell 10 - final runs: "tuned" and "baseline" configs x seeds 100-104,
             best epoch chosen by validation MACRO-RECALL. Each run is scored
             on the test split with eval_utils.run_evaluation.
7. Cell 12 - benchmark (size + latency) of the tuned run with the highest
             validation macro-recall, with benchmark.run_benchmark.
8. Cell 13 - the same runs again, but with the best epoch chosen by
             validation MACRO-F1 (run names contain "_f1sel").
9. Cells 10 + 13 - write cnn_final_runs.csv and cnn_final_runs_all.csv.
(The notebook's final_table.csv (cell 14) is NOT built here; a separate
 summary script does that.)

WHERE THE RESULTS GO (defaults)
-------------------------------
results/apple_m5/
    cnn_<config>_s<seed>/          one folder per run, e.g. cnn_tuned_s100/
        metrics.json               test scores + train_time_sec (eval_utils)
        test_predictions.csv       one row per test tweet       (eval_utils)
        training_log.json          NEW: settings, per-epoch loss / val scores,
                                   best validation scores, device, timings
    cnn_final_runs.csv             recall-selected runs (as notebook cell 10)
    cnn_final_runs_all.csv         + F1-selected runs   (as notebook cell 13)
    textcnn/benchmark.json         size + latency       (as notebook cell 12)
    textcnn_artifacts.json         vocab + max_len + config of the
                                   benchmarked model (needed by
                                   cnn_model.load_textcnn)
checkpoints_m5/
    cnn_<config>_s<seed>.pt        best weights of each run (~17 MB each;
                                   *.pt files are git-ignored)

HOW TO RUN (from the repository root)
-------------------------------------
    # Full reproduction: 20 runs (2 configs x 5 seeds x 2 selection rules)
    .venv/bin/python src/train_cnn.py

    # Quick end-to-end check (small data subset, 1 epoch, 1 seed)
    .venv/bin/python src/train_cnn.py --smoke --seeds 100 --configs tuned \
        --results_dir /tmp/cnn_smoke/results --checkpoint_dir /tmp/cnn_smoke/ckpt

    # Only rebuild the two CSV files (and the benchmark) from finished runs
    .venv/bin/python src/train_cnn.py --only_aggregate

    Useful options: --configs tuned baseline   --seeds 100 101 102 103 104
                    --selections recall f1     --max_epochs 15  --patience 5
                    --device auto|cuda|mps|cpu --skip_benchmark  --resume

DATA NOTE
---------
Member A loaded the data from Hugging Face (load_tweet_eval_sentiment(
parquet_dir=None)). By default this script reads dataset/sentiment/, which
holds the same official cardiffnlp/tweet_eval "sentiment" Parquet files, so
the tweets, labels and split sizes are identical. Pass --parquet_dir hf to
download from Hugging Face exactly as the notebook did.

WHY NUMBERS WILL NOT MATCH THE NOTEBOOK TO THE LAST DIGIT
----------------------------------------------------------
Same seeds, but a different GPU (Colab CUDA vs Apple MPS) uses different
random-number streams and floating-point kernels, so scores differ slightly
from Member A's. The protocol (and therefore the comparison) is the same.
"""

import argparse
import gc
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

# The team's shared code (all in src/). Python finds these modules because
# this script lives in the same folder.
from benchmark import run_benchmark                       # size + latency  (cell 12)
from cnn_model import TextCNN, encode_texts, make_predict_fn   # the CNN itself (cell 6)
from data_loader import (
    PROJECT_ROOT,                # absolute path of the repository
    compute_dataset_stats,       # class balance table printed in cell 0
    load_tweet_eval_sentiment,   # train / validation / test DataFrames
    set_seed,                    # seeds Python, NumPy and PyTorch
)
from eval_utils import run_evaluation                      # test scoring (cells 10, 13)
from glove_embeddings import load_glove_matrix             # GloVe matrix (cell 5)
from tweet_tokenizer import build_vocab, glove_tokenize    # tokenizer + vocab (cell 4)


# ---------------------------------------------------------------------------
# Settings copied from the notebook
# ---------------------------------------------------------------------------

# Cell 3 / 10: the test metrics stored for every run in the CSV files.
METRICS = ["accuracy", "macro_recall", "macro_f1", "f1_negative", "f1_neutral", "f1_positive"]

# Cell 8: the "default" CNN settings (frozen GloVe, Kim-2014 style).
BASELINE_CFG = dict(freeze_emb=True, n_filters=100, kernel_sizes=(2, 3, 4, 5), dropout=0.5,
                    emb_dropout=0.0, lr=1e-3, weight_decay=0.0, batch_size=64)

# Cell 9 output: the winner of Member A's random search (trial 2 in
# results/colab/cnn_search_log.csv, highest mean validation macro-recall over seeds 0 and 1).
TUNED_CFG = {'freeze_emb': False, 'n_filters': 200, 'kernel_sizes': (2, 3, 4, 5),
             'dropout': 0.3, 'emb_dropout': 0.0, 'lr': 0.001, 'weight_decay': 0.0001,
             'batch_size': 64}

# Cell 10: the five seeds used for every final run.
FINAL_SEEDS = [100, 101, 102, 103, 104]

# Cell 8: random-search space (only used with --run_search).
SEARCH_SPACE = {
    "freeze_emb":   [True, False],
    "n_filters":    [100, 200, 300],
    "kernel_sizes": [(2, 3, 4, 5), (3, 4, 5), (1, 2, 3, 4, 5), (2, 3, 4)],
    "dropout":      [0.3, 0.5, 0.6],
    "emb_dropout":  [0.0, 0.2, 0.4],
    "lr":           [3e-4, 1e-3, 2e-3],
    "weight_decay": [0.0, 1e-5, 1e-4],
    "batch_size":   [32, 64, 128],
}
N_TRIALS, SEARCH_SEEDS = 10, [0, 1]

# The order in which the notebook trained the runs. Each entry is
# (config name, selection metric, the "config" label used in the CSV files).
#   cell 10: recall-selected runs, tuned first, then baseline
RECALL_GROUPS = [("tuned", "macro_recall", "tuned"),
                 ("baseline", "macro_recall", "baseline")]
#   cell 13: F1-selected runs, baseline first, then tuned
F1_GROUPS = [("baseline", "macro_f1", "baseline_f1sel"),
             ("tuned", "macro_f1", "tuned_f1sel")]

# Size of the data subset used by --smoke (only to test that the script runs).
SMOKE_SIZES = {"train": 2000, "validation": 500, "test": 1000}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def pick_device(choice):
    """'auto' picks the fastest available device: NVIDIA GPU > Apple GPU > CPU."""
    if choice != "auto":
        return choice
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def wait_for_gpu(device):
    """GPUs run work in the background. Wait until it is finished before
    reading the clock, otherwise the measured time would be too short."""
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device.startswith("mps"):
        torch.mps.synchronize()


def free_gpu_memory(device):
    """Give unused GPU memory back after a model has been deleted."""
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    elif device.startswith("mps"):
        torch.mps.empty_cache()


def split_cfg(cfg):
    """Cell 8: separate the training settings (lr, weight_decay, batch_size)
    from the model settings (everything else, passed to TextCNN)."""
    hp = dict(cfg)
    train_kw = {k: hp.pop(k) for k in ("lr", "weight_decay", "batch_size")}
    return train_kw, hp


def run_tag(config_name, select):
    """Run-name prefix used by the notebook: cnn_tuned_s100 (recall-selected)
    or cnn_tuned_f1sel_s100 (F1-selected)."""
    return f"cnn_{config_name}" if select == "macro_recall" else f"cnn_{config_name}_f1sel"


# ---------------------------------------------------------------------------
# Cell 7: train one CNN
# ---------------------------------------------------------------------------

def train_cnn(tag, seed, cfg, data, emb_matrix, device, checkpoint_dir,
              max_epochs=15, patience=5, use_class_weights=True,
              select="macro_recall", verbose=True):
    """
    Train one TextCNN exactly like the notebook's train_cnn() and return
    (model with the best epoch's weights, best validation scores,
     training seconds, per-epoch history).

    select = "macro_recall" or "macro_f1": the validation score that decides
    which epoch is "best" and when to stop early.
    """
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    train_kw, model_kw = split_cfg(cfg)

    # Same seed -> same initial weights and same batch order every time.
    set_seed(seed)

    # Build the model. The GloVe matrix is COPIED into the model, so the
    # numpy array itself is never changed (checked again at the end).
    m = TextCNN(len(data["itos"]), emb_matrix=emb_matrix, **model_kw).to(device)

    # Adam only on trainable parameters (the embedding is frozen in the
    # baseline config, so it is left out there).
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad],
                           lr=train_kw["lr"], weight_decay=train_kw["weight_decay"])

    # "Balanced" class weights: rarer classes (negative) count more in the loss.
    # weight_c = n_samples / (3 * n_samples_in_class_c), computed on TRAIN.
    counts = np.bincount(y_train.numpy(), minlength=3)
    cw = torch.tensor(len(y_train) / (3 * counts), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=cw if use_class_weights else None)

    # Shuffled mini-batches of pre-encoded tweets.
    dl = DataLoader(TensorDataset(X_train, y_train), batch_size=train_kw["batch_size"], shuffle=True)

    os.makedirs(checkpoint_dir, exist_ok=True)
    ckpt = os.path.join(checkpoint_dir, f"{tag}.pt")

    # The training clock starts HERE, exactly where the notebook starts it:
    # after the model / optimiser / data loader are built, just before the
    # first epoch. It therefore includes training, the validation pass after
    # each epoch, checkpoint saving and the final reload of the best weights.
    best, bad, best_val, t0 = -1.0, 0, {}, time.perf_counter()
    best_epoch, history = -1, []

    for epoch in range(max_epochs):
        # --- one pass over the training data ---
        m.train()
        total = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(m(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)

        # --- score the whole validation split in one forward pass ---
        m.eval()
        with torch.no_grad():
            pred = m(X_val.to(device)).argmax(1).cpu().numpy()
        val = {"macro_f1": f1_score(y_val.numpy(), pred, average="macro"),
               "macro_recall": recall_score(y_val.numpy(), pred, average="macro")}

        history.append({"epoch": epoch, "train_loss": total / len(y_train),
                        "val_macro_recall": float(val["macro_recall"]),
                        "val_macro_f1": float(val["macro_f1"])})
        if verbose:
            print(f"  [{tag}] epoch {epoch}  loss {total / len(y_train):.3f}  "
                  f"val recall {val['macro_recall']:.4f}  val F1 {val['macro_f1']:.4f}", flush=True)

        # --- keep the best epoch (strictly better than before), else count
        #     a "bad" epoch and stop after `patience` bad epochs in a row ---
        if val[select] > best:
            best, bad, best_val, best_epoch = val[select], 0, val, epoch
            torch.save(m.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= patience:
                break

    # Reload the best epoch's weights (map_location keeps them on `device`).
    m.load_state_dict(torch.load(ckpt, map_location=device))
    # Only addition to the notebook's timing: wait for the GPU to finish the
    # queued work before reading the clock (see wait_for_gpu). The start and
    # stop points are the notebook's.
    wait_for_gpu(device)
    secs = time.perf_counter() - t0

    info = {"best_epoch": best_epoch, "epochs_run": len(history), "history": history}
    return m, best_val, secs, info


# ---------------------------------------------------------------------------
# Cells 8-9 (optional): random hyper-parameter search on the validation split
# ---------------------------------------------------------------------------

def sample_trials(space, n, seed=123, first=None):
    """Cell 8: draw `n` different random configs; trial 0 = `first`."""
    rng, trials, seen = random.Random(seed), [], set()
    if first is not None:
        trials.append(first)
        seen.add(json.dumps(first, sort_keys=True))
    while len(trials) < n:
        cfg = {k: rng.choice(v) for k, v in space.items()}
        key = json.dumps(cfg, sort_keys=True)
        if key not in seen:
            seen.add(key)
            trials.append(cfg)
    return trials


def run_search(data, emb_matrix, device, args):
    """Cell 9: each trial is trained with seeds 0 and 1 (recall-selected);
    the mean validation scores go to <results_dir>/cnn_search_log.csv. Finished
    trials are skipped if the script is restarted. Returns the best config."""
    trials = sample_trials(SEARCH_SPACE, N_TRIALS, first=BASELINE_CFG)
    log_path = os.path.join(args.results_dir, "cnn_search_log.csv")
    done_ids = set(pd.read_csv(log_path)["trial"]) if os.path.exists(log_path) else set()

    for i, cfg in enumerate(trials):
        if i in done_ids:
            continue
        vals = []
        for seed in SEARCH_SEEDS:
            tag = f"search_t{i}_s{seed}"
            m, val, secs, _ = train_cnn(tag, seed, cfg, data, emb_matrix, device,
                                        args.checkpoint_dir, max_epochs=args.max_epochs,
                                        patience=args.patience, verbose=False)
            vals.append(val)
            del m
            free_gpu_memory(device)
            os.remove(os.path.join(args.checkpoint_dir, f"{tag}.pt"))   # keep disk usage small
        row = {"trial": i, **{k: str(v) for k, v in cfg.items()},
               "val_macro_recall": float(np.mean([v["macro_recall"] for v in vals])),
               "val_macro_f1": float(np.mean([v["macro_f1"] for v in vals]))}
        pd.DataFrame([row]).to_csv(log_path, mode="a", header=not os.path.exists(log_path), index=False)
        print(f"trial {i} done | val recall {row['val_macro_recall']:.4f} | val F1 {row['val_macro_f1']:.4f}")

    log = pd.read_csv(log_path).sort_values("val_macro_recall", ascending=False)
    best_cfg = trials[int(log.iloc[0]["trial"])]
    print("Best config by validation macro-recall:", best_cfg)
    return best_cfg


# ---------------------------------------------------------------------------
# Cells 10 and 13: one final run = train + test evaluation + log file
# ---------------------------------------------------------------------------

def final_run(config_name, cfg, select, seed, data, emb_matrix, device, args):
    """Train one final model, score it on the test split, save its log."""
    tag = f"{run_tag(config_name, select)}_s{seed}"
    run_dir = Path(args.results_dir) / tag
    ckpt = Path(args.checkpoint_dir) / f"{tag}.pt"

    # --resume: skip runs that already finished (all three files exist).
    if args.resume and (run_dir / "metrics.json").exists() \
            and (run_dir / "training_log.json").exists() and ckpt.exists():
        print(f"{tag}: already finished, skipping (--resume)")
        return

    print(f"\n=== {tag}  (config={config_name}, best epoch chosen by val {select}, seed={seed}) ===",
          flush=True)
    m, val, secs, info = train_cnn(tag, seed, cfg, data, emb_matrix, device, args.checkpoint_dir,
                                   max_epochs=args.max_epochs, patience=args.patience,
                                   select=select, verbose=True)

    # Test evaluation with the team's shared function. predict_fn takes raw
    # tweets, tokenizes them the same way as in training and returns logits
    # (identical to the notebook's inline predict()).
    predict = make_predict_fn(m, data["stoi"], data["max_len"], device)
    r = run_evaluation(tag, predict, data["test_df"], args.results_dir, train_time_sec=secs)

    # Extra file (not in the notebook): everything needed to rebuild the CSV
    # rows later and to describe the run in the report.
    log = {
        "run_name": tag, "config_name": config_name, "select": select, "seed": seed,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
        "max_epochs": args.max_epochs, "patience": args.patience, "use_class_weights": True,
        "best_val_macro_recall": float(val["macro_recall"]),
        "best_val_macro_f1": float(val["macro_f1"]),
        "best_epoch": info["best_epoch"], "epochs_run": info["epochs_run"],
        "train_time_sec": float(secs), "test_eval_time_sec": r["test_eval_time_sec"],
        "sec_per_epoch": float(secs) / max(info["epochs_run"], 1),
        "device": device, "torch_version": torch.__version__,
        "n_train": len(data["y_train"]), "n_val": len(data["y_val"]), "n_test": len(data["test_df"]),
        "max_len": data["max_len"], "vocab_size": len(data["itos"]),
        "checkpoint": str(ckpt), "smoke": args.smoke,
        "history": info["history"],
    }
    with open(run_dir / "training_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    print(f"{tag} done | epochs {info['epochs_run']} (best {info['best_epoch']}) | "
          f"train {secs:.1f}s | val recall {val['macro_recall']:.4f} F1 {val['macro_f1']:.4f} | "
          f"test macro-F1 {round(r['macro_f1'], 4)}", flush=True)

    # Free this model before the next run, so only one model is ever on the GPU.
    del m, predict
    free_gpu_memory(device)


# ---------------------------------------------------------------------------
# Cells 10 and 13: the two CSV summary files
# ---------------------------------------------------------------------------

def collect_rows(groups, seeds, results_dir):
    """Read finished runs from disk and build the notebook's CSV rows:
    config, seed, val_macro_recall, val_macro_f1, then the METRICS."""
    rows = []
    for config_name, select, label in groups:
        for seed in seeds:
            run_dir = Path(results_dir) / f"{run_tag(config_name, select)}_s{seed}"
            if not (run_dir / "metrics.json").exists() or not (run_dir / "training_log.json").exists():
                print(f"  (missing, not in CSV: {run_dir.name})")
                continue
            r = json.load(open(run_dir / "metrics.json", encoding="utf-8"))
            log = json.load(open(run_dir / "training_log.json", encoding="utf-8"))
            rows.append({"config": label, "seed": seed,
                         "val_macro_recall": log["best_val_macro_recall"],
                         "val_macro_f1": log["best_val_macro_f1"],
                         **{k: r[k] for k in METRICS}})
    return rows


def mean_std_table(df):
    """The notebook's 'mean ± std over seeds' view, one row per config."""
    return df.groupby("config", sort=False)[METRICS].agg(lambda s: f"{s.mean():.3f} ± {s.std():.3f}")


def write_aggregates(seeds, results_dir):
    """cnn_final_runs.csv     = tuned s100-104, then baseline s100-104  (cell 10)
       cnn_final_runs_all.csv = the above + baseline_f1sel + tuned_f1sel (cell 13)"""
    print("\n=== Aggregating runs found in", results_dir, "===")
    final_rows = collect_rows(RECALL_GROUPS, seeds, results_dir)
    sel_rows = collect_rows(F1_GROUPS, seeds, results_dir)
    final_df = pd.DataFrame(final_rows)
    all_df = pd.concat([final_df, pd.DataFrame(sel_rows)], ignore_index=True)

    if final_rows:
        final_df.to_csv(os.path.join(results_dir, "cnn_final_runs.csv"), index=False)
        print("wrote", os.path.join(results_dir, "cnn_final_runs.csv"))
    if len(all_df):
        all_df.to_csv(os.path.join(results_dir, "cnn_final_runs_all.csv"), index=False)
        print("wrote", os.path.join(results_dir, "cnn_final_runs_all.csv"))
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(mean_std_table(all_df))
    else:
        print("  no finished runs found, nothing written")
    return final_df


# ---------------------------------------------------------------------------
# Cell 12: benchmark the best tuned (recall-selected) model
# ---------------------------------------------------------------------------

def benchmark_best_tuned(final_df, cfgs, data, emb_matrix, device, args):
    """Pick the tuned recall-selected run with the highest validation
    macro-recall, save textcnn_artifacts.json for it and benchmark it."""
    tuned = final_df[final_df["config"] == "tuned"] if len(final_df) else final_df
    if len(tuned) == 0:
        print("\n(benchmark skipped: no finished tuned recall-selected run)")
        return
    b = tuned.sort_values("val_macro_recall", ascending=False).iloc[0]
    tag = f"cnn_tuned_s{int(b['seed'])}"
    ckpt = os.path.join(args.checkpoint_dir, f"{tag}.pt")
    if not os.path.exists(ckpt):
        print(f"\n(benchmark skipped: checkpoint {ckpt} not found)")
        return
    print(f"\n=== Benchmark: {tag} (highest val macro-recall {b['val_macro_recall']:.4f}) ===")

    # Rebuild exactly the model the notebook kept in models[tag]: same config
    # (so the frozen / trainable parameter counts match) with the best
    # epoch's weights loaded.
    # NOTE: the notebook still had all 10 recall-selected models on the GPU
    # while benchmarking. Here every other model has already been freed, so
    # only this one model is on the device (cleaner latency numbers; it does
    # not change the model itself).
    free_gpu_memory(device)
    _, model_kw = split_cfg(cfgs["tuned"])
    model = TextCNN(len(data["itos"]), emb_matrix=emb_matrix, **model_kw).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))

    # textcnn_artifacts.json: what cnn_model.load_textcnn() needs to rebuild
    # this model on another machine (vocabulary, max length, config).
    artifacts = {"config": {k: (list(v) if isinstance(v, tuple) else v)
                            for k, v in cfgs["tuned"].items()},
                 "itos": data["itos"], "max_len": data["max_len"],
                 "checkpoint": os.path.basename(ckpt)}
    art_path = os.path.join(args.results_dir, "textcnn_artifacts.json")
    with open(art_path, "w", encoding="utf-8") as f:
        json.dump(artifacts, f)
    print("wrote", art_path)

    # Same call as the notebook: the inputs are the first `bs` pre-encoded
    # validation tweets (kept on the CPU; run_benchmark moves them).
    X_val = data["X_val"]
    stats = run_benchmark("textcnn", model, ckpt, make_batch_fn=lambda bs: X_val[:bs],
                          output_dir=args.results_dir, device=device)
    print(json.dumps(stats, indent=2))
    del model
    free_gpu_memory(device)


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Re-train Member A's TextCNN (CNN_Pipeline.ipynb).")
    p.add_argument("--parquet_dir", default="dataset/sentiment",
                   help="Folder with the TweetEval Parquet files (same data as Hugging Face). "
                        "Use 'hf' to download from Hugging Face like the notebook.")
    p.add_argument("--configs", nargs="+", default=["tuned", "baseline"], choices=["tuned", "baseline"],
                   help="Which configs to train (default: both).")
    p.add_argument("--seeds", nargs="+", type=int, default=FINAL_SEEDS,
                   help="Seeds for the final runs (default: 100 101 102 103 104).")
    p.add_argument("--selections", nargs="+", default=["recall", "f1"], choices=["recall", "f1"],
                   help="Best-epoch rule(s): val macro-recall (cell 10) and/or val macro-F1 (cell 13).")
    p.add_argument("--max_epochs", type=int, default=None,
                   help="Maximum epochs per run (default 15, or 1 with --smoke).")
    p.add_argument("--patience", type=int, default=5,
                   help="Stop after this many epochs without improvement (default 5).")
    p.add_argument("--device", default="auto", help="auto (cuda > mps > cpu), cuda, mps or cpu.")
    p.add_argument("--results_dir", default="results/apple_m5", help="Where metrics / CSVs go.")
    p.add_argument("--checkpoint_dir", default="checkpoints_m5", help="Where .pt weights go.")
    p.add_argument("--only_aggregate", action="store_true",
                   help="Train nothing: rebuild the CSV files (and benchmark) from finished runs.")
    p.add_argument("--skip_benchmark", action="store_true", help="Do not run the cell-12 benchmark.")
    p.add_argument("--run_search", action="store_true",
                   help="Re-run the cell 8-9 random search and use its winner as 'tuned' "
                        "(off by default: Member A already ran it).")
    p.add_argument("--resume", action="store_true",
                   help="Skip final runs whose metrics.json, training_log.json and checkpoint exist.")
    p.add_argument("--smoke", action="store_true",
                   help="Quick test: small data subset and (unless --max_epochs is given) 1 epoch.")
    args = p.parse_args()
    if args.max_epochs is None:
        args.max_epochs = 1 if args.smoke else 15
    return args


def main():
    args = parse_args()
    device = pick_device(args.device)

    # ---- Cell 0: seed, device, data ----
    set_seed(42)
    print(f"device: {device} | torch {torch.__version__} | max_epochs {args.max_epochs} | "
          f"patience {args.patience}{' | SMOKE TEST' if args.smoke else ''}")

    parquet_dir = None if args.parquet_dir.lower() in ("hf", "none") else args.parquet_dir
    splits = load_tweet_eval_sentiment(parquet_dir=parquet_dir)
    train_df, val_df, test_df = splits["train"], splits["validation"], splits["test"]
    print(compute_dataset_stats(splits).to_string(index=False))

    # ---- Cell 4: vocabulary, MAX_LEN ----
    # Built from the FULL training split even in --smoke mode, so the cached
    # GloVe matrix (which is tied to this exact vocabulary) is reused and not
    # overwritten by a smoke test.
    itos, stoi = build_vocab(train_df["text"], min_count=2)
    lens = train_df["text"].map(lambda t: len(glove_tokenize(t)))
    print(lens.quantile([0.5, 0.95, 0.99]))
    max_len = int(lens.quantile(0.99))
    print("MAX_LEN =", max_len, "| vocab size =", len(itos))

    # ---- Cell 5: GloVe-Twitter 200-d embedding matrix ----
    # Cached at <repo>/glove_cache/glove_twitter_200d.npz (git-ignored); the
    # first call scans the downloaded GloVe zip, later calls are instant.
    glove_cache = PROJECT_ROOT / "glove_cache" / "glove_twitter_200d.npz"
    emb_matrix, glove_info = load_glove_matrix(itos, dim=200, cache_path=str(glove_cache))
    print(f"GloVe coverage {glove_info['coverage']:.4f}", glove_info["missing_sample"][:20])

    # --smoke: shrink the splits AFTER the vocabulary is built.
    if args.smoke:
        train_df = train_df.sample(n=SMOKE_SIZES["train"], random_state=0).reset_index(drop=True)
        val_df = val_df.sample(n=SMOKE_SIZES["validation"], random_state=0).reset_index(drop=True)
        test_df = test_df.sample(n=SMOKE_SIZES["test"], random_state=0).reset_index(drop=True)
        print(f"SMOKE subset: train {len(train_df)} | val {len(val_df)} | test {len(test_df)}")

    # Cell 4: pre-encode train and validation tweets once (padded id tensors).
    data = {
        "itos": itos, "stoi": stoi, "max_len": max_len, "test_df": test_df,
        "X_train": encode_texts(train_df["text"].tolist(), stoi, max_len),
        "y_train": torch.tensor(train_df["label"].values),
        "X_val": encode_texts(val_df["text"].tolist(), stoi, max_len),
        "y_val": torch.tensor(val_df["label"].values),
    }

    os.makedirs(args.results_dir, exist_ok=True)
    cfgs = {"tuned": TUNED_CFG, "baseline": BASELINE_CFG}

    if not args.only_aggregate:
        # ---- Cells 8-9 (optional): random search ----
        if args.run_search:
            cfgs["tuned"] = run_search(data, emb_matrix, device, args)
        print("tuned config:   ", cfgs["tuned"])
        print("baseline config:", cfgs["baseline"])

        # ---- Cell 10: recall-selected runs (tuned, then baseline) ----
        if "recall" in args.selections:
            for config_name, select, _ in RECALL_GROUPS:
                if config_name in args.configs:
                    for seed in args.seeds:
                        final_run(config_name, cfgs[config_name], select, seed,
                                  data, emb_matrix, device, args)

        # ---- Cell 12: benchmark (the notebook runs it right after cell 10) ----
        if not args.skip_benchmark and "recall" in args.selections and "tuned" in args.configs:
            final_df = pd.DataFrame(collect_rows(RECALL_GROUPS, args.seeds, args.results_dir))
            benchmark_best_tuned(final_df, cfgs, data, emb_matrix, device, args)

        # ---- Cell 13: F1-selected runs (baseline, then tuned) ----
        if "f1" in args.selections:
            for config_name, select, _ in F1_GROUPS:
                if config_name in args.configs:
                    for seed in args.seeds:
                        final_run(config_name, cfgs[config_name], select, seed,
                                  data, emb_matrix, device, args)

        # Cell 10's safety check: training must not have changed the GloVe matrix.
        assert np.array_equal(emb_matrix, np.load(glove_cache)["matrix"]), \
            "embedding matrix was modified in place"

    # ---- Cells 10 + 13: the two CSV files (from every finished run on disk) ----
    final_df = write_aggregates(args.seeds, args.results_dir)

    # --only_aggregate: also (re)run the benchmark from the saved checkpoint.
    if args.only_aggregate and not args.skip_benchmark:
        benchmark_best_tuned(final_df, cfgs, data, emb_matrix, device, args)

    print("\nAll done. Results in", args.results_dir, "| checkpoints in", args.checkpoint_dir)


if __name__ == "__main__":
    main()
