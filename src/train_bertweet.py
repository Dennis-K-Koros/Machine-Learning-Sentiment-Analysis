"""
train_bertweet.py  -  Fine-tune BERTweet for three-class tweet sentiment
========================================================================

Owner: Member C (BERTweet & Error Analysis), Group 14.

This script follows the SAME experimental protocol Member A used for the CNN
in CNN_Pipeline.ipynb, so the models can be compared fairly:

  * the official TweetEval sentiment splits (train 45,615 | validation 2,000 |
    test 12,284), loaded with the team's data_loader.py
  * five final runs with seeds 100, 101, 102, 103 and 104
  * "balanced" class weights in the loss, exactly like the CNN
  * after every epoch the model is scored on the VALIDATION split and two
    "best epochs" are kept:
        - recall-selected : highest validation macro-recall  -> <prefix>_<config>_s<seed>
        - F1-selected     : highest validation macro-F1      -> <prefix>_<config>_f1sel_s<seed>
    (the test split is never used to choose anything)
  * training time is measured like the CNN: from the start of the first epoch
    until the best checkpoint has been reloaded, so it INCLUDES the per-epoch
    validation passes and checkpoint saving
  * each selected model is scored once on the TEST split with the team's
    eval_utils.run_evaluation  ->  metrics.json + test_predictions.csv

One difference from the CNN, to save time: the CNN trained a separate run for
each selection rule, while here ONE training run per seed provides both the
recall-selected and the F1-selected checkpoint. (A BERTweet run takes ~18 min,
a CNN run under 1 min.) Both runs share the same training time.

WHERE THE RESULTS GO
--------------------
<results_dir>/<prefix>_<config>_s<seed>/          recall-selected model
<results_dir>/<prefix>_<config>_f1sel_s<seed>/    F1-selected model
    metrics.json          test scores (written by eval_utils.run_evaluation)
    test_predictions.csv  one row per test tweet (for the error analysis)
    training_log.json     settings, hardware, per-epoch scores and timings
<results_dir>/bertweet/benchmark.json             size + speed (--benchmark_only)
<checkpoint_dir>/<run tag>/                       model weights (large, not in Git)

HOW TO RUN (from the repository root)
-------------------------------------
    # One final run (repeat for seeds 100-104)
    python src/train_bertweet.py --seed 100

    # All five seeds, one after another
    for s in 100 101 102 103 104; do python src/train_bertweet.py --seed $s; done

    # Speed benchmark of the chosen checkpoint (the recall-selected run with the
    # highest validation macro-recall, exactly as done for the CNN)
    python src/train_bertweet.py --benchmark_only bertweet_baseline_s102

    # Quick check that everything works (a few minutes on a laptop)
    python src/train_bertweet.py --seed 100 --max_train_samples 500 \
        --max_eval_samples 200 --epochs 1 --results_dir /tmp/bertweet_smoke

WHY BERTWEET GETS THE RAW TWEET TEXT
------------------------------------
The CNN uses the team's glove_tokenize() (tweet_tokenizer.py). BERTweet must
NOT: it was pretrained with its own conventions, and its tokenizer (loaded with
normalization=True) already converts
    @user  -> @USER        http / https://...  -> HTTPURL
    emojis -> text names    e.g. 😂 -> :face_with_tears_of_joy:
             (this needs the `emoji` package; see requirements.txt)
    HTML codes such as &amp; -> &
"""

import argparse
import contextlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

# The team's shared code (all in src/). Re-using it keeps the models' data,
# metrics and timing measurements identical.
from benchmark import run_benchmark
from data_loader import (
    LABEL_NAMES,                 # {0: "negative", 1: "neutral", 2: "positive"}
    PROJECT_ROOT,                # absolute path of the repository
    load_tweet_eval_sentiment,   # reads the train / validation / test splits
    make_text_dataloader,        # yields (list_of_texts, tensor_of_labels) batches
    set_seed,                    # fixes all random seeds for reproducibility
)
# evaluate.py was renamed to eval_utils.py by Member A (the old name clashed
# with the Hugging Face "evaluate" package).
from eval_utils import evaluate_predictions, run_evaluation

# Name of the pretrained model on Hugging Face.
MODEL_NAME = "vinai/bertweet-base"

# BERTweet can read at most 128 tokens per tweet (130 positions minus the two
# special start/end tokens). The tokenizer does not enforce this itself, so we
# always pass max_length explicitly. TweetEval tweets are at most 104 tokens,
# so nothing is actually cut off.
MAX_LENGTH = 128


# ---------------------------------------------------------------------------
# Command-line settings
# ---------------------------------------------------------------------------
def parse_args():
    """Read the settings for this run from the command line."""
    parser = argparse.ArgumentParser(description="Fine-tune BERTweet on TweetEval sentiment.")

    # Which run this is. The result folders are named <prefix>_<config>_s<seed>
    # (recall-selected) and <prefix>_<config>_f1sel_s<seed> (F1-selected),
    # matching the CNN's names such as cnn_baseline_s100 / cnn_baseline_f1sel_s100.
    parser.add_argument("--seed", type=int, default=100,
                        help="Random seed. The team's final seeds are 100, 101, 102, 103, 104.")
    parser.add_argument("--prefix", default="bertweet", help="Model name used in folder names.")
    parser.add_argument("--config", default="baseline",
                        help="Settings label. 'baseline' = the plan's default settings "
                             "(the CNN calls these 'default HP').")

    # Where the data is and where to save results.
    parser.add_argument("--parquet_dir", default="dataset/sentiment",
                        help="Folder with the official TweetEval Parquet files.")
    parser.add_argument("--results_dir", default="results/apple_m5",
                        help="Folder for metrics/predictions/logs (results/apple_m5 = runs on the Apple M5).")
    parser.add_argument("--checkpoint_dir", default="checkpoints_m5",
                        help="Folder for model weights (large; kept out of Git).")

    # Training settings. The defaults follow the project plan
    # (learning rate 2e-5, warm-up ratio 0.1, max length 128).
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate.")
    parser.add_argument("--epochs", type=int, default=2,
                        help="Passes over the training data (validation loss rises after 1-2).")
    parser.add_argument("--batch_size", type=int, default=32, help="Tweets per training step.")
    parser.add_argument("--warmup_ratio", type=float, default=0.1,
                        help="Fraction of steps over which the learning rate ramps up from 0.")
    parser.add_argument("--no_class_weights", action="store_true",
                        help="Turn OFF the balanced class weights (the CNN uses them, so they are on by default).")

    # Hardware.
    parser.add_argument("--device", default="auto",
                        help="auto (pick the best available), cuda, mps (Apple GPU) or cpu.")
    parser.add_argument("--fp16", action="store_true",
                        help="Use half precision on an NVIDIA GPU: about 2x faster training.")

    # Benchmark mode: load a saved checkpoint and only measure size and speed.
    parser.add_argument("--benchmark_only", default=None, metavar="RUN_TAG",
                        help="Benchmark the checkpoint <checkpoint_dir>/<RUN_TAG> and exit.")

    # Small subsets, ONLY for quick checks that the code runs.
    parser.add_argument("--max_train_samples", type=int, default=None,
                        help="Train on a random subset of this many tweets (testing only).")
    parser.add_argument("--max_eval_samples", type=int, default=None,
                        help="Validate/test on random subsets of this many tweets (testing only).")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def pick_device(choice):
    """Return the device to run on: NVIDIA GPU > Apple GPU > CPU."""
    if choice != "auto":
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def wait_for_gpu(device):
    """
    GPUs run work in the background. Before reading the clock we wait for
    that work to finish, otherwise the timings would be too short.
    """
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def to_absolute(path):
    """Relative paths start at the repository root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def tokenize(tokenizer, texts):
    """
    Turn a list of tweets into the number tensors BERTweet expects.
    padding=True pads every tweet to the longest one in THIS batch (not to
    128), which keeps batches small and fast.
    """
    return tokenizer(texts, padding=True, truncation=True,
                     max_length=MAX_LENGTH, return_tensors="pt")


def predict_logits(model, tokenizer, texts, device, batch_size=64):
    """
    Run the model on a list of tweets and return its raw scores (logits),
    one row of 3 numbers per tweet: [negative, neutral, positive].
    """
    model.eval()                      # switch off dropout for prediction
    all_scores = []
    with torch.inference_mode():      # no gradients needed: faster, less memory
        for start in range(0, len(texts), batch_size):
            batch = tokenize(tokenizer, texts[start:start + batch_size])
            batch = {name: tensor.to(device) for name, tensor in batch.items()}
            all_scores.append(model(**batch).logits.float().cpu().numpy())
    return np.vstack(all_scores)


def describe_hardware(device):
    """Record the software and hardware used, for the paper's setup section."""
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": str(device),
        "gpu_name": None,
    }
    if device.type == "cuda":
        info["gpu_name"] = torch.cuda.get_device_name(device)
    elif device.type == "mps":
        info["gpu_name"] = "Apple silicon GPU (" + platform.processor() + ")"
    return info


def balanced_class_weights(labels):
    """
    Same formula as the CNN notebook: weight = n_tweets / (3 * tweets_in_class).
    Rare classes (negative is only 15.5% of training tweets) get a larger
    weight, so the model is not rewarded for ignoring them.
    """
    counts = np.bincount(labels, minlength=3)
    return torch.tensor(len(labels) / (3 * counts), dtype=torch.float32)


def load_data(args):
    """Load the official splits (optionally small random subsets for testing)."""
    splits = load_tweet_eval_sentiment(parquet_dir=args.parquet_dir)
    train_df, val_df, test_df = splits["train"], splits["validation"], splits["test"]
    if args.max_train_samples:
        train_df = train_df.sample(n=args.max_train_samples, random_state=args.seed)
    if args.max_eval_samples:
        val_df = val_df.sample(n=args.max_eval_samples, random_state=args.seed)
        test_df = test_df.sample(n=args.max_eval_samples, random_state=args.seed)
    return [df.reset_index(drop=True) for df in (train_df, val_df, test_df)]


# ---------------------------------------------------------------------------
# Benchmark mode
# ---------------------------------------------------------------------------
def benchmark_checkpoint(args, device):
    """
    Measure parameter count, checkpoint size and latency at batch size 1 and 32
    with the team's benchmark.py, exactly as done for the CNN:
      * the inputs are the first 1 / 32 VALIDATION tweets, tokenized BEFORE the
        timer starts (so only the model itself is timed, like the CNN)
      * only this one model is loaded, so no other model shares the GPU
    The result is written to <results_dir>/bertweet/benchmark.json
    (the CNN's equivalent is <results_dir>/textcnn/benchmark.json).
    """
    checkpoint = to_absolute(args.checkpoint_dir) / args.benchmark_only
    # IMPORTANT: load the tokenizer from the ORIGINAL model, not from the
    # checkpoint folder. Fine-tuning does not change the tokenizer, and with
    # transformers 5.24 a re-loaded saved BERTweet tokenizer is broken (it splits
    # every word into single letters, making inputs ~3x longer and slower).
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, normalization=True)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint).to(device).eval()

    _, val_df, _ = load_data(args)
    val_texts = val_df["text"].tolist()

    # Padding: each batch is padded to its longest tweet (BERTweet's normal use).
    # The CNN instead pads every tweet to a fixed 40 tokens.
    def make_batch_fn(batch_size):
        return dict(tokenize(tokenizer, val_texts[:batch_size]))

    stats = run_benchmark(
        model_name=args.prefix,
        model=model,
        checkpoint_path=str(checkpoint / "model.safetensors"),  # the weights FILE
        make_batch_fn=make_batch_fn,
        output_dir=str(to_absolute(args.results_dir)),
        device=str(device),
    )
    print(f"BENCHMARK ({args.benchmark_only}): {stats['total_params']:,} parameters, "
          f"{stats['checkpoint_size_mb']} MB, BS=1 {stats['batch_1_mean_ms']} ms, "
          f"BS=32 {stats['batch_32_mean_ms']} ms per batch")


# ---------------------------------------------------------------------------
# Main program: one training run for one seed
# ---------------------------------------------------------------------------
def main():
    # Team rule: every training script calls set_seed(42) first, before any
    # model or DataLoader is created (the CNN script does the same).
    set_seed(42)

    args = parse_args()
    device = pick_device(args.device)

    if args.benchmark_only:
        benchmark_checkpoint(args, device)
        return

    # ---- 1. Run names, folders and seed ------------------------------------
    recall_tag = f"{args.prefix}_{args.config}_s{args.seed}"        # e.g. bertweet_baseline_s100
    f1_tag = f"{args.prefix}_{args.config}_f1sel_s{args.seed}"      # e.g. bertweet_baseline_f1sel_s100
    results_root = to_absolute(args.results_dir)
    checkpoint_root = to_absolute(args.checkpoint_dir)

    # Then each final run re-seeds with its own seed (100-104), exactly like the
    # CNN's train_cnn() does, before the data loader and model are created.
    # Fixing the seed means the same run gives (nearly) the same results each
    # time. Like the CNN, no extra "deterministic" GPU flags are set.
    set_seed(args.seed)
    use_fp16 = args.fp16 and device.type == "cuda"   # fp16 only works on NVIDIA GPUs
    print(f"Run {recall_tag} / {f1_tag} on {device} (fp16: {use_fp16})")

    # ---- 2. Load the data ---------------------------------------------------
    train_df, val_df, test_df = load_data(args)
    print(f"Tweets - train: {len(train_df)}, validation: {len(val_df)}, test: {len(test_df)}")

    # preprocess_fn=None: BERTweet gets the RAW text (see the note at the top).
    # shuffle=True: a new random order of training tweets every epoch.
    train_loader = make_text_dataloader(train_df, batch_size=args.batch_size,
                                        shuffle=True, preprocess_fn=None)

    # ---- 3. Load the pretrained model -------------------------------------
    # normalization=True switches on BERTweet's tweet-specific clean-up.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, normalization=True)

    # Loads BERTweet and adds a new, untrained 3-way classification layer on
    # top. (Hugging Face prints a list of "MISSING" classifier weights and
    # "UNEXPECTED" language-model weights here; that is normal and expected.)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        id2label=LABEL_NAMES,
        label2id={name: number for number, name in LABEL_NAMES.items()},
    )
    model.to(device)

    # ---- 4. Loss, optimizer and learning-rate schedule ---------------------
    # Class-weighted cross-entropy, the same as the CNN (unless switched off).
    if args.no_class_weights:
        class_weights = None
    else:
        class_weights = balanced_class_weights(train_df["label"].to_numpy()).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)

    # AdamW is the standard optimizer for fine-tuning transformer models.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    # The learning rate rises from 0 to --lr during the first 10% of steps
    # (warm-up, which keeps early training stable), then falls linearly to 0.
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(args.warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )

    # Needed for fp16 training: scales the loss so small gradients do not
    # round down to zero. When fp16 is off it does nothing.
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    # ---- 5. Training loop ---------------------------------------------------
    val_texts = val_df["text"].tolist()
    val_labels = val_df["label"].to_numpy()

    history = []                                  # one entry per epoch
    best = {"macro_recall": -1.0, "macro_f1": -1.0}       # best validation scores so far
    best_epoch = {"macro_recall": None, "macro_f1": None}
    best_val_metrics = {"macro_recall": None, "macro_f1": None}
    save_dir = {"macro_recall": checkpoint_root / recall_tag, "macro_f1": checkpoint_root / f1_tag}
    pure_train_seconds = 0.0                      # time spent only on training steps
    val_seconds_total = 0.0                       # time spent only on validation

    # Training time is measured like the CNN: from here (model and data ready)
    # until the best checkpoint is reloaded below.
    wait_for_gpu(device)
    run_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()          # switch dropout on for training
        loss_sum = 0.0
        epoch_start = time.perf_counter()

        for texts, labels in train_loader:
            # Turn the tweets into tensors and move everything to the GPU.
            batch = tokenize(tokenizer, texts)
            batch = {name: tensor.to(device) for name, tensor in batch.items()}
            labels = labels.to(device)

            # Forward pass and (class-weighted) cross-entropy loss.
            fp16_context = (torch.autocast("cuda", dtype=torch.float16)
                            if use_fp16 else contextlib.nullcontext())
            with fp16_context:
                logits = model(**batch).logits
                loss = loss_fn(logits.float(), labels)

            # Backward pass and update.
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            # Clip very large gradients so one bad batch cannot destabilize training.
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            loss_sum += loss.item()

        wait_for_gpu(device)
        epoch_seconds = time.perf_counter() - epoch_start
        pure_train_seconds += epoch_seconds

        # Score this epoch on the VALIDATION split (never the test split).
        val_start = time.perf_counter()
        val_scores = predict_logits(model, tokenizer, val_texts, device)
        wait_for_gpu(device)
        val_seconds = time.perf_counter() - val_start
        val_seconds_total += val_seconds
        val_metrics = evaluate_predictions(val_labels, val_scores.argmax(axis=1))

        # Validation loss (unweighted): if it starts rising while the training
        # loss keeps falling, the model is overfitting.
        val_loss = torch.nn.functional.cross_entropy(
            torch.tensor(val_scores), torch.tensor(val_labels)
        ).item()

        history.append({
            "epoch": epoch,
            "train_loss": round(loss_sum / len(train_loader), 4),
            "train_seconds": round(epoch_seconds, 1),
            "val_seconds": round(val_seconds, 1),
            "val_loss": round(val_loss, 4),
            "val_accuracy": round(val_metrics["accuracy"], 4),
            "val_macro_f1": round(val_metrics["macro_f1"], 4),
            # Macro-recall is TweetEval's official metric for this task.
            "val_macro_recall": round(val_metrics["macro_recall"], 4),
            "val_macro_precision": round(val_metrics["macro_precision"], 4),
            # Per-class F1 shows which sentiment improves or struggles each epoch.
            "val_f1_negative": round(val_metrics["f1_negative"], 4),
            "val_f1_neutral": round(val_metrics["f1_neutral"], 4),
            "val_f1_positive": round(val_metrics["f1_positive"], 4),
        })
        print(f"Epoch {epoch}/{args.epochs}: train loss {history[-1]['train_loss']}, "
              f"val loss {history[-1]['val_loss']}, val macro-recall {history[-1]['val_macro_recall']}, "
              f"val macro-F1 {history[-1]['val_macro_f1']}, "
              f"train {epoch_seconds:.0f}s, validation {val_seconds:.1f}s")

        # Keep the best epoch for EACH selection rule (strictly better, like the CNN).
        for rule in ("macro_recall", "macro_f1"):
            if val_metrics[rule] > best[rule]:
                best[rule] = val_metrics[rule]
                best_epoch[rule] = epoch
                best_val_metrics[rule] = {"macro_recall": val_metrics["macro_recall"],
                                          "macro_f1": val_metrics["macro_f1"]}
                # Only the model weights are saved. The tokenizer is not, because
                # fine-tuning does not change it and a saved-then-reloaded BERTweet
                # tokenizer is broken in transformers 5.24 (see benchmark_checkpoint).
                model.save_pretrained(save_dir[rule])

    # Reload the recall-selected best epoch, then stop the training clock
    # (the CNN's train_time_sec also ends after reloading its best checkpoint).
    model = AutoModelForSequenceClassification.from_pretrained(save_dir["macro_recall"]).to(device)
    wait_for_gpu(device)
    train_time_sec = time.perf_counter() - run_start

    print(f"Best epoch by val macro-recall: {best_epoch['macro_recall']} ({best['macro_recall']:.4f}); "
          f"by val macro-F1: {best_epoch['macro_f1']} ({best['macro_f1']:.4f}); "
          f"training time {train_time_sec:.0f}s incl. validation")

    # ---- 6. Test-set evaluation of both selected models ---------------------
    for rule, tag in (("macro_recall", recall_tag), ("macro_f1", f1_tag)):
        model = AutoModelForSequenceClassification.from_pretrained(save_dir[rule]).to(device).eval()

        # eval_utils.py calls this function on batches of raw test tweets.
        def predict_fn(batch_texts, model=model):
            return predict_logits(model, tokenizer, batch_texts, device)

        metrics = run_evaluation(
            model_name=tag,
            predict_fn=predict_fn,
            test_df=test_df,
            output_dir=str(results_root),
            train_time_sec=train_time_sec,
        )
        print(f"TEST {tag}: accuracy {metrics['accuracy']:.4f}, macro-recall {metrics['macro_recall']:.4f}, "
              f"macro-F1 {metrics['macro_f1']:.4f}")

        # Training log next to the test results (read by summarize_runs.py).
        log = {
            "model": MODEL_NAME,
            "run_tag": tag,
            "selection": rule,
            "settings": vars(args),
            "hardware": describe_hardware(device),
            "train_size": len(train_df),
            "class_weights": None if class_weights is None else [round(w, 4) for w in class_weights.tolist()],
            "best_epoch": best_epoch[rule],
            "best_val_macro_recall": round(best_val_metrics[rule]["macro_recall"], 6),
            "best_val_macro_f1": round(best_val_metrics[rule]["macro_f1"], 6),
            "train_time_sec": round(train_time_sec, 1),          # CNN definition (incl. validation)
            "pure_train_time_sec": round(pure_train_seconds, 1),  # training steps only
            "validation_time_sec": round(val_seconds_total, 1),   # validation passes only
            "test_eval_time_sec": round(metrics["test_eval_time_sec"], 1),
            "history": history,
        }
        with open(results_root / tag / "training_log.json", "w", encoding="utf-8") as file:
            json.dump(log, file, indent=2)


if __name__ == "__main__":
    main()
