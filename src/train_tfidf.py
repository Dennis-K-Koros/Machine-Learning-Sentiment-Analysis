"""
train_tfidf.py  -  Re-run Member A's TF-IDF + Logistic Regression baselines
==========================================================================

WHAT THIS SCRIPT IS
-------------------
A plain-Python copy of the two baseline cells (cells 1 and 2) of Member A's
notebook CNN_Pipeline.ipynb. It exists so the simple baseline can be
re-run on the SAME machine as every other model (e.g. an Apple-silicon Mac),
so that all numbers in the paper's tables come from one computer.

The baseline is a classic, non-neural model:
    1. TF-IDF   turns every tweet into a long vector of word (and word-pair)
                scores: words that are frequent in this tweet but rare in the
                whole training set get high scores.
    2. Logistic regression then learns one weight per word / word pair and
       class (negative / neutral / positive).
It runs on the CPU only (scikit-learn), so no GPU is involved.

THE TWO VARIANTS (same names as in the notebook)
------------------------------------------------
  tfidf_lr           -> tweets cleaned with data_loader.basic_tweet_normalize,
                        split on spaces; C tried from [0.1, 1, 10, 30, 100]
  tfidf_lr_gloveTok  -> tweets split with the SAME tokenizer the CNN, LSTM and
                        GRU use (tweet_tokenizer.glove_tokenize); C tried from
                        [1, 10, 30]. This is the one in the final table.

For both: the value of C (how strongly the model is held back from
over-fitting; smaller C = simpler model) is chosen by validation macro-F1,
exactly as in the notebook, and only the chosen model is scored on the test
set with eval_utils.run_evaluation. "train_time_sec" is the fit time of the
chosen model, as in the notebook.

HOW TO RUN (from the repository root)
-------------------------------------
    python src/train_tfidf.py                          # -> results/apple_m5/tfidf_lr*/
    python src/train_tfidf.py --results_dir results/colab    # Member A's Colab folder

Each run folder gets metrics.json and test_predictions.csv (the same files the
notebook wrote), so summarize_runs.py can use them with --extra.
"""

import argparse
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline

from data_loader import basic_tweet_normalize, load_tweet_eval_sentiment, set_seed
from eval_utils import run_evaluation
from tweet_tokenizer import glove_tokenize


def make_pipeline_for(variant, c):
    """
    Build one TF-IDF + logistic-regression model (not trained yet).

    variant : "tfidf_lr" or "tfidf_lr_gloveTok" (see the top of this file)
    c       : the C value of the logistic regression
    The settings are copied from notebook cells 1 and 2.
    """
    if variant == "tfidf_lr":
        vectorizer = TfidfVectorizer(
            preprocessor=basic_tweet_normalize,   # lower-case + light clean-up
            token_pattern=r"\S+",                 # a "word" = anything between spaces
            ngram_range=(1, 2),                   # single words AND word pairs
            min_df=2,                             # ignore words seen in only 1 tweet
            sublinear_tf=True,                    # use 1 + log(count) instead of count
        )
    else:  # "tfidf_lr_gloveTok"
        vectorizer = TfidfVectorizer(
            tokenizer=glove_tokenize,             # same tokenizer as the CNN / RNNs
            token_pattern=None,                   # (needed when a tokenizer is given)
            lowercase=False,                      # glove_tokenize already lower-cases
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
        )
    # class_weight="balanced" = the same idea as the class weights used for
    # the neural models: mistakes on the rare negative class count more.
    classifier = LogisticRegression(max_iter=1000, C=c, class_weight="balanced")
    return make_pipeline(vectorizer, classifier)


def run_variant(variant, c_values, train_df, val_df, test_df, results_dir):
    """
    Try every C on the validation set, keep the best one (by validation
    macro-F1), then score that model on the test set.
    Returns the test metrics dictionary from run_evaluation.
    """
    print(f"\n=== {variant} ===")
    best_score, best_c, best_pipe, best_secs = -np.inf, None, None, None

    for c in c_values:
        pipe = make_pipeline_for(variant, c)

        # Time only the training (fit) step, as the notebook does.
        t0 = time.perf_counter()
        pipe.fit(train_df["text"], train_df["label"])
        secs = time.perf_counter() - t0

        # Score on the VALIDATION set (the test set is never used for choices).
        val_pred = pipe.predict(val_df["text"])
        score = f1_score(val_df["label"], val_pred, average="macro")
        print(f"  C={c:<5} | val macro-F1={score:.4f} | train_time={secs:.2f}s")

        if score > best_score:   # strictly better -> the first of equal scores wins
            best_score, best_c, best_pipe, best_secs = score, c, pipe, secs

    print(f"  best C: {best_c} (val macro-F1={best_score:.4f})")

    # run_evaluation expects a function that turns a list of tweets into one
    # row of 3 class scores per tweet. The notebook passes log-probabilities
    # (the small 1e-12 avoids log(0)); we do exactly the same.
    def predict(texts):
        return np.log(best_pipe.predict_proba(texts) + 1e-12)

    metrics = run_evaluation(variant, predict, test_df, results_dir, train_time_sec=best_secs)
    print(f"  TEST: accuracy {metrics['accuracy']:.4f} | macro-recall {metrics['macro_recall']:.4f} "
          f"| macro-F1 {metrics['macro_f1']:.4f} | train {best_secs:.1f}s")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Re-run Member A's TF-IDF + LR baselines.")
    parser.add_argument("--parquet_dir", default="dataset/sentiment",
                        help="Folder with the TweetEval parquet files ('hf' = download).")
    parser.add_argument("--results_dir", default="results/apple_m5",
                        help="Where the run folders are written.")
    args = parser.parse_args()

    set_seed(42)   # team rule: seed 42 first (logistic regression itself is deterministic)

    parquet_dir = None if args.parquet_dir.lower() in ("hf", "none") else args.parquet_dir
    splits = load_tweet_eval_sentiment(parquet_dir=parquet_dir)
    train_df, val_df, test_df = splits["train"], splits["validation"], splits["test"]

    # Notebook cell 1, then cell 2.
    run_variant("tfidf_lr", [0.1, 1, 10, 30, 100], train_df, val_df, test_df, args.results_dir)
    run_variant("tfidf_lr_gloveTok", [1.0, 10.0, 30.0], train_df, val_df, test_df, args.results_dir)


if __name__ == "__main__":
    main()
