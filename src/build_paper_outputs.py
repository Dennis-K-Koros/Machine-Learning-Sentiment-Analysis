"""
build_paper_outputs.py  -  Build every table, figure and error-analysis file of the paper
=========================================================================================

WHAT THIS SCRIPT DOES
---------------------
It takes the results of the FINAL runs (all trained, tested and timed on the
same Apple M5 Mac) and writes everything the paper needs into ONE folder,
results/paper/:

    Table 1   the dataset            (split sizes and class balance)
    Table 2   predictive performance (5-seed mean ± std + 5-seed ensemble)
    Table 3   computational efficiency (parameters, size, training time,
                                        test-scoring time, latency, throughput)
    Figures   Macro-F1 vs latency, confusion matrices          (via analysis.py)
    Error analysis  disagreements between models, heuristic tweet categories,
                    accuracy per category                       (via analysis.py)
    summary.md   headline numbers
    README.md    one line per file + the command to rebuild the folder

Running it again deletes results/paper/ and builds it from scratch, so the
folder never contains stale files.

WHICH RUNS ARE USED (the "main" row of every model)
---------------------------------------------------
    Model         run folders (5 seeds: 100-104)          benchmark folder
    TF-IDF + LR   tfidf_lr_gloveTok/ (one run, CPU only)    (none)
    CNN           cnn_tuned_f1sel_s<seed>/                  textcnn/
    Uni-LSTM      unilstm_tuned_f1sel_s<seed>/              unilstm/
    Bi-LSTM       bilstm_tuned_f1sel_s<seed>/               bilstm/
    Uni-GRU       unigru_tuned_f1sel_s<seed>/               unigru/
    Bi-GRU        bigru_tuned_f1sel_s<seed>/                bigru/
    BERTweet      bertweet_baseline_f1sel_s<seed>/          bertweet/

All of these folders live inside --results_dir (default results/apple_m5).
"tuned_f1sel" = tuned hyper-parameters, best epoch picked by validation
macro-F1. BERTweet uses its default ("baseline") hyper-parameters.

HOW THE NUMBERS ARE MADE
------------------------
  * "mean ± std" = average over the 5 seeds ± the SAMPLE standard deviation
    (ddof=1), formatted like "0.613 ± 0.007" (the same helper as
    summarize_runs.py, so the numbers match results/apple_m5/final_table.csv).
  * "5-seed ensemble" = for every test tweet, average the three class
    probabilities (prob_neg, prob_neu, prob_pos) of the 5 seeds and pick the
    class with the highest average. Scored with eval_utils.evaluate_predictions.
  * TF-IDF + LR is deterministic and was run once, so it has single values and
    no ensemble.

HOW analysis.py IS USED
-----------------------
analysis.py expects ONE folder per model with metrics.json,
test_predictions.csv and benchmark.json. We have five runs per model, so this
script first builds ("stages") such a folder per model in the git-ignored
folder outputs/paper_models/<model>/:

    test_predictions.csv  the 5-seed ENSEMBLE predictions (same columns as a
                          normal run: id, text, true_label, pred_label,
                          prob_neg, prob_neu, prob_pos)
    metrics.json          the 5-seed MEAN scores (so the F1-vs-latency figure
                          shows the same Macro-F1 as Table 2), the mean
                          training / test-scoring time, and the confusion
                          matrix of the ENSEMBLE predictions
    benchmark.json        copied unchanged from results/apple_m5/<bench>/

So: scores = 5-seed means; confusion matrices and error analysis = 5-seed
ensemble predictions. analysis.py writes its own (percentage-style) Table 2 and
Table 3; this script then OVERWRITES them with the mean ± std versions, so
results/paper/ contains exactly one Table 2 and one Table 3. analysis.py's
two figures are laid out for about four models, so this script also redraws
them for seven models under the same file names (same style and colours; see
Step 6 below).

HOW TO RUN (from the repository root)
-------------------------------------
    .venv/bin/python src/build_paper_outputs.py
    .venv/bin/python src/build_paper_outputs.py --results_dir results/apple_m5 --out_dir results/paper

OPTIONS
-------
    --results_dir DIR   folder with the run and benchmark folders (default results/apple_m5)
    --out_dir DIR       where the paper files go; DELETED and rebuilt (default results/paper)
    --staging_dir DIR   where the per-model folders for analysis.py go
                        (default outputs/paper_models; git-ignored)
    --dataset_dir DIR   TweetEval parquet files (default dataset/sentiment)
    --sample_n N        tweets in disagreements_sample.csv (default 100)
    --seed N            random seed of that sample (default 42)

Labels everywhere: 0 = negative, 1 = neutral, 2 = positive.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# The other team scripts live in src/ (the folder of THIS file). Adding it to
# Python's search path makes the imports below work from any folder.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis  # noqa: E402  (tables/figures/error analysis, Phase 3)
from data_loader import compute_dataset_stats, load_tweet_eval_sentiment  # noqa: E402
from eval_utils import evaluate_predictions  # noqa: E402
from summarize_runs import (  # noqa: E402
    PROB_COLUMNS, ensemble_metrics, find_runs, latex_escape, mean_std_cell, read_json)


# --------------------------------------------------------------------------- #
# Fixed settings                                                              #
# --------------------------------------------------------------------------- #

# The models of the paper, in table order (top to bottom).
#   key        short name, used for the staging folders and in the error-analysis CSVs
#   name       how the model is written in the paper
#   prefix     run folders are <prefix>_s100 ... <prefix>_s104 (None = single run)
#   single     folder of a single-run model (TF-IDF only)
#   benchmark  folder with benchmark.json (None = not benchmarked)
MODELS = [
    {"key": "tfidf_lr", "name": "TF-IDF + LR", "prefix": None,
     "single": "tfidf_lr_gloveTok", "benchmark": None},
    {"key": "cnn", "name": "CNN", "prefix": "cnn_tuned_f1sel",
     "single": None, "benchmark": "textcnn"},
    {"key": "unilstm", "name": "Uni-LSTM", "prefix": "unilstm_tuned_f1sel",
     "single": None, "benchmark": "unilstm"},
    {"key": "bilstm", "name": "Bi-LSTM", "prefix": "bilstm_tuned_f1sel",
     "single": None, "benchmark": "bilstm"},
    {"key": "unigru", "name": "Uni-GRU", "prefix": "unigru_tuned_f1sel",
     "single": None, "benchmark": "unigru"},
    {"key": "bigru", "name": "Bi-GRU", "prefix": "bigru_tuned_f1sel",
     "single": None, "benchmark": "bigru"},
    {"key": "bertweet", "name": "BERTweet", "prefix": "bertweet_baseline_f1sel",
     "single": None, "benchmark": "bertweet"},
]

# The seeds every neural model must have (a missing seed stops the script,
# because the paper says "5 seeds").
EXPECTED_SEEDS = [100, 101, 102, 103, 104]

# Table 2: (key in metrics.json, CSV column title, LaTeX column title)
PERFORMANCE_COLUMNS = [
    ("accuracy", "accuracy", "Acc."),
    ("macro_precision", "macro_precision", "Macro-P"),
    ("macro_recall", "macro_recall", "Macro-R"),
    ("macro_f1", "macro_f1", "Macro-F1"),
    ("f1_negative", "f1_negative", "F1$_{neg}$"),
    ("f1_neutral", "f1_neutral", "F1$_{neu}$"),
    ("f1_positive", "f1_positive", "F1$_{pos}$"),
]

# What we write when a number does not exist (e.g. TF-IDF has no latency).
DASH = "–"

# The hardware every neural model was trained, tested and timed on.
DEVICE_TEXT = "Apple M5 GPU (PyTorch MPS backend)"

# One line of description per output file, used to write results/paper/README.md.
FILE_DESCRIPTIONS = {
    "table1_dataset.csv": "Table 1: split sizes, class counts/percentages and tweet lengths (train / validation / test).",
    "table1_dataset.tex": "Table 1 as a booktabs LaTeX table.",
    "table2_performance.csv": "Table 2: accuracy, macro P/R/F1 and per-class F1 as 5-seed mean ± std, plus 5-seed-ensemble macro-F1.",
    "table2_performance.tex": "Table 2 as a booktabs LaTeX table (best value per column in bold).",
    "table3_efficiency.csv": "Table 3: parameters, checkpoint size, training time, test-scoring time, latency and throughput.",
    "table3_efficiency.tex": "Table 3 as a booktabs LaTeX table (device stated in the footnote).",
    "fig_f1_vs_latency.png": "Figure: 5-seed mean Macro-F1 vs batch-1 latency per tweet (300 dpi PNG).",
    "fig_f1_vs_latency.pdf": "Same figure as vector PDF for the paper.",
    "fig_confusion_matrices.png": "Figure: row-normalised confusion matrices of the 5-seed ensembles (300 dpi PNG).",
    "fig_confusion_matrices.pdf": "Same figure as vector PDF for the paper.",
    "disagreement_summary.csv": "How often all models are right / all wrong / disagree, and how often each model is the only one right or wrong.",
    "pairwise_agreement.csv": "Share of test tweets on which each pair of models predicts the same label.",
    "disagreements_tagged.csv": "Every test tweet on which the models disagree, with all predictions, confidences and heuristic tags.",
    "disagreements_sample.csv": "Reproducible random sample (seed 42) of disagreement tweets, for reading by hand.",
    "category_accuracy.csv": "Accuracy of every model inside each heuristic tweet category (negation, sarcasm cue, emoji, ...).",
    "category_accuracy.tex": "Category accuracy as a booktabs LaTeX table.",
    "summary.md": "Headline numbers (computed, not typed), warnings, and the list of files.",
    "README.md": "This file: what every file is and how to rebuild the folder.",
}


# --------------------------------------------------------------------------- #
# Small helpers                                                               #
# --------------------------------------------------------------------------- #

def write_json(data, path):
    """Save a Python dictionary as a nicely indented .json file."""
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def mean_std_text(values, decimals):
    """
    "mean ± std" for any number of decimals (e.g. seconds with 1 decimal).
    Uses the SAMPLE standard deviation (pandas default, ddof=1), as everywhere
    else in the project.
    """
    series = pd.Series(values, dtype=float)
    return f"{series.mean():.{decimals}f} ± {series.std():.{decimals}f}"


def number_text(value, decimals):
    """A number with thousands commas, e.g. 134902275 -> "134,902,275"."""
    return f"{value:,.{decimals}f}"


def to_latex_cell(text, bold=False):
    """
    Turn a CSV cell into a LaTeX cell:
        "0.613 ± 0.007" -> "0.613 $\\pm$ 0.007"
        "134,902,275"   -> "134{,}902{,}275"  (no extra space after the commas)
        "–"             -> "--"               (LaTeX en dash)
    and make it bold if asked.
    """
    text = str(text)
    if text == DASH:
        return "--"
    text = text.replace(",", "{,}").replace("±", "$\\pm$")
    if bold:
        text = "\\textbf{" + text + "}"
    return text


def latex_table(header, rows, caption, label, note="", full_width=False, column_format=None):
    """
    Build the text of a booktabs LaTeX table (\\usepackage{booktabs} needed).
    header = list of column titles; rows = list of lists of LaTeX cells.
    full_width=True uses table* so a wide table spans both columns of a
    two-column paper.
    """
    environment = "table*" if full_width else "table"
    if column_format is None:
        column_format = "l" + "c" * (len(header) - 1)   # model names left, numbers centred
    lines = [
        "% Generated by src/build_paper_outputs.py -- needs \\usepackage{booktabs}",
        "\\begin{" + environment + "}[t]",
        "\\centering",
        "\\small",
        "\\caption{" + caption + "}",
        "\\label{" + label + "}",
        "\\begin{tabular}{" + column_format + "}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(row) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    if note:
        lines.append("\\par\\smallskip{\\footnotesize " + note + "}")
    lines.append("\\end{" + environment + "}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Step 1: load the runs of every model                                        #
# --------------------------------------------------------------------------- #

def load_model_runs(results_dir, model):
    """
    Find and read the run folders of ONE model.

    Returns a dictionary with
        seed_runs   list of (seed, folder) - what summarize_runs' helpers expect
        per_seed    DataFrame, one row per seed: every score + timing
        benchmark   the benchmark.json dictionary, or None
    For the single-run TF-IDF model, seed_runs has one entry with seed None.
    """
    results_dir = Path(results_dir)

    if model["prefix"] is None:
        # TF-IDF + LR: one folder, one metrics.json.
        folder = results_dir / model["single"]
        seed_runs = [(None, folder)]
    else:
        # A neural model: reuse summarize_runs.find_runs, which returns
        # {config: [(seed, folder), ...]}. The prefix already contains the
        # config (e.g. "cnn_tuned_f1sel"), so we split it back into
        # family ("cnn") and config ("tuned_f1sel").
        family, config = model["prefix"].split("_", 1)
        seed_runs = find_runs(results_dir, family).get(config, [])
        seeds = [seed for seed, _ in seed_runs]
        if seeds != EXPECTED_SEEDS:
            sys.exit(f"{model['prefix']}: expected seeds {EXPECTED_SEEDS}, found {seeds}")

    # One row per seed with the scores and the times stored in metrics.json.
    rows = []
    for seed, folder in seed_runs:
        metrics = read_json(folder / "metrics.json")
        row = {"seed": seed}
        for key, _csv_title, _tex_title in PERFORMANCE_COLUMNS:
            row[key] = metrics[key]
        row["train_time_sec"] = metrics["train_time_sec"]
        row["test_eval_time_sec"] = metrics["test_eval_time_sec"]
        rows.append(row)

    # The benchmark (speed / size), if this model has one.
    benchmark = None
    if model["benchmark"] is not None:
        benchmark = read_json(results_dir / model["benchmark"] / "benchmark.json")

    return {"seed_runs": seed_runs, "per_seed": pd.DataFrame(rows), "benchmark": benchmark}


def ensemble_predictions(seed_runs):
    """
    Build the 5-seed ENSEMBLE prediction table of one model:
    the same columns as a normal test_predictions.csv, but prob_* are the
    averages over the seeds and pred_label is the class with the highest
    average probability.

    (summarize_runs.ensemble_metrics does the same averaging but only returns
    the scores; we need the per-tweet table for analysis.py. Both results are
    compared in main(), so the two can never silently disagree.)
    """
    # keep_default_na=False keeps tweets such as "NA" as text (not as missing).
    tables = [pd.read_csv(folder / "test_predictions.csv", keep_default_na=False)
              for _, folder in seed_runs]
    first = tables[0]

    # Averaging only makes sense if row i is the same tweet in every file.
    for (_seed, folder), table in zip(seed_runs, tables):
        if not (np.array_equal(table["id"], first["id"])
                and np.array_equal(table["true_label"], first["true_label"])):
            sys.exit(f"{folder}/test_predictions.csv lists different tweets than the other seeds.")

    # Shape (seeds, tweets, 3) -> average over the seeds -> (tweets, 3).
    all_probs = np.stack([table[PROB_COLUMNS].to_numpy(dtype=float) for table in tables])
    mean_probs = all_probs.mean(axis=0)

    ensemble = first[["id", "text", "true_label"]].copy()
    ensemble["pred_label"] = mean_probs.argmax(axis=1)      # 0 = neg, 1 = neu, 2 = pos
    for column_number, column in enumerate(PROB_COLUMNS):
        ensemble[column] = mean_probs[:, column_number]
    return ensemble


# --------------------------------------------------------------------------- #
# Step 2: Table 1 - the dataset                                               #
# --------------------------------------------------------------------------- #

def make_table1(dataset_dir, out_dir):
    """
    Table 1: number of tweets per split, how many are negative / neutral /
    positive (count and %), and the average tweet length in words.
    The numbers come from data_loader.compute_dataset_stats.
    """
    splits = load_tweet_eval_sentiment(parquet_dir=dataset_dir)
    stats = compute_dataset_stats(splits)

    # Build a readable table: "7,093 (15.55%)" style cells.
    rows = []
    for _, split in stats.iterrows():
        rows.append({
            "split": split["split"].capitalize(),
            "tweets": number_text(split["total"], 0),
            "negative": f"{number_text(split['neg_count'], 0)} ({split['neg_pct']:.1f}%)",
            "neutral": f"{number_text(split['neu_count'], 0)} ({split['neu_pct']:.1f}%)",
            "positive": f"{number_text(split['pos_count'], 0)} ({split['pos_pct']:.1f}%)",
            "mean_words": f"{split['mean_tokens']:.1f}",
            "max_words": int(split["max_tokens"]),
        })

    # A "Total" row at the bottom (all three splits together).
    total = int(stats["total"].sum())
    total_row = {"split": "Total", "tweets": number_text(total, 0)}
    for label, column in [("negative", "neg_count"), ("neutral", "neu_count"), ("positive", "pos_count")]:
        count = int(stats[column].sum())
        total_row[label] = f"{number_text(count, 0)} ({100.0 * count / total:.1f}%)"
    total_row["mean_words"] = DASH
    total_row["max_words"] = DASH
    rows.append(total_row)
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "table1_dataset.csv", index=False)

    # LaTeX version ("%" must be escaped as "\%").
    header = ["Split", "Tweets", "Negative", "Neutral", "Positive", "Mean words", "Max words"]
    latex_rows = []
    for _, row in table.iterrows():
        latex_rows.append([to_latex_cell(value).replace("%", "\\%") for value in row])
    text = latex_table(
        header, latex_rows,
        caption=("TweetEval sentiment dataset: number of tweets and class distribution per split. "
                 "Words are whitespace-separated tokens."),
        label="tab:dataset")
    # A rule above the "Total" row makes it stand out.
    text = text.replace("\nTotal &", "\n\\midrule\nTotal &")
    (out_dir / "table1_dataset.tex").write_text(text, encoding="utf-8")
    print("Saved table1_dataset.csv and table1_dataset.tex")
    return table


# --------------------------------------------------------------------------- #
# Step 3: Table 2 - predictive performance                                    #
# --------------------------------------------------------------------------- #

def make_table2(runs, out_dir):
    """
    Table 2: one row per model. Every score is "mean ± std" over the 5 seeds
    (TF-IDF: its single value), plus the macro-F1 of the 5-seed ensemble.
    The best mean of every column is printed in bold in the .tex file.
    """
    csv_rows = []
    means = {}          # (model key, metric) -> mean, used to find the best values
    for model in MODELS:
        info = runs[model["key"]]
        per_seed = info["per_seed"]
        row = {"model": model["name"],
               "n_seeds": len(per_seed) if model["prefix"] else 1}
        for key, csv_title, _tex_title in PERFORMANCE_COLUMNS:
            # mean_std_cell (from summarize_runs) gives "0.613 ± 0.007", or the
            # single value rounded to 3 decimals for a one-run model.
            cell = mean_std_cell(per_seed[key])
            row[csv_title] = cell if isinstance(cell, str) else f"{cell:.3f}"
            means[(model["key"], key)] = per_seed[key].mean()
        if info["ensemble_metrics"] is None:
            row["macro_f1_ensemble"] = DASH
        else:
            row["macro_f1_ensemble"] = f"{info['ensemble_metrics']['macro_f1']:.3f}"
            means[(model["key"], "macro_f1_ensemble")] = info["ensemble_metrics"]["macro_f1"]
        csv_rows.append(row)
    table = pd.DataFrame(csv_rows)
    table.to_csv(out_dir / "table2_performance.csv", index=False)

    # Which model is best in each column? Compare the values as they are
    # SHOWN (3 decimals), so two values that look equal are both bold.
    metric_keys = [key for key, _c, _t in PERFORMANCE_COLUMNS] + ["macro_f1_ensemble"]
    best = {}
    for key in metric_keys:
        values = {model["key"]: round(means[(model["key"], key)], 3)
                  for model in MODELS if (model["key"], key) in means}
        best[key] = max(values.values())

    # LaTeX rows.
    latex_rows = []
    for model, (_, row) in zip(MODELS, table.iterrows()):
        cells = [latex_escape(model["name"])]
        for key, csv_title, _tex_title in PERFORMANCE_COLUMNS:
            is_best = round(means[(model["key"], key)], 3) == best[key]
            cells.append(to_latex_cell(row[csv_title], bold=is_best))
        ensemble_key = (model["key"], "macro_f1_ensemble")
        is_best = ensemble_key in means and round(means[ensemble_key], 3) == best["macro_f1_ensemble"]
        cells.append(to_latex_cell(row["macro_f1_ensemble"], bold=is_best))
        latex_rows.append(cells)

    header = ["Model"] + [tex for _k, _c, tex in PERFORMANCE_COLUMNS] + ["Macro-F1 (ens.)"]
    text = latex_table(
        header, latex_rows,
        caption=("Predictive performance on the TweetEval sentiment test set (12{,}284 tweets). "
                 "Neural models: mean $\\pm$ sample standard deviation over 5 random seeds; "
                 "Macro-F1 (ens.) averages the class probabilities of the 5 seeds. "
                 "TF-IDF + LR is deterministic and was run once. Best value per column in bold."),
        label="tab:performance",
        full_width=True)
    (out_dir / "table2_performance.tex").write_text(text, encoding="utf-8")
    print("Saved table2_performance.csv and table2_performance.tex")
    return table


# --------------------------------------------------------------------------- #
# Step 4: Table 3 - computational efficiency                                  #
# --------------------------------------------------------------------------- #

def make_table3(runs, out_dir):
    """
    Table 3: model size, training cost and inference speed.

    From metrics.json (one value per run, so mean ± std over the 5 runs):
        training time per run (s), test-set scoring time (s)
    From benchmark.json (measured once per model):
        parameters, checkpoint size, latency at batch size 1 and 32
        (mean ± std over repeated timings), throughput at batch size 1 and 32.
    TF-IDF + LR was not benchmarked (it runs on the CPU with scikit-learn), so
    it only has a training time and a test-scoring time.
    """
    rows = []
    for model in MODELS:
        info = runs[model["key"]]
        per_seed = info["per_seed"]
        bench = info["benchmark"]
        row = {"model": model["name"]}

        # Device: what the model ran on.
        row["device"] = DEVICE_TEXT if bench is not None else "CPU (scikit-learn)"
        if bench is not None and bench.get("device") != "mps":
            print(f"  [warning] {model['name']} benchmark device is {bench.get('device')}, not mps")

        # Size of the model (only for benchmarked models).
        if bench is None:
            row["total_params"] = DASH
            row["trainable_params"] = DASH
            row["checkpoint_size_mb"] = DASH
        else:
            row["total_params"] = number_text(bench["total_params"], 0)
            row["trainable_params"] = number_text(bench["trainable_params"], 0)
            row["checkpoint_size_mb"] = f"{bench['checkpoint_size_mb']:.1f}"

        # Training and test-scoring time from the runs.
        if model["prefix"] is None:
            # One run only: no std, and no "5 runs" total.
            row["train_time_per_run_s"] = f"{per_seed['train_time_sec'].iloc[0]:.1f}"
            row["train_time_5_runs_min"] = DASH
            row["test_scoring_time_s"] = f"{per_seed['test_eval_time_sec'].iloc[0]:.2f}"
        else:
            row["train_time_per_run_s"] = mean_std_text(per_seed["train_time_sec"], 1)
            row["train_time_5_runs_min"] = f"{per_seed['train_time_sec'].sum() / 60.0:.1f}"
            row["test_scoring_time_s"] = mean_std_text(per_seed["test_eval_time_sec"], 2)

        # Speed from the benchmark.
        if bench is None:
            for column in ["latency_bs1_ms", "latency_bs32_ms",
                           "throughput_bs1_tweets_per_s", "throughput_bs32_tweets_per_s"]:
                row[column] = DASH
        else:
            row["latency_bs1_ms"] = f"{bench['batch_1_mean_ms']:.2f} ± {bench['batch_1_std_ms']:.2f}"
            row["latency_bs32_ms"] = f"{bench['batch_32_mean_ms']:.2f} ± {bench['batch_32_std_ms']:.2f}"
            row["throughput_bs1_tweets_per_s"] = number_text(bench["batch_1_tweets_per_sec"], 0)
            row["throughput_bs32_tweets_per_s"] = number_text(bench["batch_32_tweets_per_sec"], 0)
        rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "table3_efficiency.csv", index=False)

    # LaTeX version (the device goes into the footnote instead of a column).
    header = ["Model", "Params", "Trainable", "Size (MB)", "Train/run (s)", "Train 5 runs (min)",
              "Test scoring (s)", "Lat.\\ BS=1 (ms)", "Lat.\\ BS=32 (ms)",
              "Thr.\\ BS=1 (tw/s)", "Thr.\\ BS=32 (tw/s)"]
    csv_columns = ["total_params", "trainable_params", "checkpoint_size_mb", "train_time_per_run_s",
                   "train_time_5_runs_min", "test_scoring_time_s", "latency_bs1_ms", "latency_bs32_ms",
                   "throughput_bs1_tweets_per_s", "throughput_bs32_tweets_per_s"]
    latex_rows = []
    for model, (_, row) in zip(MODELS, table.iterrows()):
        name = latex_escape(model["name"]) + ("$^{\\dagger}$" if model["prefix"] is None else "")
        latex_rows.append([name] + [to_latex_cell(row[column]) for column in csv_columns])

    note = ("All neural models were trained, tested and timed on one machine: an "
            + DEVICE_TEXT + ". Training and test-scoring times are mean $\\pm$ sample std over the "
            "5 seeded runs (training time includes the per-epoch validation passes). "
            "Latency is the time for one forward pass of a batch (mean $\\pm$ std over repeated "
            "timings); throughput is tweets per second. "
            "$^{\\dagger}$TF-IDF + LR runs on the CPU (scikit-learn) of the same machine, was run "
            "once, and its training time is the fit of the selected C only; it was not "
            "latency-benchmarked.")
    text = latex_table(
        header, latex_rows,
        caption="Computational efficiency of the compared models.",
        label="tab:efficiency",
        note=note,
        full_width=True)
    # Make the wide table fit the page width.
    text = text.replace("\\begin{tabular}", "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}")
    text = text.replace("\\end{tabular}", "\\end{tabular}}")
    text = text.replace("% Generated by src/build_paper_outputs.py -- needs \\usepackage{booktabs}",
                        "% Generated by src/build_paper_outputs.py -- needs \\usepackage{booktabs} "
                        "and \\usepackage{graphicx}")
    (out_dir / "table3_efficiency.tex").write_text(text, encoding="utf-8")
    print("Saved table3_efficiency.csv and table3_efficiency.tex")
    return table


# --------------------------------------------------------------------------- #
# Step 5: stage one folder per model for analysis.py                          #
# --------------------------------------------------------------------------- #

def stage_model_folders(runs, staging_dir):
    """
    Write outputs/paper_models/<model>/{test_predictions.csv, metrics.json,
    benchmark.json} in the format analysis.py expects (see the top of this file).
    """
    if staging_dir.exists():
        shutil.rmtree(staging_dir)            # start clean every time

    for model in MODELS:
        info = runs[model["key"]]
        folder = staging_dir / model["key"]
        folder.mkdir(parents=True)
        per_seed = info["per_seed"]

        # (a) test_predictions.csv: the ensemble (TF-IDF: its own single file).
        info["predictions"].to_csv(folder / "test_predictions.csv", index=False)

        # (b) metrics.json: 5-seed MEAN scores + mean times + ensemble confusion matrix.
        metrics = {key: float(per_seed[key].mean()) for key, _c, _t in PERFORMANCE_COLUMNS}
        metrics["train_time_sec"] = float(per_seed["train_time_sec"].mean())
        metrics["test_eval_time_sec"] = float(per_seed["test_eval_time_sec"].mean())
        prediction_scores = evaluate_predictions(info["predictions"]["true_label"].to_numpy(),
                                                 info["predictions"]["pred_label"].to_numpy())
        metrics["confusion_matrix"] = prediction_scores["confusion_matrix"]
        metrics["model_name"] = model["key"]
        metrics["n_seeds"] = len(per_seed) if model["prefix"] else 1
        metrics["_note"] = ("Scores and times are 5-seed MEANS (single run for TF-IDF); "
                            "confusion_matrix and test_predictions.csv are the 5-seed ENSEMBLE. "
                            "Staged by src/build_paper_outputs.py.")
        write_json(metrics, folder / "metrics.json")

        # (c) benchmark.json: copied unchanged (TF-IDF has none).
        if info["benchmark"] is not None:
            write_json(info["benchmark"], folder / "benchmark.json")
    print(f"Staged {len(MODELS)} model folders in {staging_dir}")


# --------------------------------------------------------------------------- #
# Step 6: redraw the two figures for the paper layout                         #
# --------------------------------------------------------------------------- #
# analysis.py draws its figures for about four models: the confusion matrices
# in ONE row (with 7 models that strip is ~13 inches wide, so the text becomes
# unreadably small once the figure is shrunk to the page width), and the
# F1-vs-latency labels at a fixed offset (with 7 models the labels of the
# close-together RNNs overlap). We therefore draw both figures again here,
# under the SAME file names, with the same style, colours and markers as
# analysis.py (we reuse its helper functions and constants), but with:
#   * the confusion matrices in a 2 x 4 grid that fits the page width, and
#   * hand-placed labels, seed-std error bars on Macro-F1, and the TF-IDF
#     baseline as a dashed reference line in the F1-vs-latency plot.

# Where to put each model's label in the F1-vs-latency plot, as
# (x offset, y offset) in points and the horizontal alignment of the text.
LABEL_POSITIONS = {
    "cnn": ((-7, 0), "right"),
    "unilstm": ((-5, -8), "right"),
    "unigru": ((-5, 6), "right"),
    "bilstm": ((7, -2), "left"),
    "bigru": ((6, 4), "left"),
    "bertweet": ((-7, -2), "right"),
}


def plot_f1_vs_latency(runs, out_dir):
    """
    Scatter plot: x = latency for ONE tweet (batch size 1, log scale),
    y = 5-seed mean Macro-F1 (%). Vertical bars = std over the 5 seeds;
    horizontal bars = std over the repeated latency timings. TF-IDF has no
    latency, so it is shown as a dashed horizontal reference line.
    """
    import matplotlib.pyplot as plt   # analysis.py already selected the "Agg" backend

    analysis.use_paper_style()
    figure, axis = plt.subplots(figsize=(3.4, 2.6))   # one column of a two-column paper

    for model_number, model in enumerate(MODELS):
        info = runs[model["key"]]
        f1_values = 100.0 * info["per_seed"]["macro_f1"]
        if info["benchmark"] is None:
            # TF-IDF + LR: dashed line at its Macro-F1 across the whole plot.
            axis.axhline(f1_values.mean(), color="0.45", linestyle="--", linewidth=0.8, zorder=1)
            axis.text(0.98, f1_values.mean() + 0.3, f"{model['name']} (CPU, no latency benchmark)",
                      transform=axis.get_yaxis_transform(), ha="right", va="bottom",
                      fontsize=6.5, color="0.35")
            continue
        bench = info["benchmark"]
        colour = analysis.MODEL_COLOURS[model_number % len(analysis.MODEL_COLOURS)]
        marker = analysis.MODEL_MARKERS[model_number % len(analysis.MODEL_MARKERS)]
        x = bench["batch_1_per_tweet_ms"]
        y = f1_values.mean()
        axis.errorbar(x, y, xerr=bench["batch_1_std_ms"], yerr=f1_values.std(),
                      fmt=marker, color=colour, markersize=5.5, markeredgecolor="white",
                      markeredgewidth=0.5, elinewidth=0.8, capsize=1.5, zorder=3)
        offset, alignment = LABEL_POSITIONS.get(model["key"], ((5, 4), "left"))
        axis.annotate(model["name"], (x, y), xytext=offset, textcoords="offset points",
                      ha=alignment, va="center", fontsize=7, color="0.1")

    axis.set_xscale("log")
    axis.set_xlim(0.3, 15)
    axis.set_ylim(57, 73)
    axis.set_xlabel("Inference latency, batch size 1 (ms per tweet, log scale)")
    axis.set_ylabel("Macro-F1 (%), mean of 5 seeds")
    axis.grid(True, which="major", color="0.9", linewidth=0.6, zorder=0)
    analysis.save_figure(figure, out_dir, "fig_f1_vs_latency")


def plot_confusion_matrices(runs, out_dir):
    """
    Row-normalised confusion matrices of the 5-seed ENSEMBLE predictions
    (TF-IDF: its single run), in a 2 x 4 grid; the 8th cell holds the colour
    bar. Diagonal cell of a row = recall of that class.
    """
    import matplotlib.pyplot as plt

    analysis.use_paper_style()
    class_names = ["negative", "neutral", "positive"]
    figure, axes = plt.subplots(2, 4, figsize=(7.0, 3.9))   # full text width
    image = None
    for panel_number, model in enumerate(MODELS):
        axis = axes.flat[panel_number]
        predictions = runs[model["key"]]["predictions"]
        matrix = np.array(evaluate_predictions(predictions["true_label"].to_numpy(),
                                               predictions["pred_label"].to_numpy())["confusion_matrix"],
                          dtype=float)
        matrix = analysis.normalise_rows(matrix)
        image = axis.imshow(matrix, cmap="Blues", vmin=0.0, vmax=1.0)   # same scale everywhere

        # The value in every cell (white on dark cells so it stays readable).
        for true_label in range(3):
            for predicted_label in range(3):
                value = matrix[true_label, predicted_label]
                axis.text(predicted_label, true_label, f"{value:.2f}", ha="center", va="center",
                          fontsize=7, color="white" if value > 0.6 else "black")

        axis.set_title(model["name"], fontsize=8)
        # Class names only on the left column (y) and bottom row (x) of
        # panels; the other panels use the same order.
        row, column = divmod(panel_number, 4)
        axis.set_xticks(range(3), class_names if row == 1 else [],
                        rotation=30, ha="right", rotation_mode="anchor")
        axis.set_yticks(range(3), class_names if column == 0 else [])
        if column == 0:
            axis.set_ylabel("True label")
        if row == 1:
            axis.set_xlabel("Predicted label")
        axis.tick_params(length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)

    # The 8th cell: no matrix, just the colour bar.
    last = axes.flat[7]
    last.axis("off")
    colour_axis = last.inset_axes([0.2, 0.0, 0.09, 1.0])
    colour_bar = figure.colorbar(image, cax=colour_axis)
    colour_bar.set_label("Row-normalised share\n(diagonal = recall)", fontsize=7)
    colour_bar.outline.set_visible(False)
    figure.tight_layout(w_pad=0.4, h_pad=0.8)
    analysis.save_figure(figure, out_dir, "fig_confusion_matrices")


# --------------------------------------------------------------------------- #
# Step 7: summary.md and README.md                                            #
# --------------------------------------------------------------------------- #

def fix_summary(out_dir, staging_dir):
    """
    analysis.py's summary.md describes the staged folders. Here we
      * add a short note saying where the numbers come from,
      * explain the (expected) warnings about TF-IDF having no benchmark,
      * rebuild its file list, because Table 1 and README.md are added later
        and Tables 2/3 were replaced by this script.
    """
    path = out_dir / "summary.md"
    text = path.read_text(encoding="utf-8")

    note = (
        "# Paper results summary\n\n"
        "Built by `src/build_paper_outputs.py` (which runs `src/analysis.py` on the staged "
        f"per-model folders in `{staging_dir}`). All models were trained, tested and timed on the "
        f"same machine: {DEVICE_TEXT}; TF-IDF + LR runs on that machine's CPU.\n\n"
        "- **Scores** (Macro-F1, accuracy, per-class F1 below, Table 2 and the F1-vs-latency "
        "figure) are **5-seed means** (seeds 100-104; TF-IDF + LR: one deterministic run). "
        "Below they are shown as percentages; Table 2 shows the same values as fractions "
        "with the sample std.\n"
        "- **Confusion matrices and the error analysis** (disagreements, pairwise agreement, "
        "category accuracy) use the **5-seed ensemble predictions** (class probabilities averaged "
        "over the 5 seeds, then argmax).\n"
        "- \"Fastest training\" below is the mean training time of ONE run.\n"
        "- Tables 2 and 3 in this folder are the mean ± std versions written by "
        "`build_paper_outputs.py` (they replace the versions `analysis.py` writes). The two "
        "figures are also redrawn by `build_paper_outputs.py` with a seven-model layout.\n"
    )
    # Replace analysis.py's title line with our note.
    text = text.replace("# Phase-3 analysis summary\n", note, 1)

    # Explain the expected TF-IDF warnings.
    text = text.replace(
        "## Warnings\n",
        "## Warnings\n\nThe warnings about `tfidf_lr` having no `benchmark.json` are expected: "
        "TF-IDF + LR was not latency-benchmarked, so it has no point in the F1-vs-latency figure "
        "and only training / test-scoring times in Table 3.\n", 1)

    # Cut off the old "## Files" list and write the real one.
    text = text.split("## Files")[0].rstrip() + "\n\n## Files\n\n"
    for file in sorted(out_dir.iterdir()):
        text += f"- `{file.name}`\n"
    if not (out_dir / "README.md").exists():
        text += "- `README.md`\n"
    path.write_text(text, encoding="utf-8")
    print("Updated summary.md")


def write_readme(out_dir, args):
    """results/paper/README.md: one line per file + the rebuild command."""
    lines = [
        "# Paper tables, figures and error analysis",
        "",
        "Everything in this folder is generated by `src/build_paper_outputs.py` from the "
        f"same-machine results in `{args.results_dir}` ({DEVICE_TEXT}). Do not edit by hand.",
        "",
        "Scores are 5-seed means ± sample std (seeds 100-104) of the main configuration of each model "
        "(CNN / LSTMs / GRUs: tuned, best epoch by validation macro-F1; BERTweet: default "
        "hyper-parameters, best epoch by validation macro-F1; TF-IDF + LR: one run). "
        "Confusion matrices and the error analysis use the 5-seed ensemble predictions.",
        "",
        "## Rebuild (from the repository root)",
        "",
        "```bash",
        ".venv/bin/python src/build_paper_outputs.py",
        "```",
        "",
        f"(defaults: `--results_dir {args.results_dir} --out_dir {args.out_dir} "
        f"--sample_n {args.sample_n} --seed {args.seed}`). The folder is deleted and rebuilt; "
        f"the per-model input folders for `analysis.py` are staged in `{args.staging_dir}/` "
        "(git-ignored).",
        "",
        "## Files",
        "",
    ]
    for name in sorted([path.name for path in out_dir.iterdir()] + ["README.md"]):
        description = FILE_DESCRIPTIONS.get(name)
        if description is None:
            # A new file appeared (e.g. analysis.py was extended): flag it so
            # someone adds a description above.
            print(f"  [warning] no README description for {name}")
            description = "(no description yet - add one to FILE_DESCRIPTIONS)"
        lines.append(f"- `{name}` - {description}")
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Saved README.md")


# --------------------------------------------------------------------------- #
# Main program                                                                #
# --------------------------------------------------------------------------- #

def parse_args():
    parser = argparse.ArgumentParser(description="Build every table, figure and error-analysis "
                                                 "file of the paper into one folder.")
    parser.add_argument("--results_dir", default="results/apple_m5",
                        help="folder with the run folders and benchmark folders")
    parser.add_argument("--out_dir", default="results/paper",
                        help="output folder (deleted and rebuilt)")
    parser.add_argument("--staging_dir", default="outputs/paper_models",
                        help="where the per-model folders for analysis.py are written (git-ignored)")
    parser.add_argument("--dataset_dir", default="dataset/sentiment",
                        help="folder with the TweetEval parquet files")
    parser.add_argument("--sample_n", type=int, default=100,
                        help="number of tweets in disagreements_sample.csv")
    parser.add_argument("--seed", type=int, default=42,
                        help="random seed for the disagreement sample")
    return parser.parse_args()


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    staging_dir = Path(args.staging_dir)

    # Start with an empty output folder so no stale file survives.
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    # 1. Load every model's runs, build its ensemble and check it.
    runs = {}
    for model in MODELS:
        print(f"Loading {model['name']}")
        info = load_model_runs(results_dir, model)
        if model["prefix"] is None:
            # TF-IDF: its own predictions, no ensemble.
            folder = info["seed_runs"][0][1]
            info["predictions"] = pd.read_csv(folder / "test_predictions.csv", keep_default_na=False)
            info["ensemble_metrics"] = None
        else:
            info["predictions"] = ensemble_predictions(info["seed_runs"])
            # Score the ensemble twice - from our table and with summarize_runs'
            # own ensemble_metrics() - and make sure both agree.
            ours = evaluate_predictions(info["predictions"]["true_label"].to_numpy(),
                                        info["predictions"]["pred_label"].to_numpy())
            reference = ensemble_metrics(info["seed_runs"])
            if abs(ours["macro_f1"] - reference["macro_f1"]) > 1e-12:
                sys.exit(f"{model['name']}: ensemble macro-F1 mismatch {ours['macro_f1']} "
                         f"vs {reference['macro_f1']}")
            info["ensemble_metrics"] = ours
        runs[model["key"]] = info

    # 2. Stage the per-model folders and run analysis.py on them. analysis.py
    #    only knows a few pretty names, so we tell it ours first.
    stage_model_folders(runs, staging_dir)
    for model in MODELS:
        analysis.PRETTY_MODEL_NAMES[model["key"]] = model["name"]
    print("\nRunning analysis.py ...")
    analysis.run_analysis(str(staging_dir), str(out_dir), sample_size=args.sample_n,
                          seed=args.seed, models=[model["key"] for model in MODELS])
    print()

    # 3. Our tables. Tables 2 and 3 OVERWRITE the files analysis.py just wrote
    #    under the same names, so only the mean ± std versions remain.
    make_table1(args.dataset_dir, out_dir)
    table2 = make_table2(runs, out_dir)
    table3 = make_table3(runs, out_dir)

    # 4. Redraw the two figures for 7 models (same file names; see Step 6).
    plot_f1_vs_latency(runs, out_dir)
    plot_confusion_matrices(runs, out_dir)

    # 5. summary.md note + file list, then README.md.
    fix_summary(out_dir, staging_dir)
    write_readme(out_dir, args)

    # 6. Show the two main tables on screen.
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print("\nTable 2\n", table2.to_string(index=False))
        print("\nTable 3\n", table3.to_string(index=False))
    print(f"\nDone. Everything is in {out_dir}/")


if __name__ == "__main__":
    main()
