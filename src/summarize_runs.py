"""
summarize_runs.py  -  Build the team's final comparison table
==============================================================

WHAT THIS SCRIPT DOES
---------------------
It reads the saved results of many training runs (one folder per run) and
builds ONE table that compares the models. The table has exactly the same
format as Member A's original CNN table (made in CNN_Pipeline.ipynb,
cells 11-14), so every model family (CNN, BERTweet, ...) is reported the same
way and the tables can be pasted side by side in the paper.

WHERE THE INPUT COMES FROM
--------------------------
Every final run lives in its own folder inside --results_dir:

    <results_dir>/<prefix>_<config>_s<seed>/metrics.json
    <results_dir>/<prefix>_<config>_s<seed>/test_predictions.csv
    <results_dir>/<prefix>_<config>_s<seed>/training_log.json   (optional)

    prefix  = the model family, e.g. "cnn" or "bertweet"
    config  = one of  tuned           tuned hyper-parameters, best epoch picked by val macro-recall
                      tuned_f1sel     tuned hyper-parameters, best epoch picked by val macro-F1
                      baseline        default hyper-parameters, picked by val macro-recall
                      baseline_f1sel  default hyper-parameters, picked by val macro-F1
    seed    = the random seed of that run, e.g. 100

Example: results/apple_m5/cnn_tuned_f1sel_s103/metrics.json

A family does NOT need all four configs. The script looks at the folders that
really exist and only makes columns for those (e.g. BERTweet may only have
"baseline" and "baseline_f1sel").

WHAT THE TABLE LOOKS LIKE
-------------------------
Rows = metrics (always in this order):
    accuracy, macro_recall, macro_f1, f1_negative, f1_neutral, f1_positive,
    f1_pos_neg_avg   (= (f1_negative + f1_positive) / 2, SemEval's extra score)

Columns = models. For every family, in this order (only those that exist):
    "<Name> tuned, F1-selected (N seeds)"            mean ± std over the seeds
    "<Name> tuned, F1-selected (N-seed ensemble)"    one number (see below)
    "<Name> tuned, recall-selected (N seeds)"
    "<Name> default HP, F1-selected (N seeds)"
    "<Name> default HP, recall-selected (N seeds)"
followed by any single-run models given with --extra (e.g. TF-IDF + LR).

    * "mean ± std" cells look like "0.605 ± 0.010". The std is the normal
      pandas sample standard deviation (ddof=1), exactly as in the notebook.
    * Single numbers (ensemble, single-run models) are rounded to 3 decimals.
    * The ENSEMBLE averages the predicted probabilities (prob_neg, prob_neu,
      prob_pos) of all seeds for every test tweet, then picks the class with
      the highest average probability. It is scored with the team's
      eval_utils.evaluate_predictions, so the numbers are computed the same
      way as for every other model.

HOW TO RUN (from the repository root)
-------------------------------------
    # The original Colab runs (CNN, LSTM/GRU, TF-IDF baseline):
    python src/summarize_runs.py --results_dir results/colab --family cnn=CNN \\
        --family unilstm=Uni-LSTM --family bilstm=Bi-LSTM \\
        --family unigru=Uni-GRU --family bigru=Bi-GRU \\
        --extra "TF-IDF + LR (C picked on val)=results/colab/tfidf_lr_gloveTok/metrics.json" \\
        --out results/colab/final_table.csv --latex

    # Several families side by side, plus a LaTeX copy of the table:
    python src/summarize_runs.py --results_dir results/apple_m5 \\
        --family cnn=CNN --family unilstm=Uni-LSTM --family bilstm=Bi-LSTM \\
        --family unigru=Uni-GRU --family bigru=Bi-GRU --family bertweet=BERTweet \\
        --extra "TF-IDF + LR (C picked on val)=results/apple_m5/tfidf_lr_gloveTok/metrics.json" \\
        --out results/apple_m5/final_table.csv --latex

    # Also (re)build the per-run CSVs  <prefix>_final_runs.csv  and
    # <prefix>_final_runs_all.csv  inside --results_dir:
    python src/summarize_runs.py --results_dir results/apple_m5 --family cnn=CNN --write_runs_csv

OPTIONS IN SHORT
----------------
    --results_dir DIR          folder that holds the run folders (default: results/apple_m5)
    --family PREFIX=NAME       one model family; repeat for more; left-to-right order
    --extra "LABEL=PATH"       one single-run model (path to its metrics.json); repeatable
    --ensemble_config CONFIG   which config gets an ensemble column:
                               "auto" (default) = tuned_f1sel if it exists,
                               otherwise baseline_f1sel; "none" = no ensemble;
                               or a config name such as "tuned" or "baseline_f1sel"
    --out FILE                 where to save the table (default: <results_dir>/final_table.csv)
    --latex [FILE]             also save a booktabs LaTeX table (default: same name as --out, .tex)
    --write_runs_csv           also (re)build the per-run CSV files (see above)

Labels everywhere: 0 = negative, 1 = neutral, 2 = positive.
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# The team's shared scoring function lives in src/eval_utils.py. We add the
# folder of THIS file (src/) to Python's search path so that the import works
# no matter which folder the script is started from.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_utils import evaluate_predictions  # noqa: E402


# --------------------------------------------------------------------------- #
# Fixed settings (the same as in Member A's notebook)                         #
# --------------------------------------------------------------------------- #

# The six metrics that come straight from metrics.json, in table order.
METRICS = ["accuracy", "macro_recall", "macro_f1",
           "f1_negative", "f1_neutral", "f1_positive"]

# The 7th row: the average of the negative and positive F1 scores.
POS_NEG_ROW = "f1_pos_neg_avg"

# All rows of the final table, top to bottom.
TABLE_ROWS = METRICS + [POS_NEG_ROW]

# The order in which the configs appear as columns (left to right) inside one
# family. This is the order Member A used in results/colab/final_table.csv.
CONFIG_ORDER = ["tuned_f1sel", "tuned", "baseline_f1sel", "baseline"]

# The order of the configs in the per-run CSV files. This is the order Member
# A's notebook wrote them: first the recall-selected runs (cell 10), then the
# F1-selected runs (cell 13).
RUNS_CSV_ORDER = ["tuned", "baseline", "baseline_f1sel", "tuned_f1sel"]

# Configs whose best epoch was picked by validation macro-RECALL. Only these
# go into <prefix>_final_runs.csv (the "all" file has every config).
RECALL_SELECTED = ["tuned", "baseline"]

# Columns of the per-run CSV files (same as results/colab/cnn_final_runs_all.csv).
RUNS_CSV_COLUMNS = ["config", "seed", "val_macro_recall", "val_macro_f1"] + METRICS

# The three probability columns written by eval_utils.run_evaluation.
PROB_COLUMNS = ["prob_neg", "prob_neu", "prob_pos"]


# --------------------------------------------------------------------------- #
# Small helpers                                                               #
# --------------------------------------------------------------------------- #

def read_json(path):
    """Open a .json file and return its content as a Python dictionary."""
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def mean_std_cell(values):
    """
    Turn a list of numbers (one per seed) into the text "mean ± std".

    pandas' .std() uses the SAMPLE standard deviation (ddof=1), which is what
    the notebook used, so we use pandas here too to get identical numbers.
    With only ONE seed a standard deviation does not exist, so we just show
    the single value rounded to 3 decimals.
    """
    series = pd.Series(values, dtype=float)
    if len(series) == 1:
        return round(float(series.iloc[0]), 3)
    return f"{series.mean():.3f} ± {series.std():.3f}"


def single_value_column(metrics):
    """
    Build one table column for a model that has ONE set of scores
    (an ensemble, or a single-run model such as TF-IDF + LR).
    Every value is rounded to 3 decimals, as in the notebook.
    """
    column = {name: round(metrics[name], 3) for name in METRICS}
    # The 7th row is computed from the UNrounded scores, then rounded.
    column[POS_NEG_ROW] = round((metrics["f1_negative"] + metrics["f1_positive"]) / 2, 3)
    return column


def describe_config(config):
    """
    Turn a config name into the words used in the column titles.

        "tuned"          -> "tuned, recall-selected"
        "tuned_f1sel"    -> "tuned, F1-selected"
        "baseline"       -> "default HP, recall-selected"
        "baseline_f1sel" -> "default HP, F1-selected"
    """
    hyper_params = "tuned" if config.startswith("tuned") else "default HP"
    selection = "F1-selected" if config.endswith("_f1sel") else "recall-selected"
    return f"{hyper_params}, {selection}"


# --------------------------------------------------------------------------- #
# Step 1: find the run folders of one family                                  #
# --------------------------------------------------------------------------- #

def find_runs(results_dir, prefix):
    """
    Look inside results_dir for folders named <prefix>_<config>_s<seed>
    that contain a metrics.json file.

    Returns a dictionary   config -> sorted list of (seed, folder path)
    e.g. {"tuned": [(100, Path(...)), (101, Path(...)), ...], ...}
    Configs without any folder are simply not in the dictionary.
    """
    # A "regular expression" that matches e.g. "cnn_tuned_f1sel_s103".
    # The longer names (with _f1sel) are listed first so that they win.
    pattern = re.compile(
        "^" + re.escape(prefix)
        + r"_(?P<config>tuned_f1sel|baseline_f1sel|tuned|baseline)_s(?P<seed>\d+)$"
    )

    runs = {}
    for folder in sorted(Path(results_dir).iterdir()):
        match = pattern.match(folder.name)
        if not folder.is_dir() or match is None:
            continue                              # not a run folder of this family
        if not (folder / "metrics.json").exists():
            print(f"  [skip] {folder} has no metrics.json")
            continue
        config = match.group("config")
        seed = int(match.group("seed"))
        runs.setdefault(config, []).append((seed, folder))

    # Sort every list by seed number (100, 101, 102, ...).
    for config in runs:
        runs[config].sort()
    return runs


# --------------------------------------------------------------------------- #
# Step 2: the mean ± std columns                                              #
# --------------------------------------------------------------------------- #

def seed_scores_table(seed_runs):
    """
    Read metrics.json of every seed of ONE config and put the scores in a
    small DataFrame: one row per seed, one column per metric.
    """
    rows = []
    for seed, folder in seed_runs:
        metrics = read_json(folder / "metrics.json")
        rows.append({"seed": seed, **{name: metrics[name] for name in METRICS}})
    return pd.DataFrame(rows)


def mean_std_column(seed_runs):
    """
    Build the "mean ± std" column for ONE config (all its seeds together).
    """
    scores = seed_scores_table(seed_runs)
    column = {name: mean_std_cell(scores[name]) for name in METRICS}

    # f1_pos_neg_avg is computed for EACH seed first, and only then averaged
    # (exactly as the notebook's pn() function did).
    pos_neg_per_seed = (scores["f1_negative"] + scores["f1_positive"]) / 2
    column[POS_NEG_ROW] = mean_std_cell(pos_neg_per_seed)
    return column


# --------------------------------------------------------------------------- #
# Step 3: the ensemble column                                                 #
# --------------------------------------------------------------------------- #

def ensemble_metrics(seed_runs):
    """
    Combine all seeds of one config into one "ensemble" model:
      1. read test_predictions.csv of every seed,
      2. check that all files list the same tweets in the same order,
      3. average the three class probabilities over the seeds,
      4. predict the class with the highest average probability,
      5. score these predictions with the team's evaluate_predictions().
    """
    tables = [pd.read_csv(folder / "test_predictions.csv") for _, folder in seed_runs]
    first = tables[0]

    # Safety check: averaging only makes sense if row i is the same tweet in
    # every file. We compare the tweet ids and the true labels.
    for (seed, folder), table in zip(seed_runs, tables):
        same_ids = np.array_equal(table["id"].to_numpy(), first["id"].to_numpy())
        same_labels = np.array_equal(table["true_label"].to_numpy(),
                                     first["true_label"].to_numpy())
        if not (same_ids and same_labels):
            raise ValueError(f"{folder}/test_predictions.csv does not list the same "
                             f"tweets (ids / true labels) as the other seeds.")

    # Shape (number of seeds, number of tweets, 3) -> mean over the seeds.
    all_probs = np.stack([table[PROB_COLUMNS].to_numpy() for table in tables])
    mean_probs = all_probs.mean(axis=0)
    predictions = mean_probs.argmax(axis=1)       # 0 = neg, 1 = neu, 2 = pos

    return evaluate_predictions(first["true_label"].to_numpy(), predictions)


def choose_ensemble_config(requested, available_configs):
    """
    Decide which config of a family gets an ensemble column.

        "none"  -> no ensemble column
        "auto"  -> tuned_f1sel if it exists, otherwise baseline_f1sel
                   (Member A's table used tuned_f1sel)
        a name  -> that config, if this family has it
    Returns the config name, or None for "no ensemble".
    """
    if requested == "none":
        return None
    if requested == "auto":
        for candidate in ["tuned_f1sel", "baseline_f1sel"]:
            if candidate in available_configs:
                return candidate
        return None
    if requested in available_configs:
        return requested
    print(f"  [note] --ensemble_config {requested}: this family has no such runs, "
          f"so no ensemble column is added.")
    return None


# --------------------------------------------------------------------------- #
# Step 4: all columns of one family                                           #
# --------------------------------------------------------------------------- #

def family_columns(results_dir, prefix, display_name, ensemble_request):
    """
    Build every column of one model family, in the left-to-right order of
    CONFIG_ORDER, with the ensemble column right after the config it uses.
    Returns a list of (column title, column dictionary).
    """
    runs = find_runs(results_dir, prefix)
    if not runs:
        print(f"  [warning] no run folders '{prefix}_<config>_s<seed>' found in {results_dir}")
        return []

    for config in CONFIG_ORDER:
        if config in runs:
            seeds = [seed for seed, _ in runs[config]]
            print(f"  {prefix}_{config}: {len(seeds)} seed(s) {seeds}")

    ensemble_config = choose_ensemble_config(ensemble_request, runs)
    columns = []
    for config in CONFIG_ORDER:
        if config not in runs:
            continue                              # this family has no such runs
        seed_runs = runs[config]
        n_seeds = len(seed_runs)
        words = describe_config(config)
        seed_word = "seed" if n_seeds == 1 else "seeds"

        # (a) the mean ± std column
        title = f"{display_name} {words} ({n_seeds} {seed_word})"
        columns.append((title, mean_std_column(seed_runs)))

        # (b) the ensemble column (only for the chosen config, and only if
        #     there are at least two seeds to combine)
        if config == ensemble_config:
            if n_seeds < 2:
                print(f"  [note] {prefix}_{config} has only one seed: no ensemble column.")
            else:
                title = f"{display_name} {words} ({n_seeds}-seed ensemble)"
                columns.append((title, single_value_column(ensemble_metrics(seed_runs))))
    return columns


# --------------------------------------------------------------------------- #
# Optional: the per-run CSV files (<prefix>_final_runs*.csv)                  #
# --------------------------------------------------------------------------- #

def find_validation_scores(folder):
    """
    Look for the run's validation scores in <folder>/training_log.json.
    Different training scripts save them under different names, so we try
    several places, from most to least specific:
        1. top-level keys  best_val_macro_recall / best_val_macro_f1
        2. top-level keys  val_macro_recall / val_macro_f1
        3. the "history" list: the entry of the "best_epoch"
    Returns (val_macro_recall, val_macro_f1); a value that cannot be found
    is NaN ("not a number" = empty cell in the CSV).
    """
    found = {"macro_recall": math.nan, "macro_f1": math.nan}
    log_path = folder / "training_log.json"
    if not log_path.exists():
        return found["macro_recall"], found["macro_f1"]

    log = read_json(log_path)
    for metric in found:
        for key in [f"best_val_{metric}", f"val_{metric}"]:
            if isinstance(log.get(key), (int, float)):
                found[metric] = float(log[key])
                break

    # Still missing? Try the per-epoch history at the best epoch.
    best_epoch = log.get("best_epoch")
    for entry in log.get("history", []) or []:
        if isinstance(entry, dict) and entry.get("epoch") == best_epoch:
            for metric in found:
                value = entry.get(f"val_{metric}")
                if math.isnan(found[metric]) and isinstance(value, (int, float)):
                    found[metric] = float(value)
    return found["macro_recall"], found["macro_f1"]


def write_runs_csv(results_dir, prefix):
    """
    (Re)build  <prefix>_final_runs_all.csv  (every config) and
               <prefix>_final_runs.csv      (recall-selected configs only)
    from the per-run metrics.json files, in Member A's column format.

    metrics.json has no validation scores, so they are taken from each run's
    training_log.json. If a run has no training log, the value already stored
    in an existing <prefix>_final_runs_all.csv / _final_runs.csv is kept
    (so re-running this never throws away numbers it cannot recompute).
    """
    results_dir = Path(results_dir)
    all_path = results_dir / f"{prefix}_final_runs_all.csv"
    recall_path = results_dir / f"{prefix}_final_runs.csv"

    # Old validation scores, keyed by (config, seed), from the existing files.
    old_val = {}
    for old_path in [recall_path, all_path]:
        if old_path.exists():
            old = pd.read_csv(old_path)
            for _, row in old.iterrows():
                old_val[(row["config"], int(row["seed"]))] = (
                    row.get("val_macro_recall", math.nan), row.get("val_macro_f1", math.nan))

    runs = find_runs(results_dir, prefix)
    rows = []
    for config in RUNS_CSV_ORDER:
        for seed, folder in runs.get(config, []):
            metrics = read_json(folder / "metrics.json")
            val_recall, val_f1 = find_validation_scores(folder)
            old_recall, old_f1 = old_val.get((config, seed), (math.nan, math.nan))
            rows.append({
                "config": config,
                "seed": seed,
                "val_macro_recall": old_recall if math.isnan(val_recall) else val_recall,
                "val_macro_f1": old_f1 if math.isnan(val_f1) else val_f1,
                **{name: metrics[name] for name in METRICS},
            })

    if not rows:
        print(f"  [warning] no runs for '{prefix}': per-run CSVs not written.")
        return
    all_runs = pd.DataFrame(rows, columns=RUNS_CSV_COLUMNS)
    all_runs.to_csv(all_path, index=False)
    print(f"  Saved {all_path}  ({len(all_runs)} runs)")

    recall_runs = all_runs[all_runs["config"].isin(RECALL_SELECTED)]
    if len(recall_runs) > 0:
        recall_runs.to_csv(recall_path, index=False)
        print(f"  Saved {recall_path}  ({len(recall_runs)} runs)")


# --------------------------------------------------------------------------- #
# Optional: LaTeX version of the table                                        #
# --------------------------------------------------------------------------- #

def latex_escape(text):
    """Make text safe for LaTeX (e.g. "TF-IDF & LR_1" -> "TF-IDF \\& LR\\_1")."""
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
                    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(replacements.get(character, character) for character in str(text))


def write_latex(table, path):
    """
    Save the table as a LaTeX "booktabs" table (add \\usepackage{booktabs} to
    the paper). Models become ROWS here and metrics COLUMNS, because a paper
    page is narrow and there are usually more models than metrics.
    """
    flipped = table.T                              # rows = models, columns = metrics
    header = ["Model"] + [latex_escape(name) for name in flipped.columns]
    lines = [
        "% Generated by src/summarize_runs.py -- needs \\usepackage{booktabs}",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{l" + "c" * len(flipped.columns) + "}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        "\\midrule",
    ]
    for model, values in flipped.iterrows():
        cells = [latex_escape(model)]
        for value in values:
            # "0.605 ± 0.010" -> "0.605 $\pm$ 0.010"; plain numbers as 0.618
            if isinstance(value, str):
                cells.append(value.replace("±", "$\\pm$"))
            else:
                cells.append(f"{value:.3f}")
        lines.append(" & ".join(cells) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Test-set results (mean $\\pm$ sample std over seeds, or a single value "
        "for ensembles and single-run models).}",
        "\\label{tab:final_results}",
        "\\end{table}",
        "",
    ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {path}")


# --------------------------------------------------------------------------- #
# Main program                                                                #
# --------------------------------------------------------------------------- #

def split_pair(text, option):
    """Split "left=right" into ("left", "right"); stop with a clear message if no "="."""
    if "=" not in text:
        sys.exit(f"{option} expects LEFT=RIGHT, got: {text!r}")
    left, right = text.split("=", 1)
    return left.strip(), right.strip()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build the final comparison table (same format as Member A's original CNN table).")
    parser.add_argument("--results_dir", default="results/apple_m5",
                        help="folder that holds the <prefix>_<config>_s<seed> run folders")
    parser.add_argument("--family", action="append", default=[], metavar="PREFIX=NAME",
                        help='model family, e.g. "cnn=CNN" or "bertweet=BERTweet" (repeatable)')
    parser.add_argument("--extra", action="append", default=[], metavar="LABEL=PATH",
                        help='single-run model: "column title=path/to/metrics.json" (repeatable)')
    parser.add_argument("--ensemble_config", default="auto",
                        help='"auto" (default), "none", or a config name such as tuned_f1sel')
    parser.add_argument("--out", default=None,
                        help="output CSV (default: <results_dir>/final_table.csv)")
    parser.add_argument("--latex", nargs="?", const="", default=None, metavar="FILE",
                        help="also write a booktabs .tex table (default name: --out with .tex)")
    parser.add_argument("--write_runs_csv", action="store_true",
                        help="also (re)build <prefix>_final_runs.csv and _final_runs_all.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.family and not args.extra:
        sys.exit("Nothing to do: give at least one --family PREFIX=NAME or --extra LABEL=PATH.")

    valid = ["auto", "none"] + CONFIG_ORDER
    if args.ensemble_config not in valid:
        sys.exit(f"--ensemble_config must be one of {valid}")

    # Each column is stored as (title, {row name: value}); the order of this
    # list is the left-to-right order of the final table.
    columns = []

    # 1. The model families, in the order they were given on the command line.
    for family in args.family:
        prefix, display_name = split_pair(family, "--family")
        print(f"Family '{prefix}' -> '{display_name}'")
        if args.write_runs_csv:
            write_runs_csv(args.results_dir, prefix)
        columns += family_columns(args.results_dir, prefix, display_name, args.ensemble_config)

    # 2. The single-run models (e.g. the TF-IDF + LR baseline).
    for extra in args.extra:
        label, path = split_pair(extra, "--extra")
        print(f"Extra column '{label}' <- {path}")
        columns.append((label, single_value_column(read_json(path))))

    if not columns:
        sys.exit("No columns could be built (no runs found).")

    # Two columns with the same title would overwrite each other: stop early.
    titles = [title for title, _ in columns]
    if len(set(titles)) != len(titles):
        sys.exit(f"Two columns have the same title: {titles}")

    # 3. Put everything into one DataFrame: rows = metrics, columns = models.
    table = pd.DataFrame({title: column for title, column in columns}, index=TABLE_ROWS)

    # 4. Save. index=True writes the metric names as the first column, whose
    #    header is left empty, exactly like Member A's final_table.csv.
    out_path = Path(args.out) if args.out else Path(args.results_dir) / "final_table.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_path)
    print(f"\nSaved {out_path}")

    if args.latex is not None:
        latex_path = Path(args.latex) if args.latex else out_path.with_suffix(".tex")
        write_latex(table, latex_path)

    # 5. Show the table on screen (flipped, so long column titles fit).
    with pd.option_context("display.width", 200, "display.max_columns", None,
                           "display.max_colwidth", 60):
        print()
        print(table.T)


if __name__ == "__main__":
    main()
