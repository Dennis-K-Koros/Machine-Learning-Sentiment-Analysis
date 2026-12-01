"""
Phase-3 analysis: turn every model's saved results into the tables, figures and
error-analysis files used in the paper.

WHAT GOES IN
------------
A results folder with one sub-folder per model (for example cnn, lstm, gru,
bertweet). Each sub-folder may contain the three files written by the shared
team code:

    metrics.json          <- written by eval_utils.run_evaluation  (accuracy, F1, ...)
    test_predictions.csv  <- written by eval_utils.run_evaluation  (one row per test tweet)
    benchmark.json        <- written by benchmark.run_benchmark  (speed, size, memory)

If a model is missing a file, that model is simply left out of the outputs that
need the file, and a warning is printed (and listed again in summary.md).

WHAT COMES OUT (all inside --out_dir)
-------------------------------------
    table2_performance.csv / .tex      Table 2: accuracy, macro P/R/F1, F1 per class
    table3_efficiency.csv / .tex       Table 3: parameters, size, training time,
                                       latency, throughput, peak GPU memory
    fig_f1_vs_latency.png / .pdf       Figure: Macro-F1 against inference latency
    fig_confusion_matrices.png / .pdf  Figure: one confusion matrix per model
    disagreement_summary.csv           How often all models are right / all wrong / disagree
    pairwise_agreement.csv             For each pair of models: share of tweets with the same prediction
    disagreements_sample.csv           Random (reproducible) sample of tweets where models disagree
    disagreements_tagged.csv           ALL disagreement tweets, with heuristic category tags
    category_accuracy.csv / .tex       Accuracy of every model inside each heuristic category
    summary.md                         Headline numbers, computed from the files above

The .tex files are complete LaTeX tables in "booktabs" style (add
\\usepackage{booktabs} to the paper). The best value in each column is bold.

HOW TO RUN (from the repository root)
-------------------------------------
    python src/analysis.py --results_dir outputs/paper_models --out_dir results/paper
    python src/analysis.py --results_dir outputs/paper_models --out_dir results/paper \\
        --sample_n 100 --seed 42 --models cnn lstm gru bertweet

Labels everywhere: 0 = negative, 1 = neutral, 2 = positive.
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

# Use the "Agg" backend: it draws straight to files, so the script also works
# on servers / Colab sessions that have no screen. It must be set before pyplot
# is imported.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# --------------------------------------------------------------------------- #
# Constants shared by the whole script
# --------------------------------------------------------------------------- #
LABEL_NAMES = {0: "negative", 1: "neutral", 2: "positive"}

# Order in which models appear in tables and figures (any other model folders
# found are added afterwards, alphabetically).
PREFERRED_MODEL_ORDER = ["cnn", "lstm", "gru", "bertweet"]

# How each model folder name is written in the paper.
PRETTY_MODEL_NAMES = {"cnn": "CNN", "lstm": "LSTM", "gru": "GRU", "bertweet": "BERTweet"}

# The three files a model folder can contain.
MODEL_FILES = ["metrics.json", "benchmark.json", "test_predictions.csv"]

# Probability columns in test_predictions.csv (negative, neutral, positive).
PROBABILITY_COLUMNS = ["prob_neg", "prob_neu", "prob_pos"]

# Colours that stay distinguishable for colour-blind readers (Okabe-Ito palette)
# and a different marker shape per model, so the plot also works in grey-scale print.
MODEL_COLOURS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#000000"]
MODEL_MARKERS = ["o", "s", "^", "D", "v", "P", "X"]

# Every warning is stored here as well as printed, so summary.md can list them.
WARNINGS: List[str] = []


def warn(message: str) -> None:
    """Print a warning and remember it for summary.md."""
    print(f"WARNING: {message}")
    WARNINGS.append(message)


def pretty_name(model: str) -> str:
    """Return the paper name of a model, e.g. 'bertweet' -> 'BERTweet'."""
    if model.lower() in PRETTY_MODEL_NAMES:
        return PRETTY_MODEL_NAMES[model.lower()]
    return model


# =========================================================================== #
# 1. LOADING THE RESULTS
# =========================================================================== #
def find_model_folders(results_dir: Path, out_dir: Path, requested_models: Optional[List[str]]) -> List[str]:
    """
    Decide which model folders to analyse.

    If the user listed models with --models we use exactly those (in that order).
    Otherwise we look at every sub-folder that contains at least one of the
    expected files. The output folder itself is skipped, because it is often
    placed inside the results folder (outputs/analysis).
    """
    # Case 1: the user told us which models to use.
    if requested_models:
        models = []
        for model in requested_models:
            if (results_dir / model).is_dir():
                models.append(model)
            else:
                warn(f"Requested model '{model}' has no folder in {results_dir}; skipping it.")
        return models

    # Case 2: discover the model folders automatically.
    found = []
    for folder in sorted(results_dir.iterdir()):
        if not folder.is_dir():
            continue
        if folder.resolve() == out_dir.resolve():
            continue
        has_a_result_file = False
        for file_name in MODEL_FILES:
            if (folder / file_name).exists():
                has_a_result_file = True
        if has_a_result_file:
            found.append(folder.name)

    # Put the known models first in the usual order, then any others alphabetically.
    ordered = []
    for model in PREFERRED_MODEL_ORDER:
        if model in found:
            ordered.append(model)
    for model in found:
        if model not in ordered:
            ordered.append(model)
    return ordered


def read_json_file(path: Path) -> Optional[dict]:
    """Read a JSON file, or return None (with a warning) if it is missing or broken."""
    if not path.exists():
        warn(f"Missing file {path}")
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as error:
        warn(f"Could not read {path}: {error}")
        return None


def read_predictions_file(path: Path) -> Optional[pd.DataFrame]:
    """Read a test_predictions.csv file, or return None (with a warning) if unusable."""
    if not path.exists():
        warn(f"Missing file {path}")
        return None

    # keep_default_na=False stops pandas turning tweets like "NA" or "null" into missing values.
    predictions = pd.read_csv(path, keep_default_na=False)

    # Check the columns we rely on are present.
    for column in ["id", "text", "true_label", "pred_label"]:
        if column not in predictions.columns:
            warn(f"{path} has no '{column}' column; ignoring this file.")
            return None

    # Make sure every column has the type we expect.
    predictions["text"] = predictions["text"].astype(str)
    predictions["true_label"] = predictions["true_label"].astype(int)
    predictions["pred_label"] = predictions["pred_label"].astype(int)
    for column in PROBABILITY_COLUMNS:
        if column in predictions.columns:
            predictions[column] = pd.to_numeric(predictions[column], errors="coerce")
        else:
            predictions[column] = np.nan

    # Each tweet id should appear once; if not, keep the first copy.
    if predictions["id"].duplicated().any():
        warn(f"{path} contains repeated ids; keeping the first row for each id.")
        predictions = predictions.drop_duplicates(subset="id", keep="first")
    return predictions


def load_all_results(results_dir: Path, models: List[str]) -> Dict[str, dict]:
    """
    Load the three files of every model.

    Returns a dictionary like:
        {"cnn": {"metrics": {...} or None, "benchmark": {...} or None, "predictions": DataFrame or None}, ...}
    """
    results = {}
    for model in models:
        folder = results_dir / model
        results[model] = {
            "metrics": read_json_file(folder / "metrics.json"),
            "benchmark": read_json_file(folder / "benchmark.json"),
            "predictions": read_predictions_file(folder / "test_predictions.csv"),
        }
    return results


# =========================================================================== #
# 2. SMALL HELPERS FOR WRITING LATEX TABLES
# =========================================================================== #
def escape_latex(text: str) -> str:
    """Escape characters that have a special meaning in LaTeX (e.g. '_' or '%')."""
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
        "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    escaped = ""
    for character in str(text):
        escaped += replacements.get(character, character)
    return escaped


def is_missing(value) -> bool:
    """True if a value is None or NaN (i.e. we do not have that number)."""
    return value is None or pd.isna(value)


def format_number(value, decimals: int, bold: bool = False) -> str:
    """
    Format a number for LaTeX: fixed decimals, thousands separator, optional bold.
    Missing values are shown as '--'.
    """
    if is_missing(value):
        return "--"
    # "{,}" is how LaTeX writes a thousands comma without adding extra space.
    text = f"{value:,.{decimals}f}".replace(",", "{,}")
    if bold:
        text = "\\textbf{" + text + "}"
    return text


def find_best(values: list, higher_is_better: bool, decimals: int) -> List[bool]:
    """
    Return a list of True/False saying which entries are the best in the column.

    Values are compared after rounding to the number of decimals shown in the
    table, so two values that LOOK equal are both bold. Nothing is bold when
    fewer than two models have a value (there is nothing to compare).
    """
    rounded = []
    for value in values:
        if is_missing(value):
            rounded.append(None)
        else:
            rounded.append(round(float(value), decimals))

    available = [value for value in rounded if value is not None]
    if len(available) < 2:
        return [False] * len(values)

    if higher_is_better:
        best_value = max(available)
    else:
        best_value = min(available)

    is_best = []
    for value in rounded:
        is_best.append(value is not None and value == best_value)
    return is_best


def build_latex_table(header: List[str], rows: List[List[str]], caption: str, label: str,
                      note: str = "", full_width: bool = False) -> str:
    """
    Build the text of a booktabs LaTeX table.

    header: column titles; rows: list of rows (each a list of already-formatted cells).
    full_width=True uses table* so a wide table spans both columns of a two-column paper.
    """
    environment = "table*" if full_width else "table"
    column_alignment = "l" + "c" * (len(header) - 1)  # first column left, the rest centred

    lines = []
    lines.append("% Generated by src/analysis.py -- needs \\usepackage{booktabs}")
    lines.append("\\begin{" + environment + "}[t]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\caption{" + caption + "}")
    lines.append("\\label{" + label + "}")
    lines.append("\\begin{tabular}{" + column_alignment + "}")
    lines.append("\\toprule")
    lines.append(" & ".join(header) + " \\\\")
    lines.append("\\midrule")
    for row in rows:
        lines.append(" & ".join(row) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    if note:
        lines.append("\\par\\smallskip{\\footnotesize " + note + "}")
    lines.append("\\end{" + environment + "}")
    return "\n".join(lines) + "\n"


def save_table(table: pd.DataFrame, latex_text: str, out_dir: Path, file_stem: str) -> None:
    """Save a table both as CSV (exact numbers) and as .tex (formatted for the paper)."""
    table.to_csv(out_dir / f"{file_stem}.csv", index=False)
    (out_dir / f"{file_stem}.tex").write_text(latex_text, encoding="utf-8")
    print(f"Saved {file_stem}.csv and {file_stem}.tex")


# =========================================================================== #
# 3. TABLE 2 -- PREDICTIVE PERFORMANCE
# =========================================================================== #
# (key in metrics.json, column title in the LaTeX table)
PERFORMANCE_COLUMNS = [
    ("accuracy", "Acc."),
    ("macro_precision", "Macro-P"),
    ("macro_recall", "Macro-R"),
    ("macro_f1", "Macro-F1"),
    ("f1_negative", "F1$_{neg}$"),
    ("f1_neutral", "F1$_{neu}$"),
    ("f1_positive", "F1$_{pos}$"),
]


def make_performance_table(results: Dict[str, dict], models: List[str], out_dir: Path,
                           decimals: int) -> pd.DataFrame:
    """
    Table 2: one row per model with accuracy, macro precision/recall/F1 and the F1 of each class.

    The CSV keeps the raw fractions (0-1). The LaTeX table shows percentages
    (x100), which is how sentiment results are usually reported.
    """
    # Step 1: collect one row of numbers per model.
    rows = []
    for model in models:
        metrics = results[model]["metrics"]
        if metrics is None:
            warn(f"[Table 2] {model} has no metrics.json; row left out.")
            continue
        row = {"model": model, "display_name": pretty_name(model)}
        for key, _title in PERFORMANCE_COLUMNS:
            if key not in metrics:
                warn(f"[Table 2] {model}: metrics.json has no '{key}'.")
            row[key] = metrics.get(key, np.nan)
        rows.append(row)

    table = pd.DataFrame(rows)
    if table.empty:
        warn("[Table 2] No metrics found; table not written.")
        return table

    # Step 2: find the best model in every column (higher is better for all of them).
    best_in_column = {}
    for key, _title in PERFORMANCE_COLUMNS:
        percentages = list(table[key] * 100)
        best_in_column[key] = find_best(percentages, higher_is_better=True, decimals=decimals)

    # Step 3: build the LaTeX rows.
    latex_rows = []
    for i in range(len(table)):
        cells = [escape_latex(table["display_name"][i])]
        for key, _title in PERFORMANCE_COLUMNS:
            percentage = table[key][i] * 100
            cells.append(format_number(percentage, decimals, bold=best_in_column[key][i]))
        latex_rows.append(cells)

    header = ["Model"]
    for _key, title in PERFORMANCE_COLUMNS:
        header.append(title)

    latex_text = build_latex_table(
        header=header,
        rows=latex_rows,
        caption=("Predictive performance on the TweetEval sentiment test set (\\%). Macro scores average "
                 "the negative, neutral and positive classes. Best value per column in bold."),
        label="tab:performance",
    )
    save_table(table, latex_text, out_dir, "table2_performance")
    return table


# =========================================================================== #
# 4. TABLE 3 -- COMPUTATIONAL EFFICIENCY
# =========================================================================== #
def read_number(dictionary: dict, key: str) -> float:
    """Read a number from a dictionary, turning a missing or null value into NaN."""
    value = dictionary.get(key)
    if value is None:
        return np.nan
    return float(value)


def collect_efficiency_row(model: str, benchmark: Optional[dict], metrics: Optional[dict]) -> dict:
    """Gather the efficiency numbers of one model into a flat dictionary (missing -> NaN)."""
    if benchmark is None:
        benchmark = {}
    if metrics is None:
        metrics = {}

    row = {
        "model": model,
        "display_name": pretty_name(model),
        "device": benchmark.get("device"),
        "total_params": read_number(benchmark, "total_params"),
        "trainable_params": read_number(benchmark, "trainable_params"),
        "checkpoint_size_mb": read_number(benchmark, "checkpoint_size_mb"),
        # Training time is stored in seconds; minutes are easier to read in a table.
        "train_time_min": read_number(metrics, "train_time_sec") / 60.0,
        "test_eval_time_sec": read_number(metrics, "test_eval_time_sec"),
    }

    # Speed numbers are measured for batch size 1 (one tweet at a time, like a live app)
    # and batch size 32 (bulk processing).
    for batch_size in [1, 32]:
        for measure in ["mean_ms", "std_ms", "per_tweet_ms", "tweets_per_sec", "peak_vram_mb"]:
            key = f"batch_{batch_size}_{measure}"
            row[key] = read_number(benchmark, key)

    # One "peak GPU memory" figure per model: the larger of the two batch sizes.
    # (It is missing when the benchmark ran on a CPU.)
    vram_values = []
    for key in ["batch_1_peak_vram_mb", "batch_32_peak_vram_mb"]:
        if not is_missing(row[key]):
            vram_values.append(row[key])
    if vram_values:
        row["peak_vram_mb"] = max(vram_values)
    else:
        row["peak_vram_mb"] = np.nan
    return row


def list_devices(table: pd.DataFrame) -> List[str]:
    """The distinct benchmark devices (e.g. ['cuda']) in the efficiency table, ignoring missing ones."""
    devices = set()
    for device in table["device"]:
        if not is_missing(device):
            devices.add(str(device))
    return sorted(devices)


def latency_cell(mean_ms: float, std_ms: float, bold: bool) -> str:
    """Format a latency as 'mean +- std' for LaTeX."""
    if is_missing(mean_ms):
        return "--"
    text = format_number(mean_ms, 2, bold)
    if not is_missing(std_ms):
        text += f" $\\pm$ {std_ms:.2f}"
    return text


def make_efficiency_table(results: Dict[str, dict], models: List[str], out_dir: Path) -> pd.DataFrame:
    """
    Table 3: parameter count, model size, training time, latency (batch 1 and 32),
    throughput (batch 32) and peak GPU memory. Lower is better for everything
    except throughput.
    """
    # Step 1: one row of numbers per model.
    rows = []
    for model in models:
        benchmark = results[model]["benchmark"]
        metrics = results[model]["metrics"]
        if benchmark is None and metrics is None:
            warn(f"[Table 3] {model} has neither benchmark.json nor metrics.json; row left out.")
            continue
        if benchmark is None:
            warn(f"[Table 3] {model} has no benchmark.json; only its training time is shown.")
        rows.append(collect_efficiency_row(model, benchmark, metrics))

    table = pd.DataFrame(rows)
    if table.empty:
        warn("[Table 3] No benchmark or metrics found; table not written.")
        return table

    # Latencies are only comparable if all models ran on the same hardware.
    devices = list_devices(table)
    if len(devices) > 1:
        warn(f"[Table 3] Models were benchmarked on different devices {devices}; latencies are not comparable.")

    # Optional columns are shown only if at least one model has the number.
    show_train_time = table["train_time_min"].notna().any()
    show_vram = table["peak_vram_mb"].notna().any()
    if not show_train_time:
        warn("[Table 3] No metrics.json has train_time_sec; training-time column left out.")

    # Step 2: the best model in each column.
    params_in_millions = list(table["total_params"] / 1e6)
    best_params = find_best(params_in_millions, higher_is_better=False, decimals=2)
    best_size = find_best(list(table["checkpoint_size_mb"]), higher_is_better=False, decimals=1)
    best_train = find_best(list(table["train_time_min"]), higher_is_better=False, decimals=1)
    best_latency_1 = find_best(list(table["batch_1_mean_ms"]), higher_is_better=False, decimals=2)
    best_latency_32 = find_best(list(table["batch_32_mean_ms"]), higher_is_better=False, decimals=2)
    best_throughput = find_best(list(table["batch_32_tweets_per_sec"]), higher_is_better=True, decimals=0)
    best_vram = find_best(list(table["peak_vram_mb"]), higher_is_better=False, decimals=0)

    # Step 3: the header (optional columns only when they have data).
    header = ["Model", "Params (M)", "Size (MB)"]
    if show_train_time:
        header.append("Train (min)")
    header += ["Lat.\\ BS=1 (ms)", "Lat.\\ BS=32 (ms)", "Thr.\\ BS=32 (tweets/s)"]
    if show_vram:
        header.append("Peak VRAM (MB)")

    # Step 4: the LaTeX rows.
    latex_rows = []
    for i in range(len(table)):
        cells = [escape_latex(table["display_name"][i]),
                 format_number(params_in_millions[i], 2, best_params[i]),
                 format_number(table["checkpoint_size_mb"][i], 1, best_size[i])]
        if show_train_time:
            cells.append(format_number(table["train_time_min"][i], 1, best_train[i]))
        cells.append(latency_cell(table["batch_1_mean_ms"][i], table["batch_1_std_ms"][i], best_latency_1[i]))
        cells.append(latency_cell(table["batch_32_mean_ms"][i], table["batch_32_std_ms"][i], best_latency_32[i]))
        cells.append(format_number(table["batch_32_tweets_per_sec"][i], 0, best_throughput[i]))
        if show_vram:
            cells.append(format_number(table["peak_vram_mb"][i], 0, best_vram[i]))
        latex_rows.append(cells)

    # Step 5: a small note under the table saying which hardware was used.
    note = ""
    if devices:
        note += "Device: " + escape_latex(", ".join(devices)) + ". "
    if show_vram:
        note += "Peak VRAM is the maximum over BS=1 and BS=32."

    latex_text = build_latex_table(
        header=header,
        rows=latex_rows,
        caption=("Computational efficiency. Latency is the mean $\\pm$ std time for one forward pass of a "
                 "batch; throughput is tweets per second at batch size 32. Best value per column in bold."),
        label="tab:efficiency",
        note=note,
        full_width=len(header) > 7,  # many columns -> span the full page width
    )
    save_table(table, latex_text, out_dir, "table3_efficiency")
    return table


# =========================================================================== #
# 5. FIGURES
# =========================================================================== #
def use_paper_style() -> None:
    """Small fonts that match a two-column IEEE/ACL paper; embed fonts so the PDF is accepted."""
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "pdf.fonttype": 42, "ps.fonttype": 42,  # TrueType fonts (some venues reject Type-3 fonts)
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.bbox": "tight",
    })


def save_figure(figure, out_dir: Path, file_stem: str) -> None:
    """Save a figure as PNG (300 dpi, for slides/preview) and PDF (vector, for the paper)."""
    figure.savefig(out_dir / f"{file_stem}.png", dpi=300)
    figure.savefig(out_dir / f"{file_stem}.pdf")
    plt.close(figure)
    print(f"Saved {file_stem}.png and {file_stem}.pdf")


def plot_f1_vs_latency(results: Dict[str, dict], models: List[str], out_dir: Path) -> None:
    """
    Scatter plot: x = time to classify ONE tweet (batch size 1), y = Macro-F1.
    It shows the accuracy/speed trade-off: the best models sit top-left.
    Horizontal error bars show the standard deviation of the latency.
    """
    # Step 1: collect one point per model that has both files.
    points = []
    for model_number, model in enumerate(models):
        metrics = results[model]["metrics"]
        benchmark = results[model]["benchmark"]
        if metrics is None or benchmark is None or benchmark.get("batch_1_per_tweet_ms") is None:
            warn(f"[F1-vs-latency figure] {model} needs both metrics.json and benchmark.json; point left out.")
            continue
        points.append({
            "model": model,
            "model_number": model_number,  # keeps colours fixed per model even if one is missing
            "latency_ms": float(benchmark["batch_1_per_tweet_ms"]),
            "latency_std_ms": float(benchmark.get("batch_1_std_ms") or 0.0),
            "macro_f1": 100.0 * float(metrics["macro_f1"]),
        })
    if not points:
        warn("[F1-vs-latency figure] No model has both metrics and benchmark; figure not written.")
        return

    # Step 2: draw the points with a text label next to each.
    use_paper_style()
    figure, axis = plt.subplots(figsize=(3.4, 2.5))  # about one column wide
    for point in points:
        colour = MODEL_COLOURS[point["model_number"] % len(MODEL_COLOURS)]
        marker = MODEL_MARKERS[point["model_number"] % len(MODEL_MARKERS)]
        axis.errorbar(point["latency_ms"], point["macro_f1"], xerr=point["latency_std_ms"],
                      fmt=marker, color=colour, markersize=6, markeredgecolor="white",
                      elinewidth=1, capsize=2, zorder=3)
        axis.annotate(pretty_name(point["model"]), (point["latency_ms"], point["macro_f1"]),
                      xytext=(5, 4), textcoords="offset points", fontsize=7)

    # Step 3: use a log scale when latencies differ by more than 10x (e.g. CNN vs BERTweet),
    # otherwise the small models would all be squashed together at the left.
    latencies = [point["latency_ms"] for point in points]
    if min(latencies) > 0 and max(latencies) / min(latencies) > 10:
        axis.set_xscale("log")
        axis.set_xlabel("Inference latency, BS=1 (ms per tweet, log scale)")
    else:
        axis.set_xlabel("Inference latency, BS=1 (ms per tweet)")

    # Step 4: a little space around the points so labels are not cut off.
    f1_values = [point["macro_f1"] for point in points]
    padding = max(1.0, 0.15 * (max(f1_values) - min(f1_values)))
    axis.set_ylim(min(f1_values) - padding, max(f1_values) + padding)
    axis.margins(x=0.25)
    axis.set_ylabel("Macro-F1 (%)")
    axis.grid(True, color="0.9", linewidth=0.6, zorder=0)
    save_figure(figure, out_dir, "fig_f1_vs_latency")


def get_confusion_matrix(model: str, model_results: dict) -> Optional[np.ndarray]:
    """
    Return the 3x3 confusion matrix (rows = true label, columns = predicted label).
    Taken from metrics.json; if it is not there, it is counted from the predictions file.
    """
    metrics = model_results["metrics"]
    predictions = model_results["predictions"]
    if metrics is not None and metrics.get("confusion_matrix") is not None:
        return np.array(metrics["confusion_matrix"], dtype=float)

    if predictions is not None:
        warn(f"[Confusion figure] {model}: no confusion_matrix in metrics.json; counted from predictions.")
        matrix = np.zeros((3, 3))
        for true_label, predicted_label in zip(predictions["true_label"], predictions["pred_label"]):
            matrix[true_label, predicted_label] += 1
        return matrix
    return None


def normalise_rows(matrix: np.ndarray) -> np.ndarray:
    """
    Divide every row by its total, so each row sums to 1.

    WHY: the classes have very different sizes (neutral is about half the test
    set). Raw counts would make the neutral row look dominant. After dividing,
    the diagonal cell of a row is the RECALL of that class ("of all truly
    negative tweets, what fraction did the model call negative?"), which can be
    compared fairly across classes and across models.
    """
    normalised = np.zeros_like(matrix)
    for row in range(matrix.shape[0]):
        row_total = matrix[row].sum()
        if row_total > 0:
            normalised[row] = matrix[row] / row_total
    return normalised


def plot_confusion_matrices(results: Dict[str, dict], models: List[str], out_dir: Path) -> None:
    """
    One row-normalised confusion matrix per model, side by side.
    All panels use the same colour scale (0 to 1) so the colours can be compared between models.
    """
    # Step 1: gather the matrices.
    panels = []
    for model in models:
        matrix = get_confusion_matrix(model, results[model])
        if matrix is None:
            warn(f"[Confusion figure] {model} has no confusion matrix or predictions; panel left out.")
            continue
        panels.append((model, normalise_rows(matrix)))
    if not panels:
        warn("[Confusion figure] Nothing to draw; figure not written.")
        return

    # Step 2: one panel per model.
    use_paper_style()
    class_names = ["negative", "neutral", "positive"]
    figure, axes = plt.subplots(1, len(panels), figsize=(1.75 * len(panels) + 0.8, 2.3), squeeze=False)
    image = None
    for panel_number, (model, matrix) in enumerate(panels):
        axis = axes[0, panel_number]
        image = axis.imshow(matrix, cmap="Blues", vmin=0.0, vmax=1.0)  # shared scale 0..1

        # Write the value in each cell (white text on dark cells so it stays readable).
        for true_label in range(3):
            for predicted_label in range(3):
                value = matrix[true_label, predicted_label]
                text_colour = "white" if value > 0.6 else "black"
                axis.text(predicted_label, true_label, f"{value:.2f}", ha="center", va="center",
                          fontsize=7, color=text_colour)

        axis.set_title(pretty_name(model))
        # Rotated x labels so the full class names fit under the narrow panels.
        axis.set_xticks(range(3), class_names, rotation=35, ha="right", rotation_mode="anchor")
        axis.set_xlabel("Predicted")
        # Only the first panel needs the y-axis labels; the others share them.
        if panel_number == 0:
            axis.set_yticks(range(3), class_names)
            axis.set_ylabel("True")
        else:
            axis.set_yticks(range(3), [])
        axis.tick_params(length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)

    # Step 3: one colour bar for all panels.
    colour_bar = figure.colorbar(image, ax=list(axes[0]), fraction=0.1 / len(panels), pad=0.02)
    colour_bar.set_label("Recall (row-normalised)")
    colour_bar.outline.set_visible(False)
    save_figure(figure, out_dir, "fig_confusion_matrices")


# =========================================================================== #
# 6. HEURISTIC TWEET CATEGORIES
# =========================================================================== #
# IMPORTANT: these tags are APPROXIMATE. They are simple text patterns (regular
# expressions), NOT human annotations. For example "sure" is tagged as a possible
# sarcasm cue even in a sincere tweet, and sarcasm without any of these words is
# missed. They are only meant to point us at interesting groups of tweets for the
# qualitative error analysis; every claim in the paper should be checked by
# reading the actual tweets.

# Negation: "not", "no", "never", ... and any "n't" contraction (don't, can't, ...).
# Both the straight (') and curly (’) apostrophe are accepted, as tweets use both.
NEGATION_PATTERN = re.compile(
    r"\b(not|no|never|none|nobody|nothing|neither|nor|nowhere|without|cannot|cant|dont|doesnt|"
    r"didnt|isnt|wasnt|arent|werent|wont|wouldnt|shouldnt|couldnt|aint|hardly|barely)\b|n['’]t\b",
    re.IGNORECASE,
)

# Possible sarcasm / irony cues: typical phrases, the "/s" marker, #sarcasm or #not,
# runs of !!! or ???, "?!" and a contrastive "but" (positive start, negative end).
SARCASM_PATTERN = re.compile(
    r"\byeah,? right\b|(^|\s)/s\b|\bsure\b|#sarcasm\b|#not\b|\bas if\b|\boh,? (great|joy|wow)\b|"
    r"\bthanks a lot\b|\bjust what i needed\b|\bwhat a surprise\b|\btotally\b|\bobviously\b|"
    r"[!?]{3,}|\?!|!\?|\bbut\b",
    re.IGNORECASE,
)

# Elongated words: the same letter three or more times in a row ("soooo", "yesss").
ELONGATION_PATTERN = re.compile(r"([A-Za-z])\1{2,}")

# A short list of common internet slang and abbreviations.
SLANG_PATTERN = re.compile(
    r"\b(lol|lmao|lmfao|rofl|omg|omfg|smh|tbh|idk|imo|imho|af|ya|yall|gonna|wanna|gotta|u|ur|r|b4|"
    r"thx|pls|plz|bruh|fam|lit|nah|yep|yup|dat|dis|da|wat|cuz|coz|tho|bc|ppl|rn|ikr|fml|wtf|ffs|"
    r"tf|bout|kinda|sorta)\b",
    re.IGNORECASE,
)

# Hashtags: a "#" at the start of a word followed by letters/digits.
HASHTAG_PATTERN = re.compile(r"(^|\s)#\w+")

# Emoji: the main Unicode emoji / pictograph ranges, or the ":name:" text form (":smile:").
EMOJI_PATTERN = re.compile(
    "[\U0001F300-\U0001F5FF"  # symbols and pictographs
    "\U0001F600-\U0001F64F"   # faces
    "\U0001F680-\U0001F6FF"   # transport and map symbols
    "\U0001F900-\U0001F9FF"   # supplemental symbols
    "\U0001FA70-\U0001FAFF"   # more pictographs
    "\U0001F1E6-\U0001F1FF"   # flags
    "☀-➿"           # misc symbols and dingbats (sun, heart, check mark, ...)
    "⭐⭕]"           # star, circle
    "|:[a-z0-9_+-]{2,}:",
    re.IGNORECASE,
)

# User mentions (TweetEval replaces names with "@user") and links ("http...").
MENTION_OR_URL_PATTERN = re.compile(r"@\w+|\bhttps?\S*", re.IGNORECASE)

# Tag names, in the order they appear in the tables, with a plain-English description.
TAG_DESCRIPTIONS = {
    "negation": "negation word or n't contraction (not, no, never, nothing, don't, ...)",
    "sarcasm_cue": "possible sarcasm cue: 'yeah right', '/s', 'sure', #sarcasm, #not, 'as if', "
                   "'oh great', 'totally', '!!!' / '???' / '?!', contrastive 'but'",
    "slang_elongation": "letter repeated 3+ times (e.g. 'soooo') or common slang (lol, omg, u, gonna, ...)",
    "hashtag": "contains a #hashtag",
    "emoji": "contains a Unicode emoji or a :name: emoji code",
    "mention_or_url": "contains an @user mention or an http link",
    "short_le5_tokens": "five or fewer words (split on spaces)",
}

# How each category is written in the LaTeX table.
TAG_LATEX_NAMES = {
    "all": "All tweets",
    "negation": "Negation",
    "sarcasm_cue": "Sarcasm cue",
    "slang_elongation": "Slang / elongation",
    "hashtag": "Hashtag",
    "emoji": "Emoji",
    "mention_or_url": "@user / URL",
    "short_le5_tokens": "Short ($\\le$5 words)",
    "no_tag": "No tag",
}


def tag_one_tweet(text: str) -> Dict[str, bool]:
    """Return {tag name: True/False} for a single tweet."""
    has_elongation = bool(ELONGATION_PATTERN.search(text))
    has_slang = bool(SLANG_PATTERN.search(text))
    return {
        "negation": bool(NEGATION_PATTERN.search(text)),
        "sarcasm_cue": bool(SARCASM_PATTERN.search(text)),
        "slang_elongation": has_elongation or has_slang,
        "hashtag": bool(HASHTAG_PATTERN.search(text)),
        "emoji": bool(EMOJI_PATTERN.search(text)),
        "mention_or_url": bool(MENTION_OR_URL_PATTERN.search(text)),
        "short_le5_tokens": len(text.split()) <= 5,
    }


def tag_all_tweets(texts: pd.Series) -> pd.DataFrame:
    """
    Tag every tweet. Returns one True/False column per tag plus a 'tags' column
    listing the tags of that tweet, e.g. "negation;hashtag" ("" if none).
    """
    rows = []
    for text in texts:
        tags = tag_one_tweet(text)
        tag_names = []
        for name in TAG_DESCRIPTIONS:
            if tags[name]:
                tag_names.append(name)
        tags["tags"] = ";".join(tag_names)
        rows.append(tags)
    return pd.DataFrame(rows, index=texts.index)


# =========================================================================== #
# 7. ERROR ANALYSIS
# =========================================================================== #
def check_same_tweets(model: str, reference_model: str, merged: pd.DataFrame) -> None:
    """
    Warn if a model's tweet text differs from the reference model's text for the same id.
    WHY: if two models were evaluated on differently ordered test sets, the ids
    would point at different tweets and the comparison would be meaningless.
    """
    different_text = merged["text"].str.strip() != merged[f"text_{model}"].str.strip()
    number_different = int(different_text.sum())
    if number_different > 0:
        example_ids = list(merged.loc[different_text, "id"][:5])
        warn(f"[Error analysis] {model}: {number_different} tweets have a different text than "
             f"{reference_model} for the same id (e.g. ids {example_ids}). Check the test split/order.")


def merge_predictions(results: Dict[str, dict], models: List[str]) -> Optional[pd.DataFrame]:
    """
    Put all models' predictions side by side, one row per test tweet (joined on 'id').

    Result columns: id, text, true_label, and for every model:
        pred_<model>     predicted label (0/1/2)
        conf_<model>     confidence = probability of the predicted label
        correct_<model>  True if the prediction equals the true label
    Only tweets present in every model's file are kept.
    """
    models_with_predictions = []
    for model in models:
        if results[model]["predictions"] is None:
            warn(f"[Error analysis] {model} has no test_predictions.csv; left out of the error analysis.")
        else:
            models_with_predictions.append(model)
    if not models_with_predictions:
        return None

    # The first model gives the reference id, text and true label of every tweet.
    reference_model = models_with_predictions[0]
    reference = results[reference_model]["predictions"]
    merged = reference[["id", "text", "true_label"]].copy()
    reference_ids = set(reference["id"])

    for model in models_with_predictions:
        predictions = results[model]["predictions"]

        if set(predictions["id"]) != reference_ids:
            warn(f"[Error analysis] {model}: its tweet ids differ from {reference_model}; "
                 f"only tweets present in every model are analysed.")

        # Confidence = the highest of the three class probabilities (= probability of the predicted class).
        this_model = pd.DataFrame({
            "id": predictions["id"],
            f"text_{model}": predictions["text"],
            f"true_{model}": predictions["true_label"],
            f"pred_{model}": predictions["pred_label"],
            f"conf_{model}": predictions[PROBABILITY_COLUMNS].max(axis=1),
        })
        merged = merged.merge(this_model, on="id", how="inner")

        # Sanity checks: same text and same gold label for the same id.
        check_same_tweets(model, reference_model, merged)
        different_label = merged["true_label"] != merged[f"true_{model}"]
        if different_label.any():
            warn(f"[Error analysis] {model}: {int(different_label.sum())} tweets have a different "
                 f"true_label than {reference_model}; those tweets are dropped.")
            merged = merged[~different_label]

        merged = merged.drop(columns=[f"text_{model}", f"true_{model}"])
        merged[f"correct_{model}"] = merged[f"pred_{model}"] == merged["true_label"]

    if len(merged) < len(reference):
        warn(f"[Error analysis] {len(merged)} of {len(reference)} tweets are shared by all models.")
    merged = merged.sort_values("id").reset_index(drop=True)
    return merged


def models_disagree(merged: pd.DataFrame, models: List[str]) -> pd.Series:
    """True for every tweet where at least two models predict different labels."""
    prediction_columns = [f"pred_{model}" for model in models]
    number_of_different_predictions = merged[prediction_columns].nunique(axis=1)
    return number_of_different_predictions > 1


def compute_disagreement_summary(merged: pd.DataFrame, models: List[str], out_dir: Path) -> dict:
    """
    Count how often the models agree and who is right, and save disagreement_summary.csv.

    Counts:
      all_correct                every model is right
      all_wrong                  every model is wrong (the hardest tweets)
      all_wrong_same_prediction  every model makes the SAME mistake (possible label noise)
      models_disagree            at least two models predict different labels
      only_<model>_correct       this model is the only one that is right
      only_<model>_wrong         this model is the only one that is wrong
    """
    correct_columns = [f"correct_{model}" for model in models]
    number_correct = merged[correct_columns].sum(axis=1)  # how many models got each tweet right
    disagree = models_disagree(merged, models)
    number_of_models = len(models)

    counts = {
        "all_correct": int((number_correct == number_of_models).sum()),
        "all_wrong": int((number_correct == 0).sum()),
        "all_wrong_same_prediction": int(((number_correct == 0) & ~disagree).sum()),
        "models_disagree": int(disagree.sum()),
    }
    for model in models:
        this_correct = merged[f"correct_{model}"]
        counts[f"only_{model}_correct"] = int((this_correct & (number_correct == 1)).sum())
        counts[f"only_{model}_wrong"] = int((~this_correct & (number_correct == number_of_models - 1)).sum())

    # Save as a small table with a percentage column.
    total_tweets = len(merged)
    rows = []
    for name, count in counts.items():
        rows.append({"statistic": name, "count": count,
                     "pct_of_tweets": round(100.0 * count / total_tweets, 2)})
    pd.DataFrame(rows).to_csv(out_dir / "disagreement_summary.csv", index=False)
    print("Saved disagreement_summary.csv")

    counts["n_tweets"] = total_tweets
    return counts


def compute_pairwise_agreement(merged: pd.DataFrame, models: List[str], out_dir: Path) -> pd.DataFrame:
    """
    For every pair of models: the fraction of tweets where they predict the same label.
    Saved as a square table (pairwise_agreement.csv); the diagonal is always 1.
    """
    names = [pretty_name(model) for model in models]
    agreement = pd.DataFrame(index=names, columns=names, dtype=float)
    for i, model_a in enumerate(models):
        for j, model_b in enumerate(models):
            same_prediction = merged[f"pred_{model_a}"] == merged[f"pred_{model_b}"]
            agreement.iloc[i, j] = round(float(same_prediction.mean()), 4)
    agreement.to_csv(out_dir / "pairwise_agreement.csv", index_label="model")
    print("Saved pairwise_agreement.csv")
    return agreement


def make_readable(rows: pd.DataFrame, models: List[str]) -> pd.DataFrame:
    """Turn label numbers into words (0 -> 'negative', ...) so the CSV can be read by people."""
    readable = pd.DataFrame({
        "id": rows["id"],
        "text": rows["text"],
        "true_label": rows["true_label"].map(LABEL_NAMES),
    })
    for model in models:
        readable[f"pred_{model}"] = rows[f"pred_{model}"].map(LABEL_NAMES)
        readable[f"conf_{model}"] = rows[f"conf_{model}"].round(4)
        readable[f"correct_{model}"] = rows[f"correct_{model}"]
    correct_columns = [f"correct_{model}" for model in models]
    readable["n_models_correct"] = rows[correct_columns].sum(axis=1)
    return readable


def write_disagreement_files(merged: pd.DataFrame, tags: pd.DataFrame, models: List[str],
                             out_dir: Path, sample_size: int, seed: int) -> None:
    """
    Save the tweets on which the models disagree:
      disagreements_tagged.csv  ALL of them, with the heuristic tags (for counting / filtering)
      disagreements_sample.csv  a random sample of them (for reading by hand)

    WHY a fixed seed: with the same seed every teammate gets exactly the same
    sample, so the examples quoted in the paper can be found again and checked.
    """
    disagree = models_disagree(merged, models)
    disagreement_rows = merged[disagree]

    # Join the readable predictions with the tags of the same tweets.
    readable = make_readable(disagreement_rows, models)
    readable = pd.concat([readable, tags.loc[disagreement_rows.index]], axis=1)
    readable.to_csv(out_dir / "disagreements_tagged.csv", index=False)
    print(f"Saved disagreements_tagged.csv ({len(readable)} tweets)")

    # Draw the sample (or take everything if there are fewer disagreements than asked for).
    if len(readable) < sample_size:
        warn(f"[Error analysis] Only {len(readable)} disagreement tweets; the sample contains all of them.")
        sample = readable
    else:
        sample = readable.sample(n=sample_size, random_state=seed)
    sample = sample.sort_values("id")
    sample.to_csv(out_dir / "disagreements_sample.csv", index=False)
    print(f"Saved disagreements_sample.csv ({len(sample)} tweets, seed {seed})")


def compute_category_accuracy(merged: pd.DataFrame, tags: pd.DataFrame, models: List[str],
                              out_dir: Path, decimals: int) -> pd.DataFrame:
    """
    Accuracy of each model inside each heuristic category, on the WHOLE test set
    (not only the disagreements). Example: "on tweets with a negation, CNN gets 61% right".
    Categories overlap (a tweet can be in several), so the n's do not add up to the total.
    """
    # The groups of tweets to evaluate: everything, each tag, and tweets with no tag at all.
    groups = [("all", pd.Series(True, index=merged.index))]
    for tag_name in TAG_DESCRIPTIONS:
        groups.append((tag_name, tags[tag_name]))
    groups.append(("no_tag", tags["tags"] == ""))

    # One row per group: its size and every model's accuracy in it.
    rows = []
    for group_name, in_group in groups:
        row = {"category": group_name,
               "n": int(in_group.sum()),
               "pct_of_test": round(100.0 * in_group.mean(), 2)}
        for model in models:
            if in_group.any():
                row[f"acc_{model}"] = float(merged.loc[in_group, f"correct_{model}"].mean())
            else:
                row[f"acc_{model}"] = np.nan
        rows.append(row)
    table = pd.DataFrame(rows)

    # LaTeX: one row per category, best model in each row in bold.
    latex_rows = []
    for i in range(len(table)):
        accuracies = [table[f"acc_{model}"][i] * 100 for model in models]
        best = find_best(accuracies, higher_is_better=True, decimals=decimals)
        category = table["category"][i]
        cells = [TAG_LATEX_NAMES.get(category, escape_latex(category)),
                 format_number(table["n"][i], 0)]
        for accuracy, is_best in zip(accuracies, best):
            cells.append(format_number(accuracy, decimals, is_best))
        latex_rows.append(cells)

    header = ["Category", "$n$"]
    for model in models:
        header.append(escape_latex(pretty_name(model)))
    latex_text = build_latex_table(
        header=header,
        rows=latex_rows,
        caption=("Test accuracy (\\%) per heuristic tweet category. Categories come from simple text "
                 "patterns, overlap, and are not gold annotations. Best model per row in bold."),
        label="tab:category-accuracy",
    )
    save_table(table, latex_text, out_dir, "category_accuracy")
    return table


# =========================================================================== #
# 8. SUMMARY.MD -- HEADLINE NUMBERS (all computed, nothing typed in by hand)
# =========================================================================== #
def summary_performance_lines(performance: pd.DataFrame) -> List[str]:
    """Bullet points about Table 2: best / runner-up / worst model, hardest class."""
    lines = ["## Predictive performance (test set)", ""]
    if performance is None or performance.empty or performance["macro_f1"].isna().all():
        return lines + ["- No metrics.json files found.", ""]

    # Rank the models from best to worst Macro-F1.
    ranked = performance.dropna(subset=["macro_f1"])
    ranked = ranked.sort_values("macro_f1", ascending=False).reset_index(drop=True)
    best = ranked.iloc[0]
    lines.append(f"- Best Macro-F1: **{best['display_name']}** ({100 * best['macro_f1']:.2f}).")
    if len(ranked) > 1:
        second = ranked.iloc[1]
        worst = ranked.iloc[-1]
        gap = 100 * (best["macro_f1"] - second["macro_f1"])
        lines.append(f"- Runner-up: {second['display_name']} ({100 * second['macro_f1']:.2f}); "
                     f"gap {gap:.2f} points.")
        lines.append(f"- Lowest Macro-F1: {worst['display_name']} ({100 * worst['macro_f1']:.2f}).")

    best_accuracy = performance.loc[performance["accuracy"].idxmax()]
    lines.append(f"- Best accuracy: {best_accuracy['display_name']} ({100 * best_accuracy['accuracy']:.2f}).")

    # Best model per class, and the class that is hardest on average.
    class_columns = {"negative": "f1_negative", "neutral": "f1_neutral", "positive": "f1_positive"}
    average_f1 = {}
    for class_name, column in class_columns.items():
        best_row = performance.loc[performance[column].idxmax()]
        lines.append(f"- Best F1 on {class_name}: {best_row['display_name']} ({100 * best_row[column]:.2f}).")
        average_f1[class_name] = performance[column].mean()
    hardest_class = min(average_f1, key=average_f1.get)
    lines.append(f"- Hardest class on average across models: **{hardest_class}** "
                 f"(mean F1 {100 * average_f1[hardest_class]:.2f}).")
    return lines + [""]


def summary_tradeoff_line(efficiency: pd.DataFrame, performance: pd.DataFrame) -> List[str]:
    """One bullet: how much Macro-F1 the most accurate model gains, and how much slower it is."""
    if performance is None or performance.empty:
        return []
    both = performance.merge(efficiency[["model", "batch_1_per_tweet_ms"]], on="model")
    both = both.dropna(subset=["macro_f1", "batch_1_per_tweet_ms"])
    if len(both) < 2:
        return []

    most_accurate = both.loc[both["macro_f1"].idxmax()]
    fastest = both.loc[both["batch_1_per_tweet_ms"].idxmin()]
    if most_accurate["model"] == fastest["model"]:
        return [f"- {most_accurate['display_name']} is both the most accurate and the fastest at BS=1."]

    f1_gain = 100 * (most_accurate["macro_f1"] - fastest["macro_f1"])
    slowdown = most_accurate["batch_1_per_tweet_ms"] / fastest["batch_1_per_tweet_ms"]
    return [f"- Trade-off: {most_accurate['display_name']} gains {f1_gain:+.2f} Macro-F1 points "
            f"over {fastest['display_name']} but is {slowdown:.1f}x slower at BS=1."]


def summary_efficiency_lines(efficiency: pd.DataFrame, performance: pd.DataFrame) -> List[str]:
    """Bullet points about Table 3 and the accuracy/speed trade-off."""
    lines = ["## Efficiency", ""]
    if efficiency is None or efficiency.empty:
        return lines + ["- No benchmark.json files found.", ""]

    # (column, description, number format, True if smaller is better)
    headline_columns = [
        ("batch_1_per_tweet_ms", "Fastest at BS=1", "{:.3f} ms/tweet", True),
        ("batch_32_tweets_per_sec", "Highest throughput at BS=32", "{:,.0f} tweets/s", False),
        ("total_params", "Fewest parameters", "{:,.0f}", True),
        ("checkpoint_size_mb", "Smallest checkpoint", "{:.1f} MB", True),
        ("train_time_min", "Fastest training", "{:.1f} min", True),
    ]
    for column, description, number_format, smaller_is_better in headline_columns:
        available = efficiency.dropna(subset=[column])
        if available.empty:
            continue
        if smaller_is_better:
            best_row = available.loc[available[column].idxmin()]
        else:
            best_row = available.loc[available[column].idxmax()]
        value_text = number_format.format(best_row[column])
        lines.append(f"- {description}: **{best_row['display_name']}** ({value_text}).")

    devices = list_devices(efficiency)
    if devices:
        lines.append(f"- Benchmark device(s): {', '.join(devices)}.")

    lines += summary_tradeoff_line(efficiency, performance)
    return lines + [""]


def summary_error_lines(disagreement: Optional[dict], categories: Optional[pd.DataFrame],
                        error_models: List[str]) -> List[str]:
    """Bullet points about agreement between models and the hardest heuristic categories."""
    lines = ["## Error analysis", ""]

    if disagreement:
        total = disagreement["n_tweets"]

        def count_and_percent(key: str) -> str:
            return f"{disagreement[key]:,} ({100 * disagreement[key] / total:.1f}%)"

        model_list = ", ".join(pretty_name(model) for model in error_models)
        lines.append(f"- Models compared: {model_list} on {total:,} shared test tweets.")
        lines.append(f"- All models correct: {count_and_percent('all_correct')}; "
                     f"all wrong: {count_and_percent('all_wrong')} "
                     f"(same wrong label: {count_and_percent('all_wrong_same_prediction')}); "
                     f"models disagree: {count_and_percent('models_disagree')}.")
        only_correct = {}
        for model in error_models:
            only_correct[model] = disagreement[f"only_{model}_correct"]
        top_model = max(only_correct, key=only_correct.get)
        lines.append(f"- Model most often the ONLY one right: {pretty_name(top_model)} "
                     f"({only_correct[top_model]:,} tweets).")
    else:
        lines.append("- Disagreement statistics need predictions from at least two models.")

    if categories is not None and not categories.empty:
        # Ignore tiny categories (fewer than 30 tweets): their accuracy is too noisy to quote.
        real_tags = categories[~categories["category"].isin(["all", "no_tag"])]
        large_enough = real_tags[real_tags["n"] >= 30]
        for model in error_models:
            column = f"acc_{model}"
            if large_enough.empty or large_enough[column].isna().all():
                continue
            worst = large_enough.loc[large_enough[column].idxmin()]
            lines.append(f"- Hardest heuristic category for {pretty_name(model)} (n >= 30): "
                         f"`{worst['category']}` (accuracy {100 * worst[column]:.2f}, n = {worst['n']:,}).")
        lines += ["", "Heuristic categories are simple text patterns, NOT ground-truth annotations:", ""]
        for tag_name, description in TAG_DESCRIPTIONS.items():
            lines.append(f"- `{tag_name}`: {description}")
    return lines + [""]


def write_summary(out_dir: Path, results_dir: Path, models: List[str], performance: pd.DataFrame,
                  efficiency: pd.DataFrame, disagreement: Optional[dict],
                  categories: Optional[pd.DataFrame], error_models: List[str]) -> None:
    """Write summary.md: headline numbers, warnings, and the list of produced files."""
    model_list = ", ".join(pretty_name(model) for model in models)
    lines = ["# Phase-3 analysis summary", ""]
    lines.append(f"Generated by `src/analysis.py` from `{results_dir}`. Models: {model_list}.")
    lines.append("")
    lines += summary_performance_lines(performance)
    lines += summary_efficiency_lines(efficiency, performance)
    lines += summary_error_lines(disagreement, categories, error_models)

    if WARNINGS:
        lines += ["## Warnings", ""]
        for message in WARNINGS:
            lines.append(f"- {message}")
        lines.append("")

    lines += ["## Files", ""]
    for path in sorted(out_dir.iterdir()):
        if path.is_file() and path.name != "summary.md":
            lines.append(f"- `{path.name}`")
    lines.append("- `summary.md`")

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Saved summary.md")


# =========================================================================== #
# 9. MAIN -- RUN EVERYTHING IN ORDER
# =========================================================================== #
def run_error_analysis(results: Dict[str, dict], models: List[str], out_dir: Path,
                       sample_size: int, seed: int, decimals: int):
    """
    Run all the per-tweet analysis. Returns (disagreement counts, category table, models used);
    the first two are None when they could not be computed.
    """
    merged = merge_predictions(results, models)
    if merged is None or merged.empty:
        warn("[Error analysis] No usable predictions; error analysis skipped.")
        return None, None, []

    # The models that actually have predictions (columns pred_<model> in the merged table).
    error_models = []
    for model in models:
        if f"pred_{model}" in merged.columns:
            error_models.append(model)

    tags = tag_all_tweets(merged["text"])

    # Disagreements only make sense with at least two models.
    disagreement = None
    if len(error_models) >= 2:
        disagreement = compute_disagreement_summary(merged, error_models, out_dir)
        compute_pairwise_agreement(merged, error_models, out_dir)
        write_disagreement_files(merged, tags, error_models, out_dir, sample_size, seed)
    else:
        warn("[Error analysis] Fewer than two models have predictions; disagreement files not written.")

    categories = compute_category_accuracy(merged, tags, error_models, out_dir, decimals)
    return disagreement, categories, error_models


def run_analysis(results_dir: str, out_dir: str, sample_size: int = 100, seed: int = 42,
                 models: Optional[List[str]] = None, decimals: int = 2) -> None:
    """Produce every table, figure and error-analysis file."""
    WARNINGS.clear()
    results_path = Path(results_dir)
    out_path = Path(out_dir)
    if not results_path.is_dir():
        raise FileNotFoundError(f"Results folder '{results_path}' does not exist.")
    out_path.mkdir(parents=True, exist_ok=True)

    # Step 1: find and load every model's files.
    model_list = find_model_folders(results_path, out_path, models)
    if not model_list:
        raise SystemExit(f"No model folders containing {MODEL_FILES} were found in '{results_path}'.")
    print(f"Models: {', '.join(model_list)}")
    results = load_all_results(results_path, model_list)

    # Step 2: tables and figures.
    performance = make_performance_table(results, model_list, out_path, decimals)
    efficiency = make_efficiency_table(results, model_list, out_path)
    plot_f1_vs_latency(results, model_list, out_path)
    plot_confusion_matrices(results, model_list, out_path)

    # Step 3: error analysis (needs the per-tweet predictions).
    disagreement, categories, error_models = run_error_analysis(
        results, model_list, out_path, sample_size, seed, decimals)

    # Step 4: the human-readable summary.
    write_summary(out_path, results_path, model_list, performance, efficiency,
                  disagreement, categories, error_models)
    print(f"Done with {len(WARNINGS)} warning(s). Outputs are in {out_path}")


def parse_args() -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description="Phase-3 tables, figures and error analysis for all models.")
    parser.add_argument("--results_dir", type=str, default="outputs/paper_models",
                        help="Folder with one sub-folder per model (metrics.json, benchmark.json, "
                             "test_predictions.csv).")
    parser.add_argument("--out_dir", type=str, default="results/paper",
                        help="Folder where all analysis outputs are written.")
    parser.add_argument("--sample_n", type=int, default=100,
                        help="Number of tweets in disagreements_sample.csv.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for the disagreement sample (same seed = same sample).")
    parser.add_argument("--models", nargs="+", default=None,
                        help="Model sub-folders to include, in table order (default: find them automatically).")
    parser.add_argument("--decimals", type=int, default=2,
                        help="Decimal places for percentages in the LaTeX tables.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_analysis(args.results_dir, args.out_dir, args.sample_n, args.seed, args.models, args.decimals)
