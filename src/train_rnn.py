"""
train_rnn.py - Train, tune, evaluate, and benchmark Member B's recurrent models
               (Uni-LSTM, Bi-LSTM, Uni-GRU, Bi-GRU) using the team pipeline.
"""

import argparse
import gc
import json
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

from benchmark import run_benchmark
from data_loader import (
    PROJECT_ROOT,
    compute_dataset_stats,
    load_tweet_eval_sentiment,
    set_seed,
)
from eval_utils import run_evaluation
from glove_embeddings import load_glove_matrix
from rnn_model import TextRNN, encode_texts, make_predict_fn
from tweet_tokenizer import build_vocab, glove_tokenize


METRICS = ["accuracy", "macro_recall", "macro_f1", "f1_negative", "f1_neutral", "f1_positive"]
MODEL_SPECS = {
    "unilstm": {"rnn_type": "lstm", "bidirectional": False, "label": "Uni-LSTM"},
    "bilstm":  {"rnn_type": "lstm", "bidirectional": True,  "label": "Bi-LSTM"},
    "unigru":  {"rnn_type": "gru",  "bidirectional": False, "label": "Uni-GRU"},
    "bigru":   {"rnn_type": "gru",  "bidirectional": True,  "label": "Bi-GRU"},
}

BASELINE_BASE = dict(
    freeze_emb=True,
    hidden_dim=128,
    num_layers=1,
    dropout=0.5,
    emb_dropout=0.0,
    lr=1e-3,
    weight_decay=0.0,
    batch_size=64,
)

TUNED_BASE = dict(
    freeze_emb=False,
    hidden_dim=128,
    num_layers=1,
    dropout=0.3,
    emb_dropout=0.1,
    lr=1e-3,
    weight_decay=1e-4,
    batch_size=64,
)

SEARCH_SPACE = {
    "freeze_emb":   [True, False],
    "hidden_dim":   [64, 128, 256],
    "num_layers":   [1, 2],
    "dropout":      [0.3, 0.5],
    "emb_dropout":  [0.0, 0.2],
    "lr":           [5e-4, 1e-3, 2e-3],
    "weight_decay": [0.0, 1e-5, 1e-4],
    "batch_size":   [32, 64],
}

FINAL_SEEDS = [100, 101, 102, 103, 104]
N_TRIALS, SEARCH_SEEDS = 8, [0, 1]
SMOKE_SIZES = {"train": 2000, "validation": 500, "test": 1000}


def pick_device(choice):
    if choice != "auto":
        return choice
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def wait_for_gpu(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device.startswith("mps"):
        torch.mps.synchronize()


def free_gpu_memory(device):
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    elif device.startswith("mps"):
        torch.mps.empty_cache()


def split_cfg(cfg):
    hp = dict(cfg)
    train_kw = {k: hp.pop(k) for k in ("lr", "weight_decay", "batch_size")}
    return train_kw, hp


def run_tag(prefix, config_name, select):
    return f"{prefix}_{config_name}" if select == "macro_recall" else f"{prefix}_{config_name}_f1sel"


def train_rnn(
    tag,
    seed,
    cfg,
    data,
    emb_matrix,
    device,
    checkpoint_dir,
    max_epochs=15,
    patience=5,
    use_class_weights=True,
    select="macro_recall",
    verbose=True,
):
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    train_kw, model_kw = split_cfg(cfg)

    set_seed(seed)
    m = TextRNN(len(data["itos"]), emb_matrix=emb_matrix, **model_kw).to(device)

    opt = torch.optim.Adam(
        [p for p in m.parameters() if p.requires_grad],
        lr=train_kw["lr"],
        weight_decay=train_kw["weight_decay"],
    )

    counts = np.bincount(y_train.numpy(), minlength=3)
    cw = torch.tensor(len(y_train) / (3 * counts), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=cw if use_class_weights else None)

    dl = DataLoader(TensorDataset(X_train, y_train), batch_size=train_kw["batch_size"], shuffle=True)

    os.makedirs(checkpoint_dir, exist_ok=True)
    ckpt = os.path.join(checkpoint_dir, f"{tag}.pt")

    best, bad, best_val, t0 = -1.0, 0, {}, time.perf_counter()
    best_epoch, history = -1, []

    for epoch in range(max_epochs):
        m.train()
        total = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(m(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=1.0)
            opt.step()
            total += loss.item() * len(xb)

        m.eval()
        with torch.no_grad():
            pred = m(X_val.to(device)).argmax(1).cpu().numpy()
        val = {
            "macro_f1": f1_score(y_val.numpy(), pred, average="macro"),
            "macro_recall": recall_score(y_val.numpy(), pred, average="macro"),
        }

        history.append({
            "epoch": epoch,
            "train_loss": total / len(y_train),
            "val_macro_recall": float(val["macro_recall"]),
            "val_macro_f1": float(val["macro_f1"]),
        })
        if verbose:
            print(
                f"  [{tag}] epoch {epoch}  loss {total / len(y_train):.3f}  "
                f"val recall {val['macro_recall']:.4f}  val F1 {val['macro_f1']:.4f}",
                flush=True,
            )

        if val[select] > best:
            best, bad, best_val, best_epoch = val[select], 0, val, epoch
            torch.save(m.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= patience:
                break

    m.load_state_dict(torch.load(ckpt, map_location=device))
    wait_for_gpu(device)
    secs = time.perf_counter() - t0

    info = {"best_epoch": best_epoch, "epochs_run": len(history), "history": history}
    return m, best_val, secs, info


def sample_trials(space, n, seed=123, first=None):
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


def run_search(prefix, spec, data, emb_matrix, device, args):
    base_first = {**TUNED_BASE, "rnn_type": spec["rnn_type"], "bidirectional": spec["bidirectional"]}
    raw_trials = sample_trials(SEARCH_SPACE, N_TRIALS, first={k: base_first[k] for k in SEARCH_SPACE})
    trials = [{**t, "rnn_type": spec["rnn_type"], "bidirectional": spec["bidirectional"]} for t in raw_trials]

    log_path = os.path.join(args.results_dir, f"{prefix}_search_log.csv")
    done_ids = set(pd.read_csv(log_path)["trial"]) if os.path.exists(log_path) else set()

    for i, cfg in enumerate(trials):
        if i in done_ids:
            continue
        vals = []
        for seed in SEARCH_SEEDS:
            tag = f"{prefix}_search_t{i}_s{seed}"
            m, val, _, _ = train_rnn(
                tag, seed, cfg, data, emb_matrix, device,
                args.checkpoint_dir, max_epochs=args.max_epochs,
                patience=args.patience, verbose=False,
            )
            vals.append(val)
            del m
            free_gpu_memory(device)
            ckpt_tmp = os.path.join(args.checkpoint_dir, f"{tag}.pt")
            if os.path.exists(ckpt_tmp):
                os.remove(ckpt_tmp)

        row = {
            "trial": i,
            **{k: str(v) for k, v in cfg.items()},
            "val_macro_recall": float(np.mean([v["macro_recall"] for v in vals])),
            "val_macro_f1": float(np.mean([v["macro_f1"] for v in vals])),
        }
        pd.DataFrame([row]).to_csv(log_path, mode="a", header=not os.path.exists(log_path), index=False)
        print(f"[{prefix}] trial {i} done | val recall {row['val_macro_recall']:.4f} | val F1 {row['val_macro_f1']:.4f}")

    log = pd.read_csv(log_path).sort_values("val_macro_f1", ascending=False)
    best_cfg = trials[int(log.iloc[0]["trial"])]
    print(f"[{prefix}] Best tuned config:", best_cfg)
    return best_cfg


def final_run(prefix, config_name, cfg, select, seed, data, emb_matrix, device, args):
    tag = f"{run_tag(prefix, config_name, select)}_s{seed}"
    run_dir = Path(args.results_dir) / tag
    ckpt = Path(args.checkpoint_dir) / f"{tag}.pt"

    if (
        args.resume
        and (run_dir / "metrics.json").exists()
        and (run_dir / "training_log.json").exists()
        and ckpt.exists()
    ):
        print(f"{tag}: already finished, skipping (--resume)")
        return

    print(f"\n=== {tag} (config={config_name}, best epoch by val {select}, seed={seed}) ===", flush=True)
    m, val, secs, info = train_rnn(
        tag, seed, cfg, data, emb_matrix, device, args.checkpoint_dir,
        max_epochs=args.max_epochs, patience=args.patience,
        select=select, verbose=True,
    )

    predict = make_predict_fn(m, data["stoi"], data["max_len"], device)
    r = run_evaluation(tag, predict, data["test_df"], args.results_dir, train_time_sec=secs)

    log = {
        "run_name": tag,
        "model_family": prefix,
        "config_name": config_name,
        "select": select,
        "seed": seed,
        "config": cfg,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "use_class_weights": True,
        "best_val_macro_recall": float(val["macro_recall"]),
        "best_val_macro_f1": float(val["macro_f1"]),
        "best_epoch": info["best_epoch"],
        "epochs_run": info["epochs_run"],
        "train_time_sec": float(secs),
        "test_eval_time_sec": r["test_eval_time_sec"],
        "sec_per_epoch": float(secs) / max(info["epochs_run"], 1),
        "device": device,
        "torch_version": torch.__version__,
        "n_train": len(data["y_train"]),
        "n_val": len(data["y_val"]),
        "n_test": len(data["test_df"]),
        "max_len": data["max_len"],
        "vocab_size": len(data["itos"]),
        "checkpoint": str(ckpt),
        "smoke": args.smoke,
        "history": info["history"],
    }
    with open(run_dir / "training_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    print(
        f"{tag} done | epochs {info['epochs_run']} (best {info['best_epoch']}) | "
        f"train {secs:.1f}s | val recall {val['macro_recall']:.4f} F1 {val['macro_f1']:.4f} | "
        f"test macro-F1 {round(r['macro_f1'], 4)}",
        flush=True,
    )

    del m, predict
    free_gpu_memory(device)


def benchmark_best_model(prefix, tuned_cfg, seeds, data, emb_matrix, device, args):
    """Benchmark the best tuned F1-selected (or recall-selected) checkpoint for `prefix`."""
    candidates = []
    for select, label in [("macro_f1", "tuned_f1sel"), ("macro_recall", "tuned")]:
        for seed in seeds:
            tag = f"{run_tag(prefix, 'tuned', select)}_s{seed}"
            log_path = Path(args.results_dir) / tag / "training_log.json"
            ckpt_path = Path(args.checkpoint_dir) / f"{tag}.pt"
            if log_path.exists() and ckpt_path.exists():
                log = json.load(open(log_path, encoding="utf-8"))
                candidates.append((log["best_val_macro_f1"], tag, str(ckpt_path), log["config"]))
        if candidates:
            break

    if not candidates:
        print(f"\n[{prefix}] benchmark skipped: no finished tuned run found")
        return

    candidates.sort(reverse=True)
    best_val_f1, tag, ckpt, best_cfg = candidates[0]
    print(f"\n=== Benchmark: {tag} (val macro-F1 {best_val_f1:.4f}) ===")

    free_gpu_memory(device)
    _, model_kw = split_cfg(best_cfg)
    model = TextRNN(len(data["itos"]), emb_matrix=emb_matrix, **model_kw).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))

    artifacts = {
        "config": best_cfg,
        "itos": data["itos"],
        "max_len": data["max_len"],
        "checkpoint": os.path.basename(ckpt),
    }
    art_path = os.path.join(args.results_dir, f"{prefix}_artifacts.json")
    with open(art_path, "w", encoding="utf-8") as f:
        json.dump(artifacts, f, indent=2)

    X_val = data["X_val"]
    stats = run_benchmark(
        prefix,
        model,
        ckpt,
        make_batch_fn=lambda bs: X_val[:bs],
        output_dir=args.results_dir,
        device=device,
    )
    print(json.dumps(stats, indent=2))
    del model
    free_gpu_memory(device)


def generate_section_5_1_outputs(results_dir, figures_dir="results/apple_m5/figures"):
    """Generate Section 5.1 training convergence curves and parameter-efficiency summary."""
    res_path = Path(results_dir)
    fig_path = Path(figures_dir)
    fig_path.mkdir(parents=True, exist_ok=True)

    # 1. Convergence Curves (mean validation Macro-F1 and train loss across seeds)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    plotted_any = False

    for prefix, spec in MODEL_SPECS.items():
        histories = []
        for folder in sorted(res_path.glob(f"{prefix}_tuned_f1sel_s*")):
            log_file = folder / "training_log.json"
            if log_file.exists():
                histories.append(json.load(open(log_file, encoding="utf-8"))["history"])
        if not histories:
            for folder in sorted(res_path.glob(f"{prefix}_baseline_f1sel_s*")):
                log_file = folder / "training_log.json"
                if log_file.exists():
                    histories.append(json.load(open(log_file, encoding="utf-8"))["history"])
        if not histories:
            continue

        max_ep = max(len(h) for h in histories)
        epochs = np.arange(1, max_ep + 1)
        loss_mat = np.full((len(histories), max_ep), np.nan)
        f1_mat = np.full((len(histories), max_ep), np.nan)
        for r_idx, h in enumerate(histories):
            for entry in h:
                ep = entry["epoch"]
                loss_mat[r_idx, ep] = entry["train_loss"]
                f1_mat[r_idx, ep] = entry["val_macro_f1"]

        axes[0].plot(epochs, np.nanmean(loss_mat, axis=0), marker="o", label=spec["label"])
        axes[1].plot(epochs, np.nanmean(f1_mat, axis=0), marker="o", label=spec["label"])
        plotted_any = True

    if plotted_any:
        axes[0].set_title("Training Loss Convergence")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Cross-Entropy Loss")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        axes[1].set_title("Validation Macro-F1 Convergence")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Validation Macro-F1")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()

        plt.tight_layout()
        out_curve = fig_path / "rnn_convergence_curves.png"
        plt.savefig(out_curve, dpi=300)
        print(f"Saved Section 5.1 convergence plot -> {out_curve}")
    plt.close(fig)

    # 2. Parameter-efficiency summary table & plot
    eff_rows = []
    for prefix, spec in MODEL_SPECS.items():
        bench_file = res_path / prefix / "benchmark.json"
        if not bench_file.exists():
            continue
        b = json.load(open(bench_file, encoding="utf-8"))
        f1_vals = []
        for m_file in sorted(res_path.glob(f"{prefix}_tuned_f1sel_s*/metrics.json")):
            f1_vals.append(json.load(open(m_file, encoding="utf-8"))["macro_f1"])
        if not f1_vals:
            for m_file in sorted(res_path.glob(f"{prefix}_baseline_f1sel_s*/metrics.json")):
                f1_vals.append(json.load(open(m_file, encoding="utf-8"))["macro_f1"])
        if f1_vals:
            eff_rows.append({
                "model": spec["label"],
                "total_params": b["total_params"],
                "trainable_params": b["trainable_params"],
                "checkpoint_size_mb": b["checkpoint_size_mb"],
                "bs1_latency_ms": b["batch_1_mean_ms"],
                "bs32_throughput_tps": b["batch_32_tweets_per_sec"],
                "test_macro_f1_mean": round(float(np.mean(f1_vals)), 4),
            })

    if eff_rows:
        eff_df = pd.DataFrame(eff_rows)
        eff_csv = res_path / "rnn_parameter_efficiency.csv"
        eff_df.to_csv(eff_csv, index=False)
        print(f"Saved parameter-efficiency table -> {eff_csv}")
        print(eff_df.to_string(index=False))


def parse_args():
    p = argparse.ArgumentParser(description="Train and evaluate Member B's LSTM & GRU models.")
    p.add_argument("--parquet_dir", default="dataset/sentiment")
    p.add_argument("--models", nargs="+", default=["unilstm", "bilstm", "unigru", "bigru"],
                   choices=list(MODEL_SPECS.keys()))
    p.add_argument("--configs", nargs="+", default=["tuned", "baseline"], choices=["tuned", "baseline"])
    p.add_argument("--seeds", nargs="+", type=int, default=FINAL_SEEDS)
    p.add_argument("--selections", nargs="+", default=["recall", "f1"], choices=["recall", "f1"])
    p.add_argument("--max_epochs", type=int, default=None)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--device", default="auto")
    p.add_argument("--results_dir", default="results/apple_m5")
    p.add_argument("--checkpoint_dir", default="checkpoints_m5")
    p.add_argument("--figures_dir", default="results/apple_m5/figures")
    p.add_argument("--run_search", action="store_true",
                   help="Run validation hyperparameter search before final multi-seed runs.")
    p.add_argument("--skip_benchmark", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.max_epochs is None:
        args.max_epochs = 1 if args.smoke else 15
    return args


def main():
    args = parse_args()
    device = pick_device(args.device)
    set_seed(42)

    print(f"device: {device} | torch {torch.__version__} | models: {args.models}")
    parquet_dir = None if args.parquet_dir.lower() in ("hf", "none") else args.parquet_dir
    splits = load_tweet_eval_sentiment(parquet_dir=parquet_dir)
    train_df, val_df, test_df = splits["train"], splits["validation"], splits["test"]
    print(compute_dataset_stats(splits).to_string(index=False))

    itos, stoi = build_vocab(train_df["text"], min_count=2)
    lens = train_df["text"].map(lambda t: len(glove_tokenize(t)))
    max_len = int(lens.quantile(0.99))

    glove_cache = PROJECT_ROOT / "glove_cache" / "glove_twitter_200d.npz"
    emb_matrix, glove_info = load_glove_matrix(itos, dim=200, cache_path=str(glove_cache))
    print(f"MAX_LEN = {max_len} | vocab = {len(itos)} | GloVe coverage = {glove_info['coverage']:.4f}")

    if args.smoke:
        train_df = train_df.sample(n=SMOKE_SIZES["train"], random_state=0).reset_index(drop=True)
        val_df = val_df.sample(n=SMOKE_SIZES["validation"], random_state=0).reset_index(drop=True)
        test_df = test_df.sample(n=SMOKE_SIZES["test"], random_state=0).reset_index(drop=True)

    data = {
        "itos": itos,
        "stoi": stoi,
        "max_len": max_len,
        "test_df": test_df,
        "X_train": encode_texts(train_df["text"].tolist(), stoi, max_len),
        "y_train": torch.tensor(train_df["label"].values),
        "X_val": encode_texts(val_df["text"].tolist(), stoi, max_len),
        "y_val": torch.tensor(val_df["label"].values),
    }

    os.makedirs(args.results_dir, exist_ok=True)
    selection_map = [("recall", "macro_recall"), ("f1", "macro_f1")]

    for prefix in args.models:
        spec = MODEL_SPECS[prefix]
        cfgs = {
            "baseline": {**BASELINE_BASE, "rnn_type": spec["rnn_type"], "bidirectional": spec["bidirectional"]},
            "tuned": {**TUNED_BASE, "rnn_type": spec["rnn_type"], "bidirectional": spec["bidirectional"]},
        }

        if args.run_search and "tuned" in args.configs:
            cfgs["tuned"] = run_search(prefix, spec, data, emb_matrix, device, args)

        for sel_key, sel_metric in selection_map:
            if sel_key not in args.selections:
                continue
            for cfg_name in args.configs:
                for seed in args.seeds:
                    final_run(prefix, cfg_name, cfgs[cfg_name], sel_metric, seed, data, emb_matrix, device, args)

        if not args.skip_benchmark and "tuned" in args.configs:
            benchmark_best_model(prefix, cfgs["tuned"], args.seeds, data, emb_matrix, device, args)

    generate_section_5_1_outputs(args.results_dir, args.figures_dir)
    print("\nAll RNN runs complete.")


if __name__ == "__main__":
    main()