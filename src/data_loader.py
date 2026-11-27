import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

LABEL_NAMES = {0: "negative", 1: "neutral", 2: "positive"}
PROJECT_ROOT = Path(__file__).resolve().parent.parent

def set_seed(seed: int = 42) -> None:
    """Lock random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_parquet_dir(parquet_dir: str) -> Path:
    candidate = Path(parquet_dir)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    if candidate.exists():
        return candidate.resolve()
    from_root = PROJECT_ROOT / candidate
    if from_root.exists():
        return from_root.resolve()
    raise FileNotFoundError(
        f"Parquet directory '{parquet_dir}' not found. "
        f"Checked '{Path.cwd() / candidate}' and '{from_root}'."
    )


def load_tweet_eval_sentiment(
    parquet_dir: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Load train, validation, and test splits for TweetEval Sentiment as pandas DataFrames.
    - If `parquet_dir` is provided, recursively searches for parquet files matching *{split}*.parquet.
    - Otherwise loads `cardiffnlp/tweet_eval` (`sentiment`) from Hugging Face.
    """
    splits: Dict[str, pd.DataFrame] = {}

    if parquet_dir is not None:
        base = _resolve_parquet_dir(parquet_dir)
        all_parquets = sorted(base.rglob("*.parquet"))
        for split in ["train", "validation", "test"]:
            matches = [p for p in all_parquets if split in p.stem.lower() or split in [part.lower() for part in p.parts]]
            if not matches:
                found_names = [str(p.relative_to(base)) for p in all_parquets[:15]]
                raise FileNotFoundError(
                    f"No parquet file found for split '{split}' in '{base}'. "
                    f"Parquet files found ({len(all_parquets)}): {found_names}"
                )
            df = pd.concat([pd.read_parquet(p) for p in matches], ignore_index=True)
            splits[split] = _clean_dataframe(df)
    else:
        ds = load_dataset("cardiffnlp/tweet_eval", "sentiment", cache_dir=cache_dir)
        for split in ["train", "validation", "test"]:
            splits[split] = _clean_dataframe(ds[split].to_pandas())

    return splits


def _clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names, drop empty/null tweets, and cast labels to int."""
    df = df[["text", "label"]].copy()
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df["label"] = df["label"].astype(int)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    return df


def basic_tweet_normalize(text: str, lowercase: bool = True) -> str:
    """
    Lightweight shared normalization for CNN/LSTM/GRU baselines.
    Note: TweetEval already normalizes many mentions/URLs as `@user` and `http`.
    """
    tokens = text.split()
    norm_tokens: List[str] = []
    for tok in tokens:
        low = tok.lower()
        if low.startswith("http://") or low.startswith("https://") or low == "http":
            norm_tokens.append("<url>")
        elif low.startswith("@") and len(low) > 1:
            norm_tokens.append("<user>")
        else:
            norm_tokens.append(tok.lower() if lowercase else tok)
    return " ".join(norm_tokens)


def compute_dataset_stats(splits: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Generate split size, class distribution, and whitespace token-length stats for the paper."""
    rows = []
    for split_name, df in splits.items():
        lengths = df["text"].str.split().str.len()
        counts = df["label"].value_counts().to_dict()
        total = len(df)
        rows.append({
            "split": split_name,
            "total": total,
            "neg_count": counts.get(0, 0),
            "neg_pct": round(100.0 * counts.get(0, 0) / total, 2),
            "neu_count": counts.get(1, 0),
            "neu_pct": round(100.0 * counts.get(1, 0) / total, 2),
            "pos_count": counts.get(2, 0),
            "pos_pct": round(100.0 * counts.get(2, 0) / total, 2),
            "mean_tokens": round(float(lengths.mean()), 2),
            "median_tokens": float(lengths.median()),
            "max_tokens": int(lengths.max()),
        })
    return pd.DataFrame(rows)


class RawTextDataset(Dataset):
    """Stores raw or lightly normalized tweet text + integer sentiment label."""

    def __init__(self, texts: List[str], labels: List[int]):
        assert len(texts) == len(labels), "Texts and labels must have the same length."
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Tuple[str, int]:
        return self.texts[idx], int(self.labels[idx])


def make_text_dataloader(
    df: pd.DataFrame,
    batch_size: int = 32,
    shuffle: bool = False,
    preprocess_fn=basic_tweet_normalize,
    num_workers: int = 0,
) -> DataLoader:
    """
    Build a DataLoader yielding `(texts_list, labels_tensor)` so each model
    (CNN/LSTM/GRU with vocab/embeddings, or BERTweet with HuggingFace tokenizer)
    can apply its own tokenization cleanly in its training/eval loop.
    """
    texts = df["text"].tolist()
    if preprocess_fn is not None:
        texts = [preprocess_fn(t) for t in texts]
    labels = df["label"].tolist()
    dataset = RawTextDataset(texts, labels)

    def collate_fn(batch):
        batch_texts, batch_labels = zip(*batch)
        return list(batch_texts), torch.tensor(batch_labels, dtype=torch.long)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )


if __name__ == "__main__":
    set_seed(42)
    # Pass parquet_dir="dataset/sentiment" (or set to None to load straight from Hugging Face)
    data_splits = load_tweet_eval_sentiment(parquet_dir="Machine-learning-Sentiment-Analysis/dataset/sentiment")
    stats_df = compute_dataset_stats(data_splits)
    print(stats_df.to_string(index=False))

    train_loader = make_text_dataloader(data_splits["train"], batch_size=32, shuffle=True)
    sample_texts, sample_labels = next(iter(train_loader))
    print(f"\nSample batch size: {len(sample_texts)} | Labels shape: {sample_labels.shape}")
    print(f"Example tweet: {sample_texts[0]} -> label={sample_labels[0].item()} ({LABEL_NAMES[sample_labels[0].item()]})")

    expected_names = [LABEL_NAMES[i] for i in sorted(LABEL_NAMES)]
    print("Label names:", expected_names)  # expect ['negative', 'neutral', 'positive']
    train_df = data_splits["train"]
    for lab in (0, 1, 2):
        print(lab, train_df[train_df.label == lab]["text"].head(2).tolist())