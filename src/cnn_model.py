"""
cnn_model.py
------------
Everything needed to reload and run the trained 1D CNN on any machine:

    from cnn_model import load_textcnn, make_predict_fn, make_batch_fn
    model, stoi, max_len = load_textcnn("checkpoints/<tag>.pt", "results/apple_m5/textcnn_artifacts.json", device)
    predict_fn = make_predict_fn(model, stoi, max_len, device)     # for run_evaluation(...)
    batch_fn   = make_batch_fn(texts, stoi, max_len)               # for run_benchmark(...)

Needs: tweet_tokenizer.py (same folder), the .pt checkpoint, and textcnn_artifacts.json
(vocabulary, max length and hyperparameters saved from the training notebook).
"""
import json

import torch
import torch.nn as nn
import torch.nn.functional as F

from tweet_tokenizer import UNK_IDX, glove_tokenize


class TextCNN(nn.Module):
    """Kim (2014)-style 1D CNN. Identical to the class used in the training notebook."""

    def __init__(self, vocab_size, emb_dim=128, n_filters=100, kernel_sizes=(2, 3, 4, 5),
                 n_classes=3, dropout=0.5, emb_matrix=None, freeze_emb=False, emb_dropout=0.0):
        super().__init__()
        if emb_matrix is not None:
            self.emb = nn.Embedding.from_pretrained(torch.tensor(emb_matrix, dtype=torch.float32),
                                                    freeze=freeze_emb, padding_idx=0)
            emb_dim = emb_matrix.shape[1]
        else:
            self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.emb_drop = nn.Dropout(emb_dropout)
        self.convs = nn.ModuleList([nn.Conv1d(emb_dim, n_filters, k) for k in kernel_sizes])
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(n_filters * len(kernel_sizes), n_classes)

    def forward(self, x):                                   # x: (batch, length) token ids
        e = self.emb_drop(self.emb(x)).transpose(1, 2)      # (batch, emb_dim, length)
        pooled = [F.relu(c(e)).max(dim=2).values for c in self.convs]
        return self.fc(self.drop(torch.cat(pooled, dim=1)))  # raw logits, shape (batch, 3)


def encode_texts(texts, stoi, max_len):
    """Tokenize, map to ids (unknown -> <unk>), truncate and zero-pad to max_len."""
    ids = torch.zeros(len(texts), max_len, dtype=torch.long)
    for i, t in enumerate(texts):
        toks = [stoi.get(w, UNK_IDX) for w in glove_tokenize(t)][:max_len]
        if toks:
            ids[i, :len(toks)] = torch.tensor(toks, dtype=torch.long)
    return ids


def load_textcnn(checkpoint_path, artifacts_path, device="cpu"):
    """Rebuild the model from textcnn_artifacts.json and load the weights. Returns (model, stoi, max_len)."""
    with open(artifacts_path, encoding="utf-8") as f:
        art = json.load(f)
    cfg, itos = art["config"], art["itos"]
    state = torch.load(checkpoint_path, map_location=device)
    model = TextCNN(len(itos), emb_dim=state["emb.weight"].shape[1],
                    n_filters=cfg["n_filters"], kernel_sizes=tuple(cfg["kernel_sizes"]),
                    dropout=cfg["dropout"], emb_dropout=cfg.get("emb_dropout", 0.0))
    model.load_state_dict(state)
    model.emb.weight.requires_grad_(not cfg["freeze_emb"])   # keeps trainable-parameter counts correct
    model.to(device).eval()
    stoi = {w: i for i, w in enumerate(itos)}
    return model, stoi, art["max_len"]


def make_predict_fn(model, stoi, max_len, device="cpu"):
    """predict_fn(list_of_texts) -> (n, 3) numpy logits, as run_evaluation expects."""
    model.eval()

    def predict(texts):
        with torch.no_grad():
            return model(encode_texts(texts, stoi, max_len).to(device)).cpu().numpy()
    return predict


def make_batch_fn(texts, stoi, max_len):
    """make_batch_fn(bs) -> (bs, max_len) id tensor, as run_benchmark expects."""
    ids = encode_texts(texts, stoi, max_len)
    return lambda bs: ids[:bs]