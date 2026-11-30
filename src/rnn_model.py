"""
rnn_model.py
------------
Recurrent architectures (Uni-LSTM, Bi-LSTM, Uni-GRU, Bi-GRU) and reload helpers
matching cnn_model.py so every model plugs directly into eval_utils.py and benchmark.py.
"""
import json

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from tweet_tokenizer import UNK_IDX, glove_tokenize


class TextRNN(nn.Module):
    """Unidirectional or Bidirectional LSTM / GRU classifier over pretrained GloVe embeddings."""

    def __init__(
        self,
        vocab_size: int,
        emb_dim: int = 200,
        hidden_dim: int = 128,
        num_layers: int = 1,
        rnn_type: str = "lstm",
        bidirectional: bool = False,
        n_classes: int = 3,
        dropout: float = 0.5,
        emb_matrix=None,
        freeze_emb: bool = False,
        emb_dropout: float = 0.0,
    ):
        super().__init__()
        self.rnn_type = rnn_type.lower()
        self.bidirectional = bidirectional
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        if emb_matrix is not None:
            self.emb = nn.Embedding.from_pretrained(
                torch.tensor(emb_matrix, dtype=torch.float32),
                freeze=freeze_emb,
                padding_idx=0,
            )
            emb_dim = emb_matrix.shape[1]
        else:
            self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)

        self.emb_drop = nn.Dropout(emb_dropout)
        rnn_dropout = dropout if num_layers > 1 else 0.0

        if self.rnn_type == "lstm":
            self.rnn = nn.LSTM(
                input_size=emb_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=bidirectional,
                dropout=rnn_dropout,
            )
        elif self.rnn_type == "gru":
            self.rnn = nn.GRU(
                input_size=emb_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=bidirectional,
                dropout=rnn_dropout,
            )
        else:
            raise ValueError(f"Unsupported rnn_type '{rnn_type}'. Expected 'lstm' or 'gru'.")

        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(out_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, max_len) token IDs with padding_idx=0
        lengths = (x != 0).sum(dim=1).clamp(min=1).cpu()
        e = self.emb_drop(self.emb(x))
        packed = pack_padded_sequence(e, lengths, batch_first=True, enforce_sorted=False)

        if self.rnn_type == "lstm":
            _, (h_n, _) = self.rnn(packed)
        else:
            _, h_n = self.rnn(packed)

        if self.bidirectional:
            feat = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            feat = h_n[-1]

        return self.fc(self.drop(feat))


def encode_texts(texts, stoi, max_len):
    """Tokenize, map to IDs (unknown -> <unk>), truncate and zero-pad to max_len."""
    ids = torch.zeros(len(texts), max_len, dtype=torch.long)
    for i, t in enumerate(texts):
        toks = [stoi.get(w, UNK_IDX) for w in glove_tokenize(t)][:max_len]
        if toks:
            ids[i, : len(toks)] = torch.tensor(toks, dtype=torch.long)
    return ids


def load_textrnn(checkpoint_path, artifacts_path, device="cpu"):
    """Rebuild a trained TextRNN from <prefix>_artifacts.json and load its weights."""
    with open(artifacts_path, encoding="utf-8") as f:
        art = json.load(f)
    cfg, itos = art["config"], art["itos"]
    state = torch.load(checkpoint_path, map_location=device)
    model = TextRNN(
        vocab_size=len(itos),
        emb_dim=state["emb.weight"].shape[1],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        rnn_type=cfg["rnn_type"],
        bidirectional=cfg["bidirectional"],
        dropout=cfg["dropout"],
        emb_dropout=cfg.get("emb_dropout", 0.0),
    )
    model.load_state_dict(state)
    model.emb.weight.requires_grad_(not cfg["freeze_emb"])
    model.to(device).eval()
    stoi = {w: i for i, w in enumerate(itos)}
    return model, stoi, art["max_len"]


def make_predict_fn(model, stoi, max_len, device="cpu"):
    """predict_fn(list_of_texts) -> (n, 3) numpy logits, as eval_utils.run_evaluation expects."""
    model.eval()

    def predict(texts):
        with torch.no_grad():
            return model(encode_texts(texts, stoi, max_len).to(device)).cpu().numpy()

    return predict


def make_batch_fn(texts, stoi, max_len):
    """make_batch_fn(bs) -> (bs, max_len) ID tensor, as benchmark.run_benchmark expects."""
    ids = encode_texts(texts, stoi, max_len)
    return lambda bs: ids[:bs]