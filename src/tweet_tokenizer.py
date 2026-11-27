"""
tweet_tokenizer.py
------------------
Shared tweet tokenizer and vocabulary builder for every model that uses GloVe-Twitter
(CNN, LSTM, GRU). Standard library only: no torch or numpy needed.

    from tweet_tokenizer import glove_tokenize, build_vocab
    itos, stoi = build_vocab(train_df["text"])        # build from TRAIN only

Why it exists: GloVe-Twitter has no vector for glued tokens like "good!!" or "\"\"\"hello", and
writes repeated punctuation as "! <repeat>". Splitting punctuation off and mapping urls,
mentions, hashtags and numbers to special tokens raised GloVe coverage from ~51% to ~92%.

Do not edit the rules without rebuilding the vocabulary and the GloVe cache.
"""
import re
from collections import Counter
from typing import Dict, Iterable, List, Tuple

PAD_TOKEN, UNK_TOKEN = "<pad>", "<unk>"
PAD_IDX, UNK_IDX = 0, 1

_URL = re.compile(r"https?://\S+|\bhttp\b")
_USER = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#(\w+)")
_NUMBER = re.compile(r"\b\d+(?:[.,:]\d+)*\b")
_REPEAT = re.compile(r"([!?.,])\1+")
_TOKEN = re.compile(r"<[a-z]+>|\w+(?:'\w+)?|[^\w\s]")


def glove_tokenize(text: str) -> List[str]:
    """Lowercase, normalise urls/mentions/hashtags/numbers/repeated punctuation, then split."""
    t = text.lower().replace("\u2019", "'")
    t = _URL.sub(" <url> ", t)
    t = _USER.sub(" <user> ", t)
    t = _HASHTAG.sub(r" <hashtag> \1 ", t)
    t = _NUMBER.sub(" <number> ", t)
    t = _REPEAT.sub(r" \1 <repeat> ", t)
    return _TOKEN.findall(t)


def build_vocab(texts: Iterable[str], min_count: int = 2) -> Tuple[List[str], Dict[str, int]]:
    """Return (itos, stoi). Index 0 = <pad>, 1 = <unk>, then words by frequency (min_count)."""
    counter = Counter(tok for t in texts for tok in glove_tokenize(t))
    itos = [PAD_TOKEN, UNK_TOKEN] + [w for w, c in counter.most_common() if c >= min_count]
    stoi = {w: i for i, w in enumerate(itos)}
    return itos, stoi


if __name__ == "__main__":
    demo = "@user this is sooo good!!! http #blessed 2 hours"
    print(glove_tokenize(demo))