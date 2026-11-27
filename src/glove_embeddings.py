"""
glove_embeddings.py
-------------------
Download and load the GloVe Twitter vectors (2B tweets, 27B tokens, uncased)
without gensim. Only needs numpy (plus huggingface_hub for the download step).

Typical notebook use
    from glove_embeddings import load_glove_matrix
    emb_matrix, info = load_glove_matrix(itos, dim=200)   # itos = your index->word list
    model = TextCNN(len(itos), emb_matrix=emb_matrix)

Command line (just fetches the file and shows what is inside)
    python glove_embeddings.py
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HF_REPO_ID = "stanfordnlp/glove"
HF_FILENAME = "glove.twitter.27B.zip"
VALID_DIMS = (25, 50, 100, 200)


def download_glove_twitter(cache_dir: Optional[str] = None) -> Path:
    """
    Download glove.twitter.27B.zip (~1.5 GB) from Hugging Face and return its local path.
    The file is cached by huggingface_hub, so calling this again does not re-download.
    """
    from huggingface_hub import hf_hub_download  # imported lazily: not needed for local files

    path = hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME, cache_dir=cache_dir)
    return Path(path)


@contextmanager
def _open_glove_text(path: Path, dim: int):
    """
    Yield a text stream of the GloVe file for `dim`. Accepts:
      - the original glove.twitter.27B.zip (reads the right member without unzipping),
      - a .txt.gz file (e.g. the Zenodo mirror),
      - a plain .txt file (e.g. from Kaggle).
    """
    path = Path(path)
    if path.suffix == ".zip":
        member = f"glove.twitter.27B.{dim}d.txt"
        with zipfile.ZipFile(path) as z:
            matches = [n for n in z.namelist() if n.endswith(member)]
            if not matches:
                raise FileNotFoundError(f"'{member}' not found in {path}. Contents: {z.namelist()}")
            with z.open(matches[0]) as raw:
                yield io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
    elif path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            yield f
    else:
        with open(path, encoding="utf-8", errors="replace") as f:
            yield f


def _fingerprint(itos: Sequence[str], dim: int) -> str:
    """Hash of the vocabulary + dim, so a cached matrix is never reused for a different vocab."""
    h = hashlib.sha256()
    h.update(str(dim).encode())
    h.update("\n".join(itos).encode("utf-8"))
    return h.hexdigest()


def load_glove_matrix(
    itos: Sequence[str],
    dim: int = 200,
    source_path: Optional[str] = None,
    cache_path: Optional[str] = None,
    pad_idx: int = 0,
    unk_idx: int = 1,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[np.ndarray, Dict]:
    """
    Build an embedding matrix of shape (len(itos), dim); row i is the GloVe vector for itos[i].

    - Words missing from GloVe get small random vectors (std 0.1), so they remain trainable.
    - Row `pad_idx` is all zeros.
    - The result is cached as .npz and reused only if the vocabulary and dim are unchanged.
    - `source_path` can point to a local .zip / .txt.gz / .txt; if None, the zip is downloaded.

    Returns (matrix, info) where info has found / total / coverage / missing_sample / from_cache.
    """
    if dim not in VALID_DIMS:
        raise ValueError(f"dim must be one of {VALID_DIMS}, got {dim}")

    itos = list(itos)
    cache = Path(cache_path) if cache_path else Path("glove_cache") / f"glove_twitter_{dim}d.npz"
    fingerprint = _fingerprint(itos, dim)

    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        if str(data["fingerprint"]) == fingerprint:
            missing = [str(w) for w in data["missing"]]
            total = int(data["total"])
            info = _make_info(total - len(missing), total, missing, from_cache=True)
            if verbose:
                print(f"[glove] loaded cached matrix {cache} | coverage {info['coverage']:.1%}")
            return data["matrix"], info

    src = Path(source_path) if source_path else download_glove_twitter()

    rng = np.random.default_rng(seed)
    matrix = rng.normal(0.0, 0.1, (len(itos), dim)).astype("float32")
    matrix[pad_idx] = 0.0

    wanted = {w: i for i, w in enumerate(itos) if i not in (pad_idx, unk_idx)}
    remaining = set(wanted)
    if verbose:
        print(f"[glove] scanning {src.name} ({dim}d) for {len(wanted):,} words ...")

    with _open_glove_text(src, dim) as f:
        for line in f:
            word, _, rest = line.partition(" ")
            idx = wanted.get(word)
            if idx is None or word not in remaining:
                continue
            vec = rest.split()
            if len(vec) != dim:          # also skips a Zenodo-style header line
                continue
            matrix[idx] = np.asarray(vec, dtype="float32")
            remaining.discard(word)
            if not remaining:
                break

    missing = sorted(remaining)
    total = len(wanted)
    info = _make_info(total - len(missing), total, missing, from_cache=False)

    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, matrix=matrix, fingerprint=np.array(fingerprint),
             missing=np.array(missing, dtype=str), total=np.array(total))
    if verbose:
        print(f"[glove] coverage {info['coverage']:.1%} ({info['found']:,}/{total:,}) | cached to {cache}")
    return matrix, info


def _make_info(found: int, total: int, missing: List[str], from_cache: bool) -> Dict:
    return {
        "found": found,
        "total": total,
        "coverage": found / total if total else 0.0,
        "missing_sample": missing[:50],
        "from_cache": from_cache,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download GloVe Twitter vectors and check the file.")
    parser.add_argument("--cache-dir", default=None, help="huggingface_hub cache directory")
    args = parser.parse_args()
    zip_path = download_glove_twitter(args.cache_dir)
    print(f"Downloaded to: {zip_path}")
    with zipfile.ZipFile(zip_path) as z:
        print("Contents:", z.namelist())