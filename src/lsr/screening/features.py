"""Text representations for title/abstract screening.

Three families are supported:

* ``tfidf``  - sparse word 1-2 gram TF-IDF (sublinear tf). Fast, strong baseline.
* ``lsa``    - TF-IDF followed by truncated SVD (latent semantic analysis); a dense,
               fully offline embedding that needs no model download.
* ``sbert``  - biomedical sentence embeddings from Hugging Face via
               ``sentence-transformers`` (e.g. SPECTER2 or PubMedBERT). Needs the model
               weights, so it runs on Kaggle / GitHub Actions rather than air-gapped hosts.

All features are fit transductively on the full candidate pool (unlabelled text only),
which is standard practice in technology-assisted review and leaks no labels.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

SBERT_MODELS = {
    "specter2": "allenai/specter2_base",
    "pubmedbert": "pritamdeka/S-PubMedBert-MS-MARCO",
}


def record_text(df: pd.DataFrame) -> list[str]:
    """Concatenate title and abstract, tolerating missing values."""
    title = df.get("title", pd.Series([""] * len(df))).fillna("").astype(str)
    abstract = df.get("abstract", pd.Series([""] * len(df))).fillna("").astype(str)
    return (title + ". " + abstract).str.strip().tolist()


def tfidf(texts: list[str], max_features: int | None = 50_000) -> sparse.csr_matrix:
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        stop_words="english",
        max_features=max_features,
        dtype=np.float32,
    )
    X = vec.fit_transform(texts)
    if X.shape[1] == 0:  # tiny corpora: fall back to unigrams with min_df=1
        X = TfidfVectorizer(sublinear_tf=True, dtype=np.float32).fit_transform(texts)
    return X.tocsr()


def lsa(texts: list[str], n_components: int = 300, seed: int = 0) -> np.ndarray:
    X = tfidf(texts)
    k = max(2, min(n_components, X.shape[1] - 1, X.shape[0] - 1))
    Z = TruncatedSVD(n_components=k, random_state=seed).fit_transform(X)
    return normalize(Z).astype(np.float32)


def sbert(texts: list[str], model: str = "specter2", cache_dir: str | Path | None = None,
          batch_size: int = 64) -> np.ndarray:
    """Sentence embeddings, cached on disk by a hash of model + texts."""
    from sentence_transformers import SentenceTransformer  # optional dependency

    name = SBERT_MODELS.get(model, model)
    key = hashlib.sha1((name + "\x00".join(texts)).encode()).hexdigest()[:16]
    if cache_dir is not None:
        path = Path(cache_dir) / f"emb_{model}_{key}.npy"
        if path.exists():
            return np.load(path)
    enc = SentenceTransformer(name)
    Z = enc.encode(texts, batch_size=batch_size, show_progress_bar=False,
                   normalize_embeddings=True).astype(np.float32)
    if cache_dir is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, Z)
    return Z


def build(texts: list[str], kind: str, **kw):
    if kind == "tfidf":
        return tfidf(texts)
    if kind == "lsa":
        return lsa(texts, **kw)
    if kind.startswith("sbert"):
        model = kind.split(":", 1)[1] if ":" in kind else "specter2"
        return sbert(texts, model=model, **kw)
    raise ValueError(f"unknown feature kind: {kind}")
