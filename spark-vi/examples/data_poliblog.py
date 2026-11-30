"""The poliblog5k corpus, as R's `stm` package ships it, read without R.

poliblog5k is a 5,000-document sample of the CMU 2008 Political Blog Corpus
(Eisenstein and Xing, 2010) that the R `stm` package (Roberts, Stewart and Tingley)
distributes as its worked example: posts from six blogs in the 2008 US election year,
already stemmed and stop-word filtered to a 2,632-term vocabulary, with three
document covariates:

- `rating`: the blog's political leaning, "Conservative" or "Liberal";
- `day`: day of the year 2008 the post was written (1 to 366);
- `blog`: which of the six blogs ("at", "db", "ha", "mm", "tp", "tpm").

The loader downloads the `stm` source tarball (a pinned version, checked against its
SHA-256) from CRAN into the shared example cache (see `_data.py`), pulls
`data/poliblog5k.RData` out of it, and reads that with the pure-Python `rdata`
package (in the `examples` extra), so no R installation is needed.

R stores the documents as a list of 2 x N integer matrices: row 1 holds 1-based
vocabulary indices (sorted, distinct), row 2 the counts. They come back here with
0-based indices, which is what a `SparseVector` over the vocabulary wants.
"""
from __future__ import annotations

import hashlib
import tarfile
import urllib.error
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from _data import cache_dir, download   # examples/ is on sys.path when run from it

STM_VERSION = "1.3.10"
STM_SHA256 = "e82441acadd00d2e2229628ee00fb88010b1c3d71544761fb15482bf7e0cdbdf"
# CRAN keeps the current release in src/contrib/ and moves it to the archive when a
# newer one appears; try both so the pin keeps working.
_CRAN = "https://cran.r-project.org/src/contrib"
STM_URLS = (
    f"{_CRAN}/stm_{STM_VERSION}.tar.gz",
    f"{_CRAN}/Archive/stm/stm_{STM_VERSION}.tar.gz",
)
_MEMBER = "stm/data/poliblog5k.RData"


@dataclass(frozen=True)
class Poliblog:
    """The corpus. `docs[d]` is `(indices, counts)`: 0-based int32 vocabulary indices
    (sorted, distinct) and float64 counts. `meta` is a pandas DataFrame with one row
    per document, in the same order: `rating` (str), `day` (int), `blog` (str)."""
    docs: list
    vocab: list
    meta: "object"

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _tarball() -> Path:
    """The pinned `stm` source tarball, downloaded once and checksum-verified."""
    dest = cache_dir("poliblog") / f"stm_{STM_VERSION}.tar.gz"
    if not dest.exists():
        last_error = None
        for url in STM_URLS:
            try:
                download(url, dest)
                break
            except urllib.error.HTTPError as e:   # 404: moved to (or not yet in) Archive
                last_error = e
        else:
            raise RuntimeError(f"could not download stm {STM_VERSION} from CRAN: "
                               f"{last_error}")
    digest = _sha256(dest)
    if digest != STM_SHA256:
        dest.unlink()
        raise RuntimeError(f"{dest.name}: SHA-256 {digest} does not match the pinned "
                           f"{STM_SHA256}; the cached copy was removed, retry.")
    return dest


def _rdata_file() -> Path:
    """`poliblog5k.RData`, extracted from the tarball into the cache."""
    out = cache_dir("poliblog") / f"poliblog5k-{STM_VERSION}.RData"
    if not out.exists():
        with tarfile.open(_tarball(), "r:gz") as tar:
            data = tar.extractfile(_MEMBER).read()  # one member, read as bytes
        tmp = out.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(out)
    return out


def load_poliblog(n_docs: int | None = None) -> Poliblog:
    """Load poliblog5k (all 5,000 documents, or the first `n_docs`).

    Needs `rdata` and `pandas` (the `examples` extra); downloads about 1.8 MB from
    CRAN on first use."""
    import pandas as pd
    import rdata

    raw = rdata.read_rda(str(_rdata_file()))
    # The R list of documents converts to a dict keyed by the list's names
    # ("1".."5000"), in list order; the order is what matters, it matches the meta rows.
    mats = list(raw["poliblog5k.docs"].values())
    meta_r = raw["poliblog5k.meta"]
    vocab = [str(w) for w in raw["poliblog5k.voc"]]
    if len(mats) != len(meta_r):
        raise ValueError(f"{len(mats)} documents but {len(meta_r)} metadata rows")

    docs = []
    for m in mats:
        m = np.asarray(m)
        if m.shape[0] != 2:
            raise ValueError(f"expected a 2 x N matrix per document, got {m.shape}")
        idx = m[0].astype(np.int32) - 1          # R's 1-based -> 0-based
        if idx.min() < 0 or idx.max() >= len(vocab) or np.any(np.diff(idx) <= 0):
            raise ValueError("document word indices out of range or not increasing")
        docs.append((idx, m[1].astype(np.float64)))

    meta = pd.DataFrame({
        "rating": meta_r["rating"].astype(str).to_numpy(),
        "day": meta_r["day"].astype("int64").to_numpy(),
        "blog": meta_r["blog"].astype(str).to_numpy(),
    })
    if n_docs is not None:
        docs, meta = docs[:n_docs], meta.iloc[:n_docs].reset_index(drop=True)
    return Poliblog(docs=docs, vocab=vocab, meta=meta)


if __name__ == "__main__":
    corpus = load_poliblog()
    lengths = np.array([c.sum() for _, c in corpus.docs])
    print(f"{len(corpus.docs)} documents, {corpus.vocab_size} terms, "
          f"{int(lengths.sum())} tokens (median {int(np.median(lengths))} per document)")
    print(corpus.meta["rating"].value_counts().to_string())
    print(corpus.meta["blog"].value_counts().to_string())
