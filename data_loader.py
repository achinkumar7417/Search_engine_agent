"""
Loads the ML-ArXiv-Papers dataset and turns it into the cleaned
`paper_text` DataFrame the rest of the system relies on.

Mirrors the "Load Dataset" + cleaning cells of the original notebook,
but wraps everything in a single cached function instead of scattered
exploratory cells.
"""

from __future__ import annotations

import logging

import pandas as pd

from config import settings

logger = logging.getLogger(__name__)


def load_papers_dataframe(force_reload: bool = False) -> pd.DataFrame:
    """Load, clean, and cache the papers DataFrame.

    Returns a DataFrame with columns: ``title``, ``abstract``, ``paper_text``.
    ``paper_text`` is ``title + " " + abstract`` with newlines collapsed,
    which is what gets embedded downstream.
    """
    cache_path = settings.dataframe_cache_path

    if cache_path.exists() and not force_reload:
        logger.info("Loading cached papers DataFrame from %s", cache_path)
        return pd.read_parquet(cache_path)

    logger.info("Downloading dataset %s ...", settings.dataset_name)
    from datasets import load_dataset  # imported lazily: heavy + optional

    dataset = load_dataset(settings.dataset_name, split=settings.dataset_split)
    df = pd.DataFrame(dataset)

    df = df[["title", "abstract"]].dropna(subset=["title", "abstract"])

    if settings.max_rows is not None:
        df = df.head(settings.max_rows)

    df = df.reset_index(drop=True)

    df["paper_text"] = (df["title"] + " " + df["abstract"]).str.replace(
        "\n", " ", regex=False
    ).str.strip()

    df.to_parquet(cache_path)
    logger.info("Cached %d papers to %s", len(df), cache_path)

    return df
