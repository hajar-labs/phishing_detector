"""
preprocessing.py
-----------------
Loads raw PhishTank phishing URLs and a legitimate-domains reference list,
cleans both, and builds a balanced labeled dataset (500 phishing + 500 legit).

Note on the "Alexa top 1M" requirement: Alexa rankings were discontinued by
Amazon in 2022. This project substitutes the Chrome UX Report (CrUX) top
sites list, which has been shown in recent research to be a more accurate
and reproducible ranking than the old Alexa list. See report Section 2 for
discussion.
"""

import pandas as pd
import numpy as np
from urllib.parse import urlparse

RANDOM_STATE = 42
N_PER_CLASS = 500


def load_phishing_urls(path: str) -> pd.DataFrame:
    """Load raw PhishTank CSV export and keep verified, currently-online phishes."""
    df = pd.read_csv(path)
    df = df[(df["verified"] == "yes") & (df["online"] == "yes")]
    df = df[["url"]].dropna().drop_duplicates()
    df["label"] = 1  # 1 = phishing
    return df.reset_index(drop=True)


def load_legitimate_urls(path: str, max_rank: int = 100_000) -> pd.DataFrame:
    """
    Load the CrUX top-sites CSV (columns: origin, rank) and keep only
    highly popular, well-established domains (rank <= max_rank) as our
    stand-in for "known legitimate" sites.
    """
    df = pd.read_csv(path)
    df = df[df["rank"] <= max_rank]
    df = df.rename(columns={"origin": "url"})
    df = df[["url"]].dropna().drop_duplicates()
    df["label"] = 0  # 0 = legitimate
    return df.reset_index(drop=True)


def _is_parseable(url: str) -> bool:
    try:
        p = urlparse(url)
        return bool(p.netloc)
    except Exception:
        return False


def clean_urls(df: pd.DataFrame) -> pd.DataFrame:
    """Drop malformed URLs that would break feature extraction."""
    mask = df["url"].astype(str).apply(_is_parseable)
    return df[mask].reset_index(drop=True)


def build_balanced_dataset(
    phishing_path: str,
    legit_path: str,
    n_per_class: int = N_PER_CLASS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Sample n_per_class from each source and return a shuffled, balanced dataframe."""
    phish = clean_urls(load_phishing_urls(phishing_path))
    legit = clean_urls(load_legitimate_urls(legit_path))

    if len(phish) < n_per_class:
        raise ValueError(f"Only {len(phish)} phishing URLs available, need {n_per_class}")
    if len(legit) < n_per_class:
        raise ValueError(f"Only {len(legit)} legitimate URLs available, need {n_per_class}")

    phish_sample = phish.sample(n=n_per_class, random_state=random_state)
    legit_sample = legit.sample(n=n_per_class, random_state=random_state)

    combined = pd.concat([phish_sample, legit_sample], ignore_index=True)
    combined = combined.sample(frac=1, random_state=random_state).reset_index(drop=True)
    return combined


if __name__ == "__main__":
    dataset = build_balanced_dataset(
        phishing_path="data/phishtank_full.csv",
        legit_path="data/current.csv",
    )
    dataset.to_csv("data/balanced_dataset.csv", index=False)
    print(f"Saved balanced dataset: {dataset.shape[0]} rows")
    print(dataset["label"].value_counts())
