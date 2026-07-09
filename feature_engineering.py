"""
feature_engineering.py
-----------------------
Extracts lexical features from a URL string alone (no content fetching,
no DNS lookups, no external API calls) — everything a classifier could
compute in real time before a page even loads.

Feature rationale (also discussed in the report):
  url_length          Phishing URLs tend to be longer (extra subdomains,
                       encoded params, long random paths).
  num_dots             More dots usually means more subdomains, a common
                       trick to make a URL look like it belongs to a
                       trusted brand (e.g. paypal.com.verify-login.ru).
  has_ip                Legitimate sites almost never expose a raw IP
                       address as the host; phishing kits often do,
                       especially on compromised servers.
  domain_entropy        Shannon entropy of the domain string. Randomly
                       generated / algorithmically generated domains
                       (common in phishing kits) have higher entropy
                       than human-chosen brand names.
  num_special_chars      Count of -, @, %, _, = in the full URL. Used for
                       obfuscation, tracking parameter stuffing, or to
                       embed a fake "safe" hostname before an @.
  tld_type               Encodes whether the TLD is one of the common,
                       long-established ones (.com, .org, .net, etc.)
                       vs. a cheap/newer TLD frequently abused in
                       phishing campaigns (.tk, .xyz, .top, .click, ...).
  num_subdomains         Extra signal on top of num_dots, isolating the
                       subdomain count specifically.
  digit_ratio             Fraction of characters in the URL that are
                       digits. Auto-generated phishing paths often
                       contain long numeric IDs.
  has_https_token_in_path Checks for the literal string "https" or a
                       brand name appearing *inside* the path/query
                       rather than as the real scheme — a classic
                       impersonation trick.
"""

import re
import math
from collections import Counter
from urllib.parse import urlparse

import pandas as pd

COMMON_TLDS = {
    "com", "org", "net", "edu", "gov", "io", "co", "uk", "de", "fr",
    "jp", "cn", "us", "ca", "au", "info", "biz", "ma",
}

SUSPICIOUS_CHARS = set("-@%_=")

IP_REGEX = re.compile(
    r"^(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|[01]?\d\d?)$"
)


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    length = len(s)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _get_domain(url: str) -> str:
    try:
        netloc = urlparse(url).netloc
        return netloc.split(":")[0]  # strip port if present
    except Exception:
        return ""


def _has_ip_address(domain: str) -> int:
    return int(bool(IP_REGEX.match(domain)))


def _tld_type(domain: str) -> int:
    """1 = common/established TLD, 0 = uncommon/suspicious TLD."""
    parts = domain.split(".")
    if len(parts) < 2:
        return 0
    tld = parts[-1].lower()
    return int(tld in COMMON_TLDS)


def _num_subdomains(domain: str) -> int:
    parts = [p for p in domain.split(".") if p]
    # crude: subtract domain + tld (2 labels) from total label count
    return max(0, len(parts) - 2)


def _has_https_token_in_path(url: str) -> int:
    try:
        parsed = urlparse(url)
        rest = (parsed.path or "") + "?" + (parsed.query or "")
        return int("https" in rest.lower() or "secure" in rest.lower())
    except Exception:
        return 0


def extract_features(url: str) -> dict:
    """Extract the full feature vector for a single URL string."""
    url = str(url)
    domain = _get_domain(url)

    total_len = len(url)
    num_dots = url.count(".")
    has_ip = _has_ip_address(domain)
    entropy = _shannon_entropy(domain)
    num_special = sum(1 for ch in url if ch in SUSPICIOUS_CHARS)
    tld_common = _tld_type(domain)
    num_subdomains = _num_subdomains(domain)
    digit_ratio = (sum(ch.isdigit() for ch in url) / total_len) if total_len else 0.0
    https_token_in_path = _has_https_token_in_path(url)

    return {
        "url_length": total_len,
        "num_dots": num_dots,
        "has_ip": has_ip,
        "domain_entropy": round(entropy, 4),
        "num_special_chars": num_special,
        "tld_common": tld_common,
        "num_subdomains": num_subdomains,
        "digit_ratio": round(digit_ratio, 4),
        "https_token_in_path": https_token_in_path,
    }


def build_feature_matrix(df: pd.DataFrame, url_col: str = "url") -> pd.DataFrame:
    """Apply extract_features to every row and return a feature dataframe
    (keeps the original url and label columns alongside the features)."""
    feats = df[url_col].apply(extract_features).apply(pd.Series)
    result = pd.concat([df.reset_index(drop=True), feats], axis=1)
    return result


FEATURE_COLUMNS = [
    "url_length",
    "num_dots",
    "has_ip",
    "domain_entropy",
    "num_special_chars",
    "tld_common",
    "num_subdomains",
    "digit_ratio",
    "https_token_in_path",
]


if __name__ == "__main__":
    dataset = pd.read_csv("data/balanced_dataset.csv")
    features_df = build_feature_matrix(dataset)
    features_df.to_csv("data/features.csv", index=False)
    print(f"Extracted {len(FEATURE_COLUMNS)} features for {len(features_df)} URLs")
    print(features_df[FEATURE_COLUMNS].describe())
