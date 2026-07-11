<div align="center">

# 🎣 Phishing URL Detector

**A machine learning classifier that flags phishing URLs from the URL text alone — no page fetching, no DNS lookups, no reputation APIs.**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](#license)
[![Status](https://img.shields.io/badge/status-course%20project-lightgrey)]()

<sub>Course project — *AI for Cybersecurity*</sub>

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Results at a glance](#-results-at-a-glance)
- [Data](#-data)
- [Features](#-features)
- [Project structure](#-project-structure)
- [Getting started](#-getting-started)
- [Pipeline](#-pipeline)
- [Key findings](#-key-findings)
- [False negatives](#-false-negatives-the-important-part)
- [Limitations](#-limitations)
- [Report](#-report)
- [Author](#-author)

---

## 🔍 Overview

Three classifiers — **Logistic Regression**, **Random Forest**, and **Gradient Boosting** — are trained on 9 lexical features extracted directly from raw URL strings, then benchmarked against a naive blacklist baseline. The interesting part isn't just "which model wins" — it's *why the winning model still misses some phishing URLs*, since in a security context a missed phishing URL (false negative) is far more costly than a false alarm.

> **Constraint by design:** every feature here is computable in microseconds, before a single byte of the destination page is fetched. That's what makes URL-only classification viable as a pre-click filter.

## 🏆 Results at a glance

| Model | Accuracy | Precision | Recall | F1 |
|:--|:--:|:--:|:--:|:--:|
| Logistic Regression | 0.915 | **1.000** | 0.83 | 0.907 |
| Random Forest | 0.915 | 0.946 | 0.88 | 0.912 |
| **🥇 Gradient Boosting** | **0.940** | **1.000** | **0.88** | **0.936** |
| Blacklist baseline | 0.500 | 0.000 | 0.000 | 0.000 |

*Gradient Boosting wins on F1 while matching perfect precision — it never flags a legitimate URL as phishing on this test set.*

## 🗂 Data

| Source | Role | Size |
|:--|:--|:--|
| [PhishTank](https://phishtank.org/) verified-phishing feed | Phishing URLs | 32k+ rows → 500 sampled (deduped) |
| [Chrome UX Report (CrUX)](https://developer.chrome.com/docs/crux) top-sites list | Legitimate URLs | rank ≤ 100,000 → 500 sampled |

> **Why CrUX and not Alexa?** The brief calls for the Alexa top 1M, but Amazon discontinued that ranking in 2022. CrUX is the standard modern replacement — a real-usage popularity ranking derived from Chrome telemetry rather than a static crawl.

Final dataset: **1,000 URLs, balanced 500 / 500** → [`data/balanced_dataset.csv`](data/balanced_dataset.csv)

## 🧩 Features

9 features, computed from URL text alone:

`url_length` · `num_dots` · `has_ip` · `domain_entropy` · `num_special_chars` · `tld_common` · `num_subdomains` · `digit_ratio` · `https_token_in_path`

<details>
<summary><b>Class-conditional means (click to expand)</b></summary>

| Feature | Legit mean | Phishing mean |
|:--|--:|--:|
| `url_length` | 25.1 | 79.2 |
| `num_dots` | 1.90 | 2.58 |
| `has_ip` | 0.000 | 0.012 |
| `domain_entropy` | 3.32 | 3.40 |
| `num_special_chars` | 0.07 | 1.78 |
| `tld_common` | 0.568 | 0.726 |
| `num_subdomains` | 0.896 | 0.618 |
| `digit_ratio` | 0.015 | 0.094 |
| `https_token_in_path` | 0.000 | 0.048 |

See [`feature_engineering.py`](feature_engineering.py) for extraction logic and the report for the rationale behind each.
</details>

## 📁 Project structure

```
.
├── phishing_detector_final.ipynb   # Full pipeline, executed end-to-end with all figures
├── preprocessing.py                # Loads PhishTank + CrUX data, builds balanced dataset
├── feature_engineering.py          # Extracts the 9 lexical features
├── train_models.py                 # Trains the 3 classifiers (80/20 stratified split)
├── evaluation.py                   # Metrics, confusion matrices, false negative extraction
├── build_notebook.py               # Assembles the .ipynb from the modules above
├── data/
│   ├── phishtank_full.csv          # Raw PhishTank export
│   ├── current.csv                 # Raw CrUX top-sites list
│   ├── balanced_dataset.csv        # 500 phishing + 500 legit, combined
│   ├── features.csv                # Extracted features for all 1,000 URLs
│   ├── test_set.csv                # Held-out 20% test split
│   ├── false_negatives.csv         # The 5 missed phishing URLs, analysed in the report
│   ├── fitted_models.joblib        # Saved trained models
│   └── scaler.joblib               # Saved StandardScaler (for Logistic Regression)
└── figures/                        # All EDA and evaluation plots (PNG)
```

## 🚀 Getting started

```bash
git clone https://github.com/hajar-labs/phishing_detector.git
cd phishing-detector
pip install scikit-learn pandas numpy matplotlib seaborn jupyter
```

## ⚙️ Pipeline

Run the modules in order, or just open the notebook — both paths produce identical results.

```bash
python preprocessing.py         # -> data/balanced_dataset.csv
python feature_engineering.py   # -> data/features.csv
python train_models.py          # -> data/fitted_models.joblib, scaler.joblib, test_set.csv
python evaluation.py            # -> figures/confusion_matrices.png, false_negatives.csv
```

```bash
# or just open and re-run the full notebook
jupyter notebook phishing_detector_final.ipynb
```

## 💡 Key findings

- Lexical features alone catch the large majority of phishing URLs (**88% recall**, Gradient Boosting) while almost never flagging a legitimate one — comfortably beating a blacklist's **0% recall** on unseen URLs.
- Two counter-intuitive results, both discussed in the report:
  - Phishing URLs in this sample use **more** common TLDs (`.com`, `.org`, etc.) than legitimate ones — attackers register under trusted-looking TLDs on purpose.
  - Phishing URLs have **fewer** subdomains on average — many are short, freshly-registered domains rather than deep subdomain chains.

## 🕳️ False negatives — the important part

In security, a missed phishing URL is worse than a false alarm. All 5 analysed false negatives share a pattern: **short, clean-looking domains that rely on semantic deception** (brand-adjacent names, URL shorteners) rather than obvious structural red flags — the blind spot inherent to *any* URL-only feature set. Full case-by-case breakdown is in the report and in `data/false_negatives.csv`.

## ⚠️ Limitations

- No content-based signals (login forms, brand logos) — out of scope by design.
- Can't see through URL shorteners without following the redirect.
- 1,000-row dataset — some feature-mean differences should be read as sample observations, not general claims.
- Legitimate URLs are all high-popularity sites; long-tail legitimate URLs are untested.

## 📄 Report

A full write-up — data sources, feature rationale, model comparison, false-negative case studies, blacklist comparison, limitations — is included as a separate PDF / Word / LaTeX report.

## ✍️ Author

**Hajar AITLAKSSIR**
