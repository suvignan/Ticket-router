"""Per-request text metrics for drift monitoring, computed while the text is in memory (the text is never stored).

Same logic as the Model Drift Day 7 notebook, with the MODEL's own TF-IDF analyzer and vocabulary.
n_placeholders counts the exact placeholders clean_text writes, so a new redaction format (e.g. "[REDACTED]")
shows up as a drop, instead of being missed by a startswith("redacted") check.
"""
import numpy as np

PLACEHOLDERS = {"redactedinfo", "redacteddate", "redactedamount"}


def request_metrics(raw: str, cleaned: str, analyzer=None, vocab=None, proba=None) -> dict:
    """analyzer/vocab: the TF-IDF model's (None for a model without one); proba: None when the model wasn't called."""
    out = {"raw_has_xxxx": "XXXX" in raw, "n_tokens": None, "oov_rate": None, "n_placeholders": None,
           "top2_margin": None}
    if analyzer is not None:
        tokens = analyzer(cleaned)
        n = len(tokens)
        out["n_tokens"] = n
        out["oov_rate"] = (sum(t not in vocab for t in tokens) / n) if n else None
        out["n_placeholders"] = sum(t in PLACEHOLDERS for t in tokens)
    if proba is not None:
        top2 = np.sort(proba)[-2:]
        out["top2_margin"] = float(top2[1] - top2[0])
    return out
