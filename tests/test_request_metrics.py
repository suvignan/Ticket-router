"""Drift metrics in the log (Model Drift Day 11): exact values, and replays only when the server allows them."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main as main
from src.request_metrics import request_metrics
from src.text import clean_text
from tests.test_api import CFG, PARAMS, trained  # noqa: F401  (module fixture)

TEXT = "On XX/XX/2023 I paid {$50.00} to XXXX and my credit card was charged twice zzqqx"


def test_metrics_count_the_exact_placeholders():
    tokens = clean_text(TEXT).split()
    m = request_metrics(TEXT, clean_text(TEXT), analyzer=str.split, vocab={"i", "paid", "to", "and"},
                        proba=np.array([0.1, 0.7, 0.2]))
    assert m["n_tokens"] == len(tokens)
    assert m["n_placeholders"] == 3                    # redacteddate, redactedamount, redactedinfo
    assert m["oov_rate"] == pytest.approx(1 - 4 / len(tokens))
    assert m["top2_margin"] == pytest.approx(0.5)
    assert m["raw_has_xxxx"] is True


def test_a_new_redaction_format_shows_as_zero_placeholders():
    m = request_metrics("[REDACTED] paid [REDACTED]", clean_text("[REDACTED] paid [REDACTED]"), str.split, set())
    assert m["n_placeholders"] == 0 and m["raw_has_xxxx"] is False


def logged_row(trained, monkeypatch, allow_replay, headers):  # noqa: F811
    rows = []
    monkeypatch.setenv("DATABASE_URL", "postgresql://unused")
    monkeypatch.setattr(main, "save_row", lambda url, record: rows.append(record))
    if allow_replay:
        monkeypatch.setenv("ALLOW_REPLAY", "1")
    else:
        monkeypatch.delenv("ALLOW_REPLAY", raising=False)
    tmp, manifest = trained
    with TestClient(main.create_app(CFG, PARAMS["junk_rules"], manifest, tmp)) as c:
        assert c.post("/predict", json={"text": TEXT}, headers=headers).status_code == 200
    return rows[0]


REPLAY = {"X-Replay": "1", "X-Replay-Time": "2025-03-04T00:00:00+00:00"}


def test_logged_row_has_the_metrics_and_no_text(trained, monkeypatch):  # noqa: F811
    row = logged_row(trained, monkeypatch, False, {})
    assert row["n_tokens"] > 0 and row["oov_rate"] is not None and row["top2_margin"] is not None
    assert TEXT not in str(row)


def test_public_request_cannot_mark_itself_as_replay(trained, monkeypatch):  # noqa: F811
    row = logged_row(trained, monkeypatch, False, REPLAY)
    assert row["traffic"] == "live" and row["created_at"] is None


def test_allowed_replay_keeps_the_original_time(trained, monkeypatch):  # noqa: F811
    row = logged_row(trained, monkeypatch, True, REPLAY)
    assert row["traffic"] == "replay" and row["created_at"] == REPLAY["X-Replay-Time"]
