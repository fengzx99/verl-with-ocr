import os
from pathlib import Path
import importlib.util
import pytest


def _load_compute_score():
    repo_root = Path(__file__).resolve().parents[3]
    target = repo_root / "recipe/deepeyes/chart-reward.py"
    spec = importlib.util.spec_from_file_location("chart_reward", str(target))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.compute_score


compute_score = _load_compute_score()


def test_exact_text_match():
    pred = '{"items":[{"category":"Text","text":"Hello World"}]}'
    gt = '{"items":[{"category":"Text","text":"Hello World"}]}'
    score = compute_score("chart_eval", pred, gt)
    assert isinstance(score, float)
    assert score == pytest.approx(1.0, rel=1e-6, abs=1e-6)


def test_html_table_markdown_match():
    pred = '{"items":[{"category":"Table","text":"<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>"}]}'
    gt = "| A | B |\n| --- | --- |\n| 1 | 2 |"
    score = compute_score("chart_eval", pred, gt)
    assert score == pytest.approx(1.0, rel=1e-6, abs=1e-6)


def test_filters_footnote_header_footer():
    pred = '{"items":[{"type":"Footnote","text":"noise"},{"type":"Page-Header","text":"header"},{"type":"Text","text":"Main Content"},{"type":"Page-Footer","text":"footer"}]}'
    gt = "Main Content"
    score = compute_score("chart_eval", pred, gt)
    assert score == pytest.approx(1.0, rel=1e-6, abs=1e-6)


def test_negative_full_mismatch():
    pred = '{"items":[{"category":"Text","text":"abc"}]}'
    gt = "xyz"
    score = compute_score("chart_eval", pred, gt)
    assert score == pytest.approx(-1.0, rel=1e-6, abs=1e-6)

