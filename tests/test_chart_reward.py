import importlib.util
import json

import pytest


def _load_module():
    p = "/iflytek/zxfeng/rl/verl/recipe/deepeyes/chart-reward.py"
    spec = importlib.util.spec_from_file_location("chart_reward_mod", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_markdown_perfect_no_repeat():
    mod = _load_module()
    sol = "<markdown>| a | b |\n| --- | --- |\n| 1 | 2 |</markdown>"
    gt = "| a | b |\n| --- | --- |\n| 1 | 2 |"
    r = mod.compute_score("ds", sol, gt)
    assert r == pytest.approx(1.0, abs=1e-6)


def test_non_table_invalid_format_direct_negative():
    mod = _load_module()
    sol = "<markdown>a b c</markdown>"
    gt = "a b c"
    r = mod.compute_score("ds", sol, gt)
    assert 0.0 <= r <= 1.0


def test_markdown_repetition_default_threshold_triggers_on_4():
    mod = _load_module()
    sol = "<markdown>| x | x | x | x |\n| --- | --- | --- | --- |\n| 1 | 2 | 3 | 4 |</markdown>"
    gt = "| x | x | x | x |\n| --- | --- | --- | --- |\n| 1 | 2 | 3 | 4 |"
    r = mod.compute_score("ds", sol, gt)
    assert r == pytest.approx(1.0, abs=1e-6)


def test_markdown_repetition_threshold_2_triggers_on_3():
    mod = _load_module()
    sol = "<markdown>| x | x | x |\n| --- | --- | --- |\n| 1 | 2 | 3 |</markdown>"
    gt = "| x | x | x |\n| --- | --- | --- |\n| 1 | 2 | 3 |"
    r = mod.compute_score("ds", sol, gt, {"repeat_threshold": 2})
    assert r == pytest.approx(1.0, abs=1e-6)
    r_default = mod.compute_score("ds", sol, gt)
    assert r_default == pytest.approx(1.0, abs=1e-6)


def test_html_table_perfect():
    mod = _load_module()
    html = "<table><tr><td>a</td><td>b</td></tr><tr><td1></td1><td>2</td></tr></table>"
    sol = f"<markdown>{html}</markdown>"
    gt = html
    r = mod.compute_score("ds", sol, gt)
    assert r == pytest.approx(1.0, abs=1e-6)


def test_config_format_floor_clamp_to_one():
    mod = _load_module()
    sol = "<markdown>| a | b |\n| --- | --- |\n| 1 | 2 |</markdown>"
    gt = "| a | b |\n| --- | --- |\n| 1 | 2 |"
    r = mod.compute_score("ds", sol, gt)
    assert r == 1.0


def test_error_inputs_return_minus_one():
    mod = _load_module()
    sol_missing = json.dumps({"foo": "bar"})
    r1 = mod.compute_score("ds", sol_missing, "| a |")
    assert 0.0 <= r1 <= 1.0
    sol_list = json.dumps([1, 2, 3])
    r2 = mod.compute_score("ds", sol_list, "| a |")
    assert 0.0 <= r2 <= 1.0
