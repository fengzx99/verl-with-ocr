import importlib.util
import json
import math


def _load_module():
    p = "/iflytek/zxfeng/rl/verl/recipe/deepeyes/chart-reward.py"
    spec = importlib.util.spec_from_file_location("chart_reward_mod_new", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fallback_markdown_perfect():
    mod = _load_module()
    sol = "<markdown>| a | b |\n| --- | --- |\n| 1 | 2 |</markdown>"
    gt = "| a | b |\n| --- | --- |\n| 1 | 2 |"
    r = mod.compute_score("ds", sol, gt)
    assert r == 1.0


def test_fallback_markdown_close():
    mod = _load_module()
    sol = "<markdown>| a | b |\n| --- | --- |\n| 1 | 3 |</markdown>"
    gt = "| a | b |\n| --- | --- |\n| 1 | 2 |"
    r = mod.compute_score("ds", sol, gt)
    assert 0.1 <= r <= 1.0


def test_task_extremes_perfect_json():
    mod = _load_module()
    sol = json.dumps({"min": 1.0, "max": 2.0})
    gt = json.dumps({"min": 1.0, "max": 2.0})
    r = mod.compute_score("ds", sol, gt, {"task": "extremes"})
    assert math.isclose(r, 1.0, rel_tol=1e-6)


def test_task_retrieval_numeric_exact():
    mod = _load_module()
    sol = "12"
    gt = "12"
    r = mod.compute_score("ds", sol, gt, {"task": "retrieval"})
    assert math.isclose(r, 1.0, rel_tol=1e-6)


def test_task_structure_list_close():
    mod = _load_module()
    sol = json.dumps(["A", "B", "C"])
    gt = "A,B,C"
    r = mod.compute_score("ds", sol, gt, {"task": "structure", "question": "q"})
    assert 0.9 <= r <= 1.0


def test_task_reformat_exact():
    mod = _load_module()
    sol = json.dumps([{"col1": 1, "col2": 2}, {"col1": 3, "col2": 4}])
    gt = json.dumps([{"col1": 1, "col2": 2}, {"col1": 3, "col2": 4}])
    r = mod.compute_score("ds", sol, gt, {"task": "reformat"})
    assert math.isclose(r, 1.0, rel_tol=1e-6)


def test_task_extremes_format_fail():
    mod = _load_module()
    sol = "abc"
    gt = json.dumps({"min": 0.0, "max": 1.0})
    r = mod.compute_score("ds", sol, gt, {"task": "extremes"})
    assert r == -0.2


def test_empty_markdown_table_penalty():
    mod = _load_module()
    sol = "<markdown>| a | b |\n| --- | --- |\n</markdown>"
    gt = "| a | b |\n| --- | --- |\n| 1 | 2 |"
    r = mod.compute_score("ds", sol, gt)
    assert r == -1.0


def test_length_gap_penalty_reformat():
    mod = _load_module()
    sol = json.dumps([{"col1": i, "col2": i+1} for i in range(100)])
    gt = json.dumps([{"col1": 1, "col2": 2}, {"col1": 3, "col2": 4}])
    r = mod.compute_score("ds", sol, gt, {"task": "reformat"})
    assert r < 0.5
