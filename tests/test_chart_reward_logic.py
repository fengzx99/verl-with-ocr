import importlib.util
import json
import math

import pandas as pd


def _load_module():
    p = "/iflytek/zxfeng/rl/verl/recipe/deepeyes/chart-reward.py"
    spec = importlib.util.spec_from_file_location("chart_reward_mod_logic", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_markdown_and_html_detection():
    mod = _load_module()
    md = "| a | b |\n| --- | --- |\n| 1 | 2 |"
    assert mod._is_markdown_table(md)
    assert not mod._is_markdown_table("a b c")
    html = "<table><tr><td>a</td><td>b</td></tr></table>"
    assert mod._is_html_table(html)
    assert not mod._is_html_table("<div>hello</div>")


def test_extract_markdown_block():
    mod = _load_module()
    s = "<markdown>\n| a | b |\n| --- | --- |\n| 1 | 2 |\n</markdown>"
    out = mod._extract_markdown_block(s)
    assert "| a | b |" in out
    assert "markdown" not in out


def test_repeat_detectors():
    mod = _load_module()
    assert mod._has_non_digit_char_repeat("----------", 5)
    assert not mod._has_non_digit_char_repeat("1234567890", 5)
    lines = "x\ny\nx\ny\nx\ny\nx\ny"
    assert mod._has_line_repeat(lines, 3)


def test_md_to_df_and_try_parse():
    mod = _load_module()
    md = "| a | b |\n| --- | --- |\n| 1 | 2 | 3 |\n| 4 | 5 |"
    df = mod._md_to_df(md)
    assert list(map(str, df.columns)) == ["a", "b", ""]
    assert df.shape == (2, 3)
    html = "<table><tr><th>a</th><th>b</th></tr><tr><td>1</td><td>2</td></tr></table>"
    df2 = mod._try_parse_df_from_text(html)
    assert df2.shape == (1, 2)


def test_lev_ratio_and_norm():
    mod = _load_module()
    assert math.isclose(mod._lev_ratio("abc", "abc"), 1.0, rel_tol=1e-6)
    assert 0.0 <= mod._lev_ratio("abc", "xyz") <= 1.0


def test_get_conf_float_and_parse_json():
    mod = _load_module()
    ei = {"lambda_aux": "0.3"}
    assert math.isclose(mod._get_conf_float(ei, "lambda_aux", 0.4), 0.3)
    assert math.isclose(mod._get_conf_float(None, "lambda_aux", 0.4), 0.4)
    assert mod._parse_json('{"a":1}') == {"a": 1}
    assert mod._parse_json("not json") is None


def test_score_structure_task():
    mod = _load_module()
    r = mod._score_structure_task(json.dumps(["A", "B", "C"]), "A,B,C", "q")
    assert 0.9 <= r <= 1.0
    r2 = mod._score_structure_task("A,B", "A,B,C", "q")
    assert 0.0 <= r2 < 1.0


def test_score_extremes():
    mod = _load_module()
    r = mod._score_extremes(json.dumps({"min": 1.0, "max": 2.0}), json.dumps({"min": 1.0, "max": 2.0}))
    assert math.isclose(r, 1.0, rel_tol=1e-6)
    r2 = mod._score_extremes("values: 1 2 10", json.dumps({"min": 0.0, "max": 10.0}))
    assert 0.9 <= r2 <= 1.0
    r3 = mod._score_extremes("abc", "xyz")
    assert r3 == 0.0


def test_score_retrieval():
    mod = _load_module()
    assert math.isclose(mod._score_retrieval("12", "12"), 1.0, rel_tol=1e-6)
    diff = mod._score_retrieval("10", "20")
    assert 0.0 < diff < 1.0
    assert math.isclose(mod._score_retrieval("ABC", "abc"), 1.0, rel_tol=1e-6)
    assert math.isclose(mod._score_retrieval("ABC", "xyz"), 0.0, rel_tol=1e-6)


def test_value_score_df_header_match():
    mod = _load_module()
    pdf = pd.DataFrame({"Revenue": [10, 20], "Year": [2020, 2021]})
    gdf = pd.DataFrame({"Year": [2020, 2021], "Revenue": [10, 20]})
    s = mod._value_score_df(pdf, gdf)
    assert 0.9 <= s <= 1.0


def test_score_reformat_perfect_and_mismatch():
    mod = _load_module()
    sol = json.dumps([{"A": 1, "B": 2}, {"A": 3, "B": 4}])
    gt = json.dumps([{"A": 1, "B": 2}, {"A": 3, "B": 4}])
    r = mod._score_reformat(sol, gt)
    assert math.isclose(r, 1.0, rel_tol=1e-6)
    sol2 = json.dumps([{"A": 1, "B": 3}, {"A": 3, "B": 4}])
    r2 = mod._score_reformat(sol2, gt)
    assert 0.0 <= r2 < 1.0


def test_format_score_for_task():
    mod = _load_module()
    assert math.isclose(mod._format_score_for_task("retrieval", "12"), 1.0, rel_tol=1e-6)
    assert math.isclose(mod._format_score_for_task("retrieval", ""), -1.0, rel_tol=1e-6)
    assert math.isclose(mod._format_score_for_task("structure", "x"), 1.0, rel_tol=1e-6)
    assert math.isclose(mod._format_score_for_task("reformat", "[]"), -1.0, rel_tol=1e-6)
    assert math.isclose(mod._format_score_for_task("extremes", "min=1 max=2"), 1.0, rel_tol=1e-6)
    assert math.isclose(mod._format_score_for_task("unknown", "x"), 0.0, rel_tol=1e-6)


def test_compute_score_main_guards_and_similarity():
    mod = _load_module()
    md = "| a | b |\n| --- | --- |\n| 1 | 2 |"
    sol_md = f"<markdown>{md}</markdown>"
    assert math.isclose(mod.compute_score("ds", sol_md, md), 1.0, rel_tol=1e-6)
    # Empty
    assert math.isclose(mod.compute_score("ds", "", md), -0.5, rel_tol=1e-6)
    # Over-long
    long = "x" * 5001
    assert math.isclose(mod.compute_score("ds", long, md), -1.0, rel_tol=1e-6)
    # Repeat char
    rep = "-" * 20
    assert math.isclose(mod.compute_score("ds", rep, md), -1.0, rel_tol=1e-6)
    # Repeat lines
    rep_lines = "\n".join(["| a |"] * 5)
    assert math.isclose(mod.compute_score("ds", rep_lines, md), -1.0, rel_tol=1e-6)
    # Invalid table in dict
    bad = "<markdown>not a table</markdown>"
    r_bad = mod.compute_score("ds", bad, md)
    assert math.isclose(r_bad, -0.2, rel_tol=1e-6)


def test_compute_score_tasks_linear_and_penalty():
    mod = _load_module()
    # extremes
    gt_ext = json.dumps({"min": 1.0, "max": 10.0})
    sol_ext = json.dumps({"min": 1.0, "max": 10.0})
    r1 = mod.compute_score("ds", sol_ext, gt_ext, {"task": "extremes"})
    assert math.isclose(r1, 1.0, rel_tol=1e-6)
    r1b = mod.compute_score("ds", "abc", gt_ext, {"task": "extremes"})
    assert math.isclose(r1b, -0.2, rel_tol=1e-6)
    # retrieval
    r2 = mod.compute_score("ds", "12", "12", {"task": "retrieval"})
    assert math.isclose(r2, 1.0, rel_tol=1e-6)
    r2b = mod.compute_score("ds", "", "12", {"task": "retrieval"})
    assert math.isclose(r2b, -0.2, rel_tol=1e-6)
    # structure
    r3 = mod.compute_score("ds", "A,B,C", "A,B,C", {"task": "structure", "question": "q"})
    assert math.isclose(r3, 1.0, rel_tol=1e-6)
    # reformat
    sol_ref = json.dumps([{"A": 1, "B": 2}, {"A": 3, "B": 4}])
    gt_ref = json.dumps([{"A": 1, "B": 2}, {"A": 3, "B": 4}])
    r4 = mod.compute_score("ds", sol_ref, gt_ref, {"task": "reformat"})
    assert math.isclose(r4, 1.0, rel_tol=1e-6)
    r4b = mod.compute_score("ds", "[]", gt_ref, {"task": "reformat"})
    assert math.isclose(r4b, -0.2, rel_tol=1e-6)

def test_robust_table_score_perfect_md():
    mod = _load_module()
    md = "| a | b |\n| --- | --- |\n| 100 | 200 |"
    s = mod._robust_table_score(md, md)
    assert math.isclose(s, 1.0, rel_tol=1e-6)

def test_robust_table_score_tolerance_and_shape_mismatch():
    mod = _load_module()
    gt = "| a | b |\n| --- | --- |\n| 100 | 200 |\n| 300 | 400 |"
    pred = "| a | b |\n| --- | --- |\n| 105 | 199.6 |\n| 299.4 | 401 |"
    s_equal = mod._robust_table_score(pred, gt)
    assert 0.8 <= s_equal <= 1.0
    pred_mismatch = pred + "\n| 0 | 0 |"
    s_mismatch = mod._robust_table_score(pred_mismatch, gt)
    assert 0.5 < s_mismatch < 1.0

def test_extract_block_md_and_markdpwn_in_compute_score():
    mod = _load_module()
    md = "| a | b |\n| --- | --- |\n| 1 | 2 |"
    sol_md = f"<md>{md}</md>"
    sol_mdp = f"<markdpwn>{md}</markdpwn>"
    r_md = mod.compute_score("ds", sol_md, md)
    r_mdp = mod.compute_score("ds", sol_mdp, md)
    assert math.isclose(r_md, 1.0, rel_tol=1e-6)
    assert math.isclose(r_mdp, 1.0, rel_tol=1e-6)

def test_compute_score_gt_non_table_fallback_teds():
    mod = _load_module()
    sol = "ABC"
    gt = "abc"
    r = mod.compute_score("ds", sol, gt)
    assert math.isclose(r, 1.0, rel_tol=1e-6)
