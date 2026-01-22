import importlib.util
import json
from pathlib import Path


def load_compute_score():
    repo_root = Path(__file__).resolve().parents[1]
    target = repo_root / "recipe/deepeyes/chart-reward.py"
    spec = importlib.util.spec_from_file_location("chart_reward", str(target))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.compute_score


def run():
    compute_score = load_compute_score()

    md = "| a | b |\n| --- | --- |\n| 1 | 2 |"
    sol_md = json.dumps({"table": md})
    r1 = compute_score("ds", sol_md, md)
    assert abs(r1 - 1.0) < 1e-6

    md2 = "| a | b |\n| --- | --- |\n| 1 | 3 |"
    r2 = compute_score("ds", sol_md, md2)
    assert 0.0 <= r2 < 1.0

    r3 = compute_score("ds", "some text", "some text")
    assert abs(r3 - 1.0) < 1e-6

    q_cols = "请给出该表格的列名，按顺序以逗号分隔。"
    r4 = compute_score("ds", "A,B", "A,B", {"task": "structure", "question": q_cols})
    assert abs(r4 - 0.4) < 1e-6

    q_rows = "该表格共有多少行（不含表头）？"
    r5 = compute_score("ds", "10", "10", {"task": "structure", "question": q_rows})
    assert abs(r5 - 0.4) < 1e-6
    r5b = compute_score("ds", "9", "10", {"task": "structure", "question": q_rows})
    assert r5b >= 0.0

    sol_ext = json.dumps({"min": 1, "max": 10})
    gt_ext = json.dumps({"min": 1, "max": 10})
    r6 = compute_score("ds", sol_ext, gt_ext, {"task": "extremes"})
    assert abs(r6 - 0.4) < 1e-6
    r6b = compute_score("ds", json.dumps({"min": 2, "max": 10}), gt_ext, {"task": "extremes"})
    assert 0.0 <= r6b < 0.4
    r6c = compute_score("ds", "not json", gt_ext, {"task": "extremes"})
    assert r6c <= 0.0

    r7 = compute_score("ds", "35.0", "35.0", {"task": "retrieval"})
    assert abs(r7 - 0.4) < 1e-6
    r7b = compute_score("ds", "35.0", "40.0", {"task": "retrieval"})
    assert 0.0 <= r7b < 0.4
    r7c = compute_score("ds", "abc", "ABC", {"task": "retrieval"})
    assert abs(r7c - 0.4) < 1e-6

    sol_ref = json.dumps([
        {"A": 1, "B": 2},
        {"A": 3, "B": 4}
    ])
    gt_ref = json.dumps([
        {"A": 1, "B": 2},
        {"A": 3, "B": 4}
    ])
    r8 = compute_score("ds", sol_ref, gt_ref, {"task": "reformat"})
    assert abs(r8 - 0.4) < 1e-6
    sol_ref_b = json.dumps([
        {"A": 1, "B": 3},
        {"A": 3, "B": 4}
    ])
    r8b = compute_score("ds", sol_ref_b, gt_ref, {"task": "reformat"})
    assert 0.0 <= r8b < 0.4

    print("OK")


if __name__ == "__main__":
    run()
