import argparse
import importlib.util
import json
import re
from collections import defaultdict

import numpy as np
import pandas as pd


def _load_compute_score(path):
    spec = importlib.util.spec_from_file_location("chart_reward", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.compute_score


def _to_dict(x):
    if isinstance(x, dict):
        return x
    if isinstance(x, str):
        try:
            j = json.loads(x)
            if isinstance(j, dict):
                return j
        except Exception:
            return {}
    return {}


def _to_list(x):
    if isinstance(x, list):
        return x
    if isinstance(x, str):
        try:
            j = json.loads(x)
            if isinstance(j, list):
                return j
        except Exception:
            pass
        arr = [t.strip() for t in x.split(",") if t.strip()]
        if arr:
            return arr
    return []


def _find_column(df, candidates, default=None):
    for c in candidates:
        if c in df.columns:
            return c
    return default


def _perturb_number(v, frac):
    try:
        f = float(v)
        return str(f * (1.0 + frac))
    except Exception:
        return str(v)


def _perturb_extremes(gt, frac):
    j = _to_dict(gt)
    try:
        mn = float(j.get("min"))
        mx = float(j.get("max"))
        return json.dumps({"min": mn * (1.0 + frac), "max": mx * (1.0 + frac)})
    except Exception:
        return gt


def _perturb_reformat(gt, frac):
    arr = _to_list(gt)
    if not arr:
        return gt
    try:
        obj = []
        for i, row in enumerate(arr):
            if isinstance(row, dict):
                r = dict(row)
                if i == 0:
                    for k in r:
                        try:
                            r[k] = float(r[k]) * (1.0 + frac)
                            break
                        except Exception:
                            continue
                obj.append(r)
            else:
                obj.append(row)
        return json.dumps(obj, ensure_ascii=False)
    except Exception:
        return gt


def _structure_variants(gt):
    base = _to_list(gt)
    if not base:
        return []
    rev = list(reversed(base))
    drop = base[:-1] if len(base) > 1 else base
    return [
        json.dumps(base, ensure_ascii=False),
        json.dumps(rev, ensure_ascii=False),
        json.dumps(drop, ensure_ascii=False),
    ]

def _bad_cases_for_task(task: str, gt: str) -> dict[str, str]:
    cases: dict[str, str] = {}
    if not task:
        txt = str(gt)
        first_line = next((ln for ln in txt.splitlines() if ln.strip()), "| a |")
        cases["main_empty"] = ""
        cases["main_repeat_lines"] = "\n".join([first_line] * 5)
        cases["main_repeat_chars"] = "-" * 20
        cases["main_overlong"] = "x" * 5001
        cases["main_non_table_dict"] = json.dumps({"table": "not a table"})
        return cases
    if task == "extremes":
        cases["ext_text"] = "abc"
        cases["ext_json_missing"] = json.dumps({"min": 1})
        return cases
    if task == "retrieval":
        cases["ret_blank"] = ""
        cases["ret_non_numeric"] = "abc"
        return cases
    if task == "reformat":
        cases["ref_empty_list"] = "[]"
        cases["ref_wrong_type"] = "{}"
        return cases
    if task == "structure":
        cases["struct_blank"] = ""
        return cases
    return cases

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet_path")
    ap.add_argument("--reward_path", default="recipe/deepeyes/chart-reward.py")
    args = ap.parse_args()

    compute_score = _load_compute_score(args.reward_path)

    df = pd.read_parquet(args.parquet_path)
    ds_col = _find_column(df, ["data_source", "source"])
    gt_col = _find_column(df, ["text", "ground_truth", "gt", "reference", "label"])
    ei_col = _find_column(df, ["extra_info", "meta"])
    q_col = _find_column(df, ["question", "prompt"])
    t_col = _find_column(df, ["task", "subtask"])

    if gt_col is None:
        print("ground_truth column not found")
        return

    tasks = defaultdict(list)
    for i, row in df.iterrows():
        gt = str(row[gt_col])
        ds = str(row[ds_col]) if ds_col else "ds"
        ei = _to_dict(row[ei_col]) if ei_col else {}
        if not ei and (t_col in df.columns):
            ei = {"task": str(row[t_col])}
        if (q_col in df.columns) and isinstance(row[q_col], str):
            ei["question"] = row[q_col]
        task = str(ei.get("task") or "")
        tasks[task].append((ds, gt, ei))

    print("rows", len(df))
    print("columns", list(df.columns))
    print("task_groups", {k if k else "main": len(v) for k, v in tasks.items()})

    deltas = [0.0, 0.01, 0.05, 0.1, 0.2, 0.5]
    results = {}

    for task, samples in tasks.items():
        name = task if task else "main"
        curves = defaultdict(list)
        for d in deltas:
            curves[d] = []
        base_scores = []
        base_table_scores = []
        bad_acc: dict[str, list[tuple[float, int]]] = defaultdict(list)
        for ds, gt, ei in samples:
            if not task:
                sol = gt
                s = compute_score(ds, sol, gt, ei)
                base_scores.append(s)
                txt = str(gt)
                lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
                ok = False
                for i in range(len(lines) - 1):
                    a = lines[i]
                    b = lines[i + 1]
                    if "|" in a and "|" in b and re.search(r"-{3,}", b):
                        ok = True
                        break
                if ok or bool(re.search(r"<\s*table[^>]*>[\s\S]*?<\s*/\s*table\s*>", txt, flags=re.IGNORECASE)):
                    base_table_scores.append(s)
                bc = _bad_cases_for_task(task, gt)
                idx = int(_to_dict(ei).get("index", -1)) if isinstance(ei, dict) else -1
                for cname, sol_bad in bc.items():
                    sb = compute_score(ds, sol_bad, gt, ei)
                    bad_acc[cname].append((sb, idx))
                continue
            if task == "extremes":
                j = _to_dict(gt)
                ok = False
                try:
                    _ = float(j.get("min"))
                    _ = float(j.get("max"))
                    ok = True
                except Exception:
                    ok = False
                if not ok:
                    bc = _bad_cases_for_task(task, gt)
                    idx = int(_to_dict(ei).get("index", -1)) if isinstance(ei, dict) else -1
                    for cname, sol_bad in bc.items():
                        sb = compute_score(ds, sol_bad, gt, {"task": "extremes"})
                        bad_acc[cname].append((sb, idx))
                    continue
                for d in deltas:
                    sol = _perturb_extremes(gt, d)
                    s = compute_score(ds, sol, gt, {"task": "extremes"})
                    curves[d].append(s)
                bc = _bad_cases_for_task(task, gt)
                idx = int(_to_dict(ei).get("index", -1)) if isinstance(ei, dict) else -1
                for cname, sol_bad in bc.items():
                    sb = compute_score(ds, sol_bad, gt, {"task": "extremes"})
                    bad_acc[cname].append((sb, idx))
            elif task == "retrieval":
                ok = True
                try:
                    _ = float(str(gt))
                except Exception:
                    ok = False
                if not ok:
                    bc = _bad_cases_for_task(task, gt)
                    idx = int(_to_dict(ei).get("index", -1)) if isinstance(ei, dict) else -1
                    for cname, sol_bad in bc.items():
                        sb = compute_score(ds, sol_bad, gt, {"task": "retrieval"})
                        bad_acc[cname].append((sb, idx))
                    continue
                for d in deltas:
                    sol = _perturb_number(gt, d)
                    s = compute_score(ds, sol, gt, {"task": "retrieval"})
                    curves[d].append(s)
                bc = _bad_cases_for_task(task, gt)
                idx = int(_to_dict(ei).get("index", -1)) if isinstance(ei, dict) else -1
                for cname, sol_bad in bc.items():
                    sb = compute_score(ds, sol_bad, gt, {"task": "retrieval"})
                    bad_acc[cname].append((sb, idx))
            elif task == "reformat":
                arr = _to_list(gt)
                if not arr:
                    bc = _bad_cases_for_task(task, gt)
                    idx = int(_to_dict(ei).get("index", -1)) if isinstance(ei, dict) else -1
                    for cname, sol_bad in bc.items():
                        sb = compute_score(ds, sol_bad, gt, {"task": "reformat"})
                        bad_acc[cname].append((sb, idx))
                    continue
                has_num = False
                for row in arr:
                    if isinstance(row, dict):
                        for v in row.values():
                            try:
                                _ = float(v)
                                has_num = True
                                break
                            except Exception:
                                continue
                    if has_num:
                        break
                if not has_num:
                    bc = _bad_cases_for_task(task, gt)
                    idx = int(_to_dict(ei).get("index", -1)) if isinstance(ei, dict) else -1
                    for cname, sol_bad in bc.items():
                        sb = compute_score(ds, sol_bad, gt, {"task": "reformat"})
                        bad_acc[cname].append((sb, idx))
                    continue
                for d in deltas:
                    sol = _perturb_reformat(gt, d)
                    s = compute_score(ds, sol, gt, {"task": "reformat"})
                    curves[d].append(s)
                bc = _bad_cases_for_task(task, gt)
                idx = int(_to_dict(ei).get("index", -1)) if isinstance(ei, dict) else -1
                for cname, sol_bad in bc.items():
                    sb = compute_score(ds, sol_bad, gt, {"task": "reformat"})
                    bad_acc[cname].append((sb, idx))
            elif task == "structure":
                vars_ = _structure_variants(gt)
                for idx, sol in enumerate(vars_):
                    s = compute_score(ds, sol, gt, {"task": "structure", "question": ei.get("question")})
                    curves[f"struct_{idx}"].append(s)
                bc = _bad_cases_for_task(task, gt)
                ridx = int(_to_dict(ei).get("index", -1)) if isinstance(ei, dict) else -1
                for cname, sol_bad in bc.items():
                    sb = compute_score(ds, sol_bad, gt, {"task": "structure", "question": ei.get("question")})
                    bad_acc[cname].append((sb, ridx))
            else:
                sol = gt
                s = compute_score(ds, sol, gt, ei)
                base_scores.append(s)
        summary = {}
        if base_scores:
            a = np.array(base_scores, dtype=float)
            summary["baseline_count"] = int(a.size)
            summary["baseline_mean"] = float(a.mean())
            summary["baseline_std"] = float(a.std())
            summary["baseline_min"] = float(a.min())
            summary["baseline_max"] = float(a.max())
            summary["baseline_p50"] = float(np.percentile(a, 50))
            summary["baseline_p90"] = float(np.percentile(a, 90))
            if base_table_scores:
                b = np.array(base_table_scores, dtype=float)
                summary["baseline_table_count"] = int(b.size)
                summary["baseline_table_mean"] = float(b.mean())
                summary["baseline_table_std"] = float(b.std())
                summary["baseline_table_min"] = float(b.min())
                summary["baseline_table_max"] = float(b.max())
        curve_stats = {}
        for d, arr in curves.items():
            if arr:
                x = np.array(arr, dtype=float)
                curve_stats[str(d)] = {
                    "count": int(x.size),
                    "mean": float(x.mean()),
                    "std": float(x.std()),
                    "min": float(x.min()),
                    "max": float(x.max()),
                }
        bad_stats = {}
        for cname, arr in bad_acc.items():
            if arr:
                xs = np.array([v for v, _ in arr], dtype=float)
                worst = [{"index": int(idx), "score": float(v)} for v, idx in sorted(arr, key=lambda t: t[0])[:3]]
                bad_stats[cname] = {
                    "count": int(xs.size),
                    "mean": float(xs.mean()),
                    "std": float(xs.std()),
                    "min": float(xs.min()),
                    "max": float(xs.max()),
                    "worst_examples": worst,
                }
        results[name] = {"baseline": summary, "curves": curve_stats, "bad_cases": bad_stats}

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
