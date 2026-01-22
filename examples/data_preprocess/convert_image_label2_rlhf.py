import argparse
import json
import os
import random
import re
import urllib.request
from io import BytesIO

import datasets
import pandas as pd

from verl.utils.hdfs_io import copy, makedirs

PROMPT = (
    "You are an expert data analyst. Your task is to extract data from charts and "
    "convert them into Markdown tables. Your output is a html table format. Don't output others."
)
def _to_json_string(x):
    if isinstance(x, (dict, list)):
        return json.dumps(x, ensure_ascii=False)
    if isinstance(x, str):
        x_strip = x.strip()
        try:
            obj = json.loads(x_strip)
            return json.dumps(obj, ensure_ascii=False)
        except Exception:
            return x_strip
    try:
        return json.dumps(x, ensure_ascii=False)
    except Exception:
        return str(x)


def _to_image_dicts(x, image_root=None):
    def _encode_image_bytes(img):
        from PIL import Image
        if not isinstance(img, Image.Image):
            return None
        img = img.convert("RGB")
        buf = BytesIO()
        img.save(buf, format="PNG")
        return {"bytes": buf.getvalue()}

    def _open_local(path):
        from PIL import Image

        try:
            with Image.open(path) as im:
                return im.copy()
        except Exception:
            return None

    def _open_url(url, timeout=10):
        from PIL import Image

        try:
            req = urllib.request.Request(url, headers={"User-Agent": "verl"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            return Image.open(BytesIO(data))
        except Exception:
            return None

    def _one(v):
        if v is None:
            return None
        if isinstance(v, (bytes, bytearray, memoryview)):
            try:
                return {"bytes": bytes(v)}
            except Exception:
                return None
        if isinstance(v, str):
            s = v.strip()
            if s.startswith("http://") or s.startswith("https://") or s.startswith("file://"):
                return {"image": s}
            p = s
            if image_root and not os.path.isabs(p):
                p = os.path.join(image_root, p)
            p = os.path.abspath(p)
            return {"image": "file://" + p}
        if isinstance(v, dict):
            if "bytes" in v or "image" in v:
                if "bytes" in v:
                    return {"bytes": v["bytes"]}
                iv = v.get("image")
                if isinstance(iv, str):
                    s = iv.strip()
                    if s.startswith("http://") or s.startswith("https://") or s.startswith("file://"):
                        return {"image": s}
                return v
            if "path" in v:
                p = v["path"]
                p = str(p)
                if p.startswith("http://") or p.startswith("https://") or p.startswith("file://"):
                    return {"image": p}
                if image_root and not os.path.isabs(p):
                    p = os.path.join(image_root, p)
                p = os.path.abspath(p)
                return {"image": "file://" + p}
            if "url" in v:
                url = str(v["url"])
                return {"image": url}
        try:
            from PIL import Image
            if isinstance(v, Image.Image):
                enc = _encode_image_bytes(v)
                if enc is not None:
                    return enc
        except Exception:
            pass
        try:
            return {"bytes": bytes(v)}
        except Exception:
            return None

    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        out = []
        for item in x:
            d = _one(item)
            if d is not None:
                out.append(d)
        return out
    d = _one(x)
    return [d] if d is not None else []


def _markdown_to_dataframe(md):
    s = _to_json_string(md)
    if not isinstance(s, str):
        return pd.DataFrame()
    t = s.strip()
    if not t:
        return pd.DataFrame()
    if t.startswith("```") and t.endswith("```"):
        t = t.strip("`")
    raw_lines = [ln.strip() for ln in t.splitlines() if "|" in ln]
    if not raw_lines:
        return pd.DataFrame()
    def _split(line):
        u = line.strip()
        if u.startswith("|"):
            u = u[1:]
        if u.endswith("|"):
            u = u[:-1]
        return [c.strip() for c in u.split("|")]
    header = _split(raw_lines[0])
    start_idx = 1
    if len(raw_lines) > 1:
        sep_line = raw_lines[1].replace("|", "").strip()
        if set(sep_line) <= set("-: "):
            start_idx = 2
    rows = [_split(x) for x in raw_lines[start_idx:]]
    if not rows:
        return pd.DataFrame(columns=header)
    max_cols = max(len(header), max(len(r) for r in rows))
    header = header + [""] * (max_cols - len(header))
    fixed = []
    for r in rows:
        fixed.append(r + [""] * (max_cols - len(r)))
    df = pd.DataFrame(fixed, columns=header)
    return df


def _numeric_cols(df):
    cols = []
    n = df.shape[1]
    for i in range(n):
        c = df.columns[i]
        s = pd.to_numeric(df.iloc[:, i], errors="coerce")
        if s.notna().sum() >= max(1, int(len(s) * 0.5)):
            cols.append((c, s))
    return cols


def _generate_structure_qa(df):
    out = []
    cols = list(df.columns)
    q1 = "Analyze the chart structure. How many rows and columns does the data contain? List the column headers."
    a1 = ",".join([str(x) for x in cols])
    out.append((q1, a1, "structure"))
    return out


def _generate_extremes_qa(df):
    out = []
    num_cols = _numeric_cols(df)
    rng = random.Random(0)
    rng.shuffle(num_cols)
    for c, s in num_cols[:1]:
        vmin = float(s.min(skipna=True)) if s.notna().any() else None
        vmax = float(s.max(skipna=True)) if s.notna().any() else None
        q = "Identify the maximum value in the column '{}'".format(c)
        a = json.dumps({"min": vmin, "max": vmax}, ensure_ascii=False)
        out.append((q, a, "extremes"))
    return out


def _generate_retrieval_qa(df):
    out = []
    if len(df) == 0:
        return out
    rng = random.Random(1)
    key_col = df.columns[0] if len(df.columns) > 0 else None
    if key_col is None:
        return out
    rows = df.sample(n=min(3, len(df)), random_state=1)
    cols = list(df.columns)
    if len(cols) < 2:
        return out
    for _, row in rows.iterrows():
        col = rng.choice(cols[1:])
        rk = str(row[key_col])
        val = row[col]
        q = "According to the chart, what is the value of '{}' when '{}' is '{}'?".format(col, key_col, rk)
        a = _to_json_string(val)
        out.append((q, a, "retrieval"))
    return out


def _generate_reformat_qa(df):
    q = "Convert the chart data into JSON format directly."
    a = json.dumps(df.to_dict(orient="records"), ensure_ascii=False)
    return [(q, a, "reformat")]


def _build_augmented_rows(example, idx, split, image_col, label_col, data_source, image_root):
    img_val = example.get(image_col, None)
    lbl_val = example.get(label_col, None)
    df = _markdown_to_dataframe(lbl_val)
    if df is None or len(df) == 0:
        return []
    # images = _to_image_dicts(img_val, image_root=image_root)
    images = img_val
    qas = []
    qas.extend(_generate_structure_qa(df))
    qas.extend(_generate_extremes_qa(df))
    qas.extend(_generate_retrieval_qa(df))
    qas.extend(_generate_reformat_qa(df))
    def _pick_balanced(items, n=1, seed=0):
        if n <= 0 or not items:
            return []
        by_task = {}
        for q, a, t in items:
            by_task.setdefault(str(t), []).append((q, a, t))
        rng = random.Random(seed)
        tasks = list(by_task.keys())
        rng.shuffle(tasks)
        for t in tasks:
            rng.shuffle(by_task[t])
        pool = []
        # round-robin by task to encourage diversity
        idx_map = {t: 0 for t in tasks}
        while len(pool) < min(n, sum(len(v) for v in by_task.values())):
            for t in tasks:
                k = idx_map[t]
                if k < len(by_task[t]):
                    pool.append(by_task[t][k])
                    idx_map[t] = k + 1
                    if len(pool) >= n:
                        break
            if len(pool) >= n:
                break
        return pool
    # enforce 1:1 ratio => choose exactly one subtask per image
    selected = _pick_balanced(qas, n=1, seed=idx)
    out = []
    for q, a, task in selected:
        messages = [{"role": "user", "content": "<image>\n" + q}]
        out.append(
            {
                "data_source": data_source,
                "prompt": messages,
                "ability": "ocr",
                "reward_model": {"style": "rule", "ground_truth": a},
                "images": images,
                "extra_info": {"split": split, "index": idx, "task": task, "question": q},
            }
        )
    return out


def _build_map_fn(split, image_col, label_col, data_source, instruction, image_root):
    def _fn(example, idx):
        img_val = example.get(image_col, None)
        lbl_val = example.get(label_col, None)
        instruction_new = example.get('prompt', None)
        if instruction_new is None:
            instruction_new = instruction
        else:
            # 清洗已有的占位符，避免出现多个 <image> / <video> 导致与 images 数量不匹配
            instruction_new = re.sub(r"(?i)<\s*(image|video)\s*>", "", str(instruction_new)).strip()
        images = _to_image_dicts(img_val, image_root=image_root)
        gt_str = _to_json_string(lbl_val)
        Prompt = (
            "Task: Locate the UI element mentioned in the description below. "
            "Output Requirement: Return only the bounding box coordinates [xmin, ymin, xmax, ymax]"
        )
        messages = [{"role": "system", "content": Prompt},{"role": "user", "content": "<image>\n" + instruction_new}]
        return {
            "data_source": data_source,
            "prompt": messages,
            "ability": "ocr",
            "reward_model": {"style": "rule", "ground_truth": gt_str},
            "images": images,
            "extra_info": {"split": split, "index": idx},
        }

    return _fn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_train", type=str, required=True)
    parser.add_argument("--input_test", type=str, default=None)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--hdfs_dir", type=str, default=None)
    parser.add_argument("--image_column", type=str, default="images")
    parser.add_argument("--label_column", type=str, default="text")
    parser.add_argument("--data_source", type=str, default="dots_ocr")
    parser.add_argument(
        "--instruction",
        type=str,
        default=PROMPT,
    )
    parser.add_argument("--image_root", type=str, default=None)
    parser.add_argument("--test_ratio", type=float, default=0.2)
    parser.add_argument("--limit", type=int, default=-1)
    args = parser.parse_args()
    
    # 支持输入为目录或单个/多个文件。目录将匹配其下所有 *.parquet 文件。
    def _resolve_parquet_inputs(p):
        import glob as _glob
        p = os.path.expanduser(p)
        if os.path.isdir(p):
            pattern = os.path.join(p, "**", "*.parquet")
            return sorted([f for f in _glob.glob(pattern, recursive=True)])
        # 允许逗号分隔或通配符
        parts = [s.strip() for s in str(p).split(",") if s.strip()]
        resolved = []
        for s in parts:
            if any(ch in s for ch in ["*", "?"]):
                resolved.extend(sorted([f for f in _glob.glob(s, recursive=True)]))
            else:
                resolved.append(s)
        return resolved

    train_files = _resolve_parquet_inputs(args.input_train)
    if len(train_files) == 0:
        raise FileNotFoundError(f"No parquet files found under: {args.input_train}")
    train_ds = datasets.load_dataset("parquet", data_files=train_files)["train"]
    
    train_ds = train_ds.shuffle(seed=42)
    train_ds = train_ds.filter(lambda x: x[args.image_column] is not None and x[args.label_column] is not None)
    if args.limit and args.limit > 0:
        train_ds = train_ds.select(range(min(len(train_ds), args.limit)))
    if args.input_test is not None:
        test_files = _resolve_parquet_inputs(args.input_test)
        if len(test_files) == 0:
            raise FileNotFoundError(f"No parquet files found under: {args.input_test}")
        test_ds = datasets.load_dataset("parquet", data_files=test_files)["train"]
        if args.limit and args.limit > 0:
            test_ds = test_ds.select(range(min(len(test_ds), args.limit)))
    else:
        split = train_ds.train_test_split(test_size=args.test_ratio, seed=42)
        train_ds = split["train"]
        test_ds = split["test"]

    orig_train_ds = train_ds
    # orig_test_ds = test_ds

    train_ds = train_ds.map(
        function=_build_map_fn(
            split="train",
            image_col=args.image_column,
            label_col=args.label_column,
            data_source=args.data_source,
            instruction=args.instruction,
            image_root=args.image_root,
        ),
        with_indices=True,
    )
    test_ds = test_ds.map(
        function=_build_map_fn(
            split="test",
            image_col=args.image_column,
            label_col=args.label_column,
            data_source=args.data_source,
            instruction=args.instruction,
            image_root=args.image_root,
        ),
        with_indices=True,
    )

    # aug_train_rows = []
    # for i in range(len(orig_train_ds)):
    #     aug_train_rows.extend(
    #         _build_augmented_rows(
    #             orig_train_ds[i],
    #             i,
    #             "train",
    #             args.image_column,
    #             args.label_column,
    #             args.data_source,
    #             args.image_root,
    #         )
    #     )
    # if len(aug_train_rows) > 0:
    #     aug_train_ds = datasets.Dataset.from_list(aug_train_rows)
    #     train_ds = datasets.concatenate_datasets([train_ds, aug_train_ds])

    # # aug_test_rows = []
    # for i in range(len(orig_test_ds)):
    #     aug_test_rows.extend(
    #         _build_augmented_rows(
    #             orig_test_ds[i],
    #             i,
    #             "test",
    #             args.image_column,
    #             args.label_column,
    #             args.data_source,
    #             args.image_root,
    #         )
    #     )
    # if len(aug_test_rows) > 0:
    #     aug_test_ds = datasets.Dataset.from_list(aug_test_rows)
    #     test_ds = datasets.concatenate_datasets([test_ds, aug_test_ds])

    out_dir = os.path.expanduser(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    train_out = os.path.join(out_dir, "train.parquet")
    test_out = os.path.join(out_dir, "test.parquet")
    train_ds.to_parquet(train_out)
    test_ds.to_parquet(test_out)

    if args.hdfs_dir:
        hdfs_dir = args.hdfs_dir.rstrip("/")
        makedirs(hdfs_dir)
        copy(train_out, hdfs_dir + "/train.parquet")
        copy(test_out, hdfs_dir + "/test.parquet")


if __name__ == "__main__":
    main()
