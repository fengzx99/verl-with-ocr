import argparse
from cmd import PROMPT
import json
import os
from io import BytesIO

import datasets

from verl.utils.hdfs_io import copy, makedirs

PROMPT="""Please output the layout information from the PDF image, including each layout element's bbox, its category, and the corresponding text content within the bbox.

1. Bbox format: [x1, y1, x2, y2]

2. Layout Categories: The possible categories are ['Caption', 'Footnote', 'Formula', 'List-item', 'Page-footer', 'Page-header', 'Picture', 'Section-header', 'Table', 'Text', 'Title'].

3. Text Extraction & Formatting Rules:
    - Picture: For the 'Picture' category, the text field should be omitted.
    - Formula: Format its text as LaTeX.
    - Table: Format its text as HTML.
    - All Others (Text, Title, etc.): Format their text as Markdown.

4. Constraints:
    - The output text must be the original text from the image, with no translation.
    - All layout elements must be sorted according to human reading order.

5. Final Output: The entire output must be a single JSON object.
"""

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
    def _one(v):
        if v is None:
            return None
        if isinstance(v, (bytes, bytearray, memoryview)):
            return {"bytes": bytes(v)}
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
                return {"image": v["url"]}
        try:
            from PIL import Image
            if isinstance(v, Image.Image):
                buf = BytesIO()
                v.save(buf, format="PNG")
                return {"bytes": buf.getvalue()}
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


def _build_map_fn(split, image_col, label_col, data_source, instruction, image_root):
    def _fn(example, idx):
        img_val = example.get(image_col, None)
        lbl_val = example.get(label_col, None)
        images = _to_image_dicts(img_val, image_root=image_root)
        gt_str = _to_json_string(lbl_val)
        messages = [{"role": "user", "content": "<image>\n" + instruction}]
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
    parser.add_argument("--image_column", type=str, default="image")
    parser.add_argument("--label_column", type=str, default="label")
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
