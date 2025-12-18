import argparse
import json
import math
import os
import urllib.request
from io import BytesIO

import datasets

from verl.utils.hdfs_io import copy, makedirs

PROMPT="""把图片中的图表转为markdown的表格格式。
输出为json格式，key为"table"，value为markdown格式的表格字符串。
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
    def _limit_tokens_size(w, h, patch_size=14, merge_size=2, max_tokens=12000):
        if w <= 0 or h <= 0:
            return w, h
        target = max_tokens * (patch_size * merge_size) * (patch_size * merge_size)
        area = w * h
        if area > target:
            s = math.sqrt(target / area)
        else:
            s = 1.0
        nw = max(1, int(round(w * s)))
        nh = max(1, int(round(h * s)))
        for _ in range(8):
            gh = math.ceil(nh / patch_size)
            gw = math.ceil(nw / patch_size)
            tokens = (gh // merge_size) * (gw // merge_size)
            if tokens <= max_tokens:
                break
            nw = max(patch_size, int(nw * 0.98))
            nh = max(patch_size, int(nh * 0.98))
        return nw, nh

    def _encode_image_bytes(img):
        from PIL import Image

        if not isinstance(img, Image.Image):
            return None
        img = img.convert("RGB")
        nw, nh = _limit_tokens_size(img.width, img.height)
        if img.width != nw or img.height != nh:
            img = img.resize((nw, nh), Image.BICUBIC)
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
                from PIL import Image

                img = Image.open(BytesIO(bytes(v)))
                return _encode_image_bytes(img)
            except Exception:
                try:
                    return {"bytes": bytes(v)}
                except Exception:
                    return None
        if isinstance(v, str):
            s = v.strip()
            if s.startswith("http://") or s.startswith("https://") or s.startswith("file://"):
                if s.startswith("file://"):
                    p = s[7:]
                    img = _open_local(p)
                    if img is not None:
                        enc = _encode_image_bytes(img)
                        if enc is not None:
                            return enc
                else:
                    img = _open_url(s)
                    if img is not None:
                        enc = _encode_image_bytes(img)
                        if enc is not None:
                            return enc
                return {"image": s}
            p = s
            if image_root and not os.path.isabs(p):
                p = os.path.join(image_root, p)
            p = os.path.abspath(p)
            img = _open_local(p)
            if img is not None:
                enc = _encode_image_bytes(img)
                if enc is not None:
                    return enc
            return {"image": "file://" + p}
        if isinstance(v, dict):
            if "bytes" in v or "image" in v:
                if "bytes" in v:
                    try:
                        from PIL import Image

                        img = Image.open(BytesIO(v["bytes"]))
                        enc = _encode_image_bytes(img)
                        if enc is not None:
                            return enc
                    except Exception:
                        return {"bytes": v["bytes"]}
                iv = v.get("image")
                if isinstance(iv, str):
                    s = iv.strip()
                    if s.startswith("http://") or s.startswith("https://") or s.startswith("file://"):
                        if s.startswith("file://"):
                            p = s[7:]
                            img = _open_local(p)
                            if img is not None:
                                enc = _encode_image_bytes(img)
                                if enc is not None:
                                    return enc
                        else:
                            img = _open_url(s)
                            if img is not None:
                                enc = _encode_image_bytes(img)
                                if enc is not None:
                                    return enc
                        return {"image": s}
                return v
            if "path" in v:
                p = v["path"]
                p = str(p)
                if p.startswith("http://") or p.startswith("https://") or p.startswith("file://"):
                    if p.startswith("file://"):
                        img = _open_local(p[7:])
                        if img is not None:
                            enc = _encode_image_bytes(img)
                            if enc is not None:
                                return enc
                    else:
                        img = _open_url(p)
                        if img is not None:
                            enc = _encode_image_bytes(img)
                            if enc is not None:
                                return enc
                    return {"image": p}
                if image_root and not os.path.isabs(p):
                    p = os.path.join(image_root, p)
                p = os.path.abspath(p)
                img = _open_local(p)
                if img is not None:
                    enc = _encode_image_bytes(img)
                    if enc is not None:
                        return enc
                return {"image": "file://" + p}
            if "url" in v:
                url = str(v["url"])
                img = _open_url(url)
                if img is not None:
                    enc = _encode_image_bytes(img)
                    if enc is not None:
                        return enc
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
