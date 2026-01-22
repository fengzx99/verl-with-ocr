import argparse
import json
import os
import re
from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image


def _normalize_prompt(s: str) -> str:
    if not isinstance(s, str):
        return str(s)
    return re.sub(r"(?i)with point", "with bbox", s)


def _bbox_to_text(b: Any):
    if isinstance(b, np.ndarray):
        b = b.tolist()
    if isinstance(b, (list, tuple)) and len(b) == 4:
        try:
            return json.dumps([int(b[0]), int(b[1]), int(b[2]), int(b[3])], ensure_ascii=False)
        except Exception:
            return json.dumps(list(b), ensure_ascii=False)
    return json.dumps(b, ensure_ascii=False)

def _image_size(images: Any):
    try:
        img0 = None
        if isinstance(images, np.ndarray) and images.size > 0:
            img0 = images[0]
        elif isinstance(images, list) and images:
            img0 = images[0]
        if isinstance(img0, dict) and "bytes" in img0:
            im = Image.open(BytesIO(img0["bytes"]))
            return im.size
    except Exception:
        return None
    return None

def _bbox_to_text_normalized(b: Any, images: Any):
    if isinstance(b, np.ndarray):
        b = b.tolist()
    if not (isinstance(b, (list, tuple)) and len(b) == 4):
        return json.dumps(b, ensure_ascii=False)
    sz = _image_size(images)
    if not sz:
        return _bbox_to_text(b)
    w, h = sz
    if w <= 0 or h <= 0:
        return _bbox_to_text(b)
    x1, y1, x2, y2 = b
    x1 = max(0, min(float(x1), float(w)))
    x2 = max(0, min(float(x2), float(w)))
    y1 = max(0, min(float(y1), float(h)))
    y2 = max(0, min(float(y2), float(h)))
    nx1 = int(round(x1 / w * 1000))
    ny1 = int(round(y1 / h * 1000))
    nx2 = int(round(x2 / w * 1000))
    ny2 = int(round(y2 / h * 1000))
    nx1 = max(0, min(1000, nx1))
    ny1 = max(0, min(1000, ny1))
    nx2 = max(0, min(1000, nx2))
    ny2 = max(0, min(1000, ny2))
    return json.dumps([nx1, ny1, nx2, ny2], ensure_ascii=False)

def _encode_image_to_bytes(img: Any) -> bytes | None:
    try:
        if isinstance(img, dict) and "bytes" in img and isinstance(img["bytes"], (bytes, bytearray)):
            return bytes(img["bytes"])
        if isinstance(img, Image.Image):
            bio = BytesIO()
            img.convert("RGB").save(bio, format="JPEG", quality=95)
            return bio.getvalue()
        if isinstance(img, str):
            im = Image.open(img)
            bio = BytesIO()
            im.convert("RGB").save(bio, format="JPEG", quality=95)
            return bio.getvalue()
        try:
            import numpy as _np  # type: ignore
            if isinstance(img, _np.ndarray):
                im = Image.fromarray(img.astype("uint8"))
                bio = BytesIO()
                im.convert("RGB").save(bio, format="JPEG", quality=95)
                return bio.getvalue()
        except Exception:
            pass
    except Exception:
        return None
    return None

def _images_to_bytes_list(images: Any) -> list[dict]:
    arr = []
    try:
        # Normalize container to Python list
        if isinstance(images, np.ndarray):
            images = images.tolist()
        if isinstance(images, dict):
            images = [images]
        if images is None:
            images = []
        if not isinstance(images, list):
            images = [images]
        for it in images:
            b = _encode_image_to_bytes(it)
            if b is not None:
                arr.append({"bytes": b})
    except Exception:
        return arr
    return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_parquet")
    ap.add_argument("--output_parquet")
    args = ap.parse_args()
    os.makedirs(args.output_parquet, exist_ok=True)
    for path in os.listdir(args.input_parquet):
        in_path = os.path.join(args.input_parquet, path)
        if not in_path.endswith(".parquet"):
            continue
        df = pd.read_parquet(in_path)
        if "prompt" not in df.columns or "images" not in df.columns or "bbox" not in df.columns:
            raise ValueError("input parquet must contain columns: prompt, images, bbox")

        prompts = df["prompt"].apply(_normalize_prompt)
        texts = df.apply(lambda r: _bbox_to_text_normalized(r["bbox"], _images_to_bytes_list(r["images"])), axis=1)
        images_bytes = df["images"].apply(_images_to_bytes_list)
        
        out = pd.DataFrame({"prompt": prompts, "images": images_bytes, "text": texts})
        out.to_parquet(os.path.join(args.output_parquet, path), index=False)


if __name__ == "__main__":
    main()
