import json
import re


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def _lev_str(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) == 0:
        return len(b)
    if len(b) == 0:
        return len(a)
    m = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        m[i][0] = i
    for j in range(len(b) + 1):
        m[0][j] = j
    for i in range(1, len(a) + 1):
        ca = a[i - 1]
        for j in range(1, len(b) + 1):
            cb = b[j - 1]
            cost = 0 if ca == cb else 1
            m[i][j] = min(m[i - 1][j] + 1, m[i][j - 1] + 1, m[i - 1][j - 1] + cost)
    return m[-1][-1]


def _extract_items(obj):
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for k in ("items", "elements", "data"):
            v = obj.get(k)
            if isinstance(v, list):
                return v
        if set(map(str, obj.keys())) >= {"type", "text", "bbox"} or set(map(str, obj.keys())) >= {"category", "text", "bbox"}:
            return [obj]
    return None


def _get_type(it) -> str:
    if not isinstance(it, dict):
        return ""
    t = it.get("type")
    if t is None:
        t = it.get("category") or it.get("label") or it.get("kind") or it.get("class")
    return str(t) if t is not None else ""


def _norm_type(s: str) -> str:
    x = str(s).lower().strip()
    x = x.replace("-", " ")
    x = re.sub(r"\s+", " ", x)
    return x


def _get_text(it) -> str:
    if not isinstance(it, dict):
        return ""
    txt = it.get("text")
    if txt is None:
        for k in ("content", "value", "string", "caption", "name"):
            v = it.get(k)
            if v is not None:
                txt = v
                break
    if txt is None:
        return ""
    return str(txt)


def _html_table_to_markdown(s: str) -> str:
    txt = str(s)
    rows = re.findall(r"<\s*tr[^>]*>(.*?)<\s*/\s*tr\s*>", txt, flags=re.IGNORECASE | re.DOTALL)
    if rows:
        md_rows = []
        header = None
        for r in rows:
            ths = re.findall(r"<\s*th[^>]*>(.*?)<\s*/\s*th\s*>", r, flags=re.IGNORECASE | re.DOTALL)
            tds = re.findall(r"<\s*td[^>]*>(.*?)<\s*/\s*td\s*>", r, flags=re.IGNORECASE | re.DOTALL)
            if ths:
                header = [re.sub(r"<[^>]+>", "", c).strip() for c in ths]
            elif tds:
                md_rows.append([re.sub(r"<[^>]+>", "", c).strip() for c in tds])
        if header is None and md_rows:
            header = ["" for _ in range(len(md_rows[0]))]
        if header is None:
            plain = re.sub(r"<[^>]+>", "", txt).strip()
            return plain
        lines = []
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join(["---"] * len(header)) + " |")
        for row in md_rows:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)
    try:
        obj = json.loads(txt)
        if isinstance(obj, list):
            lines = []
            if obj and isinstance(obj[0], list):
                header = [str(x) for x in obj[0]]
                lines.append("| " + " | ".join(header) + " |")
                lines.append("| " + " | ".join(["---"] * len(header)) + " |")
                for row in obj[1:]:
                    if isinstance(row, list):
                        lines.append("| " + " | ".join([str(x) for x in row]) + " |")
                    else:
                        lines.append("| " + str(row) + " |")
                return "\n".join(lines)
            else:
                for row in obj:
                    if isinstance(row, list):
                        lines.append("| " + " | ".join([str(x) for x in row]) + " |")
                    else:
                        lines.append("| " + str(row) + " |")
                return "\n".join(lines)
    except Exception:
        pass
    return re.sub(r"<[^>]+>", "", txt).strip()


def compute_score(data_source: str, solution_str: str, ground_truth: str, extra_info=None) -> float:
    pred_json = None
    gt_json = None
    try:
        pred_json = json.loads(solution_str)
    except Exception:
        pred_json = None
    try:
        gt_json = json.loads(ground_truth)
    except Exception:
        gt_json = None
    items_pred = _extract_items(pred_json) if pred_json is not None else None
    items_gt = _extract_items(gt_json) if gt_json is not None else None
    pred_texts = []
    if isinstance(items_pred, list):
        for it in items_pred:
            tname = _norm_type(_get_type(it))
            if tname in {"footnote", "page header", "page footer"}:
                continue
            t = _get_text(it)
            if "<table" in str(t).lower():
                t = _html_table_to_markdown(t)
            pred_texts.append(_norm_text(t))
    else:
        t = str(solution_str)
        if "<table" in t.lower():
            t = _html_table_to_markdown(t)
        pred_texts.append(_norm_text(t))
    gt_texts = []
    if isinstance(items_gt, list):
        for it in items_gt:
            gt_texts.append(_norm_text(_get_text(it)))
    else:
        gt_texts.append(_norm_text(str(ground_truth)))
    pred_all = "\n".join([s for s in pred_texts if s])
    gt_all = "\n".join([s for s in gt_texts if s])
    d = _lev_str(pred_all, gt_all)
    mlen = max(len(pred_all), len(gt_all), 1)
    sim01 = max(0.0, 1.0 - d / mlen)
    reward = 2.0 * sim01 - 1.0
    return float(max(-1.0, min(1.0, reward)))
