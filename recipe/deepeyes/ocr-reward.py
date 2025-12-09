import json
import re
from collections import Counter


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


def _lev_seq(a, b) -> int:
    n = len(a)
    m = len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[n][m]


def _norm_sim_from_str(a: str, b: str) -> float:
    d = _lev_str(a, b)
    mlen = max(len(a), len(b), 1)
    return max(0.0, 1.0 - d / mlen)


def _norm_sim_from_seq(a, b) -> float:
    d = _lev_seq(a, b)
    mlen = max(len(a), len(b), 1)
    return max(0.0, 1.0 - d / mlen)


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


def _get_bbox(it):
    if not isinstance(it, dict):
        return None
    bbox = it.get("bbox")
    if isinstance(bbox, dict):
        xs = [bbox.get("x1"), bbox.get("y1"), bbox.get("x2"), bbox.get("y2")]
        if all(x is not None for x in xs):
            bbox = xs
    if bbox is None:
        box = it.get("box") or it.get("bounds")
        if isinstance(box, dict):
            xs = [box.get("x1"), box.get("y1"), box.get("x2"), box.get("y2")]
            if all(x is not None for x in xs):
                bbox = xs
        elif isinstance(box, (list, tuple)) and len(box) >= 4:
            bbox = list(box[:4])
    return bbox


def _is_valid_item(it) -> bool:
    if not isinstance(it, dict):
        return False
    t = _get_type(it)
    if not t:
        return False
    bbox = _get_bbox(it)
    if not isinstance(bbox, (list, tuple)):
        return False
    if len(bbox) != 4:
        return False
    try:
        float(bbox[0]); float(bbox[1]); float(bbox[2]); float(bbox[3])
    except Exception:
        return False
    return True


def _bbox_iou(a, b) -> float:
    if not isinstance(a, (list, tuple)) or not isinstance(b, (list, tuple)):
        return 0.0
    if len(a) < 4 or len(b) < 4:
        return 0.0
    try:
        ax1, ay1, ax2, ay2 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
        bx1, by1, bx2, by2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    except Exception:
        return 0.0
    if ax1 > ax2:
        ax1, ax2 = ax2, ax1
    if ay1 > ay2:
        ay1, ay2 = ay2, ay1
    if bx1 > bx2:
        bx1, bx2 = bx2, bx1
    if by1 > by2:
        by1, by2 = by2, by1
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def _match_pairs_by_iou(items_pred, items_gt, iou_threshold: float = 0.1):
    pairs = []
    if not isinstance(items_pred, list) or not isinstance(items_gt, list):
        return pairs
    candidates = []
    for gi, g in enumerate(items_gt):
        gb = _get_bbox(g)
        if not isinstance(gb, (list, tuple)):
            continue
        for pj, p in enumerate(items_pred):
            pb = _get_bbox(p)
            if not isinstance(pb, (list, tuple)):
                continue
            iou = _bbox_iou(pb, gb)
            if iou > 0.0:
                candidates.append((iou, gi, pj))
    candidates.sort(reverse=True)
    used_g = set()
    used_p = set()
    for iou, gi, pj in candidates:
        if gi in used_g or pj in used_p:
            continue
        if iou < iou_threshold:
            continue
        used_g.add(gi)
        used_p.add(pj)
        pairs.append((gi, pj, iou))
    return pairs


def _table_tokens(s: str):
    if not isinstance(s, str):
        s = str(s)
    txt = s
    rows = re.findall(r"<\s*tr\s*>(.*?)<\s*/\s*tr\s*>", txt, flags=re.IGNORECASE | re.DOTALL)
    if rows:
        tokens = []
        for r in rows:
            tokens.append("row")
            cells = re.findall(r"<\s*t[dh]\s*>(.*?)<\s*/\s*t[dh]\s*>", r, flags=re.IGNORECASE | re.DOTALL)
            for c in cells:
                tokens.append("cell")
                cnorm = _norm_text(c)
                if cnorm:
                    tokens.append(f"v:{cnorm[:32]}")
        return tokens
    try:
        obj = json.loads(txt)
        if isinstance(obj, list):
            tokens = ["row"]
            for row in obj:
                tokens.append("row")
                if isinstance(row, list):
                    for cell in row:
                        tokens.append("cell")
                        tokens.append(f"v:{_norm_text(cell)[:32]}")
                else:
                    tokens.append("cell")
                    tokens.append(f"v:{_norm_text(row)[:32]}")
            return tokens
    except Exception:
        pass
    plain = _norm_text(txt)
    if not plain:
        return []
    return ["row", "cell", f"v:{plain[:64]}"]


def _length_reward(s: str, threshold: int = 5000) -> float:
    n = len(s) if isinstance(s, str) else 0
    if n <= threshold:
        return 1.0
    over = n - threshold
    penalty = over / max(threshold, 1)
    return max(-1.0, 1.0 - penalty)


def _format_reward(items_pred) -> float:
    if items_pred is None:
        return 0.0
    if not isinstance(items_pred, list) or len(items_pred) == 0:
        return 0.0
    valid = all(_is_valid_item(it) for it in items_pred)
    return 1.0 if valid else 0.0


def _correctness_reward(items_pred, items_gt, extra_info=None) -> float:
    if items_pred is None or items_gt is None:
        return -1.0
    if len(items_gt) == 0 and len(items_pred) == 0:
        return 1.0
    iou_th = 0.1
    if isinstance(extra_info, dict):
        v = extra_info.get("iou_threshold")
        try:
            if v is not None:
                iou_th = float(v)
        except Exception:
            pass
    pairs = _match_pairs_by_iou(items_pred, items_gt, iou_threshold=iou_th)
    if len(items_pred) == 0 and len(items_gt) == 0:
        text_score = 1.0
    else:
        sims = []
        for gi, pj, _ in pairs:
            p_txt = _norm_text(_get_text(items_pred[pj]))
            g_txt = _norm_text(_get_text(items_gt[gi]))
            sims.append(_norm_sim_from_str(p_txt, g_txt))
        if len(sims) == 0:
            text_score = -1.0
        else:
            text_sim = sum(sims) / len(sims)
            text_score = 2.0 * text_sim - 1.0
    gt_has_table = any(str(_get_type(it)).lower() == "table" for it in items_gt)
    pred_has_table = any(str(_get_type(it)).lower() == "table" for it in items_pred)
    if not gt_has_table and not pred_has_table:
        table_score = 1.0
    else:
        tsims = []
        for gi, pj, _ in pairs:
            gt_it = items_gt[gi]
            pred_it = items_pred[pj]
            if str(_get_type(gt_it)).lower() != "table" or str(_get_type(pred_it)).lower() != "table":
                continue
            p_tokens = _table_tokens(_get_text(pred_it))
            g_tokens = _table_tokens(_get_text(gt_it))
            tsims.append(_norm_sim_from_seq(p_tokens, g_tokens))
        if len(tsims) == 0:
            table_score = -1.0
        else:
            table_sim = sum(tsims) / len(tsims)
            table_score = 2.0 * table_sim - 1.0
    weights = {"text": 0.7, "table": 0.3}
    if isinstance(extra_info, dict):
        w = extra_info.get("json_eval_weights")
        if isinstance(w, dict):
            for k in list(weights.keys()):
                if k in w:
                    try:
                        weights[k] = float(w[k])
                    except Exception:
                        pass
    weight_sum = sum(weights.values())
    if weight_sum <= 0:
        weight_sum = 1.0
    text_w = weights["text"] / weight_sum
    table_w = weights["table"] / weight_sum
    combined = text_w * text_score + table_w * table_score
    return max(-1.0, min(1.0, combined))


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
    format_r = _format_reward(items_pred)
    correctness_r = _correctness_reward(items_pred, items_gt, extra_info)
    length_r = _length_reward(solution_str, threshold=5000)
    weights = {"correctness": 0.8, "format": 0.2, "length": 0.2}
    if isinstance(extra_info, dict):
        wr = extra_info.get("ocr_reward_weights")
        if isinstance(wr, dict):
            for k in list(weights.keys()):
                if k in wr:
                    try:
                        weights[k] = float(wr[k])
                    except Exception:
                        pass
    final = weights["correctness"] * correctness_r + weights["format"] * format_r + weights["length"] * length_r
    return float(max(-1.0, min(1.0, final)))
