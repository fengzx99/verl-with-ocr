import json
import re

import numpy as np
import pandas as pd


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

def _is_markdown_table(s: str) -> bool:
    txt = str(s)
    lines = [line.strip() for line in txt.splitlines() if line.strip()]
    if len(lines) < 3: # Header + Separator + At least 1 row
        return False
    for i in range(len(lines) - 1):
        a = lines[i]
        b = lines[i + 1]
        if "|" in a and "|" in b and re.search(r"-{3,}", b):
            return True
    return False

def _is_html_table(s: str) -> bool:
    txt = str(s)
    if re.search(r"<\s*table[^>]*>[\s\S]*?<\s*/\s*table\s*>", txt, flags=re.IGNORECASE):
        return True
    return bool(re.search(r"<\s*tr[^>]*>[\s\S]*?<\s*/\s*tr\s*>", txt, flags=re.IGNORECASE)) and bool(
        re.search(r"<\s*td[^>]*>[\s\S]*?<\s*/\s*td\s*>", txt, flags=re.IGNORECASE)
    )

def _extract_markdown_block(s: str) -> str:
    txt = str(s)
    for tag in ("markdown", "md", "markdpwn"):
        m = re.search(rf"<\s*{tag}\s*>([\s\S]*?)<\s*/\s*{tag}\s*>", txt, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip()
    return txt

def _has_non_digit_char_repeat(s: str, n: int) -> bool:
    x = str(s)
    last = None
    cnt = 0
    for ch in x:
        if ch.isdigit():
            last = None
            cnt = 0
            continue
        if ch == last:
            cnt += 1
            if cnt + 1 > n:
                return True
        else:
            last = ch
            cnt = 0
    return False

def _has_line_repeat(s: str, n: int) -> bool:
    lines = [re.sub(r"\s+", " ", ln.strip()) for ln in str(s).splitlines() if ln.strip()]
    if not lines:
        return False
    freq = {}
    for ln in lines:
        freq[ln] = freq.get(ln, 0) + 1
        if freq[ln] > n:
            return True
    return False

def _try_parse_df_from_text(s: str):
    t = str(s)
    if _is_markdown_table(t):
        df = _md_to_df(t)
        return df
    if _is_html_table(t):
        md = _html_table_to_markdown(t)
        df = _md_to_df(md)
        return df
    return pd.DataFrame()

def _teds_like_score(pred_text: str, gt_text: str) -> float:
    return float(max(0.0, min(1.0, _lev_ratio(pred_text, gt_text))))

def _robust_table_score(pred_text: str, gt_text: str) -> float:
    pred_df = _try_parse_df_from_text(pred_text)
    gt_df = _try_parse_df_from_text(gt_text)
    if gt_df.empty:
        return _teds_like_score(_norm_text(pred_text), _norm_text(gt_text))
    if pred_df.empty:
        return -0.5
    # 调用新的数值评分逻辑
    val_score = _value_score_df(pred_df, gt_df)
    # 结构分：这里要放宽
    # 只要 Pred 行数和 GT 差不多 (允许 +- 1 行误差)，就算结构对
    row_diff = abs(len(pred_df) - len(gt_df))
    # 允许 Pred 列数比 GT 多，但不允许少
    col_score = 1.0 if len(pred_df.columns) >= len(gt_df.columns) else 0.5
    row_score = 1.0 if row_diff <= 2 else max(0.0, 1.0 - 0.1 * row_diff)
    
    shape_score = 0.5 * col_score + 0.5 * row_score
    
    # 最终加权：数值准确度占大头
    # 如果数值能拿分 (比如相关性高)，Shape 分数低一点也无所谓
    return 0.8 * val_score + 0.2 * shape_score
    
    
def _get_conf_float(info, key: str, default: float) -> float:
    try:
        if isinstance(info, dict):
            v = info.get(key)
            if v is None:
                return float(default)
            return float(v)
    except Exception:
        pass
    return float(default)

def _md_to_df(md):
    t = str(md).strip()
    lines = [ln.strip() for ln in t.splitlines() if "|" in ln]
    if not lines:
        return pd.DataFrame()
    def sp(line):
        u = line.strip()
        if u.startswith("|"):
            u = u[1:]
        if u.endswith("|"):
            u = u[:-1]
        return [c.strip() for c in u.split("|")]
    header = sp(lines[0])
    start = 1
    if len(lines) > 1:
        sep = lines[1].replace("|", "").strip()
        if set(sep) <= set("-: "):
            start = 2
    rows = [sp(x) for x in lines[start:]]
    if not rows:
        return pd.DataFrame(columns=header)
    m = max(len(header), max(len(r) for r in rows))
    header = header + [""] * (m - len(header))
    fixed = [r + [""] * (m - len(r)) for r in rows]
    return pd.DataFrame(fixed, columns=header)

def _lev_ratio(a, b):
    a1 = re.sub(r"\s+", "", _norm_text(str(a)))
    b1 = re.sub(r"\s+", "", _norm_text(str(b)))
    if len(a1) == 0 and len(b1) == 0:
        return 1.0
    n = 3
    def grams(s):
        if len(s) < n:
            return set(s)
        return {s[i:i+n] for i in range(len(s) - n + 1)}
    ga = grams(a1)
    gb = grams(b1)
    uni = len(ga | gb)
    if uni == 0:
        return 0.0
    inter = len(ga & gb)
    return float(inter / uni)

from scipy.stats import pearsonr

def _is_linear_transform(p_arr, g_arr):
    """
    检测是否存在简单的线性变换 y = ax + b (解决单位和刻度问题)
    返回: (是否匹配, 变换后的分值)
    """
    if len(p_arr) < 3: return False, 0.0
    
    # 1. 检测比例一致性 (Unit Mismatch: 10k vs 10000, or % vs float)
    # 计算 p / g 的比率，看是否大部分一致
    with np.errstate(divide='ignore', invalid='ignore'):
        ratios = p_arr / (g_arr + 1e-6)
    
    # 过滤掉 GT 为 0 的点
    valid_ratios = ratios[np.abs(g_arr) > 1e-6]
    
    if len(valid_ratios) > 0:
        median_ratio = np.median(valid_ratios)
        # 如果标准差很小，说明比例基本一致
        if np.std(valid_ratios) < 0.1 * abs(median_ratio) + 1e-3:
            # 这是一个单位换算或缩放问题
            # 比如 median_ratio 是 100, 0.01, 1000 等
            return True, 0.8 # 给 0.8 分，扣一点精度分
            
    # 2. 检测相关性 (Scale/Offset Mismatch)
    # 如果 Pred = 39.9, GT = 60，但整体走势一样
    try:
        # 计算皮尔逊相关系数
        corr, _ = pearsonr(p_arr, g_arr)
        if not np.isnan(corr) and corr > 0.95:
            return True, 0.6 # 趋势完美，给及格分 0.6，鼓励模型先抓对形状
    except:
        pass
        
    return False, 0.0

def _value_score_df(pred_df, gt_df):
    """
    Enhanced value scoring with Trend & Scale awareness.
    """
    # 1. 预处理：提取纯数值列，忽略非数值列
    def get_num_cols(df):
        cols = []
        for c in df.columns:
            try:
                # 尝试转数值，如果成功率高则是数值列
                s = pd.to_numeric(df[c], errors='coerce')
                if s.notna().sum() > 0.5 * len(s):
                    cols.append(s.to_numpy())
            except:
                pass
        return cols

    p_cols_data = get_num_cols(pred_df) # List of numpy arrays
    g_cols_data = get_num_cols(gt_df)   # List of numpy arrays

    if not g_cols_data:
        return 0.0
    if not p_cols_data:
        return 0.0

    # 2. 贪婪匹配：为每个 GT 列在 Pred 中找最佳匹配
    # 不要求 Pred 列数等于 GT，允许 Pred 有多余列 (解决 Header/Coordinate 问题)
    
    total_score = 0.0
    
    matched_p_indices = set()
    
    for g_arr in g_cols_data:
        best_col_score = 0.0
        best_p_idx = -1
        
        # 移除 NaN
        g_valid_mask = np.isfinite(g_arr)
        g_clean = g_arr[g_valid_mask]
        
        if len(g_clean) == 0:
            continue

        for idx, p_arr in enumerate(p_cols_data):
            if idx in matched_p_indices: 
                continue # 已经被匹配过的不再用 (可选，视情况而定)
                
            # 对齐长度
            length = min(len(p_arr), len(g_arr))
            if length == 0: continue
            
            p_sub = p_arr[:length]
            g_sub = g_arr[:length]
            
            # 再次清洗 NaN (取交集)
            mask = np.isfinite(p_sub) & np.isfinite(g_sub)
            p_val = p_sub[mask]
            g_val = g_sub[mask]
            
            if len(p_val) == 0: continue

            # --- A. 绝对误差得分 ---
            err = np.abs(p_val - g_val) / (np.abs(g_val) + 1e-6)
            # 容差：允许 5% 误差
            accuracy_score = np.mean(err < 0.05) 
            # 或者用软得分: mean(exp(-error))
            soft_score = float(np.exp(-3.0 * np.mean(err)))
            
            base_score = max(accuracy_score, soft_score)
            
            # --- B. 趋势/线性变换得分 (解决尺度和单位问题) ---
            is_trans, trans_score = _is_linear_transform(p_val, g_val)
            
            # 取两者最大值
            current_score = max(base_score, trans_score)
            
            if current_score > best_col_score:
                best_col_score = current_score
                best_p_idx = idx
        
        # 如果找到了匹配，记录分数
        if best_p_idx != -1:
            matched_p_indices.add(best_p_idx)
            total_score += best_col_score
        else:
            # 没找到匹配，该列得 0 分
            pass

    # 3. 最终分数归一化
    # 分数 = 总得分 / GT的列数
    final_val_score = total_score / len(g_cols_data)
    
    return float(final_val_score)


def _parse_json(text):
    try:
        return json.loads(str(text))
    except Exception:
        return None

def _score_structure_task(pred_text, gt_text, question_text):
    pa = None
    safe_pred = str(pred_text) if pred_text is not None else ""
    safe_gt = str(gt_text) if gt_text is not None else ""
    try:
        pj = json.loads(safe_pred.strip())
        if isinstance(pj, list):
            pa = [str(x).strip() for x in pj if str(x).strip()]
    except Exception:
        pass
    if pa is None:
        pa = [t.strip() for t in re.split(r"[,\n，]\s*", safe_pred.strip()) if t.strip()]
    ga = [t.strip() for t in re.split(r"[,\n，]\s*", safe_gt.strip()) if t.strip()]
    if not pa or not ga:
        return 0.0
    s1 = _lev_ratio(",".join(pa), ",".join(ga))
    ceq = 0.1 if len(pa) == len(ga) else 0.0
    return float(min(1.0, s1 + ceq))

def _score_extremes(pred_text, gt_text):
    gj = _parse_json(gt_text)
    if not isinstance(gj, dict):
        return 0.0
    pj = _parse_json(pred_text)
    if isinstance(pj, dict):
        try:
            pv = np.array([float(pj.get("min")), float(pj.get("max"))])
            gv = np.array([float(gj.get("min")), float(gj.get("max"))])
        except Exception:
            return 0.0
        err = np.abs(pv - gv) / (np.abs(gv) + 1e-6)
        me = float(np.mean(err))
        return float(np.exp(-5.0 * me))
    try:
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(pred_text))
        if not nums:
            return 0.0
        max_pred = max(float(n) for n in nums)
        max_gt = float(gj.get("max"))
        e = abs(max_pred - max_gt) / (abs(max_gt) + 1e-6)
        return float(np.exp(-5.0 * e))
    except Exception:
        return 0.0

def _score_retrieval(pred_text, gt_text):
    pt = str(pred_text).strip()
    gt = str(gt_text).strip()
    try:
        pv = float(pt)
        gv = float(gt)
        e = abs(pv - gv) / (abs(gv) + 1e-6)
        return float(np.exp(-5.0 * e))
    except Exception:
        return float(1.0 if _norm_text(pt) == _norm_text(gt) else 0.0)

def _score_reformat(pred_text, gt_text):
    pj = _parse_json(pred_text)
    gj = _parse_json(gt_text)
    if not isinstance(pj, list) or not isinstance(gj, list):
        return 0.0
    try:
        pdf = pd.DataFrame(pj)
        gdf = pd.DataFrame(gj)
    except Exception:
        return 0.0
    ks = 0.0
    try:
        pa = set(map(str, pdf.columns))
        ga = set(map(str, gdf.columns))
        uni = len(pa | ga)
        inter = len(pa & ga)
        ks = float(inter / uni) if uni > 0 else 1.0
    except Exception:
        ks = 0.0
    vs = _value_score_df(pdf, gdf)
    return float(min(1.0, 0.5 * ks + 0.5 * vs))

def _format_score_for_task(task, pred_text):
    t = str(task or "")
    s = str(pred_text or "")
    if t == "extremes":
        j = _parse_json(s)
        if isinstance(j, dict) and {"min", "max"} <= set(map(str, j.keys())):
            return 1.0
        if re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s):
            return 1.0
        return -1.0
    if t == "retrieval":
        return 1.0 if len(s.strip()) > 0 else -1.0
    if t == "structure":
        qok = len(s.strip()) > 0
        return 1.0 if qok else -1.0
    if t == "reformat":
        j = _parse_json(s)
        return 1.0 if isinstance(j, list) and len(j) > 0 else -1.0
    return 0.0

def compute_score(data_source: str, solution_str: str, ground_truth: str, extra_info=None) -> float:
    """
    Revised compute_score to prevent formatting score from masking content quality.
    """
    task = None
    question = None
    if isinstance(extra_info, dict):
        task = extra_info.get("task")
        question = extra_info.get("question")

    # 1. Handle cases without a specific task (Fallback to similarity)
    if not task:
        pred_text = _extract_markdown_block(solution_str)
        
        line_repeat_thresh = int(_get_conf_float(extra_info, "repeat_threshold", 3))
        if (
            len(pred_text) > 4000
            or _has_non_digit_char_repeat(pred_text, 10)
            or _has_line_repeat(pred_text, line_repeat_thresh)
        ):
            return -1.0
        if not str(pred_text).strip():
            return -0.5
        lines_chk = [ln.strip() for ln in str(pred_text).splitlines() if ln.strip()]
        md_header_sep = False
        if len(lines_chk) >= 2:
            a = lines_chk[0]
            b = lines_chk[1]
            if "|" in a and "|" in b and re.search(r"-{3,}", b):
                md_header_sep = True
        if _is_markdown_table(pred_text) or _is_html_table(pred_text) or md_header_sep:
            df_try = _try_parse_df_from_text(pred_text)
            if isinstance(df_try, pd.DataFrame) and (df_try.empty or len(df_try) == 0):
                return -0.2
        sim = _robust_table_score(pred_text, str(ground_truth))
        gdf_map = _try_parse_df_from_text(str(ground_truth))
        pdf_map = _try_parse_df_from_text(pred_text)
        if isinstance(gdf_map, pd.DataFrame) and not gdf_map.empty and isinstance(pdf_map, pd.DataFrame) and pdf_map.empty and sim == -0.5:
            total = -0.2
        else:
            total = 0.1 + 0.9 * sim
        return float(max(-1.0, min(1.0, total)))

    # pt = solution_str
    # gt = ground_truth
    
    # # 2. Calculate Format Score (1.0 = Pass, -1.0 = Fail)
    # rf = _format_score_for_task(task, pt)
    
    # # 3. Calculate Content Score (Range 0.0 to 1.0)
    # rs = 0.0
    # rv = 0.0
    # if task == "structure":
    #     rs = _score_structure_task(pt, gt, question)
    #     rv = 0.0
    # elif task == "extremes":
    #     rs = 0.0
    #     rv = _score_extremes(pt, gt)
    # elif task == "retrieval":
    #     rs = 0.0
    #     rv = _score_retrieval(pt, gt)
    # elif task == "reformat":
    #     rs = 0.0
    #     rv = _score_reformat(pt, gt)
    
    # content_score = rs + rv
    
    # if rf < 0:
    #     return -0.2
    # pred_md = _extract_markdown_block(pt)
    # df_pred = _try_parse_df_from_text(pred_md)
    # df_gt = _try_parse_df_from_text(gt)
    # base_score = 0.05 + 0.95 * content_score if content_score > 0.0 else -0.1
    # gap_penalty = 0.0
    # lp = None
    # lg = None
    # if task == "reformat":
    #     pj = _parse_json(pt)
    #     gj = _parse_json(gt)
    #     if isinstance(pj, list) and isinstance(gj, list):
    #         lp = int(len(pj))
    #         lg = int(len(gj))
    # elif isinstance(df_pred, pd.DataFrame) and isinstance(df_gt, pd.DataFrame):
    #     lp = int(len(df_pred))
    #     lg = int(len(df_gt))
    # if isinstance(lp, int) and isinstance(lg, int) and lg > 0:
    #     ratio = abs(lp - lg) / float(max(lg, 1))
    #     thr = _get_conf_float(extra_info, "length_gap_threshold", 0.5)
    #     if ratio >= 1.0:
    #         return -0.5
    #     if ratio > thr:
    #         gap_penalty = -0.5 * min(1.0, (ratio - thr) / max(1e-6, 1.0 - thr))
    # lam = _get_conf_float(extra_info, "lambda_aux", 1.0)
    # final = lam * base_score + gap_penalty
    # return float(max(-1.0, min(1.0, final)))
