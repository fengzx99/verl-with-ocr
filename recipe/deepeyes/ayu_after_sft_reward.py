import json
import re
try:
    import editdistance as _editdistance
except Exception:
    _editdistance = None

def extract_text_from_json_or_string(content):
    """
    鲁棒地从模型输出中提取纯文本内容。
    策略：
    1. 尝试标准 JSON 解析。
    2. 如果失败，使用正则强行提取 "text": "..." 中的内容。
    """
    content = content.strip()
    extracted_texts = []
    parsing_success = False

    # 策略 A: 尝试标准 JSON 解析
    try:
        # 有时候模型会输出 Markdown 代码块，先去除
        if content.startswith("```json"):
            content = content[7:]
        if content.endswith("```"):
            content = content[:-3]
        
        data = json.loads(content)
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and "text" in item:
                    # 过滤掉 None
                    t = item.get("text", "")
                    if t: extracted_texts.append(str(t))
            parsing_success = True
    except json.JSONDecodeError:
        pass

    # 策略 B: 如果 JSON 解析失败，使用正则救急 (Regex Rescue)
    # 这步非常重要，因为训练初期模型经常写不对 JSON 括号，
    # 我们不能因为少个括号就完全忽略它生成的文字内容。
    if not parsing_success:
        # 匹配 "text": "..." 或 'text': '...'
        # 注意：这里处理了转义字符
        pattern = re.compile(r'"text"\s*:\s*"(.*?)(?<!\\)"', re.DOTALL)
        matches = pattern.findall(content)
        if matches:
            extracted_texts = matches

    # 拼接所有文本，用空格分隔
    full_text = " ".join(extracted_texts)
    return full_text, parsing_success

# =============================================================================
# 1. 格式奖励 (Format Reward)
# =============================================================================
def soft_format_reward_func(completions, **kwargs):
    """
    奖励合法的 JSON 结构。
    """
    rewards = []
    for content in completions:
        _, success = extract_text_from_json_or_string(content)
        if success:
            rewards.append(1.0)  # 完美解析
        elif content.strip().endswith(']') or content.strip().endswith('}'):
            rewards.append(0.2)  # 没解析成功，但至少尝试闭合了，给点辛苦分
        else:
            rewards.append(0.0)  # 格式完全错误
    return rewards

# =============================================================================
# 2. 拼接文本重复惩罚 (Concatenated Repetition Penalty)
# =============================================================================
def concatenated_repetition_reward_func(completions, **kwargs):
    """
    对拼接后的全文做 N-gram 重复检测。
    """
    rewards = []
    ngram_n = 4 # 检测 4-gram 重复
    
    for content in completions:
        # 提取纯文本，忽略 JSON 结构噪音
        full_text, _ = extract_text_from_json_or_string(content)
        
        if len(full_text) < 20: # 太短不检查
            rewards.append(0.0)
            continue
            
        # 字符级 N-gram
        ngrams = [full_text[i:i+ngram_n] for i in range(len(full_text) - ngram_n + 1)]
        
        if not ngrams:
            rewards.append(0.0)
            continue
            
        unique_ngrams = len(set(ngrams))
        total_ngrams = len(ngrams)
        diversity_ratio = unique_ngrams / total_ngrams
        
        # 阈值判定：如果重复率超过 40% (diversity < 0.6)，开始扣分
        if diversity_ratio < 0.6:
            # 惩罚项：重复越严重，负分越多。区间 [-1.0, 0.0]
            # 例如 diversity 0.1 -> 惩罚 -0.9
            rewards.append(-(1.0 - diversity_ratio))
        else:
            rewards.append(0.0)
            
    return rewards

# =============================================================================
# 3. 全文准确性奖励 (Concatenated Accuracy Reward)
# =============================================================================
def content_accuracy_reward_func(prompts, completions, answer, **kwargs):
    """
    将 GT 和 Pred 都拼接成纯文本后，计算编辑距离。
    """
    rewards = []
    def _lev(a, b):
        if _editdistance is not None:
            return _editdistance.eval(a, b)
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
    
    for pred, gt in zip(completions, answer):
        # 1. 提取预测文本
        pred_text, _ = extract_text_from_json_or_string(pred)
        
        # 2. 提取 GT 文本 (假设 answer 也是 JSON string)
        # 如果 answer 已经是解析好的 list，需要适配一下
        if isinstance(gt, list):
             gt_text = " ".join([item.get("text", "") for item in gt])
        else:
             gt_text, _ = extract_text_from_json_or_string(gt)
        
        # 3. 简单的文本清洗 (去除多余空格，聚焦核心内容)
        pred_clean = re.sub(r'\s+', '', pred_text)
        gt_clean = re.sub(r'\s+', '', gt_text)
        
        if not gt_clean:
            rewards.append(0.0)
            continue
            
        # 4. 计算编辑距离
        dist = _lev(pred_clean, gt_clean)
        max_len = max(len(pred_clean), len(gt_clean), 1)
        
        # 5. 归一化得分 [0, 1]
        score = 1.0 - (dist / max_len)
        rewards.append(score)
        
    return rewards

def compute_score(data_source: str, solution_str: str, ground_truth: str, extra_info=None):
    acc_list = content_accuracy_reward_func(None, [solution_str], [ground_truth])
    acc = float(acc_list[0]) if acc_list else 0.0
    fmt_list = soft_format_reward_func([solution_str])
    fmt = float(fmt_list[0]) if fmt_list else 0.0
    rep_list = concatenated_repetition_reward_func([solution_str])
    rep = float(rep_list[0]) if rep_list else 0.0
    total = 0.8 * acc + 0.2 * fmt + rep
    total = max(-1.0, min(1.0, total))
    return {"score": total, "acc": acc, "format_reward": fmt, "repeat_penalty": rep}




if __name__ == '__main__':
    import json
    import sys
    solution_str = "[{\"text\": \"Hello World\"}, {\"text\": \"Hello World\"}]"
    ground_truth = "[{\"text\": \"Hello World\"}]"
    ground_truth = json.loads(ground_truth)
    result = compute_score(data_source=None, solution_str=solution_str, ground_truth=ground_truth)
    print(json.dumps(result, ensure_ascii=False))