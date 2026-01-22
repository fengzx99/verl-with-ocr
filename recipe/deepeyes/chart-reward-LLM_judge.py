import json
import logging
import os
import random
import re
import sys

import requests
from openai import OpenAI

# ==========================================
# 1. 环境配置 (直接读取环境变量)
# ==========================================
logger = logging.getLogger(__name__)

openai_api_key = "EMPTY"
openai_api_base = os.environ.get("LLM_AS_A_JUDGE_BASE", "http://10.1.100.71:18901/v1")
TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", 0.1))
LLM_TIMEOUT = float(os.environ.get("LLM_JUDGE_TIMEOUT", 3.0))

client = OpenAI(api_key=openai_api_key, base_url=openai_api_base)

model_name = ""
if openai_api_base:
    try:
        _resp = requests.get(f"{openai_api_base}/models", timeout=LLM_TIMEOUT)
        _resp.raise_for_status()
        _models = _resp.json()
        if _models.get("data"):
            model_name = _models["data"][0]["id"]
        else:
            logger.warning("No models found at LLM judge base.")
    except Exception as e:
        logger.warning(f"Failed to get model from {openai_api_base}: {e}")

# ==========================================
# 2. 核心工具函数
# ==========================================

def _strip_code_fences(s: str) -> str:
    """去除 Markdown 代码块标记"""
    s = str(s).strip()
    # 移除 ```json 或 ```
    s = re.sub(r"^```\w*\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()

def _parse_json_safe(s: str):
    """
    鲁棒的 JSON 解析器
    """
    if not s:
        return None
    
    # 1. 尝试直接解析清理后的文本
    cleaned = _strip_code_fences(s)
    try:
        return json.loads(cleaned)
    except Exception:
        pass
    
    # 2. 正则提取最外层的 JSON 对象 {...}
    try:
        match = re.search(r"(\{.*\})", s, re.DOTALL)
        if match:
            return json.loads(match.group(1))
    except Exception:
        pass
        
    return None

def _norm_text(s: str) -> str:
    """简单的文本标准化，用于快速完全匹配检查"""
    return re.sub(r"\s+", " ", str(s)).strip().lower()

# ==========================================
# 3. LLM API 调用
# ==========================================

def call_llm(prompt: str) -> str:
    if not client or not model_name:
        sys.stderr.write("[Error] LLM judge client not initialized or model missing.\n")
        return "{}"

    try:
        chat_response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            seed=random.randint(0, 1000000),
            temperature=TEMPERATURE,
            response_format={"type": "json_object"},
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            timeout=LLM_TIMEOUT,
        )
        return chat_response.choices[0].message.content.strip()
    except Exception as e:
        sys.stderr.write(f"[LLM Call Failed] {e}\n")
        return "{}"

# ==========================================
# 4. Prompt 构造
# ==========================================

def construct_prompt(pred, gt, query):
    return (
        "你是一个专业的数据分析评测员。\n"
        "任务：评估 AI 模型从图表提取的表格数据与标准答案的一致性。\n\n"
        f"[用户问题]: {query}\n\n"
        f"【标准答案 (Ground Truth)】:\n{gt}\n\n"
        f"【模型预测 (Prediction)】:\n{pred}\n\n"
        "评分标准 (Chain of Thought):\n"
        "1. 数值一致性 (60%): 忽略格式差异，允许单位换算、四舍五入。\n"
        "2. 结构完整性 (20%): 关键数据行/列是否遗漏？行序不影响得分。\n"
        "3. 格式规范性 (20%): 是否为合法数据结构。\n\n"
        "请直接输出 JSON，格式如下:\n"
        "{\"total_score\": 0.0到1.0, \"reason\": \"简短理由\"}"
    )

# ==========================================
# 5. 主评分入口
# ==========================================

def compute_score(data_source: str, solution_str: str, ground_truth: str, extra_info=None) -> float:
    """
    对外暴露的标准接口
    """
    pred = str(solution_str).strip()
    gt = str(ground_truth).strip()
    
    # 1. 快速检查 (Fast Pass/Fail)
    if not pred or not gt:
        return 0.0
    
    # 2. 精确匹配直接满分 (省钱)
    if _norm_text(pred) == _norm_text(gt):
        return 1.0

    # 3. 获取问题上下文
    # 如果 data_source 看起来像个问题(含空格)，则使用它，否则留空
    question = data_source if (data_source and " " in data_source) else ""
    # 如果 extra_info 里有 question，优先使用
    if isinstance(extra_info, dict) and "question" in extra_info:
        question = str(extra_info["question"])

    # 4. 调用 LLM
    prompt = construct_prompt(pred, gt, question)
    response_text = call_llm(prompt)
    
    # 5. 解析分数
    result = _parse_json_safe(response_text)
    if result and "total_score" in result:
        try:
            score = float(result["total_score"])
            return max(0.0, min(1.0, score))
        except ValueError:
            pass
            
    # 如果 LLM 失败或解析失败，返回 0.0 (因为没有 Rule-based Fallback 了)
    return 0.0

# ==========================================
# 6. 命令行入口 (CLI)
# ==========================================

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--gt", required=True, help="Ground Truth")
    p.add_argument("--solution_str", required=True, help="Model Prediction")
    p.add_argument("--question", default="", help="User Question")
    args = p.parse_args()

    # 模拟 extra_info 传参
    score = compute_score(args.question, args.solution_str, args.gt)
    print(f"Final Score: {score}")
