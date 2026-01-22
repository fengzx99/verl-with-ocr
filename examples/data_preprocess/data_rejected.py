import pandas as pd
import numpy as np
import asyncio
import os
import re
import ast
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm

# --- 1. 核心 Reward 函数 (保持你之前的逻辑) ---
def extract_bbox(text):
    try:
        if "```json" in text:
            text = text.split("```json")[-1].split("```")[0].strip()
        data = ast.literal_eval(text)
        if isinstance(data, list) and len(data) > 0 and 'bbox_2d' in data[0]:
            return [float(c) for c in data[0]['bbox_2d']]
    except:
        pass
    match = re.search(r'\[\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*\]', text)
    if match: return [float(match.group(i)) for i in range(1, 5)]
    return None

def compute_score(solution_str, ground_truth):
    pred_box = extract_bbox(solution_str)
    gt_box = ground_truth if isinstance(ground_truth, list) else extract_bbox(ground_truth)
    if not pred_box or not gt_box or len(pred_box) != 4 or len(gt_box) != 4:
        return 0.0

    # 简易 IoU 用于采样筛选
    def iou(b1, b2):
        ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
        ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = (b1[2]-b1[0])*(b1[3]-b1[1]) + (b2[2]-b2[0])*(b2[3]-b2[1]) - inter
        return inter / union if union > 0 else 0
    
    # 使用你之前设计的平滑奖励逻辑进行更精准的筛选
    dist = (( (pred_box[0]+pred_box[2])/2 - (gt_box[0]+gt_box[2])/2 )**2 + ( (pred_box[1]+pred_box[3])/2 - (gt_box[1]+gt_box[3])/2 )**2)**0.5
    dist_decay = np.exp(-dist / 50.0)
    return 0.25 * iou(pred_box, gt_box) + 1.0 * dist_decay

# --- 2. 并行采样逻辑 ---
class GroundingSampler:
    def __init__(self, model_name, api_url, n_samples=8, concurrency=10):
        self.client = AsyncOpenAI(api_key="EMPTY", base_url=api_url)
        self.model_name = model_name
        self.n_samples = n_samples
        self.semaphore = asyncio.Semaphore(concurrency)

    async def sample_one(self, row):
        async with self.semaphore:
            try:
                # 假设 Parquet 中列名为 'prompt' 和 'image_path'
                prompt = row['prompt']
                image_url = f"file://{os.path.abspath(row['image_path'])}"
                
                response = await self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": image_url}}
                        ]
                    }],
                    n=self.n_samples,
                    temperature=0.8,
                    max_tokens=128
                )
                
                res_texts = [c.message.content for c in response.choices]
                scores = [compute_score(txt, row['gts']) for txt in res_texts]
                
                # 记录该样本的基线表现
                row['max_score'] = max(scores)
                row['avg_score'] = sum(scores) / len(scores)
                return row
            except Exception as e:
                row['max_score'] = -1.0 # 标记错误样本
                return row

async def main():
    # 配置
    INPUT_PQ = "train.parquet"
    KEPT_PQ = "train_kept.parquet"
    REJECTED_PQ = "train_rejected.parquet"
    
    df = pd.read_parquet(INPUT_PQ)
    sampler = GroundingSampler(
        model_name="qwen3-vl-4b", 
        api_url="http://localhost:8000/v1",
        n_samples=8,
        concurrency=16
    )

    print(f"开始处理 {len(df)} 条样本...")
    tasks = [sampler.sample_one(row.to_dict()) for _, row in df.iterrows()]
    
    results = []
    for task in tqdm(asyncio.as_completed(tasks), total=len(tasks)):
        results.append(await task)

    res_df = pd.DataFrame(results)

    # --- 3. 过滤逻辑 ---
    # 只要最大分数 > 0.2 (即曾经找对过方向)，就保留
    kept_mask = res_df['max_score'] >= 0.2
    
    df_kept = res_df[kept_mask].copy()
    df_rejected = res_df[~kept_mask].copy()

    # 保存
    df_kept.to_parquet(KEPT_PQ, index=False)
    df_rejected.to_parquet(REJECTED_PQ, index=False)

    print("\n" + "="*30)
    print(f"处理完成！")
    print(f"保留样本 (Kept): {len(df_kept)} (可用于 GRPO 提升精度)")
    print(f"剔除样本 (Rejected): {len(df_rejected)} (主要为基线找错目标的样本)")
    print(f"剔除率: {len(df_rejected)/len(res_df)*100:.1f}% (基线找错比例约为 {len(df_rejected)/len(res_df)*100:.1f}%)")
    print("="*30)

if __name__ == "__main__":
    asyncio.run(main())