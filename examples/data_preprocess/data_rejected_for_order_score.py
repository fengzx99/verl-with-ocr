from cmd import PROMPT
import pandas as pd
import numpy as np
import asyncio
import os
import re
import ast
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm
import numpy as np
import Levenshtein

PROMPT="""<image>\nPlease output the layout information from the PDF image, including each layout element's bbox, its category, and the corresponding text content within the bbox.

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

def calculate_iou_batch(pred_box, gt_boxes):
    """
    利用 numpy 广播并行计算一个 pred_box 与多个 gt_boxes 的 IoU
    pred_box: [x1, y1, x2, y2]
    gt_boxes: np.array([[x1, y1, x2, y2], ...])
    """
    # 计算交集坐标
    ix1 = np.maximum(pred_box[0], gt_boxes[:, 0])
    iy1 = np.maximum(pred_box[1], gt_boxes[:, 1])
    ix2 = np.minimum(pred_box[2], gt_boxes[:, 2])
    iy2 = np.minimum(pred_box[3], gt_boxes[:, 3])
    
    iw = np.maximum(0, ix2 - ix1)
    ih = np.maximum(0, iy2 - iy1)
    inters = iw * ih
    
    # 计算面积
    area_pred = (pred_box[2] - pred_box[0]) * (pred_box[3] - pred_box[1])
    area_gt = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
    
    union = area_pred + area_gt - inters
    return inters / (union + 1e-6)

def calculate_reading_order_score(gt_json, pred_json, iou_threshold=0.5):
    """
    使用 Levenshtein 库加速计算阅读顺序得分
    """
    if not gt_json:
        return 0.0 if pred_json else 1.0
    if not pred_json:
        return 0.0

    # 提取 bbox 为 numpy 数组加速计算
    gt_boxes = np.array([b['bbox'] for b in gt_json])
    
    # 1. 匹配过程：为每个预测块找到最匹配的 GT 索引
    matched_ids = []
    for p_block in pred_json:
        ious = calculate_iou_batch(np.array(p_block['bbox']), gt_boxes)
        max_idx = np.argmax(ious)
        if ious[max_idx] >= iou_threshold:
            matched_ids.append(max_idx)
        else:
            # 标记为特殊 ID，代表该预测块在 GT 中不存在（插入错误）
            # 使用一个大于所有可能索引的值
            matched_ids.append(len(gt_json))

    # 2. 核心技巧：将 ID 序列转为字符串
    # Levenshtein.distance 只接受字符串，我们用 chr() 将索引转为 Unicode 字符
    # 例如：索引 0 -> 'A', 1 -> 'B', ...
    gt_str = "".join([chr(i) for i in range(len(gt_json))])
    pred_str = "".join([chr(i) for i in matched_ids])

    # 3. 计算编辑距离
    edit_dist = Levenshtein.distance(pred_str, gt_str)
    
    # 4. 归一化得分
    # 理论最大距离是两个序列长度的最大值
    max_len = max(len(gt_str), len(pred_str))
    score = 1 - (edit_dist / max_len)
    
    return max(0.0, score)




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
                prompt = PROMPT
                image = row['images']
                # image为bytes ，转换为base64
                import base64
                image = base64.b64encode(image).decode('utf-8')
                
                response = await self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image", "image": {"url": f"data:image/jpeg;base64,{image_base64}"}}
                        ]
                    }],
                    n=self.n_samples,
                    temperature=0.7,
                    max_tokens=32000
                )
                
                res_texts = [c.message.content for c in response.choices]
                edits = [calculate_reading_order_score(ast.literal_eval(row['gts']), ast.literal_eval(txt)) for txt in res_texts]
                
                # 记录该样本的基线表现
                row['min_edits'] = min(edits)
                row['avg_edits'] = sum(edits) / len(edits)
                row['max_edits'] = max(edits)
                return row
            except Exception as e:
                row['min_edits'] = -256 # 标记错误样本
                row['avg_edits'] = -256 # 标记错误样本
                row['max_edits'] = -256 # 标记错误样本
                return row

async def main():
    # 配置
    INPUT_PQ = "train.parquet"
    KEPT_PQ = "train_kept.parquet"
    REJECTED_PQ = "train_rejected.parquet"
    
    df = pd.read_parquet(INPUT_PQ)
    sampler = GroundingSampler(
        model_name="model", 
        api_url="http://172.19.15.70:8205/v1",
        n_samples=8,
        concurrency=10
    )

    print(f"开始处理 {len(df)} 条样本...")
    tasks = [sampler.sample_one(row.to_dict()) for _, row in df.iterrows()]
    
    results = []
    for task in tqdm(asyncio.as_completed(tasks), total=len(tasks)):
        results.append(await task)

    res_df = pd.DataFrame(results)
    
    # --- 3. 过滤逻辑 ---
    # 只要最大分数 > 0.2 (即曾经找对过方向)，就保留
    kept_mask = (res_df['min_edits']!=res_df['max_edits'])&\
                (res_df['min_edits']!=-256)&\
                (res_df['avg_edits']!=-256)&\
                (res_df['max_edits']!=-256)
    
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