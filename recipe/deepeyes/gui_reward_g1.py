import re
import ast

def parse_json(json_output):
    """解析 Markdown 代码块中的 JSON 内容"""
    lines = json_output.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == "```json":
            json_output = "\n".join(lines[i+1:])
            json_output = json_output.split("```")[0]
            break
    return json_output

def extract_bbox(text):
    """提取 [x1, y1, x2, y2] 坐标"""
    try:
        clean_text = parse_json(text)
        # 尝试解析为 Python 对象，匹配代码中的 ast.literal_eval 逻辑
        data = ast.literal_eval(clean_text)
        if isinstance(data, list) and len(data) > 0 and 'bbox_2d' in data[0]:
            return data[0]['bbox_2d']
    except:
        # 兜底：匹配类似 [100, 200, 300, 400] 的格式
        match = re.search(r'\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]', text)
        if match:
            return [float(match.group(i)) for i in range(1, 5)]
    return None

def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """
    针对 0-1000 相对坐标优化的评分函数
    """
    # 1. 提取坐标
    pred_box = extract_bbox(solution_str)
    # 处理 GT（假设 GT 已经是 [x1, y1, x2, y2] 列表）
    gt_box = ground_truth if isinstance(ground_truth, (list, tuple)) else extract_bbox(ground_truth)
    
    if not pred_box or not gt_box or len(pred_box) != 4 or len(gt_box) != 4:
        return {
            "score": 0.0,
            "iou_val": 0.0,
            "hit_val": 0.0,
            "box_acc": 0.0,
        }

    # 2. IoU Reward (权重 0.25)
    # 原代码中使用 +1/-1 处理像素边界，在 0-1000 离散坐标系下建议保留以保持一致
    def iou(box1, box2):
        inter_x1 = max(box1[0], box2[0])
        inter_y1 = max(box1[1], box2[1])
        inter_x2 = min(box1[2]-1, box2[2]-1)
        inter_y2 = min(box1[3]-1, box2[3]-1)
        if inter_x1 < inter_x2 and inter_y1 < inter_y2:
            inter = (inter_x2-inter_x1+1)*(inter_y2-inter_y1+1)
        else:
            inter = 0
        union = (box1[2]-box1[0])*(box1[3]-box1[1]) + (box2[2]-box2[0])*(box2[3]-box2[1]) - inter
        return float(inter)/union if union > 0 else 0.0

    iou_val = iou(pred_box, gt_box)

    # 3. Hit Reward (权重 1.0)
    def is_point_inside_bbox(x, y, bbox):
        return bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]

    center_x = (pred_box[0] + pred_box[2]) / 2.0
    center_y = (pred_box[1] + pred_box[3]) / 2.0
    hit_val = 1.0 if is_point_inside_bbox(center_x, center_y, gt_box) else 0.0

    # 4. Box Alignment Reward (权重 0.125)
    # 注意：此处分母固定为 1000，因为 pred/gt 均已缩放至 0-1000
    norm_factor = 1000.0
    x1_acc = 1 - abs(gt_box[0] - pred_box[0]) / norm_factor
    y1_acc = 1 - abs(gt_box[1] - pred_box[1]) / norm_factor
    x2_acc = 1 - abs(gt_box[2] - pred_box[2]) / norm_factor
    y2_acc = 1 - abs(gt_box[3] - pred_box[3]) / norm_factor
    
    # 使用调和平均数，防止单个坐标点严重偏移
    # 限制最小值防止除零
    coords_acc = [max(1e-6, a) for a in [x1_acc, y1_acc, x2_acc, y2_acc]]
    box_acc = 4 / sum(1.0 / a for a in coords_acc)

    # 5. 按照原代码逻辑加权求和
    # Total = 0.25 * IoU + 1.0 * Hit + 0.125 * BoxAcc
    total_score = (0.25 * iou_val) + (1.0 * hit_val) + (0.125 * box_acc)
    
    return {
        "score": float(total_score),
        "iou_val": float(iou_val),
        "hit_val": float(hit_val),
        "box_acc": float(box_acc),
    }
