import re
from typing import Any, Iterable


def _parse_box_from_text(s: str) -> list[float] | None:
    """
    从字符串中解析坐标，期望顺序为 [x1, y1, x2, y2]，允许存在任意分隔符。
    支持浮点与整数，输出为 float 列表。
    """
    nums = re.findall(r"[-+]?\d*\.?\d+", str(s))
    if len(nums) < 4:
        return None
    try:
        vals = [float(nums[0]), float(nums[1]), float(nums[2]), float(nums[3])]
        return vals
    except Exception:
        return None


def _parse_box_from_gt(gt: Any) -> list[float] | None:
    """
    解析 GT 坐标：
    - 若为 list/tuple/ndarray，取前 4 个数值
    - 若为字符串，尝试 JSON 或正则提取 4 个数值
    坐标顺序为 [x1, y1, x2, y2]
    """
    try:
        import numpy as np  # 延迟导入
        if isinstance(gt, np.ndarray):
            gt = gt.tolist()
    except Exception:
        pass
    if isinstance(gt, (list, tuple)) and len(gt) >= 4:
        try:
            return [float(gt[0]), float(gt[1]), float(gt[2]), float(gt[3])]
        except Exception:
            return None
    if isinstance(gt, str):
        # 先尝试 JSON
        try:
            import json
            j = json.loads(gt)
            if isinstance(j, (list, tuple)) and len(j) >= 4:
                return [float(j[0]), float(j[1]), float(j[2]), float(j[3])]
        except Exception:
            pass
        # 后退到正则
        return _parse_box_from_text(gt)
    return None


def _iou_x1y1x2y2(boxA: Iterable[float], boxB: Iterable[float]) -> float:
    """
    IoU 计算，输入坐标为 [x1, y1, x2, y2]
    不更改坐标顺序，仅用于交并比计算。
    """
    ax1, ay1, ax2, ay2 = [float(x) for x in boxA]
    bx1, by1, bx2, by2 = [float(x) for x in boxB]
    xA = max(ax1, bx1)
    yA = max(ay1, by1)
    xB = min(ax2, bx2)
    yB = min(ay2, by2)
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    areaA = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    areaB = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = areaA + areaB - inter
    if denom <= 0:
        return 0.0
    return float(inter / denom)

import math

def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """
    统一接口：
    - 入参与返回值参考 chart-reward.compute_score
    - data_source: 数据来源标识（此处不参与评分逻辑，仅为接口一致性）
    - solution_str: 模型输出字符串，需能解析出 [x1, y1, x2, y2]
    - ground_truth: GT，可为 list/tuple/ndarray 或包含坐标的 JSON/字符串
    - extra_info: 兼容参数，占位
    返回分数范围: [-1.0, 1.0]
    """
    pred_box = _parse_box_from_text(solution_str)
    gt_box = _parse_box_from_gt(ground_truth)
    
    # 1. 格式错误惩罚：给大一点的负反馈，强迫模型学会格式
    if pred_box is None or gt_box is None:
        return -0.2 

    # 假设 box 格式为 [x1, y1, x2, y2]，且已经归一化到 0-1 或 0-1000
    # 为了通用性，这里建议先将坐标归一化到 0-1 之间处理
    # 如果你的坐标是 0-1000，请自行除以 1000.0
    
    # 计算 IoU
    iou = _iou_x1y1x2y2(pred_box, gt_box)
    
    # 2. 计算中心点 (此处坐标在 0-1000 范围)
    pred_cx = (pred_box[0] + pred_box[2]) / 2
    pred_cy = (pred_box[1] + pred_box[3]) / 2
    gt_cx = (gt_box[0] + gt_box[2]) / 2
    gt_cy = (gt_box[1] + gt_box[3]) / 2
    # 3. 计算欧氏距离并归一化到 0-1 之间
    # 除以 1000 是为了把 0-1000 的像素级偏差转为比例级偏差
    dist = math.sqrt(((pred_cx - gt_cx) / 1000.0)**2 + ((pred_cy - gt_cy) / 1000.0)**2)
    # 4. 计算得分
    iou = _iou_x1y1x2y2(pred_box, gt_box)
    # 现在的 dist 在 0 到 1 之间了，0.01 的偏差只会让 dist_score 变成 0.99，而不是 0
    dist_score = 1.0 - min(dist, 1.0) 

    total = 0.5 * dist_score + 0.5 * iou
    return float(2.0 * total - 1.0)


if __name__=='__main__':
    data_path = "20.jsonl"
    import json
    with open('output_debug.jsonl', 'w') as f:    
        with open(data_path, 'r') as f:
            for line in f:
                data = json.loads(line)
                score = compute_score('demo', data['output'], data['gts'])
                data['reward'] = score
                f.write(json.dumps(data, ensure_ascii=False) + '\n')
                