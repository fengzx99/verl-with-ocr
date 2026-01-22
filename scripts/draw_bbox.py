"""
根据JSON文件中的bbox坐标在图片上绘制框
支持 Qwen3-VL 模型输出的归一化坐标（0-1000）自动转换
"""

import argparse
import json
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

# 不同类别对应的颜色
CATEGORY_COLORS = {
    'Caption': '#FF6B6B',      # 红色
    'Footnote': '#4ECDC4',     # 青色
    'Formula': '#45B7D1',      # 蓝色
    'List-item': '#96CEB4',    # 绿色
    'Page-footer': '#FFEAA7',  # 黄色
    'Page-header': '#DDA0DD',  # 紫色
    'Picture': '#FF8C00',      # 橙色
    'Section-header': '#98D8C8', # 薄荷绿
    'Table': '#F7DC6F',        # 金色
    'Text': '#85C1E9',         # 天蓝色
    'Title': '#E74C3C',        # 深红色
}


def convert_bbox_to_pixels(bbox, img_width, img_height, base_size=1000):
    """
    将归一化坐标（0-1000）转换为实际像素坐标
    
    参考: qwen3-vl-2d.py 中的转换逻辑
    公式: abs_x = int(x / 1000 * width)
    
    Args:
        bbox: [x1, y1, x2, y2] 归一化坐标
        img_width: 图片宽度
        img_height: 图片高度
        base_size: 归一化基准尺寸（默认1000）
    
    Returns:
        转换后的像素坐标 (x1, y1, x2, y2)
    """
    x1, y1, x2, y2 = bbox
    
    abs_x1 = int(x1 / base_size * img_width)
    abs_y1 = int(y1 / base_size * img_height)
    abs_x2 = int(x2 / base_size * img_width)
    abs_y2 = int(y2 / base_size * img_height)
    
    # 确保坐标顺序正确
    if abs_x1 > abs_x2:
        abs_x1, abs_x2 = abs_x2, abs_x1
    if abs_y1 > abs_y2:
        abs_y1, abs_y2 = abs_y2, abs_y1
    
    return abs_x1, abs_y1, abs_x2, abs_y2


def _load_image_from_any(image: Any) -> Image.Image:
    """
    支持从路径、字节结构或PIL.Image加载图片：
    - 字符串：文件路径
    - dict/list/numpy.ndarray：取首元素，若包含 {'bytes': ...} 则从字节解码
    - PIL.Image：直接使用
    """
    if isinstance(image, Image.Image):
        return image
    if isinstance(image, str):
        return Image.open(image)
    try:
        import numpy as np  # 延迟导入，避免不必要依赖
        if isinstance(image, np.ndarray) and image.size > 0:
            image0 = image[0]
        elif isinstance(image, list) and image:
            image0 = image[0]
        elif isinstance(image, dict):
            image0 = image
        else:
            image0 = None
        if isinstance(image0, dict) and "bytes" in image0:
            return Image.open(BytesIO(image0["bytes"]))
    except Exception:
        pass
    raise ValueError("无法识别的图片输入格式")


def _to_elements_from_bbox(bbox_json_or_obj: Any) -> list[dict]:
    """
    将传入的 bbox（可能是 JSON 字符串、list、dict）统一转换为元素列表：
    - [x1,y1,x2,y2] => [{'bbox': [...] }]
    - {'bbox':[...], 'category': '...'} => [{'bbox': [...], 'category': '...'}]
    - JSON 字符串 => 递归解析上述两种情况
    - [{'bbox': [...], 'category': '...'}, ...] => 原样返回
    """
    def _parse(x):
        if isinstance(x, str):
            try:
                x = json.loads(x)
            except Exception as err:
                raise ValueError("bbox 为字符串但不是合法 JSON") from err
        return x

    x = _parse(bbox_json_or_obj)
    try:
        import numpy as np
        if isinstance(x, np.ndarray):
            x = x.tolist()
    except Exception:
        pass
    if isinstance(x, (list, tuple)):
        # 单个框或元素列表
        if len(x) == 4 and all(isinstance(v, (int, float)) for v in x):
            return [{"bbox": list(x)}]
        elif x and isinstance(x[0], dict) and "bbox" in x[0]:
            return x
    if isinstance(x, dict) and "bbox" in x:
        return [x]
    raise ValueError("无法从输入中解析 bbox")


def draw_boxes_on_image_bytes(
    image_any: Any,
    bbox_json_or_obj: Any,
    line_width: int = 2,
    show_label: bool = False,
    normalize: bool = True,
) -> Image.Image:
    """
    在字节图片上绘制单个或多个 bbox（支持 0-1000 归一化或像素坐标）
    返回绘制后的 PIL.Image
    """
    img = _load_image_from_any(image_any)
    img_width, img_height = img.size
    draw = ImageDraw.Draw(img)

    elements = _to_elements_from_bbox(bbox_json_or_obj)

    # 自动检测是否需要坐标转换（与原逻辑保持一致）
    need_convert = False
    if normalize:
        max_coord = 0
        for e in elements:
            b = e.get("bbox", [])
            if b and len(b) == 4:
                max_coord = max(max_coord, *b)
        need_convert = max_coord <= 1000 and max(img_width, img_height) > 1000

    # 字体（与原逻辑一致）
    try:
        font = ImageFont.truetype("NotoSansCJK-Regular.ttc", 14)
    except Exception:
        try:
            font = ImageFont.truetype("arial.ttf", 14)
        except Exception:
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
            except Exception:
                font = ImageFont.load_default()

    for i, element in enumerate(elements):
        bbox = element.get("bbox")
        category = element.get("category", "Unknown")
        if not bbox or len(bbox) != 4:
            continue
        if need_convert:
            x1, y1, x2, y2 = convert_bbox_to_pixels(bbox, img_width, img_height)
        else:
            x1, y1, x2, y2 = bbox

        # 顺序与边界修正
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1
        x1 = max(0, min(img_width, x1))
        x2 = max(0, min(img_width, x2))
        y1 = max(0, min(img_height, y1))
        y2 = max(0, min(img_height, y2))

        # 绘制框
        color = CATEGORY_COLORS.get(category, '#FF6B6B')
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)

        if show_label:
            label = category
            label_bbox = draw.textbbox((0, 0), label, font=font)
            lw = label_bbox[2] - label_bbox[0]
            lh = label_bbox[3] - label_bbox[1]
            label_x = x1
            label_y = y1 - lh - 4 if y1 > lh + 4 else y1
            draw.rectangle([label_x, label_y, label_x + lw + 4, label_y + lh + 4], fill=color)
            draw.text((label_x + 2, label_y + 2), label, fill='white', font=font)

    return img


def draw_boxes_on_image(
    image_path: str, 
    json_path: str,
    output_path: str = None,
    line_width: int = 2,
    show_label: bool = True,
    normalize: bool = True
) -> str:
    """
    在图片上绘制bbox框
    
    Args:
        image_path: 原图片路径
        json_path: JSON文件路径，包含bbox和category信息
        output_path: 输出图片路径，默认为原图名_boxed.png
        line_width: 框线宽度
        show_label: 是否显示类别标签
        normalize: 是否需要转换归一化坐标（默认True，适用于Qwen3-VL输出）
        
    Returns:
        保存的图片路径
    """
    # 读取JSON文件
    with open(json_path, encoding='utf-8') as f:
        elements = json.load(f)
    
    # 打开图片
    img = Image.open(image_path)
    img_width, img_height = img.size
    draw = ImageDraw.Draw(img)
    
    print(f"📐 图片尺寸: {img_width}x{img_height}")
    print(f"📝 共 {len(elements)} 个元素")
    
    # 自动检测是否需要坐标转换
    if normalize:
        max_coord = 0
        for element in elements:
            bbox = element.get("bbox", [])
            if bbox and len(bbox) == 4:
                max_coord = max(max_coord, *bbox)
        
        # 如果最大坐标值 <= 1000 且图片尺寸 > 1000，则需要转换
        need_convert = max_coord <= 1000 and max(img_width, img_height) > 1000
        if need_convert:
            print("🔄 检测到归一化坐标 (0-1000)，将自动转换为像素坐标")
        else:
            print("📍 使用原始坐标（已是像素坐标）")
    else:
        need_convert = False

    
    # 尝试加载字体
    try:
        font = ImageFont.truetype("NotoSansCJK-Regular.ttc", 14)
    except Exception:
        try:
            font = ImageFont.truetype("arial.ttf", 14)
        except Exception:
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
            except Exception:
                font = ImageFont.load_default()
    
    # 绘制每个元素的框
    for i, element in enumerate(elements):
        bbox = element.get("bbox")
        category = element.get("category", "Unknown")
        
        if not bbox or len(bbox) != 4:
            print(f"⚠️  元素 {i} 缺少有效的bbox，跳过")
            continue
        
        # 坐标转换
        # x1, y1, x2, y2 = convert_bbox_to_pixels(bbox, img_width, img_height)
        if need_convert:
            x1, y1, x2, y2 = convert_bbox_to_pixels(bbox, img_width, img_height)
        else:
            x1, y1, x2, y2 = bbox
        
        # 获取类别对应的颜色
        color = CATEGORY_COLORS.get(category, '#808080')
        
        # 绘制矩形框
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)
        
        # 绘制类别标签
        if show_label:
            label = category
            label_bbox = draw.textbbox((0, 0), label, font=font)
            label_width = label_bbox[2] - label_bbox[0]
            label_height = label_bbox[3] - label_bbox[1]
            
            # 标签位置（框上方）
            label_x = x1
            label_y = y1 - label_height - 4 if y1 > label_height + 4 else y1
            
            # 标签背景
            draw.rectangle(
                [label_x, label_y, label_x + label_width + 4, label_y + label_height + 4],
                fill=color
            )
            
            # 标签文字
            draw.text((label_x + 2, label_y + 2), label, fill='white', font=font)
    
    # 生成输出路径
    if output_path is None:
        input_path = Path(image_path)
        output_path = str(input_path.with_stem(input_path.stem + "_boxed").with_suffix(".png"))
    
    # 保存图片
    img.save(output_path)
    
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="根据JSON文件中的bbox坐标在图片上绘制框（支持Qwen3-VL归一化坐标自动转换）",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("image_path", help="图片文件路径")
    parser.add_argument("--json", "-j", help="JSON文件路径（默认与图片同名.json）")
    parser.add_argument("--output", "-o", help="输出图片路径（默认为原图名_boxed.png）")
    parser.add_argument("--line-width", type=int, default=2, help="框线宽度 (默认: 2)")
    parser.add_argument("--no-label", action="store_true", help="不显示类别标签")
    parser.add_argument("--no-normalize", action="store_true", help="禁用归一化坐标自动转换")
    
    args = parser.parse_args()
    
    # 确定JSON文件路径
    if args.json:
        json_path = args.json
    else:
        json_path = str(Path(args.image_path).with_suffix(".json"))
    
    print("=" * 50)
    print("📦 Bbox绘制工具 (支持Qwen3-VL坐标转换)")
    print("=" * 50)
    print(f"🖼️  图片: {args.image_path}")
    print(f"📄 JSON: {json_path}")
    print("-" * 50)
    
    try:
        output_path = draw_boxes_on_image(
            args.image_path,
            json_path,
            args.output,
            line_width=args.line_width,
            show_label=not args.no_label,
            normalize=not args.no_normalize
        )
        print("-" * 50)
        print(f"✅ 标注图片已保存到: {output_path}")
    except FileNotFoundError as e:
        print(f"❌ 文件未找到: {e}")
    except json.JSONDecodeError as e:
        print(f"❌ JSON解析错误: {e}")
    except Exception as e:
        print(f"❌ 错误: {e}")


if __name__ == "__main__":
    main()
