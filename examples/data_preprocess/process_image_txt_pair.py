import os
import pandas as pd
from pathlib import Path

def generate_dataset_parquet(image_dir, txt_dir, output_path):
    """
    遍历 image_dir 中的图片，寻找 txt_dir 中同名的 .txt 文件。
    将匹配成功的对保存为 Parquet 文件。
    
    Args:
        image_dir (str): 图片文件夹路径
        txt_dir (str): 文本文件夹路径
        output_path (str): 输出 parquet 文件的路径
    """
    
    # 定义支持的图片扩展名 (根据需要添加)
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff'}
    
    # 转换为 Path 对象，方便操作
    img_path_obj = Path(image_dir)
    txt_path_obj = Path(txt_dir)
    
    if not img_path_obj.exists():
        print(f"错误: 图片目录不存在 -> {image_dir}")
        return
    if not txt_path_obj.exists():
        print(f"错误: 文本目录不存在 -> {txt_dir}")
        return

    data_list = []
    match_count = 0
    
    print(f"开始扫描文件夹...\n图片目录: {image_dir}\n文本目录: {txt_dir}")

    # 遍历图片文件夹中的所有文件
    for img_file in img_path_obj.iterdir():
        # 1. 检查是否为文件且后缀在支持列表中
        if img_file.is_file() and img_file.suffix.lower() in image_extensions:
            
            # 获取文件名（不含后缀），例如 "cat.jpg" -> "cat"
            file_stem = img_file.stem
            
            # 构造对应的 txt 文件路径
            expected_txt_file = txt_path_obj / f"{file_stem}.txt"
            
            # 2. 检查同名 txt 是否存在
            if expected_txt_file.exists():
                try:
                    # 读取图片为二进制 bytes
                    with open(img_file, 'rb') as f:
                        img_bytes = f.read()
                    
                    # 读取文本为字符串 utf-8
                    with open(expected_txt_file, 'r', encoding='utf-8') as f:
                        txt_content = f.read().strip()
                    
                    # 添加到列表
                    data_list.append({
                        "image": img_bytes,
                        "text": txt_content
                    })
                    match_count += 1
                    
                except Exception as e:
                    print(f"读取文件出错 ({file_stem}): {e}")
            else:
                # 如果找不到对应的 txt，可以选择打印警告或跳过
                # print(f"未找到对应的文本: {file_stem}.txt")
                pass

    # 3. 生成 Parquet
    if data_list:
        df = pd.DataFrame(data_list)
        
        # 确保列名符合要求
        df = df[['image', 'text']]
        
        # 保存
        try:
            df.to_parquet(output_path, engine='pyarrow', index=False)
            print("-" * 30)
            print(f"处理完成！")
            print(f"共匹配文件对: {match_count}")
            print(f"Parquet已保存至: {output_path}")
            
            # 打印一下数据结构信息供确认
            print("\n文件结构信息:")
            print(df.info())
        except Exception as e:
            print(f"保存 Parquet 失败: {e}")
    else:
        print("未找到任何匹配的图片和文本对，未生成文件。")

# --- 执行部分 ---
if __name__ == "__main__":
    # 配置你的路径
    input_image_folder = "path/to/your/images"  # 修改这里：图片文件夹路径
    input_text_folder = "path/to/your/texts"    # 修改这里：txt文件夹路径
    output_filename = "dataset.parquet"         # 修改这里：输出文件名

    # 运行
    generate_dataset_parquet(input_image_folder, input_text_folder, output_filename)