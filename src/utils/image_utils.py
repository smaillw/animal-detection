#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
图像处理工具模块
Image Processing Utilities Module
"""

# pyright配置指令
# pyright: reportMissingImports=false
# pyright: reportExplicitAny=false
# pyright: reportUnknownMemberType=false

import cv2
import numpy as np
import logging
from typing import Tuple, Optional, List

logger = logging.getLogger(__name__)

def resize_image(image: np.ndarray, size: tuple[int, int], 
                 keep_aspect_ratio: bool = True) -> np.ndarray:
    """
    调整图像大小
    
    Args:
        image: 输入图像
        size: 目标大小 (width, height)
        keep_aspect_ratio: 是否保持宽高比
        
    Returns:
        调整大小后的图像
    """
    if keep_aspect_ratio:
        # 计算缩放比例
        h, w = image.shape[:2]
        target_w, target_h = size
        
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        # 调整大小
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # 创建目标大小的画布
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        
        # 计算居中位置
        x_offset = (target_w - new_w) // 2
        y_offset = (target_h - new_h) // 2
        
        # 将图像放到画布上
        canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
        
        return canvas
    else:
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA)

def normalize_image(image: np.ndarray) -> np.ndarray:
    """
    归一化图像
    
    Args:
        image: 输入图像
        
    Returns:
        归一化后的图像
    """
    return image.astype(np.float32) / 255.0

def denormalize_image(image: np.ndarray) -> np.ndarray:
    """
    反归一化图像
    
    Args:
        image: 归一化后的图像
        
    Returns:
        反归一化后的图像
    """
    return (image * 255).astype(np.uint8)

def convert_color_space(image: np.ndarray, conversion: int) -> np.ndarray:
    """
    转换颜色空间
    
    Args:
        image: 输入图像
        conversion: OpenCV颜色转换常量
        
    Returns:
        转换后的图像
    """
    try:
        return cv2.cvtColor(image, conversion)
    except cv2.error as e:
        logger.error(f"颜色空间转换失败: {e}")
        return image

def enhance_image(image: np.ndarray, brightness: float = 1.0, 
                 contrast: float = 1.0, saturation: float = 1.0) -> np.ndarray:
    """
    增强图像
    
    Args:
        image: 输入图像
        brightness: 亮度调整 (0.0-2.0)
        contrast: 对比度调整 (0.0-2.0)
        saturation: 饱和度调整 (0.0-2.0)
        
    Returns:
        增强后的图像
    """
    # 亮度调整 - 修正逻辑错误：使用正确的亮度计算公式
    enhanced = cv2.convertScaleAbs(image, alpha=contrast, beta=(brightness - 1) * 128)
    
    # 饱和度调整
    if saturation != 1.0:
        hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
        enhanced = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    return enhanced

def add_text_to_image(image: np.ndarray, text: str, position: tuple[int, int],
                    font_scale: float = 1.0, color: tuple[int, int, int] = (255, 255, 255),
                    thickness: int = 2, background: bool = True) -> np.ndarray:
    """
    在图像上添加文本
    
    Args:
        image: 输入图像
        text: 文本内容
        position: 文本位置 (x, y)
        font_scale: 字体大小
        color: 文本颜色 (B, G, R)
        thickness: 文本粗细
        background: 是否添加背景
        
    Returns:
        添加文本后的图像
    """
    result_image = image.copy()
    
    # 计算文本大小
    (text_width, text_height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    
    # 如果需要，添加背景
    if background:
        # 修正逻辑错误：正确的背景矩形位置计算
        x1 = position[0]
        y1 = position[1] - text_height
        x2 = position[0] + text_width
        y2 = position[1] + baseline
        
        # 确保坐标在图像范围内
        h, w = image.shape[:2]
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))
        
        cv2.rectangle(
            result_image,
            (x1, y1),
            (x2, y2),
            (0, 0, 0), -1
        )
    
    # 添加文本
    cv2.putText(
        result_image, text, position, cv2.FONT_HERSHEY_SIMPLEX, 
        font_scale, color, thickness
    )
    
    return result_image

def draw_bbox(image: np.ndarray, bbox: list[int], label: str = "", 
             color: tuple[int, int, int] = (0, 255, 0), thickness: int = 2) -> np.ndarray:
    """
    在图像上绘制边界框
    
    Args:
        image: 输入图像
        bbox: 边界框 [x1, y1, x2, y2]
        label: 标签文本
        color: 边界框颜色 (B, G, R)
        thickness: 边界框粗细
        
    Returns:
        绘制边界框后的图像
    """
    result_image = image.copy()
    
    # 绘制边界框
    cv2.rectangle(
        result_image,
        (bbox[0], bbox[1]),
        (bbox[2], bbox[3]),
        color, thickness
    )
    
    # 如果有标签，绘制标签
    if label:
        # 计算文本大小
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        
        # 绘制标签背景
        cv2.rectangle(
            result_image,
            (bbox[0], bbox[1] - text_height - baseline - 5),
            (bbox[0] + text_width, bbox[1]),
            color, -1
        )
        
        # 绘制标签文本
        cv2.putText(
            result_image, label,
            (bbox[0], bbox[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (255, 255, 255), 1
        )
    
    return result_image

def crop_image(image: np.ndarray, bbox: list[int]) -> np.ndarray:
    """
    裁剪图像
    
    Args:
        image: 输入图像
        bbox: 边界框 [x1, y1, x2, y2]
        
    Returns:
        裁剪后的图像
    """
    x1, y1, x2, y2 = bbox
    
    # 确保坐标在图像范围内并修正逻辑错误
    h, w = image.shape[:2]
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))
    
    # 确保裁剪区域有效（x2 > x1, y2 > y1）
    if x2 <= x1 or y2 <= y1:
        logger.warning(f"无效的裁剪区域: [{x1}, {y1}, {x2}, {y2}]，返回原图")
        return image.copy()
    
    return image[y1:y2, x1:x2]


def main():
    """主函数 - 图像工具测试"""
    import argparse
    import sys
    from pathlib import Path
    import cv2
    import numpy as np
    import matplotlib.pyplot as plt
    
    # 添加项目根目录到Python路径
    project_root = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(project_root))
    
    parser = argparse.ArgumentParser(description='图像工具测试')
    parser.add_argument('--image', type=str, help='测试图像路径')
    parser.add_argument('--resize', nargs=2, type=int, metavar=('WIDTH', 'HEIGHT'), help='调整图像大小')
    parser.add_argument('--draw-bbox', nargs=4, type=int, metavar=('X1', 'Y1', 'X2', 'Y2'), help='绘制边界框')
    parser.add_argument('--label', type=str, help='边界框标签')
    parser.add_argument('--save', type=str, help='保存结果图像')
    
    args = parser.parse_args()
    
    if args.image:
        image = cv2.imread(args.image)
        if image is None:
            print(f"错误: 无法读取图像 {args.image}")
            return
        
        result_image = image.copy()
        
        # 调整大小
        if args.resize:
            width, height = args.resize
            result_image = resize_image(result_image, width, height)
            print(f"图像大小已调整为: {width}x{height}")
        
        # 绘制边界框
        if args.draw_bbox:
            bbox = args.draw_bbox
            color = (0, 255, 0)  # 绿色
            thickness = 2
            result_image = draw_bbox(result_image, bbox, args.label or "", color, thickness)
            print(f"绘制边界框: {bbox}, 标签: {args.label}")
        
        # 保存或显示结果
        if args.save:
            cv2.imwrite(args.save, result_image)
            print(f"结果已保存到: {args.save}")
        else:
            # 转换为RGB显示
            result_rgb = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)
            plt.imshow(result_rgb)
            plt.title('图像处理结果')
            plt.axis('off')
            plt.show()
    else:
        print("图像工具已创建")
        print("使用 --image 指定输入图像")
        print("使用 --resize 调整图像大小")
        print("使用 --draw-bbox 绘制边界框")
        print("使用 --label 添加标签")
        print("使用 --save 保存结果图像")


if __name__ == '__main__':
    main()