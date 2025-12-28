#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据预处理脚本
对爬取的图像进行质量检查、清洗和增强
"""

import os
import cv2
import numpy as np
from pathlib import Path
import shutil
from tqdm import tqdm
from PIL import Image
import random
import json
import yaml

class DataPreprocessor:
    def __init__(self, input_dir="model_train/crawled_data", output_dir="preprocessed_dataset"):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # 支持的图像格式
        self.supported_formats = {'.jpg', '.jpeg', '.png'}
        
        # 图像质量参数
        self.min_size = (100, 100)
        self.max_size = (2000, 2000)
        self.min_file_size = 10 * 1024
        
        # 数据集划分比例（用于分类模型）
        self.split_ratios = {'train': 0.7, 'val': 0.2, 'test': 0.1}
    
    def check_image_quality(self, image_path):
        """检查图像质量"""
        try:
            # 检查文件大小
            file_size = os.path.getsize(image_path)
            if file_size < self.min_file_size:
                return False, "文件太小"
            
            # 读取图像
            img = cv2.imread(str(image_path))
            if img is None:
                return False, "无法读取图像"
            
            # 检查图像尺寸
            h, w = img.shape[:2]
            if w < self.min_size[0] or h < self.min_size[1]:
                return False, f"尺寸过小: {w}x{h}"
            if w > self.max_size[0] or h > self.max_size[1]:
                return False, f"尺寸过大: {w}x{h}"
            
            # 检查图像是否损坏
            try:
                with Image.open(image_path) as img_pil:
                    img_pil.verify()
            except Exception:
                return False, "图像文件损坏"
            
            # 检查图像是否过于模糊
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            fm = cv2.Laplacian(gray, cv2.CV_64F).var()
            if fm < 100:
                return False, f"图像模糊: {fm:.2f}"
            
            return True, "质量良好"
            
        except Exception as e:
            return False, f"检查失败: {str(e)}"
    
    def resize_image(self, image, target_size=(224, 224)):
        """调整图像尺寸"""
        return cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
    
    def augment_image(self, image):
        """数据增强（5个版本）"""
        augmented_images = []
        
        # 原始图像
        augmented_images.append(image)
        
        h, w = image.shape[:2]
        
        # 1. 水平翻转
        flipped = cv2.flip(image, 1)
        augmented_images.append(flipped)
        
        # 2. 亮度调整
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        v_brighter = np.clip(v * 1.2, 0, 255).astype(np.uint8)
        hsv_brighter = cv2.merge([h, s, v_brighter])
        brighter = cv2.cvtColor(hsv_brighter, cv2.COLOR_HSV2BGR)
        augmented_images.append(brighter)
        
        # 3. 对比度调整
        contrasted = cv2.convertScaleAbs(image, alpha=1.2, beta=0)
        augmented_images.append(contrasted)
        
        # 4. 高斯模糊
        blurred = cv2.GaussianBlur(image, (3, 3), 0)
        augmented_images.append(blurred)
        
        return augmented_images
    
    def preprocess_single_image(self, image_path, output_dir, augment=True):
        """预处理单张图像"""
        try:
            # 检查图像质量
            is_valid, message = self.check_image_quality(image_path)
            if not is_valid:
                print(f"  跳过质量不合格图像: {image_path.name} - {message}")
                return 0
            
            # 读取图像
            img = cv2.imread(str(image_path))
            if img is None:
                print(f"  无法读取图像: {image_path.name}")
                return 0
            
            # 调整尺寸
            img_resized = self.resize_image(img)
            
            count = 0
            
            # 数据增强
            if augment:
                augmented_images = self.augment_image(img_resized)
                # 保存所有增强版本（包括原始图像）
                for i, aug_img in enumerate(augmented_images):
                    if i == 0:
                        aug_name = f"{image_path.stem}_original{image_path.suffix}"
                    else:
                        aug_name = f"{image_path.stem}_aug{i}{image_path.suffix}"
                    aug_path = output_dir / aug_name
                    cv2.imwrite(str(aug_path), aug_img)
                    count += 1
            else:
                # 如果不增强，只保存原始图像
                output_path = output_dir / image_path.name
                cv2.imwrite(str(output_path), img_resized)
                count = 1
            
            return count
            
        except Exception as e:
            print(f"  处理图像失败 {image_path.name}: {e}")
            return 0
    

    
    def preprocess_dataset(self, augment=True):
        """预处理整个数据集"""
        print("开始数据预处理...")
        
        total_processed = 0
        quality_stats = {}
        
        # 为每个行为类别创建输出文件夹
        behavior_dirs = []
        for behavior_dir in self.input_dir.iterdir():
            if behavior_dir.is_dir():
                behavior_dirs.append(behavior_dir)
        
        if not behavior_dirs:
            print("警告: 输入目录中没有行为类别文件夹")
            return 0
        
        print(f"检测到以下行为类别: {[d.name for d in behavior_dirs]}")
        
        # 使用进度条显示整体处理进度
        for behavior_dir in tqdm(behavior_dirs, desc="处理行为类别"):
            behavior_name = behavior_dir.name
            output_behavior_dir = self.output_dir / behavior_name
            output_behavior_dir.mkdir(exist_ok=True)
            
            # 获取所有图像文件
            image_files = []
            for ext in self.supported_formats:
                image_files.extend(behavior_dir.glob(f"*{ext}"))
            
            if not image_files:
                print(f"\n  警告: {behavior_name} 文件夹中没有图像文件")
                continue
            
            behavior_processed = 0
            
            # 处理每个图像文件（使用子进度条）
            for image_path in tqdm(image_files, desc=f"处理 {behavior_name}", leave=False):
                count = self.preprocess_single_image(image_path, output_behavior_dir, augment)
                behavior_processed += count
            
            total_processed += behavior_processed
            quality_stats[behavior_name] = {
                '原始数量': len(image_files),
                '处理后数量': behavior_processed
            }
            
            print(f"\n  ✓ {behavior_name}: {len(image_files)} → {behavior_processed} 张图像")
        
        # 输出质量报告
        print("\n=== 数据预处理完成 ===")
        print("质量统计:")
        for behavior, stats in quality_stats.items():
            print(f"  {behavior}: {stats['原始数量']} → {stats['处理后数量']} 张")
        print(f"总计处理: {total_processed} 张图像")
        
        return total_processed
    
    # 移除了数据集划分功能，只保留基本的数据预处理

def main():
    """主函数"""
    preprocessor = DataPreprocessor()
    
    # 预处理数据（启用数据增强）
    total_processed = preprocessor.preprocess_dataset(augment=True)
    
    print(f"\n[完成] 数据预处理完成!")
    print(f"处理图像数: {total_processed}")
    print("[下一步] 运行模型训练脚本")

if __name__ == "__main__":
    main()