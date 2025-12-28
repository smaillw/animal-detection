#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLO数据增强脚本
对图像进行数据增强时，同步变换对应的标签文件
确保图像变形时标签框也正确变换
"""

import os
import cv2
import numpy as np
from pathlib import Path
import json
import yaml
from tqdm import tqdm
import shutil
import random
import math

class YOLODataAugmentor:
    def __init__(self, input_dir="model_train2/yolo_labels", output_dir="model_train2/augmented_dataset"):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # 支持的图像格式
        self.supported_formats = {'.jpg', '.jpeg', '.png', '.bmp'}
        
        # 增强参数
        self.augment_factor = 3  # 每张原图生成3张增强图
        
        # 变换参数范围
        self.rotation_range = (-15, 15)  # 旋转角度范围
        self.scale_range = (0.8, 1.2)    # 缩放范围
        self.translation_range = (-0.1, 0.1)  # 平移范围
        self.shear_range = (-0.1, 0.1)   # 剪切范围
    
    def read_yolo_label(self, label_path):
        """读取YOLO格式的标签文件"""
        annotations = []
        if label_path.exists():
            with open(label_path, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_id = int(parts[0])
                        bbox = [float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])]
                        annotations.append({'class_id': class_id, 'bbox': bbox})
        return annotations
    
    def write_yolo_label(self, annotations, label_path):
        """写入YOLO格式的标签文件"""
        with open(label_path, 'w', encoding='utf-8') as f:
            for ann in annotations:
                bbox = ann['bbox']
                line = f"{ann['class_id']} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n"
                f.write(line)
    
    def yolo_to_absolute(self, bbox, img_width, img_height):
        """将YOLO格式转换为绝对坐标"""
        x_center, y_center, width, height = bbox
        
        x_center_abs = x_center * img_width
        y_center_abs = y_center * img_height
        width_abs = width * img_width
        height_abs = height * img_height
        
        x1 = x_center_abs - width_abs / 2
        y1 = y_center_abs - height_abs / 2
        x2 = x_center_abs + width_abs / 2
        y2 = y_center_abs + height_abs / 2
        
        return [x1, y1, x2, y2]
    
    def absolute_to_yolo(self, bbox, img_width, img_height):
        """将绝对坐标转换为YOLO格式"""
        x1, y1, x2, y2 = bbox
        
        width = x2 - x1
        height = y2 - y1
        x_center = (x1 + x2) / 2
        y_center = (y1 + y2) / 2
        
        x_center_rel = x_center / img_width
        y_center_rel = y_center / img_height
        width_rel = width / img_width
        height_rel = height / img_height
        
        return [x_center_rel, y_center_rel, width_rel, height_rel]
    
    def apply_affine_transform(self, image, annotations, transform_matrix, img_width, img_height):
        """应用仿射变换到图像和标签"""
        # 变换图像
        transformed_image = cv2.warpAffine(image, transform_matrix, (img_width, img_height))
        
        # 变换标签
        transformed_annotations = []
        
        for ann in annotations:
            # 将YOLO格式转换为绝对坐标
            bbox_abs = self.yolo_to_absolute(ann['bbox'], img_width, img_height)
            
            # 创建边界框的四个角点
            corners = np.array([
                [bbox_abs[0], bbox_abs[1], 1],  # 左上角
                [bbox_abs[2], bbox_abs[1], 1],  # 右上角
                [bbox_abs[2], bbox_abs[3], 1],  # 右下角
                [bbox_abs[0], bbox_abs[3], 1]   # 左下角
            ])
            
            # 应用变换
            transformed_corners = np.dot(corners, transform_matrix.T)
            
            # 计算变换后的边界框
            x1 = max(0, min(transformed_corners[:, 0]))
            y1 = max(0, min(transformed_corners[:, 1]))
            x2 = min(img_width, max(transformed_corners[:, 0]))
            y2 = min(img_height, max(transformed_corners[:, 1]))
            
            # 检查边界框是否有效
            if x2 > x1 and y2 > y1 and (x2 - x1) > 5 and (y2 - y1) > 5:
                # 转换回YOLO格式
                bbox_yolo = self.absolute_to_yolo([x1, y1, x2, y2], img_width, img_height)
                transformed_annotations.append({
                    'class_id': ann['class_id'],
                    'bbox': bbox_yolo
                })
        
        return transformed_image, transformed_annotations
    
    def random_rotation(self, image, annotations):
        """随机旋转"""
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        
        angle = random.uniform(*self.rotation_range)
        scale = random.uniform(*self.scale_range)
        
        # 计算旋转矩阵
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, scale)
        
        return self.apply_affine_transform(image, annotations, rotation_matrix, w, h)
    
    def random_translation(self, image, annotations):
        """随机平移"""
        h, w = image.shape[:2]
        
        tx = random.uniform(*self.translation_range) * w
        ty = random.uniform(*self.translation_range) * h
        
        # 计算平移矩阵
        translation_matrix = np.float32([[1, 0, tx], [0, 1, ty]])
        
        return self.apply_affine_transform(image, annotations, translation_matrix, w, h)
    
    def random_shear(self, image, annotations):
        """随机剪切"""
        h, w = image.shape[:2]
        
        shear_x = random.uniform(*self.shear_range)
        shear_y = random.uniform(*self.shear_range)
        
        # 计算剪切矩阵
        shear_matrix = np.float32([[1, shear_x, 0], [shear_y, 1, 0]])
        
        return self.apply_affine_transform(image, annotations, shear_matrix, w, h)
    
    def horizontal_flip(self, image, annotations):
        """水平翻转"""
        h, w = image.shape[:2]
        
        # 翻转图像
        flipped_image = cv2.flip(image, 1)
        
        # 翻转标签
        flipped_annotations = []
        for ann in annotations:
            bbox = ann['bbox']
            # 水平翻转：x_center = 1 - x_center
            flipped_bbox = [1.0 - bbox[0], bbox[1], bbox[2], bbox[3]]
            flipped_annotations.append({
                'class_id': ann['class_id'],
                'bbox': flipped_bbox
            })
        
        return flipped_image, flipped_annotations
    
    def vertical_flip(self, image, annotations):
        """垂直翻转"""
        h, w = image.shape[:2]
        
        # 翻转图像
        flipped_image = cv2.flip(image, 0)
        
        # 翻转标签
        flipped_annotations = []
        for ann in annotations:
            bbox = ann['bbox']
            # 垂直翻转：y_center = 1 - y_center
            flipped_bbox = [bbox[0], 1.0 - bbox[1], bbox[2], bbox[3]]
            flipped_annotations.append({
                'class_id': ann['class_id'],
                'bbox': flipped_bbox
            })
        
        return flipped_image, flipped_annotations
    
    def brightness_contrast_adjust(self, image, annotations):
        """亮度对比度调整（不改变标签）"""
        alpha = random.uniform(0.8, 1.2)  # 对比度
        beta = random.randint(-30, 30)    # 亮度
        
        adjusted_image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
        
        return adjusted_image, annotations  # 标签不变
    
    def gaussian_blur(self, image, annotations):
        """高斯模糊（不改变标签）"""
        kernel_size = random.choice([3, 5])
        blurred_image = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        
        return blurred_image, annotations  # 标签不变
    
    def augment_single_image(self, image_path, label_path, output_images_dir, output_labels_dir, augment_count):
        """增强单张图像及其标签"""
        try:
            # 读取图像
            image = cv2.imread(str(image_path))
            if image is None:
                return 0
            
            # 读取标签
            annotations = self.read_yolo_label(label_path)
            
            if not annotations:
                return 0
            
            # 保存原始图像和标签
            original_image_path = output_images_dir / image_path.name
            original_label_path = output_labels_dir / (image_path.stem + ".txt")
            
            cv2.imwrite(str(original_image_path), image)
            self.write_yolo_label(annotations, original_label_path)
            
            augmented_count = 0
            
            # 增强方法列表
            augmentation_methods = [
                self.random_rotation,
                self.random_translation,
                self.random_shear,
                self.horizontal_flip,
                self.vertical_flip,
                self.brightness_contrast_adjust,
                self.gaussian_blur
            ]
            
            # 生成增强图像
            for i in range(augment_count):
                method = random.choice(augmentation_methods)
                
                try:
                    augmented_image, augmented_annotations = method(image.copy(), annotations.copy())
                    
                    if augmented_annotations:  # 确保增强后还有有效的标签
                        # 保存增强图像
                        aug_image_name = f"{image_path.stem}_aug{i+1:02d}{image_path.suffix}"
                        aug_image_path = output_images_dir / aug_image_name
                        cv2.imwrite(str(aug_image_path), augmented_image)
                        
                        # 保存增强标签
                        aug_label_name = f"{image_path.stem}_aug{i+1:02d}.txt"
                        aug_label_path = output_labels_dir / aug_label_name
                        self.write_yolo_label(augmented_annotations, aug_label_path)
                        
                        augmented_count += 1
                        
                except Exception as e:
                    print(f"增强失败 {image_path} 方法 {method.__name__}: {e}")
                    continue
            
            return augmented_count + 1  # +1 包括原始图像
            
        except Exception as e:
            print(f"处理失败 {image_path}: {e}")
            return 0
    
    def augment_dataset(self):
        """增强整个数据集"""
        print("开始数据增强...")
        print(f"输入目录: {self.input_dir}")
        print(f"输出目录: {self.output_dir}")
        
        # 检查输入目录是否存在
        if not self.input_dir.exists():
            print(f"错误: 输入目录 {self.input_dir} 不存在")
            return 0
        
        # 创建输出目录结构
        output_images_dir = self.output_dir / 'images' / 'train'
        output_labels_dir = self.output_dir / 'labels' / 'train'
        output_images_dir.mkdir(parents=True, exist_ok=True)
        output_labels_dir.mkdir(parents=True, exist_ok=True)
        
        # 获取所有图像文件
        input_images_dir = self.input_dir / 'images' / 'train'
        input_labels_dir = self.input_dir / 'labels' / 'train'
        
        if not input_images_dir.exists() or not input_labels_dir.exists():
            print("错误: 输入目录结构不正确")
            return 0
        
        image_files = []
        for ext in self.supported_formats:
            image_files.extend(input_images_dir.glob(f"*{ext}"))
        
        if not image_files:
            print("警告: 没有找到图像文件")
            return 0
        
        total_original = 0
        total_augmented = 0
        
        # 处理每个图像文件
        for image_path in tqdm(image_files, desc="数据增强"):
            label_path = input_labels_dir / (image_path.stem + ".txt")
            
            if label_path.exists():
                count = self.augment_single_image(
                    image_path, label_path, 
                    output_images_dir, output_labels_dir,
                    self.augment_factor
                )
                
                if count > 0:
                    total_original += 1
                    total_augmented += count
        
        # 生成数据集配置文件
        self.generate_dataset_yaml()
        
        # 生成统计报告
        self._generate_statistics_report(total_original, total_augmented)
        
        return total_augmented
    
    def generate_dataset_yaml(self):
        """生成数据集配置文件"""
        # 读取原始数据集的类别信息
        original_yaml = self.input_dir / 'dataset.yaml'
        
        if original_yaml.exists():
            with open(original_yaml, 'r', encoding='utf-8') as f:
                original_config = yaml.safe_load(f)
            
            # 创建增强数据集的配置
            dataset_config = {
                'path': str(self.output_dir.absolute()),
                'train': 'images/train',
                'val': 'images/val',
                'test': 'images/test',
                'nc': original_config.get('nc', 0),
                'names': original_config.get('names', {})
            }
            
            yaml_path = self.output_dir / 'dataset.yaml'
            with open(yaml_path, 'w', encoding='utf-8') as f:
                yaml.dump(dataset_config, f, default_flow_style=False, allow_unicode=True)
            
            return yaml_path
        
        return None
    
    def _generate_statistics_report(self, total_original, total_augmented):
        """生成统计报告"""
        print("\n" + "="*60)
        print("数据增强完成!")
        print("详细统计:")
        print(f"  原始图像数量: {total_original}")
        print(f"  增强后图像数量: {total_augmented}")
        print(f"  增强倍数: {total_augmented / total_original:.1f}x")
        print(f"  数据位置: {self.output_dir}")
        
        # 保存统计信息
        stats_data = {
            'original_images': total_original,
            'augmented_images': total_augmented,
            'augmentation_factor': total_augmented / total_original
        }
        
        stats_file = self.output_dir / 'augmentation_stats.json'
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats_data, f, ensure_ascii=False, indent=2)
        
        print(f"统计信息已保存到: {stats_file}")

def main():
    """主函数"""
    # 创建数据增强器
    augmentor = YOLODataAugmentor()
    
    # 执行数据增强
    total_augmented = augmentor.augment_dataset()
    
    print(f"\n[完成] 数据增强完成!")
    print(f"增强后图像总数: {total_augmented}")
    print("[下一步] 可以使用增强后的数据集进行模型训练")

if __name__ == "__main__":
    main()