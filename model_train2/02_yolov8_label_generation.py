#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLOv8目标检测和标签生成脚本
使用YOLOv8对crawled_data中的图像进行检测，生成YOLO格式的标签数据
每个文件夹对应一个类别
"""

import os
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import json
import yaml
from tqdm import tqdm
import shutil

class YOLOv8LabelGenerator:
    def __init__(self, input_dir="model_train2/crawled_data", output_dir="yolo_labels"):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # 加载YOLOv8模型
        print("正在加载YOLOv8模型...")
        self.model = YOLO("model_train2/yolov8n.pt")  # 使用预训练的YOLOv8n模型
        
        # 支持的图像格式
        self.supported_formats = {'.jpg', '.jpeg', '.png', '.bmp'}
        
        # 动物类别列表（根据文件夹名称）
        self.animal_classes = []
        
        # 检测参数 - 置信度设置为0.5
        self.conf_threshold = 0.5
        self.iou_threshold = 0.45
    
    def get_animal_classes(self):
        """获取所有动物类别（文件夹名称）"""
        if not self.animal_classes:
            for item in self.input_dir.iterdir():
                if item.is_dir():
                    self.animal_classes.append(item.name)
        return sorted(self.animal_classes)
    
    def detect_objects(self, image_path):
        """使用YOLOv8检测图像中的目标"""
        try:
            # 运行YOLOv8检测
            results = self.model.predict(
                source=str(image_path),
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                verbose=False
            )
            
            if not results or len(results) == 0:
                return []
            
            # 获取检测结果
            result = results[0]
            detections = []
            
            if result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().numpy()  # 边界框坐标 [x1, y1, x2, y2]
                confidences = result.boxes.conf.cpu().numpy()  # 置信度
                class_ids = result.boxes.cls.cpu().numpy().astype(int)  # 类别ID
                
                for i in range(len(boxes)):
                    detection = {
                        'class_id': int(class_ids[i]),
                        'confidence': float(confidences[i]),
                        'bbox': boxes[i].tolist(),  # [x1, y1, x2, y2]
                        'bbox_yolo': self._convert_to_yolo_format(boxes[i], result.orig_shape)
                    }
                    detections.append(detection)
            
            return detections
            
        except Exception as e:
            print(f"检测失败 {image_path}: {e}")
            return []
    
    def _convert_to_yolo_format(self, bbox, image_shape):
        """将边界框转换为YOLO格式 (x_center, y_center, width, height)"""
        x1, y1, x2, y2 = bbox
        img_h, img_w = image_shape
        
        # 转换为相对坐标
        x_center = (x1 + x2) / 2 / img_w
        y_center = (y1 + y2) / 2 / img_h
        width = (x2 - x1) / img_w
        height = (y2 - y1) / img_h
        
        return [x_center, y_center, width, height]
    
    def generate_yolo_labels(self, image_path, detections, class_id):
        """生成YOLO格式的标签文件"""
        label_content = []
        
        for detection in detections:
            bbox_yolo = detection['bbox_yolo']
            line = f"{class_id} {bbox_yolo[0]:.6f} {bbox_yolo[1]:.6f} {bbox_yolo[2]:.6f} {bbox_yolo[3]:.6f}\n"
            label_content.append(line)
        
        return ''.join(label_content)
    
    def process_animal_category(self, animal, class_id):
        """处理单个动物类别的所有图像"""
        animal_dir = self.input_dir / animal
        
        if not animal_dir.exists():
            print(f"警告: {animal} 文件夹不存在")
            return 0
        
        # 创建输出目录
        output_animal_dir = self.output_dir / animal
        output_animal_dir.mkdir(exist_ok=True)
        
        # 获取所有图像文件
        image_files = []
        for ext in self.supported_formats:
            image_files.extend(animal_dir.glob(f"*{ext}"))
        
        if not image_files:
            print(f"警告: {animal} 文件夹中没有图像文件")
            return 0
        
        processed_count = 0
        
        # 处理每个图像文件
        for image_path in tqdm(image_files, desc=f"处理 {animal}"):
            try:
                # 检测图像中的目标
                detections = self.detect_objects(image_path)
                
                if detections:
                    # 生成标签文件
                    label_content = self.generate_yolo_labels(image_path, detections, class_id)
                    
                    # 保存标签文件
                    label_filename = image_path.stem + ".txt"
                    label_path = output_animal_dir / label_filename
                    
                    with open(label_path, 'w', encoding='utf-8') as f:
                        f.write(label_content)
                    
                    # 复制图像文件到输出目录
                    output_image_path = output_animal_dir / image_path.name
                    shutil.copy2(image_path, output_image_path)
                    
                    processed_count += 1
                    
            except Exception as e:
                print(f"处理失败 {image_path}: {e}")
        
        return processed_count
    
    def generate_dataset_yaml(self, animal_classes):
        """生成YOLO数据集配置文件"""
        dataset_config = {
            'path': str(self.output_dir.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'nc': len(animal_classes),
            'names': {i: animal for i, animal in enumerate(animal_classes)}
        }
        
        yaml_path = self.output_dir / 'dataset.yaml'
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(dataset_config, f, default_flow_style=False, allow_unicode=True)
        
        return yaml_path
    
    def create_yolo_standard_structure(self):
        """创建标准YOLO数据结构"""
        # 创建images和labels目录
        images_dir = self.output_dir / 'images'
        labels_dir = self.output_dir / 'labels'
        
        for split in ['train', 'val', 'test']:
            (images_dir / split).mkdir(parents=True, exist_ok=True)
            (labels_dir / split).mkdir(parents=True, exist_ok=True)
        
        return images_dir, labels_dir
    
    def process_animal_category_standard(self, animal, class_id, images_dir, labels_dir):
        """处理单个动物类别的所有图像（标准结构）"""
        animal_dir = self.input_dir / animal
        
        if not animal_dir.exists():
            print(f"警告: {animal} 文件夹不存在")
            return 0
        
        # 获取所有图像文件
        image_files = []
        for ext in self.supported_formats:
            image_files.extend(animal_dir.glob(f"*{ext}"))
        
        if not image_files:
            print(f"警告: {animal} 文件夹中没有图像文件")
            return 0
        
        processed_count = 0
        
        # 处理每个图像文件
        for image_path in tqdm(image_files, desc=f"处理 {animal}"):
            try:
                # 检测图像中的目标
                detections = self.detect_objects(image_path)
                
                if detections:
                    # 生成标签文件
                    label_content = self.generate_yolo_labels(image_path, detections, class_id)
                    
                    # 保存标签文件到labels目录
                    label_filename = image_path.stem + ".txt"
                    label_path = labels_dir / 'train' / label_filename
                    
                    with open(label_path, 'w', encoding='utf-8') as f:
                        f.write(label_content)
                    
                    # 复制图像文件到images目录
                    output_image_path = images_dir / 'train' / image_path.name
                    shutil.copy2(image_path, output_image_path)
                    
                    processed_count += 1
                    
            except Exception as e:
                print(f"处理失败 {image_path}: {e}")
        
        return processed_count
    
    def generate_labels_standard(self):
        """生成标准YOLO格式的标签数据"""
        print("开始使用YOLOv8生成标准YOLO格式标签数据...")
        print(f"输入目录: {self.input_dir}")
        print(f"输出目录: {self.output_dir}")
        
        # 获取所有动物类别
        animal_classes = self.get_animal_classes()
        print(f"检测到 {len(animal_classes)} 个动物类别: {animal_classes}")
        
        # 创建标准结构
        images_dir, labels_dir = self.create_yolo_standard_structure()
        
        total_processed = 0
        animal_stats = {}
        
        # 检查输入目录是否存在
        if not self.input_dir.exists():
            print(f"错误: 输入目录 {self.input_dir} 不存在")
            return 0
        
        # 处理每个动物类别
        for class_id, animal in enumerate(tqdm(animal_classes, desc="处理动物类别")):
            processed_count = self.process_animal_category_standard(animal, class_id, images_dir, labels_dir)
            animal_stats[animal] = processed_count
            total_processed += processed_count
            
            print(f"  ✓ {animal}: {processed_count} 张图像生成标签")
        
        # 生成数据集配置文件
        yaml_path = self.generate_dataset_yaml(animal_classes)
        
        # 生成统计报告
        self._generate_statistics_report(animal_stats, animal_classes, yaml_path)
        
        return total_processed
    
    def generate_labels(self):
        """生成标签数据（默认使用标准结构）"""
        return self.generate_labels_standard()
    
    def _generate_statistics_report(self, animal_stats, animal_classes, yaml_path):
        """生成统计报告"""
        print("\n" + "="*60)
        print("YOLOv8标签生成完成!")
        print("详细统计:")
        
        for animal in animal_classes:
            count = animal_stats.get(animal, 0)
            print(f"  ✓ {animal}: {count} 张图像")
        
        total_count = sum(animal_stats.values())
        print(f"\n总计处理: {total_count} 张图像")
        print(f"数据位置: {self.output_dir}")
        print(f"配置文件: {yaml_path}")
        
        # 保存统计信息
        stats_data = {
            'total_images': total_count,
            'animal_stats': animal_stats,
            'animal_classes': animal_classes,
            'dataset_yaml': str(yaml_path)
        }
        
        stats_file = self.output_dir / 'label_generation_stats.json'
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats_data, f, ensure_ascii=False, indent=2)
        
        print(f"统计信息已保存到: {stats_file}")

def main():
    """主函数"""
    # 创建标签生成器
    label_generator = YOLOv8LabelGenerator()
    
    # 生成标签数据
    total_processed = label_generator.generate_labels()
    
    print(f"\n[完成] YOLOv8标签生成完成!")
    print(f"处理图像数: {total_processed}")
    print("[下一步] 可以使用生成的标签数据进行目标检测模型训练")

if __name__ == "__main__":
    main()