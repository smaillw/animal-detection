#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
动物检测模型训练脚本 - 适配augmented_dataset
使用YOLOv8进行16种动物的目标检测
"""

import os
import sys
from pathlib import Path
import yaml
import random
import shutil

try:
    from ultralytics import YOLO
    import torch
    print("✓ 深度学习库已加载")
except ImportError as e:
    print("✗ 缺少必要的深度学习库")
    print("请运行: pip install ultralytics torch")
    sys.exit(1)

class AnimalDetectionTrainer:
    def __init__(self, data_dir=None):
        # 设置数据目录为当前脚本所在目录的augmented_dataset
        if data_dir is None:
            script_dir = Path(__file__).parent
            self.data_dir = script_dir / "augmented_dataset"
        else:
            self.data_dir = Path(data_dir)
        
        self.results_dir = Path("model_train2/training_results")
        self.results_dir.mkdir(exist_ok=True)
        
        # 训练配置（解决内存问题）
        self.training_config = {
            'model': 'yolov8n.pt',
            'epochs': 100,  
            'batch_size': 16,  
            'imgsz': 320, 
            'lr0': 0.001,  
            'patience': 10,  
            'workers': 8,  
            'device': 0,  # 使用GPU 0
            'task': 'detect'
        }
    
    def check_dataset_structure(self):
        """检查数据集结构并修复"""
        print("检查数据集结构...")
        
        if not self.data_dir.exists():
            print(f"错误: 数据集目录 {self.data_dir} 不存在")
            return False
        
        # 检查YAML文件
        yaml_file = self.data_dir / "dataset.yaml"
        if not yaml_file.exists():
            print(f"错误: 数据集配置文件 {yaml_file} 不存在")
            return False
        
        # 检查训练集
        train_images_dir = self.data_dir / "images" / "train"
        train_labels_dir = self.data_dir / "labels" / "train"
        
        if not train_images_dir.exists() or not train_labels_dir.exists():
            print("错误: 训练集目录不存在")
            return False
        
        # 统计训练集
        train_images = len(list(train_images_dir.glob("*.jpg"))) + len(list(train_images_dir.glob("*.png")))
        train_labels = len(list(train_labels_dir.glob("*.txt")))
        
        print(f"训练图片: {train_images} 张")
        print(f"训练标签: {train_labels} 个")
        
        if train_images == 0:
            print("错误: 训练集为空")
            return False
        
        # 检查验证集，如果不存在则创建
        val_images_dir = self.data_dir / "images" / "val"
        val_labels_dir = self.data_dir / "labels" / "val"
        
        # 检查验证集是否存在且有图片文件
        val_images_exist = val_images_dir.exists() and len(list(val_images_dir.glob("*.jpg"))) > 0
        val_labels_exist = val_labels_dir.exists() and len(list(val_labels_dir.glob("*.txt"))) > 0
        
        if not (val_images_exist and val_labels_exist):
            print("创建验证集...")
            if not self.create_validation_set():
                return False
        else:
            print("✓ 验证集已存在")
        
        # 确保YAML文件路径正确
        self.ensure_yaml_paths(yaml_file)
        
        return str(yaml_file)
    
    def create_validation_set(self):
        """从训练集创建验证集"""
        train_images_dir = self.data_dir / "images" / "train"
        train_labels_dir = self.data_dir / "labels" / "train"
        val_images_dir = self.data_dir / "images" / "val"
        val_labels_dir = self.data_dir / "labels" / "val"
        
        # 创建验证集目录
        val_images_dir.mkdir(parents=True, exist_ok=True)
        val_labels_dir.mkdir(parents=True, exist_ok=True)
        
        # 获取所有图片文件
        image_files = list(train_images_dir.glob("*.jpg")) + list(train_images_dir.glob("*.png"))
        
        if len(image_files) == 0:
            print("错误: 训练集为空")
            return False
        
        # 随机选择10%作为验证集（避免数据量太大）
        val_count = min(1000, int(len(image_files) * 0.1))  # 最多1000张
        val_files = random.sample(image_files, val_count)
        
        print(f"从训练集分割 {val_count} 张图片作为验证集")
        
        moved_count = 0
        for image_file in val_files:
            label_file = train_labels_dir / f"{image_file.stem}.txt"
            
            if label_file.exists():
                # 复制文件到验证集（不移动，保留原始数据）
                shutil.copy2(str(image_file), str(val_images_dir / image_file.name))
                shutil.copy2(str(label_file), str(val_labels_dir / label_file.name))
                moved_count += 1
        
        print(f"✓ 验证集创建完成: {moved_count} 张图片")
        return True
    
    def ensure_yaml_paths(self, yaml_file):
        """确保YAML文件路径正确"""
        try:
            with open(yaml_file, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
            
            # 确保路径是绝对路径
            if 'path' not in data or data['path'] == '.':
                data['path'] = str(self.data_dir.absolute())
            
            # 确保训练和验证路径正确
            if 'train' not in data:
                data['train'] = 'images/train'
            if 'val' not in data:
                data['val'] = 'images/val'
            
            with open(yaml_file, 'w', encoding='utf-8') as f:
                yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
            
            print("✓ YAML文件路径已确认")
        except Exception as e:
            print(f"警告: YAML文件检查失败: {e}")
    
    def download_model(self):
        """下载预训练模型"""
        print("检查预训练模型...")
        
        model_path = Path(self.training_config['model'])
        if model_path.exists():
            print(f"✓ 预训练模型已存在: {model_path}")
            return True
        
        try:
            print("下载YOLOv8模型...")
            model = YOLO(self.training_config['model'])
            print("✓ 模型下载成功")
            return True
        except Exception as e:
            print(f"✗ 模型下载失败: {e}")
            return False
    
    def train_model(self):
        """训练模型"""
        print("开始训练模型...")
        
        # 检查GPU可用性
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"使用设备: {device}")
        
        # 准备数据集
        yaml_file = self.check_dataset_structure()
        if not yaml_file:
            return False
        
        # 下载模型
        if not self.download_model():
            return False
        
        # 加载预训练模型
        try:
            model = YOLO(self.training_config['model'])
            print("✓ 预训练模型加载成功")
        except Exception as e:
            print(f"✗ 模型加载失败: {e}")
            return False
        
        # 训练模型
        try:
            print("\n开始训练...")
            print("训练配置:")
            for key, value in self.training_config.items():
                print(f"  {key}: {value}")
            
            results = model.train(
                data=str(yaml_file),
                epochs=self.training_config['epochs'],
                batch=self.training_config['batch_size'],
                imgsz=self.training_config['imgsz'],
                lr0=self.training_config['lr0'],
                patience=self.training_config['patience'],
                workers=self.training_config['workers'],
                device=self.training_config['device'],
                project=str(self.results_dir),
                name='animal_detection',
                exist_ok=True,
                task='detect'
            )
            
            print("\n✓ 模型训练完成")
            return True
            
        except Exception as e:
            print(f"✗ 训练失败: {e}")
            return False
    
    def evaluate_model(self):
        """评估模型"""
        print("评估模型性能...")
        
        best_model_path = self.results_dir / 'animal_detection' / 'weights' / 'best.pt'
        
        if not best_model_path.exists():
            print("警告: 未找到训练好的模型")
            return False
        
        try:
            model = YOLO(str(best_model_path))
            
            # 在验证集上评估
            results = model.val()
            
            print("\n模型评估结果:")
            print(f"  精确率 (mAP@0.5): {results.box.map50:.2%}")
            print(f"  mAP@0.5:0.95: {results.box.map:.2%}")
            print(f"  精确率: {results.box.precision:.2%}")
            print(f"  召回率: {results.box.recall:.2%}")
            
            return True
            
        except Exception as e:
            print(f"评估失败: {e}")
            return False

def main():
    """主函数"""
    print("=== 动物检测模型训练 ===")
    print("数据集: augmented_dataset")
    print("目标: 训练16种动物的目标检测模型")
    print("注意: 使用低内存配置解决页面文件问题")
    print("=" * 50)
    
    trainer = AnimalDetectionTrainer()
    
    # 1. 训练模型
    print("\n步骤1: 训练模型")
    if trainer.train_model():
        print("\n✓ 模型训练成功")
    else:
        print("\n✗ 模型训练失败")
        return
    
    # 2. 评估模型
    print("\n步骤2: 评估模型")
    if trainer.evaluate_model():
        print("\n✓ 模型评估完成")
    else:
        print("\n✗ 模型评估失败")
    
    print("\n" + "="*50)
    print("[完成] 训练流程结束")
    print("模型保存在: training_results/animal_detection")
    print("提示: 可以尝试增加Windows页面文件大小以获得更好的性能")

if __name__ == "__main__":
    main()