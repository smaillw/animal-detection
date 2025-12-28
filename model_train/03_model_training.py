#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
动物行为分类模型训练脚本
使用YOLOv8进行图像分类
"""

import os
import sys
from pathlib import Path
import yaml
from tqdm import tqdm
import time
import shutil
import random

# 检查ultralytics是否安装
try:
    from ultralytics import YOLO
    import torch
    print("✓ 深度学习库已加载")
except ImportError as e:
    print("✗ 缺少必要的深度学习库")
    print("请运行: pip install ultralytics torch")
    sys.exit(1)

class AnimalBehaviorTrainer:
    def __init__(self, data_dir="preprocessed_dataset"):
        # 使用当前脚本所在目录的相对路径
        script_dir = Path(__file__).parent
        self.data_dir = script_dir / data_dir
        self.results_dir = script_dir / "training_results"
        self.results_dir.mkdir(exist_ok=True)
        
        # 行为类别（4类明显行为）
        self.behaviors = [
            "running", "standing", "eating", "sleeping"
        ]
        
        # 训练配置
        self.training_config = {
            'model': 'yolov8n-cls.pt',
            'epochs': 100,
            'batch_size': 32,
            'imgsz': 224,
            'lr0': 0.001,
            'patience': 10,
            'workers': 4
        }
    
    def check_split_dataset_exists(self):
        """检查是否已存在划分好的数据集"""
        script_dir = Path(__file__).parent
        split_dir = script_dir / "preprocessed_dataset_split"
        train_dir = split_dir / "train"
        val_dir = split_dir / "val"
        
        # 检查划分目录是否存在且包含所有行为类别
        if not (train_dir.exists() and val_dir.exists()):
            return False
        
        # 检查每个行为类别在两个划分中都有数据
        for behavior in self.behaviors:
            train_behavior_dir = train_dir / behavior
            val_behavior_dir = val_dir / behavior
            
            if not (train_behavior_dir.exists() and 
                    val_behavior_dir.exists()):
                return False
            
            # 检查每个文件夹中是否有图片
            train_files = list(train_behavior_dir.glob("*.jpg")) + list(train_behavior_dir.glob("*.png"))
            val_files = list(val_behavior_dir.glob("*.jpg")) + list(val_behavior_dir.glob("*.png"))
            
            if len(train_files) == 0 or len(val_files) == 0:
                return False
        
        return True
    
    def prepare_dataset(self):
        """准备数据集"""
        print("准备数据集...")
        
        # 检查是否已存在划分好的数据集
        if self.check_split_dataset_exists():
            print("✓ 发现已划分的数据集，直接使用")
            self.use_split_dataset = True
            return True
        
        # 检查原始数据集是否存在
        if not self.data_dir.exists():
            print(f"错误: 数据集目录 {self.data_dir} 不存在")
            print("请先运行数据预处理脚本")
            return False
        
        # 检查每个行为类别的数据
        behavior_counts = {}
        total_images = 0
        
        # 使用进度条显示数据检查过程
        print("检查数据文件...")
        for behavior in tqdm(self.behaviors, desc="检查类别"):
            behavior_dir = self.data_dir / behavior
            if behavior_dir.exists():
                image_files = list(behavior_dir.glob("*.jpg")) + list(behavior_dir.glob("*.png"))
                behavior_counts[behavior] = len(image_files)
                total_images += len(image_files)
            else:
                print(f"\n  警告: {behavior} 文件夹不存在")
                behavior_counts[behavior] = 0
        
        # 显示详细统计信息
        print("\n数据集统计:")
        for behavior, count in behavior_counts.items():
            status = "✓" if count > 0 else "✗"
            print(f"  {status} {behavior}: {count} 张图片")
        
        # 检查数据是否足够
        min_count = min(behavior_counts.values())
        if min_count == 0:
            print("\n错误: 某些行为类别没有数据")
            return False
        
        print(f"\n数据集准备完成")
        print(f"总图片数: {total_images}")
        print(f"最小类别数量: {min_count}")
        
        self.use_split_dataset = False
        return True
    
    def split_dataset(self, train_ratio=0.8, val_ratio=0.2):
        """划分训练集和验证集"""
        print("划分数据集...")
        
        script_dir = Path(__file__).parent
        split_dir = script_dir / "preprocessed_dataset_split"
        train_dir = split_dir / "train"
        val_dir = split_dir / "val"
        
        for dir_path in [train_dir, val_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        total_files = 0
        
        # 使用进度条显示数据集划分过程
        for behavior in tqdm(self.behaviors, desc="划分数据集"):
            behavior_dir = self.data_dir / behavior
            if not behavior_dir.exists():
                continue
                
            # 为每个行为创建子文件夹
            for split_dir_path in [train_dir, val_dir]:
                (split_dir_path / behavior).mkdir(exist_ok=True)
            
            # 获取所有图像文件
            image_files = list(behavior_dir.glob("*.jpg")) + list(behavior_dir.glob("*.png"))
            
            # 随机打乱
            random.shuffle(image_files)
            
            # 计算划分点
            n_total = len(image_files)
            n_train = int(n_total * train_ratio)
            
            # 划分文件
            train_files = image_files[:n_train]
            val_files = image_files[n_train:]
            
            # 复制文件到相应目录（使用进度条显示复制进度）
            all_files = [train_files, val_files]
            split_names = ["训练集", "验证集"]
            
            for i, files in enumerate(all_files):
                split_dirs = [train_dir, val_dir]
                target_dir = split_dirs[i] / behavior
                
                # 显示复制进度
                for file_path in tqdm(files, desc=f"复制 {behavior} {split_names[i]}", leave=False):
                    target_path = target_dir / file_path.name
                    shutil.copy2(file_path, target_path)
            
            total_files += n_total
            
        print(f"\n数据集划分完成，总计 {total_files} 张图片")
        return str(split_dir)
    
    def train_model(self):
        """训练模型"""
        print("开始训练模型...")
        
        # 检查GPU可用性
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"使用设备: {device}")
        
        # 加载预训练模型
        try:
            model = YOLO(self.training_config['model'])
            print("✓ 预训练模型加载成功")
        except Exception as e:
            print(f"✗ 模型加载失败: {e}")
            return False
        
        # 确定数据路径
        if hasattr(self, 'use_split_dataset') and self.use_split_dataset:
            script_dir = Path(__file__).parent
            data_path = str(script_dir / "preprocessed_dataset_split")
            print("✓ 使用已划分的数据集进行训练")
        else:
            # 如果没有已划分的数据集，先进行划分
            print("⚠ 未发现已划分的数据集，开始划分数据...")
            data_path = self.split_dataset()
            if not data_path:
                print("✗ 数据集划分失败")
                return False
            print("✓ 数据集划分完成")
        
        # 训练模型 - 使用分类模式
        try:
            # 确保在正确的工作目录下运行
            original_cwd = os.getcwd()
            os.chdir(str(script_dir))  # 切换到 model_train 目录
            
            results = model.train(
                data=data_path,
                epochs=self.training_config['epochs'],
                batch=self.training_config['batch_size'],
                imgsz=self.training_config['imgsz'],
                lr0=self.training_config['lr0'],
                patience=self.training_config['patience'],
                workers=self.training_config['workers'],
                project=str(self.results_dir),
                name='animal_behavior_classification',
                exist_ok=True,
                task='classify',  # 明确指定分类任务
                save=True,        # 保存中间结果
                verbose=True,     # 显示详细进度
                plots=True        # 生成训练图表
            )
            
            # 恢复原始工作目录
            os.chdir(original_cwd)
            
            print("✓ 模型训练完成")
            return True
            
        except Exception as e:
            print(f"✗ 训练失败: {e}")
            return False
    
    def evaluate_model(self):
        """评估模型"""
        print("评估模型性能...")
        
        # 查找最佳模型
        best_model_path = self.results_dir / 'animal_behavior_classification' / 'weights' / 'best.pt'
        
        if not best_model_path.exists():
            print("警告: 未找到训练好的模型")
            return False
        
        # 加载最佳模型
        try:
            model = YOLO(str(best_model_path))
            
            # 在验证集上评估
            results = model.val()
            
            print("模型评估结果:")
            print(f"  准确率: {results.top1:.2%}")
            print(f"  Top-5准确率: {results.top5:.2%}")
            
            return True
            
        except Exception as e:
            print(f"评估失败: {e}")
            return False

def main():
    """主函数"""
    
    print("=== 动物行为分类模型训练 ===")
    
    trainer = AnimalBehaviorTrainer()
    
    # 1. 准备数据集（自动检测是否已存在划分数据）
    if not trainer.prepare_dataset():
        return
    
    # 2. 训练模型（自动选择正确的数据路径）
    if trainer.train_model():
        print("\n✓ 模型训练成功")
    else:
        print("\n✗ 模型训练失败")
        return
    
    # 3. 评估模型
    if trainer.evaluate_model():
        print("\n✓ 模型评估完成")
    else:
        print("\n✗ 模型评估失败")
    
    print("\n[完成] 训练流程结束")
    print("模型保存在: training_results/animal_behavior_classification")
    
    # 显示使用的数据路径信息
    if hasattr(trainer, 'use_split_dataset') and trainer.use_split_dataset:
        print("使用的数据集: preprocessed_dataset_split/ (已划分)")
    else:
        print("使用的数据集: crawled_data/ (重新划分)")

if __name__ == "__main__":
    main()