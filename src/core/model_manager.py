#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
模型管理器 - 管理和加载训练好的模型
Model Manager - Manage and Load Trained Models
"""

# pyright配置指令
# pyright: reportMissingImports=false
# pyright: reportMissingModuleSource=false
# pyright: reportUnknownVariableType=false
# pyright: reportExplicitAny=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownArgumentType=false
# pyright: reportUnknownParameterType=false
# pyright: reportUnusedImport=false

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

# 标准库导入
import cv2
import numpy as np
from datetime import datetime

# 从 types.py 导入全局常量和类型
from ..type_definitions import (
    torch, YOLO, TORCH_AVAILABLE, YOLO_AVAILABLE
)

if TYPE_CHECKING:
    import numpy.typing as npt

logger = logging.getLogger(__name__)

class ModelManager:
    """模型管理器类"""
    
    def __init__(self, models_dir: str = "models") -> None:
        """初始化模型管理器
        
        Args:
            models_dir: 模型目录
        """
        self.models_dir: Path = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        # 存储加载的模型
        self.detection_models: dict[str, Any] = {}
        self.classification_models: dict[str, Any] = {}
        
        # 当前使用的模型
        self.current_detection_model: Any = None
        self.current_detection_model_name: str | None = None
        self.current_classification_model: Any = None
        self.current_classification_model_name: str | None = None
        
        # 模型信息缓存
        self.model_info_cache: dict[str, dict[str, Any]] = {}
        
        logger.info(f"模型管理器已初始化，模型目录: {self.models_dir}")
    
    def scan_models(self) -> dict[str, dict[str, Any]]:
        """扫描模型目录，返回可用的模型列表
        
        Returns:
            dict[str, dict[str, Any]]: 模型信息字典
        """
        models_info = {
            'detection_models': {},
            'classification_models': {}
        }
        
        try:
            # 扫描检测模型
            detection_patterns = [
                'animal_detection*.pt',
                'animal_detection*.pth',
                'yolo*.pt',
                'best.pt'
            ]
            
            for pattern in detection_patterns:
                for model_path in self.models_dir.glob(pattern):
                    if model_path.is_file():
                        # 检查是否有对应的信息文件
                        info_path = model_path.with_suffix('.json')
                        model_name = model_path.name
                        
                        # 获取模型大小和修改时间
                        stat = model_path.stat()
                        size_mb = stat.st_size / (1024 * 1024)
                        mod_time = datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M:%S')
                        
                        model_info = {
                            'path': str(model_path),
                            'name': model_name,
                            'size_mb': round(size_mb, 2),
                            'modified_time': mod_time,
                            'type': 'detection'
                        }
                        
                        # 如果有信息文件，加载它
                        if info_path.exists():
                            try:
                                with open(info_path, 'r') as f:
                                    additional_info = json.load(f)
                                model_info.update(additional_info)
                            except Exception as e:
                                logger.warning(f"加载模型信息失败 {info_path}: {e}")
                        
                        models_info['detection_models'][model_name] = model_info
            
            # 扫描分类模型
            classification_patterns = [
                'behavior_classification*.pt',
                'behavior_classification*.pth',
                'animal_behavior*.pt',
                'animal_behavior*.pth',
                'classification*.pt',
                'classification*.pth'
            ]
            
            for pattern in classification_patterns:
                for model_path in self.models_dir.glob(pattern):
                    if model_path.is_file():
                        # 检查是否有对应的信息文件
                        info_path = model_path.with_suffix('.json')
                        model_name = model_path.name
                        
                        # 获取模型大小和修改时间
                        stat = model_path.stat()
                        size_mb = stat.st_size / (1024 * 1024)
                        mod_time = datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M:%S')
                        
                        model_info = {
                            'path': str(model_path),
                            'name': model_name,
                            'size_mb': round(size_mb, 2),
                            'modified_time': mod_time,
                            'type': 'classification'
                        }
                        
                        # 如果有信息文件，加载它
                        if info_path.exists():
                            try:
                                with open(info_path, 'r') as f:
                                    additional_info = json.load(f)
                                model_info.update(additional_info)
                            except Exception as e:
                                logger.warning(f"加载模型信息失败 {info_path}: {e}")
                        
                        models_info['classification_models'][model_name] = model_info
            
            # 缓存结果
            self.model_info_cache = models_info
            
            logger.info(f"扫描完成: {len(models_info['detection_models'])} 个检测模型, {len(models_info['classification_models'])} 个分类模型")
            
            return models_info
            
        except Exception as e:
            logger.error(f"扫描模型目录时出错: {e}")
            return {'detection_models': {}, 'classification_models': {}}
    
    def load_detection_model(self, model_name: str, device: str | None = None) -> bool:
        """加载检测模型
        
        Args:
            model_name: 模型名称
            device: 计算设备
            
        Returns:
            bool: 是否加载成功
        """
        try:
            # 检查是否已经加载
            if model_name in self.detection_models:
                self.current_detection_model = self.detection_models[model_name]
                self.current_detection_model_name = model_name
                logger.info(f"使用已加载的检测模型: {model_name}")
                return True
            
            # 查找模型路径
            model_path = self.models_dir / model_name
            if not model_path.exists():
                logger.error(f"检测模型文件不存在: {model_path}")
                return False
            
            # 加载模型
            logger.info(f"加载检测模型: {model_path}")
            if not YOLO_AVAILABLE or not YOLO:
                logger.error("YOLO不可用，无法加载检测模型")
                return False
            
            model: Any = YOLO(str(model_path))
            
            if device:
                # 确保模型有to方法
                if hasattr(model, 'to'):
                    model.to(device)
                else:
                    logger.warning(f"模型不支持设备转移: {model_name}")
            
            # 存储模型
            self.detection_models[model_name] = model
            self.current_detection_model = model
            self.current_detection_model_name = model_name
            
            logger.info(f"检测模型加载成功: {model_name}")
            return True
            
        except Exception as e:
            logger.error(f"加载检测模型失败 {model_name}: {e}")
            return False
    
    def load_classification_model(self, model_name: str, device: str | None = None) -> bool:
        """加载分类模型
        
        Args:
            model_name: 模型名称
            device: 计算设备
            
        Returns:
            bool: 是否加载成功
        """
        try:
            # 检查是否已经加载
            if model_name in self.classification_models:
                self.current_classification_model = self.classification_models[model_name]
                self.current_classification_model_name = model_name
                logger.info(f"使用已加载的分类模型: {model_name}")
                return True
            
            # 查找模型路径
            model_path = self.models_dir / model_name
            if not model_path.exists():
                logger.error(f"分类模型文件不存在: {model_path}")
                return False
            
            # 加载模型
            logger.info(f"加载分类模型: {model_path}")
            
            # 检查模型文件
            if model_path.suffix == '.pt' or model_path.suffix == '.pth':
                # 首先尝试作为YOLO模型加载
                try:
                    if not YOLO or not YOLO_AVAILABLE:
                        raise ImportError("YOLO不可用")
                    model: Any = YOLO(str(model_path))
                    if device:
                        # 确保模型有to方法
                        if hasattr(model, 'to'):
                            model.to(device)
                        else:
                            logger.warning(f"YOLO模型不支持设备转移: {model_name}")
                    
                    # 检查是否是YOLO模型
                    if hasattr(model, 'model') and hasattr(model.model, 'nc'):
                        # 这是YOLO模型
                        self.classification_models[model_name] = {
                            'model': model,
                            'type': 'yolo',
                            'num_classes': model.model.nc,
                            'class_names': model.names
                        }
                        
                        self.current_classification_model = self.classification_models[model_name]
                        self.current_classification_model_name = model_name
                        
                        logger.info(f"分类模型(YOLO)加载成功: {model_name}")
                        return True
                except:
                    # 如果YOLO加载失败，尝试作为传统分类模型加载
                    pass
                
                # 加载传统PyTorch模型
                if not TORCH_AVAILABLE:
                    logger.error("PyTorch不可用，无法加载传统分类模型")
                    return False
                
                checkpoint = torch.load(model_path, map_location=device or 'cpu', weights_only=False)
                
                # 获取模型信息
                model_name_in_checkpoint = checkpoint.get('model_name', 'resnet50')
                num_classes = checkpoint.get('num_classes', 10)
                idx_to_class = checkpoint.get('idx_to_class', {})
                
                # 重建模型
                if model_name_in_checkpoint.startswith('resnet'):
                    try:
                        from torchvision import models
                        if model_name_in_checkpoint == 'resnet18':
                            model = models.resnet18(pretrained=False)
                        elif model_name_in_checkpoint == 'resnet34':
                            model = models.resnet34(pretrained=False)
                        elif model_name_in_checkpoint == 'resnet50':
                            model = models.resnet50(pretrained=False)
                        elif model_name_in_checkpoint == 'resnet101':
                            model = models.resnet101(pretrained=False)
                        else:
                            raise ValueError(f"不支持的ResNet模型: {model_name_in_checkpoint}")
                        
                        if not TORCH_AVAILABLE:
                            logger.error("PyTorch不可用，无法修改模型")
                            return False
                        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
                    except ImportError:
                        logger.error("torchvision不可用，无法加载ResNet模型")
                        return False
                else:
                    raise ValueError(f"不支持的模型: {model_name_in_checkpoint}")
                
                # 加载权重
                model.load_state_dict(checkpoint['model_state_dict'])
                model.eval()
                
                if device:
                    # 确保模型有to方法
                    if hasattr(model, 'to'):
                        model.to(device)
                    else:
                        logger.warning(f"PyTorch模型不支持设备转移: {model_name}")
                
                # 存储模型和相关信息
                self.classification_models[model_name] = {
                    'model': model,
                    'type': 'traditional',
                    'idx_to_class': idx_to_class,
                    'num_classes': num_classes,
                    'model_name_in_checkpoint': model_name_in_checkpoint
                }
                
                self.current_classification_model = self.classification_models[model_name]
                self.current_classification_model_name = model_name
                
                logger.info(f"分类模型加载成功: {model_name}")
                return True
            else:
                logger.error(f"不支持的模型格式: {model_path.suffix}")
                return False
                
        except Exception as e:
            logger.error(f"加载分类模型失败 {model_name}: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def get_current_detection_model(self) -> Any:
        """获取当前加载的检测模型
        
        Returns:
            当前加载的检测模型
        """
        return self.current_detection_model
    
    def get_current_classification_model(self) -> Any:
        """获取当前加载的分类模型
        
        Returns:
            当前加载的分类模型和信息
        """
        return self.current_classification_model
    
    def get_current_model_names(self) -> tuple[str | None, str | None]:
        """获取当前使用的模型名称
        
        Returns:
            tuple[str | None, str | None]: (检测模型名称, 分类模型名称)
        """
        return self.current_detection_model_name, self.current_classification_model_name
    
    def predict_animals(self, image: np.ndarray, conf_threshold: float = 0.5) -> list[dict[str, Any]]:
        """使用当前检测模型预测动物
        
        Args:
            image: 输入图像
            conf_threshold: 置信度阈值
            
        Returns:
            list[dict[str, Any]]: 检测结果列表
        """
        try:
            if not self.current_detection_model:
                logger.error("没有加载检测模型")
                return []
            
            # 进行预测
            results = self.current_detection_model(image, conf=conf_threshold, verbose=False)
            
            # 处理结果
            detections = []
            if results and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                for i in range(len(boxes)):
                    if not TORCH_AVAILABLE:
                        continue  # 如果torch不可用，跳过处理
                        
                    x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
                    conf = float(boxes.conf[i].cpu().numpy())
                    cls = int(boxes.cls[i].cpu().numpy())
                    
                    # 获取类别名称
                    class_name = self.current_detection_model.names[cls] if cls in self.current_detection_model.names else 'standing'
                    
                    detections.append({
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': conf,
                        'class_id': cls,
                        'class_name': class_name
                    })
            
            return detections
            
        except Exception as e:
            logger.error(f"预测动物时出错: {e}")
            return []
    
    def predict_behaviors(self, animal_images: list[np.ndarray]) -> list[dict[str, Any]]:
        """使用当前分类模型预测行为
        
        Args:
            animal_images: 动物图像列表
            
        Returns:
            list[dict[str, Any]]: 行为预测结果列表
        """
        try:
            if not self.current_classification_model:
                logger.error("没有加载分类模型")
                return []
            
            model_info = self.current_classification_model
            model_type = model_info.get('type', 'traditional')
            
            behaviors = []
            
            # 导入必要的库
            if not TORCH_AVAILABLE:
                logger.error("PyTorch不可用，无法进行行为预测")
                return []
            
            if model_type == 'yolo':
                # 处理YOLO模型
                model = model_info['model']
                class_names = model_info.get('class_names', {})
                
                for i, animal_img in enumerate(animal_images):
                    try:
                        # 确保是RGB格式
                        if len(animal_img.shape) == 3 and animal_img.shape[2] == 3:
                            img_rgb = cv2.cvtColor(animal_img, cv2.COLOR_BGR2RGB)
                        else:
                            img_rgb = animal_img
                        
                        # 使用YOLO进行预测
                        results = model(img_rgb, conf=0.1, verbose=False)
                        
                        if results and len(results[0].boxes) > 0:
                            # 获取最高置信度的检测结果
                            boxes = results[0].boxes
                            
                            if TORCH_AVAILABLE:
                                # 确保torch在当前作用域中可用
                                try:
                                    from ..type_definitions import torch as local_torch
                                    best_idx = int(local_torch.argmax(boxes.conf).item())
                                    conf = float(boxes.conf[best_idx].cpu().numpy())
                                    cls = int(boxes.cls[best_idx].cpu().numpy())
                                except (ImportError, AttributeError):
                                    # 如果导入失败，使用备用方案
                                    import numpy as np
                                    conf_values = boxes.conf.cpu().numpy() if hasattr(boxes.conf, 'cpu') else boxes.conf
                                    best_idx = int(np.argmax(conf_values))
                                    conf = float(conf_values[best_idx])
                                    cls = int(boxes.cls[best_idx].cpu().numpy() if hasattr(boxes.cls, 'cpu') else boxes.cls[best_idx])
                            else:
                                # 备用方案：使用numpy
                                import numpy as np
                                conf_values = boxes.conf.cpu().numpy() if hasattr(boxes.conf, 'cpu') else boxes.conf
                                best_idx = int(np.argmax(conf_values))
                                conf = float(conf_values[best_idx])
                                cls = int(boxes.cls[best_idx].cpu().numpy() if hasattr(boxes.cls, 'cpu') else boxes.cls[best_idx])
                            
                            behavior_name = class_names.get(cls, f"class_{cls}")
                            
                            behaviors.append({
                                'animal_index': i,
                                'behavior': behavior_name,
                                'confidence': conf,
                                'class_id': cls
                            })
                        else:
                            # 没有检测到任何类别
                            behaviors.append({
                                'animal_index': i,
                                'behavior': 'standing',
                                'confidence': 0.0,
                                'class_id': -1
                            })
                            
                    except Exception as e:
                        logger.warning(f"预测第{i}个动物行为(YOLO)时出错: {e}")
                        behaviors.append({
                            'animal_index': i,
                            'behavior': 'standing',
                            'confidence': 0.0,
                            'class_id': -1
                        })
            else:
                # 处理传统分类模型
                model = model_info['model']
                idx_to_class = model_info['idx_to_class']
                
                # 导入必要的库
                import torch
                from torchvision import transforms
                
                # 定义变换
                transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
                
                for i, animal_img in enumerate(animal_images):
                    try:
                        # 转换为PIL图像
                        if len(animal_img.shape) == 3:
                            # 如果是BGR格式，转换为RGB
                            if animal_img.shape[2] == 3:
                                animal_img = cv2.cvtColor(animal_img, cv2.COLOR_BGR2RGB)
                        
                        from PIL import Image
                        pil_img = Image.fromarray(animal_img)
                        
                        # 应用变换
                        input_tensor = transform(pil_img).unsqueeze(0)
                        
                        # 移动到正确的设备
                        device = next(model.parameters()).device
                        input_tensor = input_tensor.to(device)
                        
                        # 进行预测
                        if not TORCH_AVAILABLE:
                            logger.error("PyTorch不可用，无法进行预测")
                            continue
                        
                        # 确保torch在当前作用域中可用
                        try:
                            from ..type_definitions import torch as local_torch
                            
                            with local_torch.no_grad():
                                outputs = model(input_tensor)
                                probs = local_torch.nn.functional.softmax(outputs, dim=1)
                                confidence, predicted = local_torch.max(probs, 1)
                                
                                confidence = float(confidence.item())
                                predicted_class = int(predicted.item())
                            
                                # 获取类别名称
                                behavior_name = idx_to_class.get(predicted_class, f"class_{predicted_class}")
                                
                                # 添加成功预测的结果
                                behaviors.append({
                                    'animal_index': i,
                                    'behavior': behavior_name,
                                    'confidence': confidence,
                                    'class_id': predicted_class
                                })
                        
                        except (ImportError, AttributeError) as e:
                            logger.warning(f"torch导入或使用失败: {e}")
                            behaviors.append({
                                'animal_index': i,
                                'behavior': 'standing',
                                'confidence': 0.0,
                                'class_id': -1
                            })
                        
                    except Exception as e:
                        logger.warning(f"预测第{i}个动物行为(传统)时出错: {e}")
                        behaviors.append({
                            'animal_index': i,
                            'behavior': 'standing',
                            'confidence': 0.0,
                            'class_id': -1
                        })
            
            return behaviors
            
        except Exception as e:
            logger.error(f"预测行为时出错: {e}")
            return []
    
    def predict_combined(self, image: np.ndarray, conf_threshold: float = 0.5) -> dict[str, Any]:
        """使用组合系统进行预测（检测+分类）
        
        Args:
            image: 输入图像
            conf_threshold: 置信度阈值
            
        Returns:
            dict[str, Any]: 预测结果
        """
        try:
            # 1. 检测动物
            detections = self.predict_animals(image, conf_threshold)
            
            # 2. 进行场景/行为分类
            behaviors = []
            if self.current_classification_model:
                # 对整张图片进行场景分类（而不是动物区域）
                behaviors = self.predict_behaviors([image])
            
            # 3. 组合结果
            results = []
            behavior_for_all = behaviors[0] if behaviors else None
            
            for i, detection in enumerate(detections):
                logger.info(f"处理检测 {i}: {detection}")
                logger.info(f"检测类型: {type(detection)}")
                
                try:
                    # 创建新的结果字典，避免copy问题
                    result = {
                        'bbox': detection.get('bbox', [0, 0, 0, 0]),
                        'confidence': detection.get('confidence', 0.0),
                        'class_id': detection.get('class_id', 0),
                        'class_name': detection.get('class_name', 'standing')
                    }
                    
                    # 为所有检测到的动物分配同一个行为分类结果
                    if behavior_for_all:
                        result['behavior'] = behavior_for_all['behavior']
                        result['behavior_confidence'] = behavior_for_all['confidence']
                    else:
                        result['behavior'] = 'standing'
                        result['behavior_confidence'] = 0.0
                    
                    results.append(result)
                except Exception as e:
                    logger.error(f"处理检测结果时出错: {e}")
                    # 创建一个默认的检测结果
                    result = {
                        'bbox': [0, 0, 0, 0],
                        'confidence': 0.0,
                        'class_id': 0,
                        'class_name': 'standing',
                        'behavior': 'standing',
                        'behavior_confidence': 0.0
                    }
                    results.append(result)
            
            return {
                'success': True,
                'detections': results,
                'model_names': {
                    'detection': self.current_detection_model_name,
                    'classification': self.current_classification_model_name
                }
            }
            
        except Exception as e:
            logger.error(f"组合预测时出错: {e}")
            return {
                'success': False,
                'error': str(e)
            }

def main():
    """主函数 - 测试模型管理器"""
    import argparse
    import cv2
    import matplotlib.pyplot as plt
    
    parser = argparse.ArgumentParser(description='模型管理器测试')
    parser.add_argument('--models-dir', type=str, default='models', help='模型目录')
    parser.add_argument('--scan', action='store_true', help='扫描模型目录')
    parser.add_argument('--load-detection', type=str, help='加载指定的检测模型')
    parser.add_argument('--load-classification', type=str, help='加载指定的分类模型')
    parser.add_argument('--test-image', type=str, help='测试图像路径')
    parser.add_argument('--device', type=str, help='计算设备')
    
    args = parser.parse_args()
    
    # 创建模型管理器
    manager = ModelManager(args.models_dir)
    
    # 扫描模型目录
    if args.scan:
        models_info = manager.scan_models()
        
        print("=" * 60)
        print("可用检测模型:")
        print("=" * 60)
        for name, info in models_info['detection_models'].items():
            print(f"名称: {name}")
            print(f"路径: {info['path']}")
            print(f"大小: {info['size_mb']} MB")
            print(f"修改时间: {info['modified_time']}")
            print("-" * 40)
        
        print("\n可用分类模型:")
        print("=" * 60)
        for name, info in models_info['classification_models'].items():
            print(f"名称: {name}")
            print(f"路径: {info['path']}")
            print(f"大小: {info['size_mb']} MB")
            print(f"修改时间: {info['modified_time']}")
            print("-" * 40)
    
    # 加载检测模型
    if args.load_detection:
        success = manager.load_detection_model(args.load_detection, args.device)
        if success:
            print(f"成功加载检测模型: {args.load_detection}")
        else:
            print(f"加载检测模型失败: {args.load_detection}")
    
    # 加载分类模型
    if args.load_classification:
        success = manager.load_classification_model(args.load_classification, args.device)
        if success:
            print(f"成功加载分类模型: {args.load_classification}")
        else:
            print(f"加载分类模型失败: {args.load_classification}")
    
    # 测试预测
    if args.test_image:
        print(f"\n测试图像: {args.test_image}")
        image = cv2.imread(args.test_image)
        if image is None:
            print(f"错误: 无法读取图像 {args.test_image}")
            return
        
        # 转换为RGB格式
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 进行预测
        results = manager.predict_combined(image_rgb)
        
        if results['success']:
            print(f"检测到 {len(results['detections'])} 个动物")
            
            # 在图像上绘制结果
            image_with_results = image_rgb.copy()
            
            for i, detection in enumerate(results['detections']):
                x1, y1, x2, y2 = detection['bbox']
                confidence = detection['confidence']
                class_name = detection['class_name']
                behavior = detection.get('behavior', 'unknown')
                behavior_conf = detection.get('behavior_confidence', 0.0)
                
                # 绘制边界框
                cv2.rectangle(image_with_results, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # 绘制标签
                label = f"{class_name}: {confidence:.2f}, {behavior}: {behavior_conf:.2f}"
                cv2.putText(image_with_results, label, (x1, y1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                print(f"动物 {i+1}: {class_name} (置信度: {confidence:.2f}), 行为: {behavior} (置信度: {behavior_conf:.2f})")
            
            # 显示结果
            plt.figure(figsize=(12, 8))
            plt.imshow(image_with_results)
            plt.title('Animal Detection and Behavior Recognition')
            plt.axis('off')
            plt.tight_layout()
            plt.show()
        else:
            print(f"预测失败: {results.get('error', '未知错误')}")

if __name__ == '__main__':
    main()